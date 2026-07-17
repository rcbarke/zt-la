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
    "DIRECT_MCS_RL_CONTROLLER",
    "DQN_CONTROLLER",
    "FIG_DEFENSE_FILENAME_STEM",
    "FIG_URLLC_CDF_FILENAME_STEM",
    "PPO_9D_CONTROLLER",
    "PPO_FCH_CONTROLLER",
    "RL_ABLATION_CONTROLLERS",
    "RL_KPI_CLAIM_ARTIFACTS",
    "RL_KPI_TABLE_COLUMNS",
    "RL_KPI_TABLE_SCHEMA_VERSION",
    "TABLE_4_FILENAME_STEM",
    "TABLE_RL_KPI_FILENAME_STEM",
    "TABLE_RL_KPI_METRICS_FILENAME",
    "TABLE_TRAINING_DIAG_FILENAME_STEM",
    "TABLE_TRAINING_DIAG_METRICS_FILENAME",
    "URLLC_CDF_DEFAULT_CONTROLLERS",
    "URLLC_CDF_METRICS_FILENAME",
    "URLLC_REGIME_FLAT",
    "URLLC_REGIME_FREQ_SEL",
    "URLLC_SURFACE_FILENAME",
    "URLLC_SURFACE_SCHEMA_VERSION",
    "AlgorithmParams",
    "DefenseArtifactError",
    "RLKPITableRow",
    "VerifierTableRow",
    "build_defense_metrics",
    "build_table_rl_kpi_rows",
    "build_table_training_diag_rows",
    "build_urllc_packet_surface",
    "build_verifier_table_rows",
    "compute_urllc_deadline_slack",
    "emit_defense_body_snippets",
    "emit_ppo_zt_la_algorithm",
    "emit_verifier_table",
    "empirical_cdf",
    "load_algorithm_params",
    "load_defended_rue_metrics",
    "load_detection_metrics",
    "load_resilient_la_metrics",
    "load_rl_kpi_claims",
    "load_timing_metrics",
    "load_urllc_packet_surface",
    "load_urllc_regime_membership",
    "make_fig_defense",
    "make_fig_urllc_cdf",
    "make_table_rl_kpi",
    "make_table_training_diagnostics",
    "pareto_frontier_controllers",
    "render_table_rl_kpi",
    "render_table_training_diagnostics",
    "render_verifier_table",
    "select_defense_figure_cells",
    "write_defense_metrics",
    "write_urllc_packet_surface",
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
#: Paper-clean legend labels (Sprint R3.5). One concise, code-style label
#: per leg, mirrored pairs across learners: base vs ``_fch`` for both DQN
#: and PPO-ZT-LA. ``full_ppo_zt_la_9d`` IS the plain ``ppo_zt_la`` (the
#: manuscript's PPO-ZT-LA under the Run-4 base observation); the legacy
#: Phase-8 leg name maps to the same label, and the two never co-plot
#: (legacy payloads carry no 9d leg and vice versa). The unbounded
#: LOLLA-style contrast is labeled ``lolla_residual`` -- NOT ``ppo_zt_la``
#: -- because the manuscript reserves PPO-ZT-LA for the bounded-authority
#: design and the wide-authority rung is precisely its negation.
_FIG_CONTROLLER_LABELS: dict[str, str] = {
    NOMINAL_CONTROLLER: "no_defense",
    HARD_GUARD_CONTROLLER: "hard_guard",
    PPO_CONTROLLER: "ppo_zt_la",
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

# ---------------------------------------------------------------------------
# Sprint R2.3 (DEFENSE_PEER_REVIEW.md Part II, K8) -- URLLC deadline-slack CDF
# ---------------------------------------------------------------------------

FIG_URLLC_CDF_FILENAME_STEM: str = "fig_urllc_deadline_slack_cdf"
URLLC_CDF_METRICS_FILENAME: str = "urllc_cdf_metrics.json"
URLLC_SURFACE_FILENAME: str = "urllc_packet_surface.json"
URLLC_SURFACE_SCHEMA_VERSION: str = "r23.v1"

#: Observability-regime keys. The regime MEMBERSHIP (which channels are
#: flat vs frequency-selective) is deliberately NOT hardcoded here: it is
#: pinned in ``configs/paper/claim_anchor_map.yaml`` under
#: ``urllc_cdf_regimes:`` and read back by
#: :func:`load_urllc_regime_membership`, so a re-emit that silently
#: re-pools across the ladder boundary fails loud (K8 acceptance).
URLLC_REGIME_FLAT: str = "flat"
URLLC_REGIME_FREQ_SEL: str = "frequency_selective"
_URLLC_REGIME_ORDER: tuple[str, str] = (URLLC_REGIME_FLAT, URLLC_REGIME_FREQ_SEL)
_URLLC_REGIME_LABELS: dict[str, str] = {
    URLLC_REGIME_FLAT: "Flat-fading regime",
    URLLC_REGIME_FREQ_SEL: "Frequency-selective regime",
}

#: Part II fixes the reported controller set once; K8's three curves are
#: {nominal, hard_guard, full_ppo_zt_la_fch}. ``full_ppo_zt_la_fch`` is
#: the Run-5 (f_ch) leg name; pass ``controllers=`` explicitly to render
#: a Run-4-era surface (``full_ppo_zt_la``).
PPO_FCH_CONTROLLER: str = "full_ppo_zt_la_fch"
URLLC_CDF_DEFAULT_CONTROLLERS: tuple[str, ...] = (
    NOMINAL_CONTROLLER,
    HARD_GUARD_CONTROLLER,
    PPO_FCH_CONTROLLER,
)

#: K8 curve palette / styles. Extends the Fig-5 palette with the Part II
#: learner names so R2.4's six-controller contrast reuses the same map.
_URLLC_CONTROLLER_COLORS: dict[str, str] = {
    **_FIG_CONTROLLER_COLORS,
    "full_ppo_zt_la_fch": "#d62728",
    "full_ppo_zt_la_9d": "#9467bd",
    "direct_mcs_rl": "#ff7f0e",
    "dqn": "#2ca02c",
    "dqn_vanilla": "#98df8a",
}
_URLLC_CONTROLLER_LABELS: dict[str, str] = {
    **_FIG_CONTROLLER_LABELS,
    "full_ppo_zt_la_fch": "ppo_zt_la_fch",
    "full_ppo_zt_la_9d": "ppo_zt_la",
    "direct_mcs_rl": "lolla_residual",
    "dqn": "dqn_zt_la_fch",
    "dqn_vanilla": "dqn_zt_la",
}
_URLLC_CONTROLLER_LINESTYLES: dict[str, str] = {
    NOMINAL_CONTROLLER: ":",
    HARD_GUARD_CONTROLLER: "--",
}
_URLLC_FALLBACK_COLOR: str = "#8c564b"

URLLC_SLACK_SEMANTICS_NOTE: str = (
    "Per-packet signed deadline slack in slots. A URLLC packet arriving at "
    "slot t with a deadline window of W slots has deadline slot t+W-1; its "
    "delivery slot is the first slot t' >= t on the SAME leg with decoded[t'] "
    "== True (the earliest re-delivery opportunity the trace supports), and "
    "slack = (t+W-1) - t'. Under the frozen v1 single-attempt outcome model "
    "(metrics.deadline), W = 1 and urllc_deadline_met[t] == decoded[t], so met "
    "packets have slack 0 and missed packets have slack <= -1 (minus the "
    "number of slots past the deadline before the payload could first be "
    "delivered). A miss with no later decode in-trace is CENSORED: its slack "
    "is the trace-end bound (t+W-1) - n_slots and is flagged. Positive slack "
    "requires the Phase 3+ HARQ-aware deadline accounting; met/slack sign "
    "consistency is asserted and fails loud on disagreement."
)


# ---------------------------------------------------------------------------
# Sprint R2.4 (DEFENSE_PEER_REVIEW.md Part II) -- RL KPI table + Fig-6 contrast
# ---------------------------------------------------------------------------

#: Part II learner-contrast leg names (beyond the Fig-5 trio). These are the
#: exact ``--controllers`` leg names the R3.4 re-eval dispatches through
#: ``scripts/06_eval_resilient_la.py`` / ``scripts/07_eval_rue.py``.
DIRECT_MCS_RL_CONTROLLER: str = "direct_mcs_rl"
DQN_CONTROLLER: str = "dqn"
PPO_9D_CONTROLLER: str = "full_ppo_zt_la_9d"

#: The Part II reported-controller set, fixed once and reused by every KPI
#: (DEFENSE_PEER_REVIEW.md Part II preamble): nominal (no defense), the
#: verifier-gated quarantine, the unbounded LOLLA-style continuous residual,
#: the discrete-MCS DQN (item 2), the Run-4 observation residual (no f_ch),
#: and the Run-5 f_ch residual. Order is the Table IV / Fig. 6 render order.
RL_ABLATION_CONTROLLERS: tuple[str, ...] = (
    NOMINAL_CONTROLLER,
    HARD_GUARD_CONTROLLER,
    DIRECT_MCS_RL_CONTROLLER,
    DQN_CONTROLLER,
    PPO_9D_CONTROLLER,
    PPO_FCH_CONTROLLER,
)

RL_KPI_TABLE_SCHEMA_VERSION: str = "r24.v1"

#: PPO leg-name resolution order for extractors that must work against
#: both the R3.4 six-leg surface (fch / 9d) and Run-4-era surfaces
#: (plain full_ppo_zt_la). Sprint R3.5: the goodput-recovery extractor
#: resolves the defended ppo leg through this tuple after trying the
#: cell's own ladder_choice.
_PPO_LEG_NAMES: tuple[str, ...] = (
    PPO_FCH_CONTROLLER,
    PPO_9D_CONTROLLER,
    PPO_CONTROLLER,
)
TABLE_RL_KPI_FILENAME_STEM: str = "table_rl_kpi"
TABLE_RL_KPI_METRICS_FILENAME: str = "table_rl_kpi_metrics.json"
TABLE_TRAINING_DIAG_FILENAME_STEM: str = "table_training_diagnostics"
TABLE_TRAINING_DIAG_METRICS_FILENAME: str = "table_training_diagnostics_metrics.json"

#: Table IV column registry (Part II c1-c8), in render order. Each entry is
#: ``(kpi_key, source_metric_name, column_label, oscillatory_only)``:
#: ``kpi_key`` is the JSON-sidecar / claim-anchor key, ``source_metric_name``
#: is the bootstrap-block name the Sprint-R2.1 ``06_eval`` cell assembler
#: emits per controller, and ``oscillatory_only`` scopes K3 to the stratum
#: where jitter is the story (Part II K3 paper home: "oscillatory stratum
#: only"). K1 rates are the per-seed means of the R2.1 satisfaction
#: indicators; K2 is the intervention-economy pair; K4 is the ladder
#: headline.
RL_KPI_TABLE_COLUMNS: tuple[tuple[str, str, str, bool], ...] = (
    ("k1_sat_j_bler", "k1_sat_j_bler", "c1 K1 sat J_BLER", False),
    ("k1_sat_j_p99_urllc", "k1_sat_j_p99_urllc", "c2 K1 sat J_p99", False),
    ("k1_sat_j_fr", "k1_sat_j_fr", "c3 K1 sat J_FR", False),
    ("k1_sat_j_osc", "k1_sat_j_osc", "c4 K1 sat J_osc", False),
    ("k2_intervention_rate", "k2_intervention_rate", "c5 K2 interv. rate", False),
    ("k2_false_reject_rate_honest", "k2_false_reject_rate_honest", "c6 K2 honest FR", False),
    ("k3_mcs_variance", "mcs_variance", "c7 K3 MCS var (osc.)", True),
    (
        "k4_delta_rue_good_above_quarantine",
        "k4_delta_rue_good_above_quarantine",
        "c8 K4 dRUEgood",
        False,
    ),
)

#: The artifacts the ``rl_kpi_claims:`` block of
#: ``configs/paper/claim_anchor_map.yaml`` may bind against
#: (:func:`load_rl_kpi_claims`). Table IV cells + K4 headline bind into the
#: Table IV sidecar; K8 headline bands bind into the R2.3 CDF sidecar; the
#: K5/K6 rows bind into the training-diagnostics sidecar.
RL_KPI_CLAIM_ARTIFACTS: tuple[str, ...] = (
    TABLE_RL_KPI_METRICS_FILENAME,
    URLLC_CDF_METRICS_FILENAME,
    TABLE_TRAINING_DIAG_METRICS_FILENAME,
)

#: The joint objective of the per-stratum Pareto adjudication (mirrors the
#: Sprint-8.2 ``meta.objective`` triple): ``(metric, lower_is_better)``.
_PARETO_OBJECTIVE: tuple[tuple[str, bool], ...] = (
    ("empirical_bler", True),
    ("urllc_deadline_miss_p99", True),
    ("rue_good", False),
)

#: The K3 stratum scope (Part II: MCS-variance is reported for the family
#: where jitter is the story).
_OSCILLATORY_FAMILY: str = "oscillatory"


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
    controllers: Sequence[str] | None = None,
    stem: str = FIG_DEFENSE_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit the single Section V defense figure (hybrid ZT-LA ladder).

    Layout: 3 metric rows x one column per attack family; channels on
    the x axis; one bar group per channel (paired-bootstrap CI
    whiskers). The RUE row stacks the hatched ``rue_waste`` segment on
    top of the solid ``rue_good`` bar (their sum is the scheduled RUE),
    and carries the per-stratum ladder-choice star above the
    non-dominated prevention rung -- the figure IS the hybrid-ladder
    narrative, one verdict per stratum, never a pooled bar
    (OFFLINE_DEFENSE.md Sec. 9.4 / Sec. 12).

    Sprint R2.4 (DEFENSE_PEER_REVIEW.md Part II): ``controllers=``
    selects the rendered leg set. ``None`` (default) keeps the frozen
    Sprint-8.4 trio (nominal / hard_guard / full_ppo_zt_la); pass
    :data:`RL_ABLATION_CONTROLLERS` to render the Part II
    six-controller learner contrast against an R3.4 surface. A
    requested leg absent from EVERY selected cell fails loud listing
    the legs the surface carries. The RUE row additionally carries a
    Pareto-frontier overlay: an open circle marks every controller that
    is non-dominated on the joint objective (BLER, p99 URLLC miss,
    RUEgood) in that stratum (:func:`pareto_frontier_controllers`),
    computed per stratum and never collapsed. The pinned ladder-choice
    star (the Sprint-8.2 adjudication) is unchanged; the circle shows
    the frontier the star was chosen from.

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

    order = _FIG_CONTROLLER_ORDER if controllers is None else tuple(str(c) for c in controllers)
    if not order:
        raise DefenseArtifactError("controllers must be a non-empty sequence.")
    if len(set(order)) != len(order):
        raise DefenseArtifactError(f"controllers must be unique; got {order!r}")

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

    # Sprint R2.4: a requested leg absent from EVERY selected cell is a
    # surface/controller-set mismatch (e.g. the Part II six-set against a
    # Run-4-era emit), never a silent zero-height bar group.
    available: set[str] = set()
    for cell in selected.values():
        absolute = cell.get("absolute", {})
        if isinstance(absolute, Mapping):
            available.update(str(k) for k in absolute)
    missing_everywhere = [c for c in order if c not in available]
    if missing_everywhere:
        raise DefenseArtifactError(
            f"controller leg(s) {missing_everywhere!r} absent from every selected "
            f"cell's 'absolute' block; legs present: {sorted(available)!r}. Pass "
            "controllers= matching the Sprint-8.2 surface (the Part II "
            "six-controller set requires the R3.4 six-leg re-eval; a Run-4-era "
            "surface carries nominal_no_defense / hard_guard / full_ppo_zt_la)."
        )

    # Sprint R2.4: per-stratum Pareto frontier on the joint objective. The
    # pinned Sprint-8.2 ladder star is unchanged; the frontier overlay shows
    # the non-dominated set the star was adjudicated from.
    pareto_frontier: dict[str, list[str]] = {
        f"{channel}|{family}": pareto_frontier_controllers(cell, order)
        for (channel, family), cell in sorted(selected.items())
    }

    families = _ordered(sorted({f for _c, f in selected}), _FAMILY_ORDER)
    channels = _ordered(sorted({c for c, _f in selected}), _CHANNEL_ORDER)
    n_rows = len(_FIG_METRIC_ROWS)
    n_cols = len(families)

    fig = plt.figure(figsize=(max(7.4, (2.9 + 0.55 * max(0, len(order) - 3)) * n_cols + 1.0), 7.0))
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
    bar_w = min(0.26, 0.82 / float(len(order)))
    half_span = 0.5 * float(len(order) - 1)
    offsets = {name: (i - half_span) * bar_w for i, name in enumerate(order)}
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
            for controller in order:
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
                color = _urllc_controller_color(controller)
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

                    def _stack_top(ctrl_name: str, *, _cell: Mapping[str, Any] = cell) -> float:
                        ctrl_abs = _cell.get("absolute", {}).get(ctrl_name, {})
                        good = ctrl_abs.get("rue_good", {})
                        waste = ctrl_abs.get("rue_waste", {})
                        gm = (
                            float(good.get("mean", float("nan")))
                            if isinstance(good, Mapping)
                            else 0.0
                        )
                        wm = (
                            float(waste.get("mean", float("nan")))
                            if isinstance(waste, Mapping)
                            else 0.0
                        )
                        return (gm if _is_finite(gm) else 0.0) + (wm if _is_finite(wm) else 0.0)

                    # Sprint R2.4: Pareto-frontier overlay -- an open circle
                    # above every non-dominated controller in this stratum.
                    for ctrl in pareto_frontier.get(f"{channel}|{family}", []):
                        if ctrl not in offsets:
                            continue
                        ax.plot(
                            [x[ci] + offsets[ctrl]],
                            [_stack_top(ctrl)],
                            marker="o",
                            markersize=9.5,
                            markerfacecolor="none",
                            markeredgecolor="black",
                            markeredgewidth=0.9,
                            linestyle="none",
                            zorder=4,
                        )

                    # The pinned Sprint-8.2 ladder-choice star (unchanged).
                    verdict = cell.get("ladder_verdict", {})
                    choice = str(verdict.get("ladder_choice", VERDICT_NA))
                    if choice not in offsets:
                        continue
                    ax.plot(
                        [x[ci] + offsets[choice]],
                        [_stack_top(choice)],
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
            facecolor=_urllc_controller_color(c),
            edgecolor="black",
            linewidth=0.4,
            label=_urllc_controller_label(c),
        )
        for c in order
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
    handles.append(
        Line2D(
            [],
            [],
            marker="o",
            markersize=8.5,
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=0.9,
            linestyle="none",
            label="Pareto frontier (non-dominated)",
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
        ncol=3 if len(order) <= 3 else 4,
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
        "controllers": list(order),
        "pareto_frontier": pareto_frontier,
        "below_floor_strata": list(below_floor),
        "oracle_mediated": bool(meta.get("oracle_mediated", False)),
    }


# ---------------------------------------------------------------------------
# Sprint R2.3 -- K8: URLLC deadline-slack CDF (the condensing figure)
# ---------------------------------------------------------------------------


def compute_urllc_deadline_slack(
    columns: Mapping[str, Any],
    *,
    deadline_window_slots: int = 1,
) -> dict[str, Any]:
    """Per-packet signed deadline slack from one defended-leg column bundle.

    Consumes the per-slot ``urllc_packet_present`` / ``urllc_deadline_met``
    columns (:mod:`metrics.deadline` semantics) plus ``decoded``. See
    :data:`URLLC_SLACK_SEMANTICS_NOTE` for the slack model; the recorded
    ``urllc_deadline_met`` flag remains the source of truth for met/missed,
    and the sign of the computed slack is asserted against it (fail loud --
    a disagreement means the delivery proxy and the recorded outcome use
    different accounting, e.g. ``deadline_window_slots > 1`` against the v1
    single-attempt release).

    Returns a dict with ``slack_slots`` (int, packet order), ``censored``
    (bool, per packet), ``packet_slots`` (int slot index per packet), the
    ``n_packets`` / ``n_met`` / ``n_missed`` / ``n_censored`` counts, and
    the ``deadline_window_slots`` echo.
    """
    import numpy as np

    window = int(deadline_window_slots)
    if window < 1:
        raise DefenseArtifactError(f"deadline_window_slots must be >= 1, got {window}")
    try:
        present = np.asarray(columns["urllc_packet_present"], dtype=np.bool_)
        met = np.asarray(columns["urllc_deadline_met"], dtype=np.bool_)
        decoded = np.asarray(columns["decoded"], dtype=np.bool_)
    except KeyError as exc:
        raise DefenseArtifactError(
            f"column bundle is missing {exc} (needs urllc_packet_present, "
            "urllc_deadline_met, decoded)."
        ) from exc
    if present.ndim != 1 or met.shape != present.shape or decoded.shape != present.shape:
        raise DefenseArtifactError(
            "urllc_packet_present / urllc_deadline_met / decoded must be 1-D "
            f"and same-length; got {present.shape}, {met.shape}, {decoded.shape}."
        )
    n = int(present.shape[0])

    # next_decode[t] = first slot t' >= t with decoded[t']; n == not-in-trace.
    next_decode = np.full(n + 1, n, dtype=np.int64)
    for t in range(n - 1, -1, -1):
        next_decode[t] = t if decoded[t] else next_decode[t + 1]

    slack_slots: list[int] = []
    censored_flags: list[bool] = []
    packet_slots: list[int] = []
    n_met = 0
    n_missed = 0
    n_censored = 0
    for t in np.flatnonzero(present):
        t = int(t)
        deadline_slot = t + window - 1
        t_d = int(next_decode[t])
        is_censored = t_d >= n
        slack = deadline_slot - (n if is_censored else t_d)
        is_met = bool(met[t])
        if is_met and (slack < 0 or is_censored):
            raise DefenseArtifactError(
                f"slot {t}: urllc_deadline_met is True but the computed slack "
                f"is {slack} (censored={is_censored}); the recorded outcome and "
                "the delivery proxy disagree (decode-accounting bug)."
            )
        if not is_met and slack >= 0:
            raise DefenseArtifactError(
                f"slot {t}: urllc_deadline_met is False but the computed slack "
                f"is {slack} >= 0. The v1 release uses single-attempt deadline "
                "accounting (metrics.deadline); deadline_window_slots must be 1 "
                "until HARQ-aware met accounting lands."
            )
        n_met += int(is_met)
        n_missed += int(not is_met)
        n_censored += int(is_censored)
        slack_slots.append(int(slack))
        censored_flags.append(bool(is_censored))
        packet_slots.append(t)

    return {
        "slack_slots": slack_slots,
        "censored": censored_flags,
        "packet_slots": packet_slots,
        "n_packets": len(slack_slots),
        "n_met": int(n_met),
        "n_missed": int(n_missed),
        "n_censored": int(n_censored),
        "deadline_window_slots": window,
    }


def build_urllc_packet_surface(
    legs: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    deadline_window_slots: int = 1,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the per-packet URLLC surface :func:`make_fig_urllc_cdf` reads.

    ``legs[channel][controller]`` is a sequence of defended-leg column
    bundles (one per attacked scenario leg, ascending seed order for
    determinism); the per-packet slack values are pooled across the
    sequence IN ORDER. The producer is ``scripts/06_eval_resilient_la.py``
    (the only stage that holds the reconstructed defended-leg columns);
    this builder is pure so it unit-tests on synthetic bundles.
    """
    packets: dict[str, Any] = {}
    for channel in sorted(legs):
        per_controller: dict[str, Any] = {}
        for controller in sorted(legs[channel]):
            slack_all: list[int] = []
            n_met = 0
            n_missed = 0
            n_censored = 0
            for bundle in legs[channel][controller]:
                block = compute_urllc_deadline_slack(
                    bundle, deadline_window_slots=deadline_window_slots
                )
                slack_all.extend(block["slack_slots"])
                n_met += block["n_met"]
                n_missed += block["n_missed"]
                n_censored += block["n_censored"]
            per_controller[controller] = {
                "slack_slots": slack_all,
                "n_packets": len(slack_all),
                "n_met": int(n_met),
                "n_missed": int(n_missed),
                "n_censored": int(n_censored),
            }
        packets[channel] = per_controller

    surface_meta: dict[str, Any] = {
        "task": "urllc_packet_surface",
        "sprint": "R2.3",
        "kpi": "K8",
        "schema_version": URLLC_SURFACE_SCHEMA_VERSION,
        "deadline_window_slots": int(deadline_window_slots),
        "slack_semantics": URLLC_SLACK_SEMANTICS_NOTE,
    }
    if meta is not None:
        surface_meta.update({str(k): v for k, v in dict(meta).items()})
    return {"meta": surface_meta, "packets": packets}


def write_urllc_packet_surface(
    surface: Mapping[str, Any],
    *,
    output_dir: Path,
    filename: str = URLLC_SURFACE_FILENAME,
) -> Path:
    """Byte-stable write of the per-packet URLLC surface."""
    return _write_json(Path(output_dir) / filename, surface)


def load_urllc_packet_surface(path: Path) -> dict[str, Any]:
    """Load the R2.3 per-packet URLLC surface (LFS-pointer guarded)."""
    return _load_defense_json(
        path,
        required_keys=("meta", "packets"),
        producer_hint="scripts/06_eval_resilient_la.py (R2.3 urllc_packet_surface emit)",
    )


def load_urllc_regime_membership(anchor_map_path: Path) -> dict[str, list[str]]:
    """Read the pinned K8 regime-membership set from the claim-anchor map.

    The set (flat vs frequency-selective channels) lives under the
    ``urllc_cdf_regimes:`` block of ``configs/paper/claim_anchor_map.yaml``
    so the pooling boundary is a versioned, reviewable artifact -- a
    re-emit that silently re-pools fails loud here, never averages.
    """
    import yaml

    path = Path(anchor_map_path)
    if not path.is_file():
        raise DefenseArtifactError(f"claim anchor map not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DefenseArtifactError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise DefenseArtifactError(f"{path}: top-level must be a mapping.")
    block = data.get("urllc_cdf_regimes")
    if not isinstance(block, Mapping):
        raise DefenseArtifactError(
            f"{path}: missing the Sprint R2.3 ``urllc_cdf_regimes:`` block; the "
            "K8 regime-membership set must be pinned in the claim-anchor map."
        )
    regimes: dict[str, list[str]] = {}
    for regime in _URLLC_REGIME_ORDER:
        channels = block.get(regime)
        if (
            not isinstance(channels, list)
            or not channels
            or not all(isinstance(c, str) and c for c in channels)
        ):
            raise DefenseArtifactError(
                f"{path}: urllc_cdf_regimes.{regime} must be a non-empty list "
                "of channel-name strings."
            )
        regimes[regime] = [str(c) for c in channels]
    overlap = sorted(set(regimes[URLLC_REGIME_FLAT]) & set(regimes[URLLC_REGIME_FREQ_SEL]))
    if overlap:
        raise DefenseArtifactError(
            f"{path}: urllc_cdf_regimes flat / frequency_selective overlap on "
            f"{overlap!r}; regime membership must partition the channel set."
        )
    return regimes


def empirical_cdf(values: Sequence[float]) -> tuple[list[float], list[float]]:
    """Empirical CDF support points ``(xs, ys)`` from raw per-packet values.

    ``xs`` is the sorted unique support; ``ys[i]`` is the fraction of
    values ``<= xs[i]``. ``ys`` is monotone nondecreasing and ends at
    exactly ``1.0`` for any non-empty input; empty input yields
    ``([], [])`` (the caller annotates an empty panel, never fabricates).
    """
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return [], []
    xs: list[float] = []
    ys: list[float] = []
    for i, v in enumerate(vals):
        if i + 1 < n and vals[i + 1] == v:
            continue
        xs.append(v)
        ys.append((i + 1) / n)
    ys[-1] = 1.0
    return xs, ys


def _urllc_controller_color(controller: str) -> str:
    return _URLLC_CONTROLLER_COLORS.get(controller, _URLLC_FALLBACK_COLOR)


def _urllc_controller_label(controller: str) -> str:
    return _URLLC_CONTROLLER_LABELS.get(controller, controller.replace("_", " "))


def _urllc_pool_regime(
    packets: Mapping[str, Any],
    *,
    regime_channels: Sequence[str],
    controllers: Sequence[str],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Pool per-packet slack WITHIN one regime, per controller.

    Returns ``(channels_present, pooled)`` where ``pooled[controller]``
    carries the concatenated ``slack_slots`` plus the summed counts.
    Missing controllers on a present channel fail loud listing what the
    surface carries (a producer drift, never a silent skip).
    """
    channels_present = [c for c in sorted(packets) if c in set(regime_channels)]
    pooled: dict[str, dict[str, Any]] = {
        ctrl: {"slack_slots": [], "n_packets": 0, "n_met": 0, "n_missed": 0, "n_censored": 0}
        for ctrl in controllers
    }
    for channel in channels_present:
        per_controller = packets[channel]
        if not isinstance(per_controller, Mapping):
            raise DefenseArtifactError(f"packets[{channel!r}] must be a mapping.")
        for ctrl in controllers:
            block = per_controller.get(ctrl)
            if not isinstance(block, Mapping):
                raise DefenseArtifactError(
                    f"controller {ctrl!r} absent from the URLLC surface for "
                    f"channel {channel!r}; present: {sorted(per_controller)!r}. "
                    "Pass controllers= matching the surface (e.g. "
                    "full_ppo_zt_la for a Run-4-era emit)."
                )
            slack = block.get("slack_slots")
            if not isinstance(slack, Sequence) or isinstance(slack, str | bytes):
                raise DefenseArtifactError(
                    f"packets[{channel!r}][{ctrl!r}].slack_slots must be a list."
                )
            agg = pooled[ctrl]
            agg["slack_slots"].extend(int(v) for v in slack)
            agg["n_packets"] += int(block.get("n_packets", len(slack)))
            agg["n_met"] += int(block.get("n_met", 0))
            agg["n_missed"] += int(block.get("n_missed", 0))
            agg["n_censored"] += int(block.get("n_censored", 0))
    return channels_present, pooled


def _urllc_curve_summary(pooled: Mapping[str, Any]) -> dict[str, Any]:
    slack = [int(v) for v in pooled["slack_slots"]]
    n = len(slack)
    if n:
        ordered = sorted(slack)
        mid = n // 2
        p50 = float(ordered[mid]) if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
        slack_min = float(ordered[0])
        slack_max = float(ordered[-1])
        mean = sum(ordered) / n
    else:
        p50 = float("nan")
        slack_min = float("nan")
        slack_max = float("nan")
        mean = float("nan")
    miss_rate = (int(pooled["n_missed"]) / n) if n else float("nan")
    return {
        "n_packets": int(pooled["n_packets"]),
        "n_met": int(pooled["n_met"]),
        "n_missed": int(pooled["n_missed"]),
        "n_censored": int(pooled["n_censored"]),
        "miss_rate": _round(miss_rate),
        "slack_min_slots": _round(slack_min),
        "slack_p50_slots": _round(p50),
        "slack_max_slots": _round(slack_max),
        "slack_mean_slots": _round(mean),
    }


def make_fig_fch_delta(
    *,
    metrics_path: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),  # canonical saver emits all three
    base_leg: str = "full_ppo_zt_la_9d",
    fch_leg: str = "full_ppo_zt_la_fch",
    stem: str = "fig_fch_delta",
) -> dict[str, Any]:
    """Sprint R3.5: per-cell fch-minus-base paired deltas, three axes.

    The f_ch attribution result is a null; a grouped bar chart hides a
    null as invisibly-similar bars, so this figure shows the deltas
    themselves: one panel per objective axis, per-cell paired deltas
    sorted per channel with a zero line, so the reader sees the mass on
    zero and the sign of every excursion. Emits a byte-stable
    ``fig_fch_delta_metrics.json`` sidecar (median / IQR / worst per
    channel per axis) for the prose to cite.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from attacks.impact.figures import (
        configure_matplotlib_for_reproducibility,
        save_figure_canonically,
    )

    configure_matplotlib_for_reproducibility()
    payload = _load_defense_json(
        Path(metrics_path),
        required_keys=("cells", "meta"),
        producer_hint="scripts/06_eval_resilient_la.py",
    )
    axes_spec = (
        ("empirical_bler", "Empirical BLER delta"),
        ("urllc_deadline_miss_p99", "p99 URLLC miss delta"),
        ("rue_good", "RUE goodput delta"),
    )
    per_channel: dict[str, dict[str, list[float]]] = {}
    for cell in payload["cells"].values():
        legs = cell.get("controllers", {})
        a, b = legs.get(base_leg), legs.get(fch_leg)
        if not isinstance(a, Mapping) or not isinstance(b, Mapping):
            continue
        channel = str(cell.get("stratum", {}).get("channel", "?"))
        for metric, _label in axes_spec:
            va = a.get(metric, {}).get("mean")
            vb = b.get(metric, {}).get("mean")
            if not (
                isinstance(va, (int | float))
                and isinstance(vb, (int | float))
                and math.isfinite(va)
                and math.isfinite(vb)
            ):
                continue
            per_channel.setdefault(channel, {}).setdefault(metric, []).append(float(vb - va))
    if not per_channel:
        raise DefenseArtifactError(
            f"{metrics_path}: no cells carry both {base_leg!r} and {fch_leg!r}."
        )

    channels = [c for c in _CHANNEL_ORDER if c in per_channel] + sorted(
        c for c in per_channel if c not in _CHANNEL_ORDER
    )
    fig, ax_row = plt.subplots(1, len(axes_spec), figsize=(12.5, 3.4), sharex=True)
    sidecar: dict[str, Any] = {}
    for ax, (metric, label) in zip(ax_row, axes_spec, strict=True):
        offset = 0
        ticks, tick_labels = [], []
        for channel in channels:
            deltas = sorted(per_channel[channel].get(metric, []))
            if not deltas:
                continue
            xs = np.arange(len(deltas)) + offset
            ax.plot(xs, deltas, ".", markersize=2.5, color=_urllc_controller_color(fch_leg))
            med = float(np.median(deltas))
            ax.hlines(med, xs[0], xs[-1], color="black", linewidth=1.2)
            ticks.append(offset + len(deltas) / 2)
            tick_labels.append(_channel_label(channel))
            sidecar.setdefault(metric, {})[channel] = {
                "n": len(deltas),
                "median": _round(med),
                "q1": _round(float(np.percentile(deltas, 25))),
                "q3": _round(float(np.percentile(deltas, 75))),
                "worst": _round(float(max(deltas, key=abs))),
            }
            offset += len(deltas) + 6
        ax.axhline(0.0, color="#7f7f7f", linewidth=0.8, linestyle="--")
        ax.set_title(label, fontsize=9)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle(
        f"f_ch attribution: per-cell paired deltas ({_URLLC_CONTROLLER_LABELS.get(fch_leg, fch_leg)}"
        f" minus {_URLLC_CONTROLLER_LABELS.get(base_leg, base_leg)}); black bar = channel median",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = save_figure_canonically(fig, out / stem)
    plt.close(fig)
    metrics_out = _write_json(
        out / f"{stem}_metrics.json", {"deltas": sidecar, "base_leg": base_leg, "fch_leg": fch_leg}
    )
    return {"paths": paths, "metrics": str(metrics_out), "n_channels": len(channels)}


def make_fig_urllc_cdf(
    *,
    urllc_source: Path,
    output_dir: Path,
    anchor_map: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    controllers: Sequence[str] = URLLC_CDF_DEFAULT_CONTROLLERS,
    stem: str = FIG_URLLC_CDF_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit the K8 URLLC deadline-slack CDF (two panels, regime-split).

    Sibling to :func:`make_fig_defense`. Left panel pools per-packet
    slack WITHIN the flat-fading regime, right panel WITHIN the
    frequency-selective regime -- never one CDF across the whole grid
    (that would erase the ladder boundary). The regime-membership set is
    read from the pinned ``urllc_cdf_regimes:`` block of the claim-anchor
    map; any surface channel absent from both regimes is a hard error, so
    a silent re-pool is impossible. The CDFs are built from the raw
    per-packet slack values (never from cell means -- a CDF over 5
    seed-means is a staircase, not a CDF).

    Emits the figure plus a byte-stable ``urllc_cdf_metrics.json``
    sidecar (the K8 anchor surface R2.4 binds bands against).
    """
    import matplotlib.pyplot as plt

    from attacks.impact.figures import (
        configure_matplotlib_for_reproducibility,
        save_figure_canonically,
        sha256_of_file,
    )

    configure_matplotlib_for_reproducibility()

    controllers = tuple(str(c) for c in controllers)
    if not controllers:
        raise DefenseArtifactError("controllers must be a non-empty sequence.")
    payload = load_urllc_packet_surface(Path(urllc_source))
    meta = payload.get("meta", {})
    packets = payload.get("packets", {})
    if not isinstance(packets, Mapping) or not packets:
        raise DefenseArtifactError(
            f"{urllc_source}: 'packets' block is empty; nothing to plot. Run "
            "the 06_eval per-packet URLLC emit first."
        )
    regimes = load_urllc_regime_membership(Path(anchor_map))
    known = set(regimes[URLLC_REGIME_FLAT]) | set(regimes[URLLC_REGIME_FREQ_SEL])
    unpooled = sorted(c for c in packets if c not in known)
    if unpooled:
        raise DefenseArtifactError(
            f"channels {unpooled!r} are present in the URLLC surface but in "
            "neither pinned regime (urllc_cdf_regimes in "
            f"{Path(anchor_map).name}); refusing to pool them silently. Pin "
            "each channel's regime membership first."
        )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.6, 3.6),
        sharey=True,
        gridspec_kw={"wspace": 0.10, "left": 0.085, "right": 0.985, "top": 0.80, "bottom": 0.16},
    )

    n_curves = 0
    curves: dict[str, dict[str, dict[str, list[float]]]] = {}
    summary: dict[str, dict[str, Any]] = {}
    regime_channels_present: dict[str, list[str]] = {}
    for col, regime in enumerate(_URLLC_REGIME_ORDER):
        ax = axes[col]
        channels_present, pooled = _urllc_pool_regime(
            packets, regime_channels=regimes[regime], controllers=controllers
        )
        regime_channels_present[regime] = channels_present
        curves[regime] = {}
        summary[regime] = {}
        any_curve = False
        for ctrl in controllers:
            xs, ys = empirical_cdf(pooled[ctrl]["slack_slots"])
            curves[regime][ctrl] = {"x": xs, "y": ys}
            summary[regime][ctrl] = _urllc_curve_summary(pooled[ctrl])
            if not xs:
                continue
            # Anchor the step at (x_min - 1, 0) so every CDF rises from 0.
            ax.step(
                [xs[0] - 1.0, *xs],
                [0.0, *ys],
                where="post",
                color=_urllc_controller_color(ctrl),
                linestyle=_URLLC_CONTROLLER_LINESTYLES.get(ctrl, "-"),
                linewidth=1.6,
                zorder=3,
            )
            n_curves += 1
            any_curve = True
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.3, linewidth=0.5, zorder=0)
        ax.tick_params(labelsize=7.5)
        member_tag = ", ".join(_channel_label(c) for c in regimes[regime])
        ax.set_title(f"{_URLLC_REGIME_LABELS[regime]}\n({member_tag})", fontsize=8.5)
        ax.set_xlabel("URLLC deadline slack (slots; < 0 = missed)", fontsize=8.0)
        if col == 0:
            ax.set_ylabel("fraction of packets with slack <= x", fontsize=8.0)
        if not any_curve:
            ax.text(
                0.5,
                0.5,
                "no URLLC packets in this regime",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8.0,
                color="#666666",
            )
    if n_curves == 0:
        plt.close(fig)
        raise DefenseArtifactError(
            "no controller in either regime carries URLLC packets; refusing to "
            "emit an empty K8 figure."
        )

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            color=_urllc_controller_color(c),
            linestyle=_URLLC_CONTROLLER_LINESTYLES.get(c, "-"),
            linewidth=1.6,
            label=_urllc_controller_label(c),
        )
        for c in controllers
    ]
    handles.append(
        Line2D([], [], color="#444444", linestyle="--", linewidth=0.9, label="deadline (slack 0)")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=min(4, len(handles)),
        fontsize=7.6,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = save_figure_canonically(fig, output_dir / stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}

    sidecar = {
        "schema_version": URLLC_SURFACE_SCHEMA_VERSION,
        "sprint": "R2.3",
        "kpi": "K8",
        "source": Path(urllc_source).name,
        "anchor_map": Path(anchor_map).name,
        "dataset_short_sha": str(meta.get("dataset_short_sha", "")),
        "deadline_window_slots": int(meta.get("deadline_window_slots", 1)),
        "controllers": list(controllers),
        "regime_membership_pinned": {r: list(regimes[r]) for r in _URLLC_REGIME_ORDER},
        "regime_channels_present": regime_channels_present,
        "curves_summary": summary,
    }
    sidecar_path = _write_json(output_dir / URLLC_CDF_METRICS_FILENAME, sidecar)

    return {
        "paths": paths,
        "sha256": sha,
        "sidecar_path": sidecar_path,
        "n_curves": int(n_curves),
        "n_panels": len(_URLLC_REGIME_ORDER),
        "regimes": regime_channels_present,
        "regime_membership_pinned": {r: list(regimes[r]) for r in _URLLC_REGIME_ORDER},
        "controllers": list(controllers),
        "curves": curves,
        "summary": summary,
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
        # The defended leg in a ppo_dominant cell is its ladder_choice
        # (OFFLINE_DEFENSE.md Sec. 9.4). Run-4-era surfaces carry the
        # plain full_ppo_zt_la leg; the R3.4 six-leg surface carries
        # full_ppo_zt_la_fch / full_ppo_zt_la_9d instead, so the leg is
        # resolved from the choice first, then across the known ppo leg
        # names. The pre-R3.5 hardcode on PPO_CONTROLLER returned
        # NaN / n_cells=0 against the six-leg surface -- exactly the
        # dead value DEF-G5 inverse coverage exists to catch.
        choice = str(verdict.get("ladder_choice", ""))
        candidates: tuple[str, ...] = (
            (choice, *_PPO_LEG_NAMES) if choice in _PPO_LEG_NAMES else _PPO_LEG_NAMES
        )
        ppo = float("nan")
        for leg in candidates:
            ppo = _absolute_mean(cell, leg, "rue_good")
            if _is_finite(ppo):
                break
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
            "RUEgood(ladder-choice ppo leg) - RUEgood(hard_guard) mean, per "
            "ppo_dominant cell; the 'recovers goodput above the quarantine "
            "ceiling' range (OFFLINE_DEFENSE.md Sec. 12). The ppo leg is the "
            "cell's ladder_choice (full_ppo_zt_la_fch / full_ppo_zt_la_9d on "
            "the R3.4 six-leg surface; full_ppo_zt_la on Run-4-era surfaces)."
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


# ---------------------------------------------------------------------------
# Sprint R2.4 -- per-stratum Pareto frontier (the Fig. 6 overlay)
# ---------------------------------------------------------------------------


def pareto_frontier_controllers(
    cell: Mapping[str, Any],
    controllers: Sequence[str],
    *,
    objective: Sequence[tuple[str, bool]] = _PARETO_OBJECTIVE,
    tol: float = 1e-12,
) -> list[str]:
    """Non-dominated controller set for one Sprint-8.2 cell (pure).

    Dominance is evaluated on the joint objective the ladder adjudicates
    (``objective`` entries are ``(metric, lower_is_better)``; default
    BLER / p99 URLLC miss / RUEgood) using each controller's ``absolute``
    mean. Controller A dominates B when A is at-least-as-good on every
    axis (within ``tol``) and strictly better on at least one. A
    controller missing any finite objective mean is excluded from the
    comparison (it can be neither dominated nor dominating -- an absent
    leg never poisons the frontier). The returned list follows the
    ``controllers`` order, so the overlay render is deterministic.
    """
    absolute = cell.get("absolute", {})
    if not isinstance(absolute, Mapping):
        return []
    vectors: dict[str, list[float]] = {}
    for ctrl in controllers:
        block = absolute.get(ctrl)
        if not isinstance(block, Mapping):
            continue
        vals: list[float] = []
        complete = True
        for metric, _lower in objective:
            mb = block.get(metric, {})
            v = float(mb.get("mean", float("nan"))) if isinstance(mb, Mapping) else float("nan")
            if not _is_finite(v):
                complete = False
                break
            vals.append(v)
        if complete:
            vectors[ctrl] = vals

    def _dominates(a: Sequence[float], b: Sequence[float]) -> bool:
        strictly_better = False
        for (metric, lower), va, vb in zip(objective, a, b, strict=True):
            del metric
            if lower:
                if va > vb + tol:
                    return False
                strictly_better = strictly_better or va < vb - tol
            else:
                if va < vb - tol:
                    return False
                strictly_better = strictly_better or va > vb + tol
        return strictly_better

    frontier: list[str] = []
    for ctrl in controllers:
        if ctrl not in vectors:
            continue
        dominated = any(
            other != ctrl and other in vectors and _dominates(vectors[other], vectors[ctrl])
            for other in controllers
        )
        if not dominated:
            frontier.append(ctrl)
    return frontier


# ---------------------------------------------------------------------------
# Sprint R2.4 -- Table IV (RL constraint & intervention economy; K1-K4)
# ---------------------------------------------------------------------------


def load_resilient_la_metrics(path: Path) -> dict[str, Any]:
    """Load the Sprint 8.1 / R2.1 stratified RQ3 surface (LFS-guarded)."""
    return _load_defense_json(
        path,
        required_keys=("cells", "meta"),
        producer_hint="scripts/06_eval_resilient_la.py (Sprint 8.1 + R2.1 KPI emit)",
    )


@dataclass(frozen=True)
class RLKPITableRow:
    """One Table IV row: one controller on one (channel x family) stratum.

    ``values`` maps every :data:`RL_KPI_TABLE_COLUMNS` ``kpi_key`` to a
    ``(mean, ci_lower, ci_upper)`` triple, or ``None`` where the column
    is out of scope for the stratum (K3 outside the oscillatory family).
    """

    controller: str
    channel: str
    attack_family: str
    values: Mapping[str, tuple[float, float, float] | None]


def build_table_rl_kpi_rows(
    payload: Mapping[str, Any],
    *,
    controllers: Sequence[str] = RL_ABLATION_CONTROLLERS,
    baseline_controller: str = "olla",
    strength_value: float = 9.0,
    traffic_profile: str | None = None,
) -> list[RLKPITableRow]:
    """Assemble Table IV rows from the R2.1 ``resilient_la_metrics.json``.

    Selects exactly one cell per (channel, attack_family) at the
    canonical operating point (the same filter as the defense figure;
    benign cells excluded), then emits one row per (stratum x
    controller) in canonical channel/family order followed by the
    requested controller order. Fail-loud contract:

    * A requested controller absent from ANY selected cell raises
      listing the legs the cell carries (Part II acceptance: "all six
      controllers reported" -- a partial dispatch is a wiring bug, not
      a renderable table).
    * A missing KPI bootstrap block raises naming the Sprint-R2.1
      ``06_eval`` wiring (the emit that must stamp it).

    K3 (``mcs_variance``) is scoped to the oscillatory family (Part II
    K3 paper home); other strata carry ``None`` and render as ``--``.
    """
    order = tuple(str(c) for c in controllers)
    if not order:
        raise DefenseArtifactError("controllers must be a non-empty sequence.")
    if len(set(order)) != len(order):
        raise DefenseArtifactError(f"controllers must be unique; got {order!r}")

    cells = payload.get("cells", {})
    selected = select_defense_figure_cells(
        cells,
        baseline_controller=baseline_controller,
        strength_value=strength_value,
        traffic_profile=traffic_profile,
    )
    families = _ordered(sorted({f for _c, f in selected}), _FAMILY_ORDER)
    channels = _ordered(sorted({c for c, _f in selected}), _CHANNEL_ORDER)

    rows: list[RLKPITableRow] = []
    for channel in channels:
        for family in families:
            cell = selected.get((channel, family))
            if cell is None:
                continue
            ctrl_blocks = cell.get("controllers")
            if not isinstance(ctrl_blocks, Mapping):
                raise DefenseArtifactError(
                    f"cell {channel}|{family} carries no 'controllers' block; not a "
                    "scripts/06_eval_resilient_la.py surface (the Table IV source "
                    "is results/rq3/resilient_la_metrics.json, not the rq4 RUE "
                    "surface)."
                )
            missing = [c for c in order if c not in ctrl_blocks]
            if missing:
                raise DefenseArtifactError(
                    f"controller leg(s) {missing!r} absent from cell "
                    f"{channel}|{family}; legs present: {sorted(ctrl_blocks)!r}. "
                    "Table IV requires every requested controller on every "
                    "stratum (Part II: 'all six controllers reported'); re-run "
                    "the R3.4 six-leg 06_eval dispatch or pass controllers= "
                    "matching the surface."
                )
            for controller in order:
                block = ctrl_blocks[controller]
                if not isinstance(block, Mapping):
                    raise DefenseArtifactError(
                        f"controller {controller!r} block in cell {channel}|{family} "
                        "must be a mapping of metric bootstrap blocks."
                    )
                values: dict[str, tuple[float, float, float] | None] = {}
                for kpi_key, metric_name, _label, osc_only in RL_KPI_TABLE_COLUMNS:
                    if osc_only and family != _OSCILLATORY_FAMILY:
                        values[kpi_key] = None
                        continue
                    mb = block.get(metric_name)
                    if not isinstance(mb, Mapping):
                        raise DefenseArtifactError(
                            f"metric {metric_name!r} (Table IV column {kpi_key!r}) is "
                            f"missing from controller {controller!r} in cell "
                            f"{channel}|{family}; the Sprint-R2.1 06_eval cell "
                            "assembler must stamp it (driver wiring bug, not an "
                            "inert controller)."
                        )
                    values[kpi_key] = (
                        float(mb.get("mean", float("nan"))),
                        float(mb.get("ci_lower", float("nan"))),
                        float(mb.get("ci_upper", float("nan"))),
                    )
                rows.append(
                    RLKPITableRow(
                        controller=controller,
                        channel=channel,
                        attack_family=family,
                        values=values,
                    )
                )
    return rows


def _rl_kpi_header_columns() -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = [
        ("controller", "Controller"),
        ("channel", "Channel"),
        ("attack_family", "Attack family"),
    ]
    headers.extend((kpi_key, label) for kpi_key, _metric, label, _osc in RL_KPI_TABLE_COLUMNS)
    return headers


def _rl_kpi_value_cell(triple: tuple[float, float, float] | None) -> str:
    if triple is None:
        return "--"
    mean, lo, hi = triple
    return f"{_fmt(mean)} [{_fmt(lo)}, {_fmt(hi)}]"


def render_table_rl_kpi(rows: Sequence[RLKPITableRow]) -> list[list[str]]:
    """Return the per-row string-cell matrix for Table IV."""
    rendered: list[list[str]] = []
    for row in rows:
        cells = [
            _urllc_controller_label(row.controller),
            _channel_label(row.channel),
            _family_label(row.attack_family),
        ]
        cells.extend(
            _rl_kpi_value_cell(row.values.get(kpi_key))
            for kpi_key, _metric, _label, _osc in RL_KPI_TABLE_COLUMNS
        )
        rendered.append(cells)
    return rendered


_K4_KPI_KEY = "k4_delta_rue_good_above_quarantine"


def _k4_headline(rows: Sequence[RLKPITableRow], controller: str) -> dict[str, Any]:
    """The K4 headline range block (min/max over strata for one controller).

    This is the "recovers goodput above quarantine" range the manuscript
    Sec. VI-B quotes and the ``rl_kpi_claims:`` K4 bands bind against
    (Run-4 committed range +0.017..+0.209; re-pinned to the Run-5 value
    at the R3.4 decision gate -- requirements relax to fit real data).
    """
    finite: list[float] = []
    n_strata = 0
    for row in rows:
        if row.controller != controller:
            continue
        triple = row.values.get(_K4_KPI_KEY)
        if triple is None:
            continue
        n_strata += 1
        if _is_finite(triple[0]):
            finite.append(float(triple[0]))
    if not finite:
        raise DefenseArtifactError(
            f"K4 headline controller {controller!r} carries no finite "
            f"{_K4_KPI_KEY!r} cell across the selected strata; cannot pin the "
            "'recovers goodput above quarantine' range (check the R3.4 "
            "06_eval dispatch included the hard_guard pairing leg)."
        )
    return {
        "controller": controller,
        "kpi": _K4_KPI_KEY,
        "min_over_strata": _round(min(finite)),
        "max_over_strata": _round(max(finite)),
        "n_strata": int(n_strata),
        "n_finite": len(finite),
    }


def make_table_rl_kpi(
    *,
    resilient_source: Path,
    output_dir: Path,
    controllers: Sequence[str] = RL_ABLATION_CONTROLLERS,
    baseline_controller: str = "olla",
    strength_value: float = 9.0,
    traffic_profile: str | None = "urllc_low_rate_udp",
    headline_controller: str = PPO_FCH_CONTROLLER,
    stem: str = TABLE_RL_KPI_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit Table IV (RL constraint & intervention economy) + its sidecar.

    Emits ``table_rl_kpi.{tex,csv,md}`` (three formats via the shared
    table writer) plus the byte-stable ``table_rl_kpi_metrics.json``
    sidecar the ``rl_kpi_claims:`` anchors of
    ``configs/paper/claim_anchor_map.yaml`` bind against:

    * ``cells.<controller>.<kpi_key>.<channel>|<family>`` -- every Table
      IV cell as a ``{mean, ci_lower, ci_upper}`` block (the anchor
      surface; one claim per (controller x KPI column) covers the
      per-stratum blocks beneath it).
    * ``headline.k4_delta_rue_good_above_quarantine`` -- the banded K4
      range for ``headline_controller`` (Sec. VI-B).

    Two runs over identical inputs produce byte-identical artifacts.
    """
    from attacks.impact.tables import write_table_three_formats

    order = tuple(str(c) for c in controllers)
    if headline_controller not in order:
        raise DefenseArtifactError(
            f"headline_controller {headline_controller!r} must be one of the "
            f"requested controllers {order!r} (the K4 range is a cell of the "
            "same table)."
        )
    payload = load_resilient_la_metrics(Path(resilient_source))
    rows = build_table_rl_kpi_rows(
        payload,
        controllers=order,
        baseline_controller=baseline_controller,
        strength_value=strength_value,
        traffic_profile=traffic_profile,
    )

    output_dir = Path(output_dir).resolve()
    result = write_table_three_formats(
        stem=stem,
        headers=_rl_kpi_header_columns(),
        rendered_rows=render_table_rl_kpi(rows),
        output_dir=output_dir,
        latex_caption=(
            "RL constraint and intervention economy (Part II KPI contract). "
            "One row per (controller x channel x attack family) stratum at "
            f"the canonical operating point ({strength_value:g} dB, host "
            f"baseline {baseline_controller}); every entry is a paired-"
            "bootstrap mean [CI] over the cell's shared seeds; no pooled "
            "number replaces the stratified rows. c1-c4: K1 per-constraint "
            "satisfaction rates; c5-c6: K2 intervention rate and honest-leg "
            "false-reject rate; c7: K3 MCS variance (oscillatory stratum "
            "only); c8: K4 goodput recovery above quarantine."
        ),
        latex_label="tab:rl-kpi",
    )

    strata = sorted({f"{r.channel}|{r.attack_family}" for r in rows})
    cells_json: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for row in rows:
        stratum_key = f"{row.channel}|{row.attack_family}"
        for kpi_key, _metric, _label, _osc in RL_KPI_TABLE_COLUMNS:
            triple = row.values.get(kpi_key)
            if triple is None:
                continue
            cells_json.setdefault(row.controller, {}).setdefault(kpi_key, {})[stratum_key] = {
                "mean": _round(triple[0]),
                "ci_lower": _round(triple[1]),
                "ci_upper": _round(triple[2]),
            }

    meta_src = payload.get("meta", {})
    sidecar: dict[str, Any] = {
        "schema_version": RL_KPI_TABLE_SCHEMA_VERSION,
        "sprint": "R2.4",
        "kpis": [kpi_key for kpi_key, _m, _l, _o in RL_KPI_TABLE_COLUMNS],
        "controllers": list(order),
        "strata": strata,
        "selection": {
            "baseline_controller": str(baseline_controller),
            "strength_value": float(strength_value),
            "traffic_profile": traffic_profile,
        },
        "meta": {
            "source": Path(resilient_source).name,
            "dataset_short_sha": str(meta_src.get("dataset_short_sha", "")),
            "oracle_mediated": bool(meta_src.get("oracle_mediated", True)),
        },
        "cells": cells_json,
        "headline": {_K4_KPI_KEY: _k4_headline(rows, headline_controller)},
    }
    sidecar_path = _write_json(output_dir / TABLE_RL_KPI_METRICS_FILENAME, sidecar)

    import hashlib

    sha256 = dict(result.sha256)
    sha256["json"] = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    paths = dict(result.paths)
    paths["json"] = sidecar_path
    return {
        "stem": result.stem,
        "paths": paths,
        "sha256": sha256,
        "n_rows": int(result.n_rows),
        "controllers": list(order),
        "strata": strata,
        "headline": sidecar["headline"],
        "sidecar_path": sidecar_path,
    }


# ---------------------------------------------------------------------------
# Sprint R2.4 -- training-diagnostics table (K5/K6)
# ---------------------------------------------------------------------------


def build_table_training_diag_rows(
    diagnostics_sources: Sequence[Path],
) -> list[dict[str, Any]]:
    """Load + validate one ``training_diagnostics.json`` per learner run.

    Every payload is validated against the pinned Sprint-R2.2 schema
    (:func:`ppo_zt_la.diagnostics.validate_training_diagnostics` -- the
    cross-learner key-set gate), duplicates on
    ``(learner, name, variant, seed)`` fail loud, and the rows are
    returned in a deterministic sort so the table emit is byte-stable
    regardless of the argument order.
    """
    from ppo_zt_la.diagnostics import (
        TrainingDiagnosticsError,
        validate_training_diagnostics,
    )

    sources = [Path(p) for p in diagnostics_sources]
    if not sources:
        raise DefenseArtifactError(
            "at least one training_diagnostics.json path is required (the K5/K6 "
            "table has no rows without trainer emits)."
        )
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    for path in sources:
        payload = _load_defense_json(
            path,
            required_keys=("schema_version", "learner", "name", "seed"),
            producer_hint=(
                "scripts/05_train_ppo_zt_la.py / scripts/05b_train_dqn.py "
                "(Sprint R2.2 training_diagnostics emit)"
            ),
        )
        try:
            validate_training_diagnostics(payload)
        except TrainingDiagnosticsError as exc:
            raise DefenseArtifactError(f"{path}: {exc}") from exc
        key = (
            str(payload["learner"]),
            str(payload["name"]),
            str(payload["variant"]),
            int(payload["seed"]),
        )
        if key in seen:
            raise DefenseArtifactError(
                f"duplicate training-diagnostics run {key!r} (source {path}); each "
                "(learner, name, variant, seed) may appear once in the K5/K6 table."
            )
        seen.add(key)
        row = dict(payload)
        row["source"] = Path(path).name
        rows.append(row)
    rows.sort(key=lambda r: (str(r["learner"]), str(r["name"]), str(r["variant"]), int(r["seed"])))
    return rows


def _training_diag_header_columns() -> list[tuple[str, str]]:
    return [
        ("learner", "Learner"),
        ("name", "Run"),
        ("variant", "Variant"),
        ("seed", "Seed"),
        ("policy_action_entropy", "K5 entropy (nats)"),
        ("epsilon_final", "K5 analog eps_final"),
        ("convergence_iteration", "K6 conv. iter"),
        ("auc_learning_curve", "K6 AUC (LC)"),
        ("iterations_run", "Iterations"),
        ("n_evals", "Evals"),
    ]


def render_table_training_diagnostics(rows: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """Return the per-row string-cell matrix for the K5/K6 table."""

    def _opt_float(value: Any) -> str:
        return "--" if value is None else _fmt(float(value))

    rendered: list[list[str]] = []
    for row in rows:
        conv = row["convergence_iteration"]
        rendered.append(
            [
                str(row["learner"]),
                str(row["name"]),
                str(row["variant"]),
                str(int(row["seed"])),
                _opt_float(row["policy_action_entropy"]),
                _opt_float(row["epsilon_final"]),
                "not converged" if conv is None else str(int(conv)),
                _opt_float(row["auc_learning_curve"]),
                str(int(row["iterations_run"])),
                str(int(row["n_evals"])),
            ]
        )
    return rendered


def make_table_training_diagnostics(
    *,
    diagnostics_sources: Sequence[Path],
    output_dir: Path,
    stem: str = TABLE_TRAINING_DIAG_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit the K5/K6 training-diagnostics table + its byte-stable sidecar.

    One row per learner run (PPO f_ch / PPO 9d / direct-MCS RL / DQN),
    columns K5 (Gaussian-policy entropy, or the epsilon-greedy analog)
    and K6 (convergence iteration + learning-curve AUC) -- the
    sample-efficiency contrast the manuscript's training-diagnostics
    table reports. Emits ``table_training_diagnostics.{tex,csv,md}``
    plus ``table_training_diagnostics_metrics.json`` (the anchor
    surface). Two runs over identical inputs are byte-identical.
    """
    from attacks.impact.tables import write_table_three_formats

    rows = build_table_training_diag_rows(diagnostics_sources)
    output_dir = Path(output_dir).resolve()
    result = write_table_three_formats(
        stem=stem,
        headers=_training_diag_header_columns(),
        rendered_rows=render_table_training_diagnostics(rows),
        output_dir=output_dir,
        latex_caption=(
            "Training diagnostics (Part II K5/K6). K5 is the diagonal-"
            "Gaussian policy differential entropy at the selected checkpoint "
            "(nats); epsilon-greedy learners report the exploration-schedule "
            "endpoint as the analog. K6 is the first feasible deterministic-"
            "eval iteration (convergence) and the iteration-normalized AUC of "
            "the eval-objective learning curve (stability proxy). "
            "Characterization KPIs; no pass/fail threshold."
        ),
        latex_label="tab:training-diagnostics",
    )

    sidecar: dict[str, Any] = {
        "schema_version": RL_KPI_TABLE_SCHEMA_VERSION,
        "sprint": "R2.4",
        "kpis": ["K5", "K6"],
        "n_runs": len(rows),
        "runs": rows,
    }
    sidecar_path = _write_json(output_dir / TABLE_TRAINING_DIAG_METRICS_FILENAME, sidecar)

    import hashlib

    sha256 = dict(result.sha256)
    sha256["json"] = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    paths = dict(result.paths)
    paths["json"] = sidecar_path
    return {
        "stem": result.stem,
        "paths": paths,
        "sha256": sha256,
        "n_rows": int(result.n_rows),
        "learners": sorted({str(r["learner"]) for r in rows}),
        "sidecar_path": sidecar_path,
    }


# ---------------------------------------------------------------------------
# Sprint R2.4 -- rl_kpi_claims loader (the Table IV / K4 / K8 anchor block)
# ---------------------------------------------------------------------------


def load_rl_kpi_claims(anchor_map_path: Path) -> list[dict[str, Any]]:
    """Parse + validate the ``rl_kpi_claims:`` list of the claim-anchor map.

    The R2.4 anchor extension mirrors the Sprint-8.4 ``defense_claims:``
    pattern (a parallel top-level list so the frozen G11 ``claims:``
    machinery is never perturbed), with one addition: each claim names
    its ``artifact`` -- the R2.4/R2.3 sidecar its ``anchor_key_path``
    resolves into (one of :data:`RL_KPI_CLAIM_ARTIFACTS`). The Gate-5
    (R3.5) coverage run walks this list against the live sidecars;
    ``expected_band`` entries are the DEF-G5-style banded anchors (K4 /
    K8 headline ranges), re-pinned to real data at the R3.4 decision
    gate -- requirements relax to fit data, never the reverse.

    Fail-loud contract: missing/empty block, duplicate ``claim_id``,
    unknown ``artifact``, missing ``anchor_key_path`` / ``prose_excerpt``,
    or a malformed ``expected_band`` all raise
    :class:`DefenseArtifactError`.
    """
    import yaml

    path = Path(anchor_map_path)
    if not path.is_file():
        raise DefenseArtifactError(f"claim anchor map not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DefenseArtifactError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise DefenseArtifactError(f"{path}: top-level must be a mapping.")
    claims = data.get("rl_kpi_claims")
    if not isinstance(claims, list) or not claims:
        raise DefenseArtifactError(
            f"{path}: missing the Sprint R2.4 ``rl_kpi_claims:`` block; the "
            "Table IV / K4 / K8 anchors must be pinned in the claim-anchor map."
        )
    known_artifacts = set(RL_KPI_CLAIM_ARTIFACTS)
    seen_ids: set[str] = set()
    out: list[dict[str, Any]] = []
    for raw in claims:
        if not isinstance(raw, Mapping):
            raise DefenseArtifactError(f"{path}: rl_kpi_claims entries must be mappings.")
        claim = dict(raw)
        claim_id = str(claim.get("claim_id", "")).strip()
        if not claim_id:
            raise DefenseArtifactError(f"{path}: rl_kpi_claims entry missing claim_id: {claim!r}")
        if claim_id in seen_ids:
            raise DefenseArtifactError(f"{path}: duplicate rl_kpi_claims claim_id {claim_id!r}")
        seen_ids.add(claim_id)
        artifact = str(claim.get("artifact", "")).strip()
        if artifact not in known_artifacts:
            raise DefenseArtifactError(
                f"{path}: claim {claim_id!r} names unknown artifact {artifact!r}; "
                f"expected one of {sorted(known_artifacts)!r}."
            )
        if not str(claim.get("anchor_key_path", "")).strip():
            raise DefenseArtifactError(f"{path}: claim {claim_id!r} missing anchor_key_path.")
        if not str(claim.get("prose_excerpt", "")).strip():
            raise DefenseArtifactError(f"{path}: claim {claim_id!r} missing prose_excerpt.")
        band = claim.get("expected_band")
        if band is not None and (
            not isinstance(band, Sequence)
            or isinstance(band, str | bytes)
            or len(band) != 2
            or not all(_is_finite(v) for v in band)
            or float(band[0]) > float(band[1])
        ):
            raise DefenseArtifactError(
                f"{path}: claim {claim_id!r} expected_band must be [lower, upper] "
                f"with lower <= upper; got {band!r}."
            )
        out.append(claim)
    return out
