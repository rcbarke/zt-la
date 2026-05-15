"""Phase 4 Sprint 10 Phase C -- Discussion-metrics extractor.

This module's single public entry point :func:`extract_discussion_metrics`
walks the Sprint 5 / Sprint 7 / Sprint 9 result tables and assembles
the ``discussion_metrics.json`` artifact that the paper's Section VI
(Discussion) needs.

The artifact is a single JSON file under
``<output_dir>/discussion_metrics.json`` with the schema documented
below. The values are numeric scalars or small structured dicts; the
JSON is intentionally consumer-agnostic so the paper's TeX side can
pull individual values via ``\\input{}`` macros.

Schema (``p4s10.v1``)
---------------------
Top-level keys:

* ``schema_version`` -- ``"p4s10.v1"``.
* ``release`` -- v1 release fingerprint (manifest sha, short sha,
  schema version, n_scenarios, frozen_at).
* ``saturation_knee_window_per_channel_olla_over_report`` -- map
  ``{channel: {lower, upper, label}}`` of the OLLA-over_report
  saturation-knee window per Tier-B channel.
* ``boccuzzi_rue_sched_calibration_anchor`` -- the AWGN OLLA null
  cell's rue_sched mean and CI, the calibration anchor Section VI
  references.
* ``notable_rue_waste_signatures`` -- list of ``{channel,
  attack_operator, baseline, strength, waste_share_of_sched_pct}``
  for the cells whose waste share exceeds 50% of scheduled RUE.
* ``vanilla_salad_immunity_extent`` -- counts of the
  ``harq_path_invariant`` flat-cell verdict per evidence column.
* ``salad_cqi_transient_vs_steady_ratio`` -- per-attack ratio of
  SALAD-CQI's transient-window delta over its steady-state delta,
  pulled from the three_way_separation contrasts.
* ``flat_cell_verdict_histogram`` -- count of each
  ``verdict_class`` in the flat_cell_attestation payload.
* ``multi_ue_lockstep_jain_drop_per_attack`` -- per-(attack,
  allocator) Jain index drop relative to the null baseline.
* ``olla_recovery_time_under_harq_tamper_per_channel`` -- per-channel
  recovery-time-slots mean for OLLA under harq_tamper at the
  headline strength.
* ``oscillatory_mcs_variance_growth_above_bler_plateau`` -- per-
  channel MCS variance growth at the BLER-plateau strength.
* ``dataset_axis_cardinalities`` -- per-axis cardinality summary.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

__all__ = [
    "DISCUSSION_METRICS_FILENAME",
    "DISCUSSION_SCHEMA_VERSION",
    "extract_discussion_metrics",
    "write_discussion_metrics",
]


DISCUSSION_METRICS_FILENAME: str = "discussion_metrics.json"
DISCUSSION_SCHEMA_VERSION: str = "p4s10.v1"


# ---------------------------------------------------------------------------
# Saturation-knee window (cross-cutting; lives in figures.py originally)
# ---------------------------------------------------------------------------


def _knee_to_dict(knee: Any) -> dict[str, Any] | None:
    """Convert a KneeWindow dataclass (or dict) to a JSON-safe dict."""
    if knee is None:
        return None
    if hasattr(knee, "lower"):
        return {
            "lower": float(knee.lower),
            "upper": float(knee.upper),
            "label": str(knee.label),
        }
    if isinstance(knee, dict):
        return {
            "lower": float(knee.get("lower", float("nan"))),
            "upper": float(knee.get("upper", float("nan"))),
            "label": str(knee.get("label", "")),
        }
    return None


# ---------------------------------------------------------------------------
# Boccuzzi anchor
# ---------------------------------------------------------------------------


def _boccuzzi_anchor(rue_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return the AWGN OLLA null cell's RUE summary (the Boccuzzi anchor).

    Walks ``rue_payload["per_cell"]`` for the (awgn, null, olla, 0.0)
    coordinate. The anchor is the Section VI reference point that
    every Tier-B null cell must round-trip to within bootstrap
    tolerance.
    """
    for c in rue_payload.get("per_cell", []):
        if (
            c.get("channel") == "awgn"
            and c.get("attack") == "null"
            and c.get("baseline") == "olla"
            and abs(float(c.get("strength_value", 0.0))) < 1e-9
        ):
            return {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "rue_sched_mean": float(c.get("rue_sched_mean", float("nan"))),
                "rue_sched_ci_lower": float(c.get("rue_sched_ci_lower", float("nan"))),
                "rue_sched_ci_upper": float(c.get("rue_sched_ci_upper", float("nan"))),
                "n_seeds": int(c.get("n_seeds", 0)),
            }
    return None


# ---------------------------------------------------------------------------
# RUE waste signatures
# ---------------------------------------------------------------------------


def _notable_rue_waste_signatures(
    rue_payload: dict[str, Any],
    *,
    threshold_pct: float = 50.0,
) -> list[dict[str, Any]]:
    """Return cells where waste / sched exceeds the threshold.

    Iterates the per_cell list, computes ``100 * waste / sched``
    (NaN-safe), and keeps the cells above threshold. Sorted by
    waste_share descending so the most striking cells appear first.
    """
    out: list[dict[str, Any]] = []
    for c in rue_payload.get("per_cell", []):
        sched = _safe_float(c.get("rue_sched_mean"))
        waste = _safe_float(c.get("rue_waste_mean"))
        if math.isnan(sched) or math.isnan(waste) or sched <= 0:
            continue
        share = 100.0 * waste / sched
        if share < threshold_pct:
            continue
        if c.get("attack") == "null":
            continue
        out.append(
            {
                "channel": str(c.get("channel", "")),
                "attack_operator": str(c.get("attack", "")),
                "baseline": str(c.get("baseline", "")),
                "strength_field": str(c.get("strength_field", "")),
                "strength_value": float(c.get("strength_value", 0.0)),
                "rue_sched_mean": sched,
                "rue_waste_mean": waste,
                "waste_share_of_sched_pct": share,
            }
        )
    out.sort(key=lambda x: x["waste_share_of_sched_pct"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Vanilla-SALAD immunity extent
# ---------------------------------------------------------------------------


def _vanilla_salad_immunity_extent(flat_cell_payload: dict[str, Any]) -> dict[str, Any]:
    """Count harq_path_invariant verdicts per evidence column.

    The harq_path_invariant verdict class certifies that vanilla
    SALAD's HARQ-feedback metric is byte-equal between the attacked
    and null legs for one coordinate. The evidence's ``columns`` list
    enumerates which metric streams round-trip; counting per column
    gives the per-metric immunity extent the discussion section calls
    for.
    """
    n_verdicts = 0
    per_column: Counter[str] = Counter()
    coords: list[dict[str, Any]] = []
    for v in flat_cell_payload.get("verdicts", []):
        if v.get("verdict_class") != "harq_path_invariant":
            continue
        n_verdicts += 1
        ev = v.get("evidence", {}) or {}
        for col in ev.get("columns", []) or []:
            per_column[str(col)] += 1
        coord = v.get("coordinate", {}) or {}
        coords.append(
            {
                "channel": str(coord.get("channel", "")),
                "attack": str(coord.get("attack", "")),
                "baseline": str(coord.get("baseline", "")),
            }
        )
    return {
        "n_verdicts": n_verdicts,
        "per_column_counts": dict(per_column),
        "coordinates": coords,
    }


# ---------------------------------------------------------------------------
# SALAD-CQI transient vs. steady ratio
# ---------------------------------------------------------------------------


def _salad_cqi_transient_vs_steady_ratio(
    three_way_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-(channel, attack) ratio of transient delta to steady delta.

    Each three_way contrast has a ``salad_cqi_transient`` block
    (the transient-window paired bootstrap CI on the SALAD-CQI vs.
    SALAD difference) and an ``olla_vs_salad_with_cqi.steady_state``
    block (the steady-state version). The ratio is a one-shot summary
    that anchors Discussion text on whether SALAD-CQI's transient
    advantage outweighs its steady cost.

    Returns one record per contrast; ratio is NaN when either delta
    is too small to take a stable ratio (``|denom| < 1e-9``).
    """
    out: list[dict[str, Any]] = []
    for c in three_way_payload.get("contrasts", []):
        transient = c.get("salad_cqi_transient") or {}
        steady_block = c.get("olla_vs_salad_with_cqi") or {}
        transient_delta = _safe_float(transient.get("delta_mean"))
        # Steady delta lives on the contrast block itself as
        # ``double_difference_mean`` on the steady window (Sprint
        # 4's transient/steady split defaults the contrast to steady).
        steady_delta = _safe_float(steady_block.get("double_difference_mean"))
        ratio = float("nan")
        if (
            not math.isnan(transient_delta)
            and not math.isnan(steady_delta)
            and abs(steady_delta) >= 1e-9
        ):
            ratio = transient_delta / steady_delta
        out.append(
            {
                "channel": str(c.get("channel", "")),
                "attack_operator": str(c.get("attack", "")),
                "strength_field": str(c.get("strength_field", "")),
                "strength_value": float(c.get("strength_value", 0.0)),
                "transient_delta_mean": transient_delta,
                "steady_delta_mean": steady_delta,
                "transient_over_steady_ratio": ratio,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Flat-cell verdict histogram
# ---------------------------------------------------------------------------


def _flat_cell_verdict_histogram(
    flat_cell_payload: dict[str, Any],
) -> dict[str, int]:
    """Count verdicts per verdict_class. NaN-safe; missing key returns {}."""
    counter: Counter[str] = Counter()
    for v in flat_cell_payload.get("verdicts", []):
        cls = v.get("verdict_class")
        if cls is None:
            continue
        counter[str(cls)] += 1
    return dict(counter)


# ---------------------------------------------------------------------------
# Multi-UE Jain drop per attack
# ---------------------------------------------------------------------------


def _multi_ue_lockstep_jain_drop_per_attack(
    jain_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-(allocator, attack) Jain drop relative to the null baseline.

    The Jain index is bounded in [1/N, 1] (N = num_ues); 1.0 is
    perfect fairness. The "drop" is ``null_jain - attacked_jain``;
    positive values indicate the attack moved the allocator toward a
    less-fair state. Computed against the per-allocator null cell so
    PF and round-robin are compared to their own no-attack reference.
    """
    nulls: dict[str, float] = {}
    for c in jain_payload.get("cells", []):
        if c.get("attack") != "null":
            continue
        alloc = str(c.get("allocator", ""))
        ci = c.get("headline_ci") or {}
        nulls[alloc] = _safe_float(ci.get("mean"))

    out: list[dict[str, Any]] = []
    for c in jain_payload.get("cells", []):
        if c.get("attack") == "null":
            continue
        alloc = str(c.get("allocator", ""))
        ci = c.get("headline_ci") or {}
        atk_mean = _safe_float(ci.get("mean"))
        null_mean = nulls.get(alloc, float("nan"))
        drop = float("nan")
        if not math.isnan(atk_mean) and not math.isnan(null_mean):
            drop = null_mean - atk_mean
        out.append(
            {
                "allocator": alloc,
                "attack_operator": str(c.get("attack", "")),
                "null_jain_mean": null_mean,
                "attacked_jain_mean": atk_mean,
                "jain_drop": drop,
            }
        )
    out.sort(
        key=lambda x: (
            x["allocator"],
            x["attack_operator"],
        )
    )
    return out


# ---------------------------------------------------------------------------
# OLLA recovery time under harq_tamper per channel
# ---------------------------------------------------------------------------


def _olla_recovery_time_under_harq_tamper_per_channel(
    per_attack_bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-channel recovery-time-slots mean for OLLA under harq_tamper.

    Iterates the spatial_harq per_attack family for the OLLA baseline.
    For each cell at the headline strength (p_flip=0.25), pulls the
    ``recovery_time_slots_mean`` value and emits a per-channel record.
    """
    out: list[dict[str, Any]] = []
    by_triple = per_attack_bundle.get("by_triple", {}) or {}
    for (channel, family, baseline), payload in by_triple.items():
        if family != "spatial_harq" or baseline != "olla":
            continue
        for cell in payload.get("cells", []) or []:
            if cell.get("attack") != "harq_tamper":
                continue
            try:
                if abs(float(cell.get("strength_value", 0.0)) - 0.25) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "channel": str(channel),
                    "attack_operator": "harq_tamper",
                    "p_flip": 0.25,
                    "recovery_time_slots_mean": _safe_float(cell.get("recovery_time_slots_mean")),
                }
            )
    out.sort(key=lambda x: x["channel"])
    return out


# ---------------------------------------------------------------------------
# Oscillatory MCS variance growth above plateau
# ---------------------------------------------------------------------------


def _oscillatory_mcs_variance_growth_above_bler_plateau(
    per_attack_bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-channel MCS variance under oscillatory at the BLER-plateau strength.

    The BLER-plateau strength is the spec-canonical 9 dB amplitude.
    We pull the OLLA mcs_variance at that strength and compare it
    against the per-channel null cell (amplitude_db=0) so the
    "growth" is the multiplicative ratio above the no-attack baseline.
    """
    out: list[dict[str, Any]] = []
    by_triple = per_attack_bundle.get("by_triple", {}) or {}

    # First pass: collect null amplitude_db=0 reference for each channel.
    null_var: dict[str, float] = {}
    for (channel, family, baseline), payload in by_triple.items():
        if family != "oscillatory" or baseline != "olla":
            continue
        for cell in payload.get("cells", []) or []:
            if cell.get("attack") != "oscillatory":
                continue
            try:
                sv = float(cell.get("strength_value", 0.0))
            except (TypeError, ValueError):
                continue
            if abs(sv) < 1e-9:
                null_var[str(channel)] = _safe_float(cell.get("mcs_variance"))

    # Second pass: at 9 dB.
    for (channel, family, baseline), payload in by_triple.items():
        if family != "oscillatory" or baseline != "olla":
            continue
        for cell in payload.get("cells", []) or []:
            if cell.get("attack") != "oscillatory":
                continue
            try:
                if abs(float(cell.get("strength_value", 0.0)) - 9.0) > 1e-9:
                    continue
            except (TypeError, ValueError):
                continue
            attacked_var = _safe_float(cell.get("mcs_variance"))
            ref = null_var.get(str(channel), float("nan"))
            ratio = float("nan")
            if not math.isnan(attacked_var) and not math.isnan(ref) and ref > 0:
                ratio = attacked_var / ref
            out.append(
                {
                    "channel": str(channel),
                    "attack_operator": "oscillatory",
                    "amplitude_db": 9.0,
                    "attacked_mcs_variance": attacked_var,
                    "null_mcs_variance": ref,
                    "growth_ratio": ratio,
                }
            )
    out.sort(key=lambda x: x["channel"])
    return out


# ---------------------------------------------------------------------------
# Dataset axis cardinalities
# ---------------------------------------------------------------------------


def _dataset_axis_cardinalities(
    *,
    rue_payload: dict[str, Any],
    jain_payload: dict[str, Any],
    flat_cell_payload: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize a compact axis-cardinality summary.

    Reads the n_scenarios from the release fingerprint plus the
    per-table cell counts. Useful as a Discussion-section
    cross-check.
    """
    rel = rue_payload.get("release", {}) or {}
    return {
        "n_scenarios": int(rel.get("n_scenarios", 0)),
        "rue_table_n_cells": len(rue_payload.get("per_cell", []) or []),
        "jain_fairness_n_cells": len(jain_payload.get("cells", []) or []),
        "flat_cell_n_verdicts": len(flat_cell_payload.get("verdicts", []) or []),
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float:
    """Coerce a value to float; NaN on failure (mirrors tables.py)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def extract_discussion_metrics(
    *,
    rue_payload: dict[str, Any],
    jain_payload: dict[str, Any],
    flat_cell_payload: dict[str, Any],
    three_way_payload: dict[str, Any],
    per_attack_bundle: dict[str, Any],
    saturation_knees: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the Section VI discussion-metrics dictionary.

    Every argument is a payload dict already loaded from disk; the
    caller is responsible for the I/O. This factoring lets the test
    suite feed synthetic payloads without round-tripping through the
    file system.

    Parameters
    ----------
    rue_payload
        Parsed ``rue_table.json`` payload.
    jain_payload
        Parsed ``jain_fairness.json`` payload (lockstep block).
    flat_cell_payload
        Parsed ``flat_cell_attestation.json`` payload.
    three_way_payload
        Parsed ``three_way_separation.json`` payload.
    per_attack_bundle
        Output of :func:`attacks.impact.figures.load_per_attack_metrics_dir`.
    saturation_knees
        Optional map ``{channel: KneeWindow}`` (or any object with
        ``lower`` / ``upper`` / ``label`` attributes). When provided,
        populates the saturation-knee section; otherwise that section
        is an empty dict.

    Returns
    -------
    dict[str, Any]
        JSON-safe; suitable to pass to ``json.dumps(...,
        sort_keys=True, indent=2)``.
    """
    release_block = dict(rue_payload.get("release", {}) or {})

    knee_section: dict[str, Any] = {}
    if saturation_knees is not None:
        for chan, knee in saturation_knees.items():
            d = _knee_to_dict(knee)
            if d is not None:
                knee_section[str(chan)] = d

    return {
        "schema_version": DISCUSSION_SCHEMA_VERSION,
        "release": release_block,
        "saturation_knee_window_per_channel_olla_over_report": knee_section,
        "boccuzzi_rue_sched_calibration_anchor": _boccuzzi_anchor(rue_payload),
        "notable_rue_waste_signatures": _notable_rue_waste_signatures(rue_payload),
        "vanilla_salad_immunity_extent": _vanilla_salad_immunity_extent(flat_cell_payload),
        "salad_cqi_transient_vs_steady_ratio": _salad_cqi_transient_vs_steady_ratio(
            three_way_payload
        ),
        "flat_cell_verdict_histogram": _flat_cell_verdict_histogram(flat_cell_payload),
        "multi_ue_lockstep_jain_drop_per_attack": _multi_ue_lockstep_jain_drop_per_attack(
            jain_payload
        ),
        "olla_recovery_time_under_harq_tamper_per_channel": _olla_recovery_time_under_harq_tamper_per_channel(
            per_attack_bundle
        ),
        "oscillatory_mcs_variance_growth_above_bler_plateau": _oscillatory_mcs_variance_growth_above_bler_plateau(
            per_attack_bundle
        ),
        "dataset_axis_cardinalities": _dataset_axis_cardinalities(
            rue_payload=rue_payload,
            jain_payload=jain_payload,
            flat_cell_payload=flat_cell_payload,
        ),
    }


def write_discussion_metrics(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    filename: str = DISCUSSION_METRICS_FILENAME,
) -> Path:
    """Write the discussion-metrics dict to ``<output_dir>/<filename>``.

    Uses ``json.dumps(..., sort_keys=True, indent=2,
    separators=(",", ": "))`` with explicit ASCII output and ``\\n``
    line endings so the file is byte-stable under re-emit.

    Returns the absolute path to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        separators=(",", ": "),
        ensure_ascii=True,
    )
    out_path = output_dir / filename
    out_path.write_text(text + "\n", encoding="ascii", newline="\n")
    return out_path
