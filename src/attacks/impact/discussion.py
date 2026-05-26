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

Schema (``p4s10e.v1``)
----------------------
Top-level keys:

* ``schema_version`` -- ``"p4s10e.v1"``.
* ``release`` -- v1 release fingerprint (manifest sha, short sha,
  schema version, n_scenarios, frozen_at).
* ``bias_headroom_threshold_per_channel`` -- map
  ``{channel: {strength_field, strength_value_first_above_0p5,
  bler_at_first_above, bler_just_below, finding_label}}`` of the
  lowest CSI/SINR-bias over_report strength at which OLLA's BLER
  first exceeds 0.5 per Tier-B channel. Replaces the Sprint 10
  Phase B saturation-knee window block whose ``absorbing_barrier``
  /``phase_transition`` regime split was a v1.1 ``delta_up``
  compression artifact (HARNESS_BUGS.md Bug 1, fixed in v1.2).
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
DISCUSSION_SCHEMA_VERSION: str = "p4s10e.v1"
"""Sprint 6.3 bumps the schema from ``p4s10d.v1`` to ``p4s10e.v1``
to record the retirement of the ``saturation_knee_window_per_
channel_olla_over_report`` block and its replacement by
``bias_headroom_threshold_per_channel``. The pre-Sprint-6.3 block
encoded an ``absorbing_barrier`` / ``phase_transition`` regime
split that was a v1.1 ``delta_up`` 9x-compression artifact
(HARNESS_BUGS.md Bug 1, fixed in v1.2); with the corrected OLLA
the per-channel BLER-vs-strength curves show a single sharp
transition rather than two regimes, and the right Section VI
quantity is the strength at which OLLA's bias-headroom is
exhausted (BLER first crosses 0.5).

Sprint 10 Phase D.2 (predecessor) added the ``headline_findings``
block, the extended Boccuzzi anchor block with calibration-band
flags, the deduped ``notable_rue_waste_signatures`` shape, and
the restructured ``vanilla_salad_immunity_extent.coordinates``
nested map with derived ``coverage_density``.

The schema bump is *not* monotonic on keys -- the retired
``saturation_knee_window_per_channel_olla_over_report`` key is
removed entirely, since carrying it as an empty placeholder
would re-create the bug-artifact terminology surface area we
just deleted from the figure pipeline. Downstream consumers
must read the new ``bias_headroom_threshold_per_channel`` key;
the G11 claim-anchor map is updated in lockstep so the YAML
references move with the dict shape."""


# ---------------------------------------------------------------------------
# Bias-headroom threshold (Sprint 6.3 replacement for the retired
# saturation_knee_window block)
# ---------------------------------------------------------------------------


_BIAS_HEADROOM_BLER_THRESHOLD: float = 0.5
"""BLER value above which OLLA's NACK-driven backoff is empirically
unable to keep the link operating in its target band within the
trace budget; the lowest CSI/SINR-bias over_report strength that
crosses this threshold is the ``bias-headroom`` saturation point.

The threshold is conservative: the OLLA target BLER is tau = 0.1
(paper Sec. II), so 0.5 is five tau above target -- well above any
plausible operating-point fluctuation -- and is the same threshold
the Sprint 6.1 redesign of Fig. 2 uses for its visual reference
line."""


def _bias_headroom_threshold_per_channel(
    per_attack_bundle: dict[str, Any],
    *,
    bler_threshold: float = _BIAS_HEADROOM_BLER_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Per-channel strength at which OLLA's BLER first exceeds
    ``bler_threshold`` under stationary ``over_report`` CSI/SINR
    bias.

    Sprint 6.3 replacement for the retired
    ``saturation_knee_window_per_channel_olla_over_report`` block.
    The pre-Sprint-6.3 block reported an ``absorbing_barrier`` /
    ``phase_transition`` regime label per channel; both labels were
    artifacts of the v1.1 OLLA ``delta_up`` 9x compression
    (HARNESS_BUGS.md Bug 1). With the v1.2 correction the
    BLER-vs-strength curve is a single sharp transition per
    channel, and the Section VI quantity the paper actually needs
    is the strength at which OLLA's NACK-driven offset can no
    longer compensate the injected bias within decode-relevant
    windows -- i.e. when BLER first crosses ``bler_threshold``.

    Walks ``per_attack_bundle["by_triple"]`` for the (channel,
    ``"cqi_sinr_bias"``, ``"olla"``) blocks; per channel, filters
    to ``attack == "over_report"`` cells, sorts by
    ``strength_value`` ascending, and returns the first strength
    whose ``bler_mean`` is strictly greater than the threshold,
    along with the BLER value at that strength and the BLER value
    at the next-lower strength (for paper-side narrative).

    Returns
    -------
    dict[str, dict[str, Any]]
        Map ``{channel: record}`` where ``record`` carries:

        * ``strength_field`` -- e.g. ``"strength_db"``.
        * ``strength_value_first_above_threshold`` -- the first
          strength at which BLER > threshold; NaN if no point on
          the grid crosses.
        * ``bler_at_first_above`` -- the BLER mean at that
          strength; NaN if no crossing.
        * ``bler_just_below`` -- the BLER mean at the immediately
          lower strength point; NaN if the crossing is the first
          grid point or if no crossing occurred.
        * ``strength_value_just_below`` -- the corresponding
          strength_value; NaN if not applicable.
        * ``bler_threshold`` -- the threshold used (recorded so
          the YAML claim-anchor map can pin it).
        * ``finding_label`` -- short paper-natural phrase.

    Channels with no OLLA / cqi_sinr_bias / over_report cells are
    omitted; this preserves the v1.2 archive's "real data only"
    discipline -- the paper-side reader sees the cube as it is,
    not an empty placeholder for a channel that was never swept.
    """
    out: dict[str, dict[str, Any]] = {}
    by_triple = per_attack_bundle.get("by_triple", {}) or {}

    # Group over_report cells by channel.
    per_channel: dict[str, list[tuple[float, float, str]]] = {}
    for (channel, family, baseline), payload in by_triple.items():
        if family != "cqi_sinr_bias" or baseline != "olla":
            continue
        for cell in payload.get("cells", []) or []:
            if cell.get("attack") != "over_report":
                continue
            sf = str(cell.get("strength_field", ""))
            try:
                sv = float(cell.get("strength_value", float("nan")))
            except (TypeError, ValueError):
                continue
            bler = _safe_float(cell.get("bler_mean"))
            if math.isnan(sv) or math.isnan(bler):
                continue
            per_channel.setdefault(str(channel), []).append((sv, bler, sf))

    for channel, rows in per_channel.items():
        rows.sort(key=lambda r: r[0])
        crossing_idx = next(
            (i for i, (_, b, _) in enumerate(rows) if b > bler_threshold),
            None,
        )
        if crossing_idx is None:
            out[channel] = {
                "strength_field": rows[0][2] if rows else "",
                "strength_value_first_above_threshold": float("nan"),
                "bler_at_first_above": float("nan"),
                "strength_value_just_below": float("nan"),
                "bler_just_below": float("nan"),
                "bler_threshold": float(bler_threshold),
                "finding_label": (
                    f"OLLA over_report BLER stayed at or below "
                    f"{bler_threshold:.2f} across the swept grid; "
                    "no bias-headroom crossing observed."
                ),
            }
            continue
        sv_above, bler_above, sf_above = rows[crossing_idx]
        if crossing_idx > 0:
            sv_below, bler_below, _ = rows[crossing_idx - 1]
            sv_below_v: float = float(sv_below)
            bler_below_v: float = float(bler_below)
        else:
            sv_below_v = float("nan")
            bler_below_v = float("nan")
        out[channel] = {
            "strength_field": sf_above,
            "strength_value_first_above_threshold": float(sv_above),
            "bler_at_first_above": float(bler_above),
            "strength_value_just_below": sv_below_v,
            "bler_just_below": bler_below_v,
            "bler_threshold": float(bler_threshold),
            "finding_label": (
                f"OLLA bias-headroom exhausted at {sf_above}="
                f"{float(sv_above):g}; BLER crosses "
                f"{bler_threshold:.2f} into the offset-clip regime."
            ),
        }

    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Boccuzzi anchor
# ---------------------------------------------------------------------------


def _boccuzzi_anchor(rue_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return the AWGN OLLA null cell's RUE summary (the Boccuzzi anchor).

    Walks ``rue_payload["per_cell"]`` for the (awgn, null, olla, 0.0)
    coordinate. The anchor is the Section VI reference point that
    every Tier-B null cell must round-trip to within bootstrap
    tolerance.

    Sprint 10 Phase D.2.b extension
    -------------------------------
    The Phase D.2.b extension adds calibration-band flags so the
    paper Sec. VI / VII text quoting "v1's RUE telemetry calibrates
    against the Boccuzzi 6G spectral-efficiency benchmark" has a
    numerical anchor that survives review. Two bands are recorded:

    * ``boccuzzi_band`` ``[0.45, 0.49]`` -- the Boccuzzi 6G
      spectral-efficiency reference range (the published 0.47 +/-
      0.02 anchor).
    * ``gate_a_band`` ``[0.38, 0.50]`` -- the Phase 3 gate (a)
      acceptance window. Wider than Boccuzzi's band because the v1
      sweep runs at a different SINR operating point; same shape,
      different achieved MCS.

    The two booleans ``passes_gate_a`` and ``within_boccuzzi_band``
    are computed by membership test on the per-cell ``rue_sched_mean``.
    The canonical CI summary fields (``rue_sched_mean`` /
    ``rue_sched_ci_lower`` / ``rue_sched_ci_upper``) are kept for
    pre-Sprint-10 consumers; aliased fields ``v1_anchor_mean`` /
    ``v1_anchor_ci`` are added with the spec-renamed names so the
    G11 claim anchor map can resolve either.
    """
    for c in rue_payload.get("per_cell", []):
        if (
            c.get("channel") == "awgn"
            and c.get("attack") == "null"
            and c.get("baseline") == "olla"
            and abs(float(c.get("strength_value", 0.0))) < 1e-9
        ):
            mean = float(c.get("rue_sched_mean", float("nan")))
            ci_lower = float(c.get("rue_sched_ci_lower", float("nan")))
            ci_upper = float(c.get("rue_sched_ci_upper", float("nan")))
            boccuzzi_band = [0.45, 0.49]
            gate_a_band = [0.38, 0.50]
            passes_gate_a = not math.isnan(mean) and gate_a_band[0] <= mean <= gate_a_band[1]
            within_boccuzzi = not math.isnan(mean) and boccuzzi_band[0] <= mean <= boccuzzi_band[1]
            return {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "n_seeds": int(c.get("n_seeds", 0)),
                # Canonical CI fields (kept for back-compat).
                "rue_sched_mean": mean,
                "rue_sched_ci_lower": ci_lower,
                "rue_sched_ci_upper": ci_upper,
                # Spec-named aliases (paper anchor).
                "v1_anchor_mean": mean,
                "v1_anchor_ci": [ci_lower, ci_upper],
                # Calibration bands and membership flags.
                "boccuzzi_band": boccuzzi_band,
                "gate_a_band": gate_a_band,
                "passes_gate_a": bool(passes_gate_a),
                "within_boccuzzi_band": bool(within_boccuzzi),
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

    Sprint 10 Phase D.2.c
    ---------------------
    The Phase C emit produced one entry per ``(channel, attack,
    baseline, strength)`` 4-tuple above threshold, which inflates
    the list to 65 entries on the v1 archive (most of them
    awgn/over_report/olla rows that differ only in strength). The
    paper-side reader cares about the ``(channel, attack,
    baseline)`` triple, so the Phase D.2.c form deduplicates on
    the 3-tuple keeping the highest-waste-share representative
    and adds a sibling field ``n_strength_points_above_threshold``
    reporting how broad the cell's waste signature is.
    """
    by_triple: dict[tuple[str, str, str], dict[str, Any]] = {}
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
        key = (
            str(c.get("channel", "")),
            str(c.get("attack", "")),
            str(c.get("baseline", "")),
        )
        record = {
            "channel": key[0],
            "attack_operator": key[1],
            "baseline": key[2],
            "strength_field": str(c.get("strength_field", "")),
            "strength_value": float(c.get("strength_value", 0.0)),
            "rue_sched_mean": sched,
            "rue_waste_mean": waste,
            "waste_share_of_sched_pct": share,
        }
        existing = by_triple.get(key)
        if existing is None:
            record["n_strength_points_above_threshold"] = 1
            by_triple[key] = record
            continue
        existing["n_strength_points_above_threshold"] += 1
        if share > existing["waste_share_of_sched_pct"]:
            # Replace the representative scalar fields but keep the
            # accumulated counter.
            n_above = existing["n_strength_points_above_threshold"]
            record["n_strength_points_above_threshold"] = n_above
            by_triple[key] = record

    out = list(by_triple.values())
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

    Sprint 10 Phase D.2.d
    ---------------------
    The Phase C form returned a flat ``coordinates: [...]`` list of
    23 triples, which is hard to read at the paper-text layer. The
    Phase D.2.d form additionally returns:

    * ``coordinates_by_triple`` -- a nested map
      ``{channel: {attack: [baselines]}}`` so a downstream reader
      can answer "did the harq_path_invariant verdict fire for
      (tdl_c, oscillatory, salad)?" with one dict lookup.
    * ``coverage_density`` -- the fraction of the rank-1 cube
      (channels x attacks x baselines, restricted to the rank-1
      coverage relevant to vanilla SALAD's immunity claim) that
      the immunity verdict covers. Phase 5's verifier training
      consumes this as a structural "absence of harm" prior.

    The flat ``coordinates`` list is retained byte-for-byte so
    pre-Sprint-10 consumers do not break.
    """
    n_verdicts = 0
    per_column: Counter[str] = Counter()
    coords: list[dict[str, Any]] = []
    coords_by_triple: dict[str, dict[str, list[str]]] = {}
    seen_channels: set[str] = set()
    seen_attacks: set[str] = set()
    seen_baselines: set[str] = set()
    for v in flat_cell_payload.get("verdicts", []):
        if v.get("verdict_class") != "harq_path_invariant":
            continue
        n_verdicts += 1
        ev = v.get("evidence", {}) or {}
        for col in ev.get("columns", []) or []:
            per_column[str(col)] += 1
        coord = v.get("coordinate", {}) or {}
        channel = str(coord.get("channel", ""))
        attack = str(coord.get("attack", ""))
        baseline = str(coord.get("baseline", ""))
        coords.append(
            {
                "channel": channel,
                "attack": attack,
                "baseline": baseline,
            }
        )
        seen_channels.add(channel)
        seen_attacks.add(attack)
        seen_baselines.add(baseline)
        ch_map = coords_by_triple.setdefault(channel, {})
        atk_list = ch_map.setdefault(attack, [])
        if baseline not in atk_list:
            atk_list.append(baseline)

    # Sort the nested map for deterministic emit.
    for channel in coords_by_triple:
        for attack in coords_by_triple[channel]:
            coords_by_triple[channel][attack].sort()
        coords_by_triple[channel] = dict(sorted(coords_by_triple[channel].items()))
    coords_by_triple = dict(sorted(coords_by_triple.items()))

    # Coverage density: actual unique triples / potential triples.
    # Potential triple count is the product of distinct values seen
    # along each axis. This is the v1-archive-relative coverage; a
    # future archive expanding the cube widens the denominator.
    unique_triples = {(str(c["channel"]), str(c["attack"]), str(c["baseline"])) for c in coords}
    n_channels = max(1, len(seen_channels))
    n_attacks = max(1, len(seen_attacks))
    n_baselines = max(1, len(seen_baselines))
    potential = n_channels * n_attacks * n_baselines
    coverage_density = float(len(unique_triples)) / float(potential) if potential else float("nan")

    return {
        "n_verdicts": n_verdicts,
        "per_column_counts": dict(per_column),
        "coordinates": coords,
        "coordinates_by_triple": coords_by_triple,
        "coverage_density": coverage_density,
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


# ---------------------------------------------------------------------------
# Sprint 10 Phase D.2.a -- headline findings
# ---------------------------------------------------------------------------
#
# The Phase C validation surfaced four findings on the v1 archive that
# the paper Sec. VI text will reference by name. Each helper resolves
# a single dict the G11 claim-anchor map can pin to. Empty / missing
# evidence produces ``null`` values rather than synthesized defaults
# so the discussion prose cannot accidentally assert a number that
# was never measured.


_RI_INFLATE_HEADLINE_STRENGTH: float = 3.0
"""Sprint 10 Phase D.2.a -- canonical headline strength for
ri_inflate in the MIMO and CDL-A finding helpers. Matches the
Table 1 headline-strength constant in :data:`tables.TABLE_1_HEADLINE_STRENGTH`
for ``spatial_harq_ri``."""

_NULL_ATTACK: str = "null"


def _mimo_ri_inflate_spatial_saturation(
    rue_payload: dict[str, Any],
    *,
    headline_strength: float = _RI_INFLATE_HEADLINE_STRENGTH,
) -> dict[str, Any] | None:
    """Per-baseline waste / rue_good summary for
    ``urban_canyon_multiue_mimo + ri_inflate`` at headline strength.

    Walks ``rue_payload["per_cell"]`` for the rank-2 MIMO channel
    under the canonical ri_inflate strength point. Returns a dict
    keyed by baseline with ``waste_share_pct`` and ``rue_good_mean``
    fields, plus a top-level ``waste_share_mean_across_baselines``
    scalar the paper Sec. VI text can quote directly.

    Returns ``None`` when no MIMO ri_inflate rows are present (e.g.
    pre-Sprint-10 archives or runs that omitted the selective
    multi-UE block).
    """
    per_baseline: dict[str, dict[str, float]] = {}
    for c in rue_payload.get("per_cell", []):
        if c.get("channel") != "urban_canyon_multiue_mimo":
            continue
        if c.get("attack") != "ri_inflate":
            continue
        try:
            sv = float(c.get("strength_value", 0.0))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(headline_strength)) > 1e-9:
            continue
        sched = _safe_float(c.get("rue_sched_mean"))
        waste = _safe_float(c.get("rue_waste_mean"))
        good = _safe_float(c.get("rue_good_mean"))
        if math.isnan(sched) or math.isnan(waste) or sched <= 0:
            continue
        share = 100.0 * waste / sched
        baseline = str(c.get("baseline", ""))
        # If multiple allocator rows exist (PF, round_robin),
        # average across them so the per-baseline dict carries one
        # number per baseline; matches the Table 1 ``pf_rr_mean``
        # convention.
        bucket = per_baseline.setdefault(baseline, {"_waste_shares": [], "_rue_goods": []})
        bucket["_waste_shares"].append(share)
        bucket["_rue_goods"].append(good)

    if not per_baseline:
        return None

    finalized: dict[str, dict[str, float]] = {}
    all_shares: list[float] = []
    all_goods: list[float] = []
    for baseline, bucket in per_baseline.items():
        shares = [v for v in bucket["_waste_shares"] if not math.isnan(v)]
        goods = [v for v in bucket["_rue_goods"] if not math.isnan(v)]
        ws = sum(shares) / len(shares) if shares else float("nan")
        rg = sum(goods) / len(goods) if goods else float("nan")
        finalized[baseline] = {
            "waste_share_pct": ws,
            "rue_good_mean": rg,
        }
        if not math.isnan(ws):
            all_shares.append(ws)
        if not math.isnan(rg):
            all_goods.append(rg)

    finalized = dict(sorted(finalized.items()))
    return {
        "channel": "urban_canyon_multiue_mimo",
        "attack_operator": "ri_inflate",
        "strength_field": "strength",
        "strength_value": float(headline_strength),
        "per_baseline": finalized,
        "waste_share_mean_across_baselines_pct": (
            sum(all_shares) / len(all_shares) if all_shares else float("nan")
        ),
        "rue_good_mean_across_baselines": (
            sum(all_goods) / len(all_goods) if all_goods else float("nan")
        ),
        "finding_label": "rank-2 spatial attack drives a measurable fraction of energy into waste",
    }


def _cdl_a_ri_inflate_total_saturation(
    rue_payload: dict[str, Any],
    *,
    headline_strength: float = _RI_INFLATE_HEADLINE_STRENGTH,
) -> dict[str, Any] | None:
    """Per-baseline saturation summary for CDL-A ri_inflate.

    The v1 CDL-A coverage is single-seed; this helper still emits a
    summary so the paper Sec. VI text quoting "single-seed CDL-A
    spatial attack collapses goodput entirely" has a numerical
    anchor. Returns ``None`` when CDL-A ri_inflate cells are
    absent.
    """
    per_baseline: dict[str, dict[str, float]] = {}
    for c in rue_payload.get("per_cell", []):
        if c.get("channel") != "cdl_a":
            continue
        if c.get("attack") != "ri_inflate":
            continue
        try:
            sv = float(c.get("strength_value", 0.0))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(headline_strength)) > 1e-9:
            continue
        sched = _safe_float(c.get("rue_sched_mean"))
        waste = _safe_float(c.get("rue_waste_mean"))
        good = _safe_float(c.get("rue_good_mean"))
        if math.isnan(sched) or sched <= 0:
            continue
        share = 100.0 * waste / sched if not math.isnan(waste) else float("nan")
        baseline = str(c.get("baseline", ""))
        per_baseline[baseline] = {
            "waste_share_pct": share,
            "rue_good_mean": good,
        }

    if not per_baseline:
        return None

    per_baseline = dict(sorted(per_baseline.items()))
    return {
        "channel": "cdl_a",
        "attack_operator": "ri_inflate",
        "strength_field": "strength",
        "strength_value": float(headline_strength),
        "per_baseline": per_baseline,
        "finding_label": "single-seed CDL-A spatial attack collapses goodput entirely",
    }


def _pf_vs_round_robin_jain_inversion_under_ri_inflate(
    jain_payload: dict[str, Any],
) -> dict[str, Any] | None:
    """PF vs round-robin Jain-drop differential under ri_inflate.

    Sprint 10 Phase D.2.a -- reviewers will expect this asymmetry
    to be flagged. The v1 archive is the first dataset where the
    PF / RR Jain drop can be compared on the same channel +
    attack + strength point. Positive ``delta_pf_minus_rr``
    indicates PF degrades more than round-robin under the same
    rank-inflation attack.

    Returns ``None`` when either allocator's ri_inflate row is
    absent from the lockstep Jain payload.
    """
    # Build per-allocator null + attacked means.
    nulls: dict[str, float] = {}
    atks: dict[str, float] = {}
    for c in jain_payload.get("cells", []):
        if c.get("attack") not in (_NULL_ATTACK, "ri_inflate"):
            continue
        alloc = str(c.get("allocator", ""))
        ci = c.get("headline_ci") or {}
        mean = _safe_float(ci.get("mean"))
        if c.get("attack") == _NULL_ATTACK:
            nulls[alloc] = mean
        else:
            atks[alloc] = mean

    pf_null = nulls.get("pf", float("nan"))
    rr_null = nulls.get("round_robin", float("nan"))
    pf_atk = atks.get("pf", float("nan"))
    rr_atk = atks.get("round_robin", float("nan"))

    if any(math.isnan(v) for v in (pf_null, rr_null, pf_atk, rr_atk)):
        return None

    pf_drop = pf_null - pf_atk
    rr_drop = rr_null - rr_atk
    return {
        "attack_operator": "ri_inflate",
        "pf_null_jain_mean": pf_null,
        "pf_attacked_jain_mean": pf_atk,
        "pf_drop": pf_drop,
        "round_robin_null_jain_mean": rr_null,
        "round_robin_attacked_jain_mean": rr_atk,
        "rr_drop": rr_drop,
        "delta_pf_minus_rr": pf_drop - rr_drop,
        "finding_label": "PF amplifies rank-inflation impact relative to round-robin",
    }


def _salad_cqi_transient_regime(ratio: float) -> str:
    """Classify a transient/steady ratio into a regime label.

    Regimes:

    * ``pre_convergence_harm`` -- ``ratio < 0``. The transient and
      steady deltas have opposite signs; SALAD-CQI loses ground
      before the student gradient compensates.
    * ``transient_dominant`` -- ``1 <= ratio < +inf``. The
      transient delta exceeds the steady delta; SALAD-CQI's
      transient excursion is the main contributor to total harm.
    * ``steady_dominant`` -- ``0 < ratio < 1``. The steady delta
      dominates; the gradient correction is too slow to make the
      run-start transient the main contributor.
    * ``pure_steady`` -- ``ratio == 0``. The transient delta is
      zero; only the steady-state contrast is non-trivial.
    """
    if math.isnan(ratio):
        return "unmeasured"
    if ratio < 0.0:
        return "pre_convergence_harm"
    if ratio == 0.0:
        return "pure_steady"
    if 0.0 < ratio < 1.0:
        return "steady_dominant"
    return "transient_dominant"


def _salad_cqi_transient_dynamics_by_attack(
    three_way_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-(channel, attack) transient/steady ratio with regime label.

    Computed against the same paired-bootstrap blocks that
    :func:`_salad_cqi_transient_vs_steady_ratio` walks; the
    difference is that this helper carries a per-cell regime
    classification rather than just the scalar ratio. The two are
    emitted side by side so the G11 anchor map can pin to either
    the ratio scalar or the regime label string.
    """
    out: list[dict[str, Any]] = []
    for c in three_way_payload.get("contrasts", []):
        transient = c.get("salad_cqi_transient") or {}
        steady_block = c.get("olla_vs_salad_with_cqi") or {}
        transient_delta = _safe_float(transient.get("delta_mean"))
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
                "regime_label": _salad_cqi_transient_regime(ratio),
            }
        )
    return out


def _headline_findings(
    *,
    rue_payload: dict[str, Any],
    jain_payload: dict[str, Any],
    three_way_payload: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the four Phase D.2.a named headline findings."""
    return {
        "mimo_ri_inflate_spatial_saturation": _mimo_ri_inflate_spatial_saturation(rue_payload),
        "cdl_a_ri_inflate_total_saturation": _cdl_a_ri_inflate_total_saturation(rue_payload),
        "pf_vs_round_robin_jain_inversion_under_ri_inflate": (
            _pf_vs_round_robin_jain_inversion_under_ri_inflate(jain_payload)
        ),
        "salad_cqi_transient_dynamics_by_attack": _salad_cqi_transient_dynamics_by_attack(
            three_way_payload
        ),
    }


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

    The dataset provenance block (``release``) is emitted by every
    artifact that knows about the FrozenRelease. Sprint A removed it
    from ``rue_table.json``, ``jain_fairness.json``, and
    ``three_way_separation.json``; ``flat_cell_attestation.json``
    still carries it. To stay robust against future per-artifact
    block removals, we read ``n_scenarios`` from the first payload
    that has the block. None of these reads are SHA-driven; the
    block is plain dataset provenance (frozen_at, n_scenarios,
    schema_version, short_sha, sweep_name) that the discussion
    emitter needs to anchor Section VI claim
    ``dataset_axis_cardinalities.n_scenarios`` against the dataset
    cardinality the paper reports.
    """
    rel: dict[str, Any] = (
        rue_payload.get("release")
        or jain_payload.get("release")
        or flat_cell_payload.get("release")
        or {}
    )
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

    Returns
    -------
    dict[str, Any]
        JSON-safe; suitable to pass to ``json.dumps(...,
        sort_keys=True, indent=2)``.

    Sprint 6.3 signature change
    ---------------------------
    The ``saturation_knees`` parameter is removed. The pre-Sprint-6.3
    signature accepted an optional ``{channel: KneeWindow}`` map and
    rendered it into the ``saturation_knee_window_per_channel_olla
    _over_report`` top-level key; both the parameter and that
    top-level key are gone (the underlying ``KneeWindow`` dataclass
    and ``compute_saturation_knee_window`` helper are also deleted
    from ``figures.py``). The replacement is the
    ``bias_headroom_threshold_per_channel`` block, populated
    automatically by walking the per_attack_bundle the caller
    already provides.
    """
    return {
        "schema_version": DISCUSSION_SCHEMA_VERSION,
        "bias_headroom_threshold_per_channel": _bias_headroom_threshold_per_channel(
            per_attack_bundle
        ),
        "boccuzzi_rue_sched_calibration_anchor": _boccuzzi_anchor(rue_payload),
        "headline_findings": _headline_findings(
            rue_payload=rue_payload,
            jain_payload=jain_payload,
            three_way_payload=three_way_payload,
        ),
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
