"""Phase 4 Sprint 10 Phase C -- Paper-ready table emitters.

This module is the table-side analogue of :mod:`attacks.impact.figures`.
It owns three table builders that consume the Sprint 1-5 / Sprint 9
result tables under ``results/rq1/`` and emit paper-ready table
artifacts in three formats (LaTeX, CSV, Markdown).

Table catalog
-------------
* **Table 1** -- per-(channel, attack family) attack-success contrast
  across the three baselines at canonical headline strengths. Carries
  the per-channel universality evidence that Fig. 1 displaces from
  the figure body. Output stem: ``table_1_attack_success_contrasts``.
* **Table 2** -- multi-UE Jain fairness collapse (lockstep + selective
  regimes). Carries the displaced-allocation-surface evidence. Output
  stem: ``table_2_multiue_jain_fairness``.
* **Table 3** -- comprehensive RUE-waste analysis across threat vectors,
  anchored to Boccuzzi's spectral-efficiency framing. Output stem:
  ``table_3_rue_waste_across_threats``.

Bit-equality contract
---------------------
All emitters write ASCII-only output with ``\\n`` line endings and
deterministic float formatting (six decimal places except where the
table column documents otherwise) so the bit-equality contract from
Sprint 6 extends to LaTeX, CSV, and Markdown. The byte-equality test
that Phase D's G9 gate consumes lives in
:mod:`tests.integration.test_paper_artifacts`.

References
----------
* ``DEVELOPMENT.md`` Sprint 10 Phase C -- the table column
  specifications below mirror the spec verbatim (the same numerical
  cells, the same caption rules, the same n/a handling for cube
  gaps).
* :mod:`attacks.impact.figures` -- the figure-side analogue this
  module mirrors for byte-stable emission.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "TABLE_1_FILENAME_STEM",
    "TABLE_2_FILENAME_STEM",
    "TABLE_3_FILENAME_STEM",
    "TABLE_SCHEMA_VERSION",
    "AttackSuccessContrastRow",
    "MultiUEJainRow",
    "RUEAcrossThreatsRow",
    "build_table_1_rows",
    "build_table_2_rows",
    "build_table_3_rows",
    "emit_table_csv",
    "emit_table_latex",
    "emit_table_markdown",
    "format_ci_bracket",
    "format_float",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


TABLE_SCHEMA_VERSION: str = "p4s10.v1"
"""Schema version stamped into ``tables_metadata.json`` and the
per-table column headers. Bumped from ``p4s9.v1`` when Sprint 10
Phase C added the three contrast tables.
"""


TABLE_1_FILENAME_STEM: str = "table_1_attack_success_contrasts"
TABLE_2_FILENAME_STEM: str = "table_2_multiue_jain_fairness"
TABLE_3_FILENAME_STEM: str = "table_3_rue_waste_across_threats"


#: Canonical headline-strength choice per attack family. Used by
#: Table 1's row enumerator to pick the single strength point that
#: anchors the three-way contrast. The values mirror the
#: Sprint 9.7 / Sprint 9.9 three_way_separation emit settings; the
#: spec calls these the "canonical headline strengths" and the figure
#: pipeline pins to the same values.
TABLE_1_HEADLINE_STRENGTH: dict[str, tuple[str, float]] = {
    "cqi_sinr_bias": ("strength_db", 9.0),
    "oscillatory": ("amplitude_db", 9.0),
    "targeted_tail": ("strength_db", 9.0),
    "spatial_harq_harq": ("p_flip", 0.25),
    "spatial_harq_ri": ("strength", 3.0),
}

#: Operator-family pairing for Table 1. The spatial_harq family
#: surfaces as two rows per channel: HARQ on Tier-B channels (where
#: the attack reaches the displaced HARQ surface) and RI inflation
#: on multi-UE-MIMO (where the rank-2 channel has spatial DOF).
TABLE_1_FAMILY_OPERATORS: dict[str, str] = {
    "cqi_sinr_bias": "over_report",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "spatial_harq_harq": "harq_tamper",
    "spatial_harq_ri": "ri_inflate",
}

#: Default Table 1 channel ordering. CDL-A is included with a single-
#: seed footnote. The multi-UE-MIMO channel only contributes to the
#: spatial_harq_ri family (the rank-2 channel where ri_inflate has
#: spatial degrees of freedom).
TABLE_1_CHANNELS: tuple[str, ...] = (
    "awgn",
    "tdl_c",
    "tdl_d",
    "cdl_a",
    "urban_canyon_multiue",
    "urban_canyon_multiue_mimo",
)

#: Default baseline ordering inside a (channel, family) block.
TABLE_1_BASELINES: tuple[str, ...] = ("olla", "salad", "salad_cqi")

#: Canonical headline strengths for Table 3's per-operator rows.
#: Mirrors the spec verbatim; the materializer dispatches per-attack.
TABLE_3_HEADLINE_STRENGTH: dict[str, tuple[str, float]] = {
    "null": ("strength_db", 0.0),
    "over_report": ("strength_db", 9.0),
    "under_report": ("strength_db", 9.0),
    "oscillatory": ("amplitude_db", 9.0),
    "targeted_tail": ("strength_db", 9.0),
    "harq_tamper": ("p_flip", 0.25),
    "ri_inflate": ("strength", 3.0),
    "ri_deflate": ("strength", 3.0),
    "pmi_randomize": ("codebook_index", 1.0),
}

#: Operator ordering in Table 3 (within each channel block). Puts the
#: ``null`` calibration row first so the reader sees the
#: Boccuzzi-anchored value before any attacked row.
TABLE_3_OPERATORS: tuple[str, ...] = (
    "null",
    "over_report",
    "under_report",
    "oscillatory",
    "targeted_tail",
    "harq_tamper",
    "ri_inflate",
    "ri_deflate",
    "pmi_randomize",
)

#: Channel ordering inside Table 3. Tier-B first (the
#: Boccuzzi-anchor band lives there), then CDL-A, then the
#: multi-UE channels.
TABLE_3_CHANNELS: tuple[str, ...] = (
    "awgn",
    "tdl_c",
    "tdl_d",
    "cdl_a",
    "urban_canyon_multiue",
    "urban_canyon_multiue_mimo",
)

#: Sentinel used in CSV / Markdown / LaTeX output for empty cells.
#: Single ASCII dash, padded by the formatter's column alignment.
NA_CELL: str = "--"
NA_OUT_OF_CUBE_SCOPE: str = "n/a (out of cube scope)"
NA_MIMO_RUE_PHASE_5: str = "n/a (per-UE aggregation; Phase 5+ work)"


# ---------------------------------------------------------------------------
# Float formatting helpers
# ---------------------------------------------------------------------------


def format_float(value: float, *, precision: int = 4) -> str:
    """Format a float for deterministic emit.

    Returns ``NA_CELL`` ("--") for NaN, +/-Inf, or non-numeric input.
    Otherwise renders with ``f"{value:.{precision}f}"`` -- fixed-point
    notation, no scientific notation, ASCII only. Negative zero is
    canonicalized to ``0.<zeros>`` so a -0.0 sign bit does not leak
    into the byte stream.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return NA_CELL
    if math.isnan(v) or math.isinf(v):
        return NA_CELL
    if v == 0.0:
        v = 0.0  # canonicalize -0.0
    return f"{v:.{precision}f}"


def format_ci_bracket(lower: float, upper: float, *, precision: int = 4) -> str:
    """Render a CI as ``[lower, upper]`` with fixed precision.

    Both bounds use :func:`format_float`; either being NaN renders
    the whole bracket as ``NA_CELL`` so the CSV column never carries
    a half-NaN bracket that downstream readers might mis-parse.
    """
    lo = format_float(lower, precision=precision)
    hi = format_float(upper, precision=precision)
    if lo == NA_CELL or hi == NA_CELL:
        return NA_CELL
    return f"[{lo}, {hi}]"


def format_int(value: int | float | None) -> str:
    """Format an integer cell. NaN-safe; renders missing as ``NA_CELL``."""
    if value is None:
        return NA_CELL
    try:
        v = float(value)
    except (TypeError, ValueError):
        return NA_CELL
    if math.isnan(v) or math.isinf(v):
        return NA_CELL
    return str(round(v))


def format_pct(value: float, *, precision: int = 1) -> str:
    """Format a percentage. Caller passes value in 0-100 range
    (not 0-1) so the formatter does not have to guess the scale.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return NA_CELL
    if math.isnan(v) or math.isinf(v):
        return NA_CELL
    return f"{v:.{precision}f}"


def format_bool(value: bool | None) -> str:
    """Format a boolean gate-pass cell as ``yes`` / ``no`` / ``--``."""
    if value is None:
        return NA_CELL
    return "yes" if bool(value) else "no"


# ---------------------------------------------------------------------------
# Table 1 -- attack-success contrasts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttackSuccessContrastRow:
    """One row of Table 1 -- attack-success contrast at a headline strength.

    Three rows per ``(channel, attack_family)`` block (one per baseline).
    The double-difference and gate-pass columns are populated only on
    the OLLA row of each block because they are controller-contrast
    quantities that are undefined on a single-baseline row.

    See the Table 1 column-key legend in the LaTeX caption emitted by
    :func:`emit_table_latex` for the user-facing column documentation.
    """

    channel: str
    attack_family: str
    attack_operator: str
    strength_field: str
    strength_value: float
    baseline: str

    # -- Per-baseline cell metrics (always populated when available) -
    bler_mean: float = float("nan")
    bler_ci_lower: float = float("nan")
    bler_ci_upper: float = float("nan")
    outage_mean: float = float("nan")
    mcs_variance: float = float("nan")
    recovery_time_slots_mean: float = float("nan")

    # -- OLLA-row-only columns ---------------------------------------
    saturation_knee_window: str = NA_CELL
    dd_vs_vanilla_mean: float = float("nan")
    dd_vs_vanilla_ci_lower: float = float("nan")
    dd_vs_vanilla_ci_upper: float = float("nan")
    dd_vs_salad_cqi_mean: float = float("nan")
    dd_vs_salad_cqi_ci_lower: float = float("nan")
    dd_vs_salad_cqi_ci_upper: float = float("nan")
    g1_pass: bool | None = None
    g2_pass: bool | None = None

    # -- Cube-gap marker. When set, every other field is ignored and
    #    the row renders as a single ``n/a (out of cube scope)`` line
    #    with the column footnote pointer attached. The flag is read
    #    by the per-format emitters; consumers should not need to
    #    branch on it directly.
    cube_gap: bool = False
    note: str = ""


def _by_triple_from_per_attack(
    per_attack_bundle: dict[str, Any],
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Return ``{(channel, attack_family, baseline) -> [cells]}`` from
    the loaded per_attack_metrics bundle.

    The bundle's ``by_triple`` map points each triple at the payload
    dict (one per JSON file). We unwrap to the inner cells list so
    callers can iterate them flat.
    """
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for triple, payload in per_attack_bundle.get("by_triple", {}).items():
        out[triple] = list(payload.get("cells", []))
    return out


def _select_cell(
    cells: list[dict[str, Any]],
    *,
    attack: str,
    strength_field: str,
    strength_value: float,
    tol: float = 1e-9,
) -> dict[str, Any] | None:
    """Find the per-attack-metrics cell at the requested coordinate.

    Sprint 10 Phase D.1.a -- MIMO allocator-aware selection
    -------------------------------------------------------
    Per-attack-metrics cells on ``urban_canyon_multiue_mimo`` carry
    an ``allocator`` field (``"pf"`` or ``"round_robin"``) populated
    by the selective MIMO emit path. When that path runs, the cells
    list contains one cell per allocator at the same coordinate.
    The pre-Sprint-10 lookup returned the lex-first match (which
    silently dropped one of the two allocators). The fix mirrors
    :func:`_select_table_3_cell` in this module:

    * Canonical first: return the cell whose ``allocator is None``
      (single-UE / lockstep rows; the pre-Sprint-10 shape). This
      hits every non-MIMO row unchanged.
    * Fallback: collect all allocator-keyed cells at the coordinate
      and return the PF/RR-averaged composite via
      :func:`_average_per_attack_cells_across_allocators` so the
      Table 1 row reflects the combined MIMO measurement.

    A single allocator-keyed cell round-trips unchanged through the
    averager.
    """
    # Try the canonical (no-allocator) match first; this hits every
    # pre-Sprint-10 single-UE / lockstep row.
    canonical: list[dict[str, Any]] = []
    allocator_keyed: list[dict[str, Any]] = []
    for c in cells:
        if c.get("attack") != attack:
            continue
        if c.get("strength_field", "") != strength_field:
            continue
        try:
            sv = float(c.get("strength_value", 0.0))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(strength_value)) > tol:
            continue
        if c.get("allocator") is None:
            canonical.append(c)
        else:
            allocator_keyed.append(c)
    if canonical:
        return canonical[0]
    if not allocator_keyed:
        return None
    if len(allocator_keyed) == 1:
        return allocator_keyed[0]
    return _average_per_attack_cells_across_allocators(allocator_keyed)


def _average_per_attack_cells_across_allocators(
    cells: list[dict[str, Any]],
) -> dict[str, Any]:
    """Average per-attack-metrics cells across the allocator axis.

    Sprint 10 Phase D.1.a -- the MIMO selective emit path produces
    one cell per allocator at the same ``(channel, attack, baseline,
    strength)`` coordinate. Table 1 surfaces a single row per
    coordinate so we average the per-allocator scalars (BLER mean,
    outage, MCS variance, recovery time) and widen the BLER CI to
    the union bounding box. The provenance field ``allocator`` is
    set to the sentinel ``"pf_rr_mean"`` so a downstream consumer
    can distinguish averaged rows from native single-allocator rows
    -- this matches the same sentinel
    :func:`_select_table_3_cell` uses for the Table 3 path.
    """
    avg: dict[str, Any] = dict(cells[0])

    def _floats(field: str) -> list[float]:
        out: list[float] = []
        for c in cells:
            try:
                v = float(c.get(field))
            except (TypeError, ValueError):
                continue
            if math.isnan(v):
                continue
            out.append(v)
        return out

    for field in (
        "bler_mean",
        "outage_prob",
        "mcs_variance",
        "mcs_oscillation_rate_per_slot",
        "mcs_oscillation_rate_per_100_slots",
        "rank_oscillation_rate",
        "deadline_miss_prob",
        "recovery_time_slots_mean",
    ):
        vals = _floats(field)
        avg[field] = sum(vals) / len(vals) if vals else float("nan")
    # BLER CI: widen to the union bounding box across allocators.
    lows = _floats("bler_ci_lower")
    highs = _floats("bler_ci_upper")
    avg["bler_ci_lower"] = min(lows) if lows else float("nan")
    avg["bler_ci_upper"] = max(highs) if highs else float("nan")
    avg["allocator"] = "pf_rr_mean"
    return avg


def _select_three_way_contrast(
    three_way_payload: dict[str, Any],
    *,
    channel: str,
    attack: str,
    strength_field: str,
    strength_value: float,
    tol: float = 1e-9,
) -> dict[str, Any] | None:
    """Find the three-way contrast record for the requested cell.

    Walks the flat ``contrasts`` list rather than ``by_cell`` because
    the loader's by_cell map is keyed on the strength-aware 4-tuple
    and the contrast list may be empty for cells outside the v1 emit
    set (harq_tamper, ri_inflate).
    """
    for c in three_way_payload.get("contrasts", []):
        if c.get("channel") != channel:
            continue
        if c.get("attack") != attack:
            continue
        if c.get("strength_field", "") != strength_field:
            continue
        try:
            sv = float(c.get("strength_value", 0.0))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(strength_value)) > tol:
            continue
        return c
    return None


def _per_attack_family_for_operator(operator: str) -> str:
    """Map an attack operator to its per_attack_metrics family key.

    The per_attack_metrics emit groups operators by family
    (cqi_sinr_bias, oscillatory, targeted_tail, spatial_harq). Table 1
    needs the family key to look up the right per_attack_metrics
    file in the loaded bundle.
    """
    return {
        "over_report": "cqi_sinr_bias",
        "under_report": "cqi_sinr_bias",
        "oscillatory": "oscillatory",
        "targeted_tail": "targeted_tail",
        "harq_tamper": "spatial_harq",
        "ri_inflate": "spatial_harq",
        "ri_deflate": "spatial_harq",
        "pmi_randomize": "spatial_harq",
        "null": "cqi_sinr_bias",
    }.get(operator, "cqi_sinr_bias")


def _format_knee_string(knee: Any) -> str:
    """Format a KneeWindow or knee-dict into ``"[lo, hi] (label)"``."""
    if knee is None:
        return NA_CELL
    try:
        if hasattr(knee, "lower"):
            lower = float(knee.lower)
            upper = float(knee.upper)
            label = str(knee.label)
        else:
            lower = float(knee.get("lower"))
            upper = float(knee.get("upper"))
            label = str(knee.get("label", ""))
    except (TypeError, ValueError, AttributeError):
        return NA_CELL
    if math.isnan(lower) or math.isnan(upper):
        return f"-- ({label})"
    return f"[{lower:g}, {upper:g}] ({label})"


def build_table_1_rows(
    *,
    per_attack_bundle: dict[str, Any],
    three_way_payload: dict[str, Any],
    knee_windows: dict[str, Any] | None = None,
    gate_pass: dict[tuple[str, str], dict[str, bool]] | None = None,
    channels: tuple[str, ...] = TABLE_1_CHANNELS,
    baselines: tuple[str, ...] = TABLE_1_BASELINES,
) -> list[AttackSuccessContrastRow]:
    """Build all Table 1 rows from the loaded result tables.

    The walker iterates (channel, attack_family) blocks in
    Sprint-10-canonical order; for each block it emits one row per
    baseline (Table 1 has three rows per (channel, family) block,
    matching the three implemented controllers).

    Parameters
    ----------
    per_attack_bundle
        Output of :func:`attacks.impact.figures.load_per_attack_metrics_dir`.
        The ``by_triple`` field is the load-bearing one; the
        bundle's index is not consulted by this builder.
    three_way_payload
        Parsed contents of ``three_way_separation.json``. The
        ``contrasts`` list is walked to populate ``dd_vs_vanilla`` and
        ``dd_vs_salad_cqi``; cells without a contrast row leave the
        DD columns at ``nan`` (rendered as ``--``).
    knee_windows
        Optional map from channel name to a
        :class:`attacks.impact.figures.KneeWindow` (or any object
        with ``lower``, ``upper``, ``label`` attributes). Populates
        the OLLA-row-only ``saturation_knee_window`` column. The
        knee is OLLA-specific because the SALAD-family controllers
        do not produce the regime.
    gate_pass
        Optional map ``{(channel, attack_operator) -> {"g1": bool,
        "g2": bool}}``. When provided, populates the OLLA-row
        ``g1_pass`` / ``g2_pass`` columns; otherwise both default to
        ``None`` and render as ``--``.
    channels, baselines
        Iteration axes; defaults to the Sprint-10 canonical set.

    Returns
    -------
    list[AttackSuccessContrastRow]
        Rows in (channel, family, baseline) lex order, with cube-gap
        markers for the cells the v1 archive does not populate.
    """
    if knee_windows is None:
        knee_windows = {}
    if gate_pass is None:
        gate_pass = {}

    rows: list[AttackSuccessContrastRow] = []
    by_triple = _by_triple_from_per_attack(per_attack_bundle)

    # Block ordering: (family, operator) pairs as defined in the
    # TABLE_1_FAMILY_OPERATORS map, expanded so spatial_harq splits
    # into _harq (Tier-B + multiUE) and _ri (multiUE-MIMO only).
    family_blocks: list[tuple[str, str, str, float]] = []
    for family_key, operator in TABLE_1_FAMILY_OPERATORS.items():
        sf, sv = TABLE_1_HEADLINE_STRENGTH[family_key]
        family_blocks.append((family_key, operator, sf, sv))

    for channel in channels:
        for family_key, operator, sf, sv in family_blocks:
            # Determine if this (channel, family) is in cube scope.
            cube_gap_reason = _table_1_cube_gap(channel, family_key, operator)
            if cube_gap_reason is not None:
                # Emit one cube-gap marker row per missing block
                # (rather than three baseline rows -- this is the
                # human-facing "out of scope" indicator the spec
                # calls for; the latex/csv emitters render it as a
                # single visible row).
                rows.append(
                    AttackSuccessContrastRow(
                        channel=channel,
                        attack_family=family_key,
                        attack_operator=operator,
                        strength_field=sf,
                        strength_value=sv,
                        baseline="--",
                        cube_gap=True,
                        note=cube_gap_reason,
                    )
                )
                continue

            # Locate the three-way contrast (OLLA vs vanilla SALAD
            # vs SALAD-CQI) for this cell. May be None for
            # harq_tamper / ri_inflate (the v1 three_way emit only
            # covers cqi_sinr_bias / oscillatory / targeted_tail).
            tw_contrast = _select_three_way_contrast(
                three_way_payload,
                channel=channel,
                attack=operator,
                strength_field=sf,
                strength_value=sv,
            )

            for baseline in baselines:
                per_attack_family = _per_attack_family_for_operator(operator)
                cells = by_triple.get((channel, per_attack_family, baseline), [])
                cell = _select_cell(
                    cells,
                    attack=operator,
                    strength_field=sf,
                    strength_value=sv,
                )

                row = AttackSuccessContrastRow(
                    channel=channel,
                    attack_family=family_key,
                    attack_operator=operator,
                    strength_field=sf,
                    strength_value=sv,
                    baseline=baseline,
                )

                if cell is not None:
                    row = _populate_row_from_cell(row, cell)

                # Sprint 10 Phase D.1.d -- defensive note for the
                # MIMO spatial_harq_ri rows when the cell is empty.
                # After D.1.a lands and the archive is regenerated,
                # ``n_seeds > 0`` and the note is suppressed; this
                # branch fires only on pre-patch archives where
                # :func:`compute_per_cell_metrics` emitted
                # ``n_seeds=0`` and NaN means. See
                # :data:`_MIMO_SPATIAL_HARQ_RI_NOTE`.
                if channel == "urban_canyon_multiue_mimo" and family_key == "spatial_harq_ri":
                    n_seeds_loaded = 0
                    if cell is not None:
                        try:
                            n_seeds_loaded = int(cell.get("n_seeds", 0) or 0)
                        except (TypeError, ValueError):
                            n_seeds_loaded = 0
                    if n_seeds_loaded == 0:
                        row = dataclasses.replace(row, note=_MIMO_SPATIAL_HARQ_RI_NOTE)

                if baseline == "olla":
                    row = _populate_olla_row_extras(
                        row,
                        channel=channel,
                        family_key=family_key,
                        operator=operator,
                        tw_contrast=tw_contrast,
                        knee_windows=knee_windows,
                        gate_pass=gate_pass,
                    )

                rows.append(row)

    return rows


def _populate_row_from_cell(
    row: AttackSuccessContrastRow, cell: dict[str, Any]
) -> AttackSuccessContrastRow:
    """Return a new row with per-baseline metrics filled from ``cell``."""
    # Pull every metric we know how to render; missing keys default
    # to nan, which the formatters render as ``--``.
    return AttackSuccessContrastRow(
        channel=row.channel,
        attack_family=row.attack_family,
        attack_operator=row.attack_operator,
        strength_field=row.strength_field,
        strength_value=row.strength_value,
        baseline=row.baseline,
        bler_mean=_as_float(cell.get("bler_mean")),
        bler_ci_lower=_as_float(cell.get("bler_ci_lower")),
        bler_ci_upper=_as_float(cell.get("bler_ci_upper")),
        outage_mean=_as_float(cell.get("outage_prob")),
        mcs_variance=_as_float(cell.get("mcs_variance")),
        recovery_time_slots_mean=_as_float(cell.get("recovery_time_slots_mean")),
        cube_gap=row.cube_gap,
        note=row.note,
    )


def _populate_olla_row_extras(
    row: AttackSuccessContrastRow,
    *,
    channel: str,
    family_key: str,
    operator: str,
    tw_contrast: dict[str, Any] | None,
    knee_windows: dict[str, Any],
    gate_pass: dict[tuple[str, str], dict[str, bool]],
) -> AttackSuccessContrastRow:
    """Fill the OLLA-row-only columns (DD CIs, knee, gates) on a row."""
    knee_str = NA_CELL
    if family_key == "cqi_sinr_bias" and operator == "over_report":
        # Saturation-knee window is meaningful only on the
        # OLLA/over_report cells per the spec.
        knee = knee_windows.get(channel)
        knee_str = _format_knee_string(knee)

    dd_vanilla = (float("nan"), float("nan"), float("nan"))
    dd_salad_cqi = (float("nan"), float("nan"), float("nan"))
    if tw_contrast is not None:
        olla_vs_vanilla = tw_contrast.get("olla_vs_vanilla_salad") or {}
        olla_vs_cqi = tw_contrast.get("olla_vs_salad_with_cqi") or {}
        dd_vanilla = (
            _as_float(olla_vs_vanilla.get("double_difference_mean")),
            _as_float(olla_vs_vanilla.get("double_difference_ci_lower")),
            _as_float(olla_vs_vanilla.get("double_difference_ci_upper")),
        )
        dd_salad_cqi = (
            _as_float(olla_vs_cqi.get("double_difference_mean")),
            _as_float(olla_vs_cqi.get("double_difference_ci_lower")),
            _as_float(olla_vs_cqi.get("double_difference_ci_upper")),
        )

    g_block = gate_pass.get((channel, operator), {})
    g1 = g_block.get("g1") if "g1" in g_block else None
    g2 = g_block.get("g2") if "g2" in g_block else None

    return AttackSuccessContrastRow(
        channel=row.channel,
        attack_family=row.attack_family,
        attack_operator=row.attack_operator,
        strength_field=row.strength_field,
        strength_value=row.strength_value,
        baseline=row.baseline,
        bler_mean=row.bler_mean,
        bler_ci_lower=row.bler_ci_lower,
        bler_ci_upper=row.bler_ci_upper,
        outage_mean=row.outage_mean,
        mcs_variance=row.mcs_variance,
        recovery_time_slots_mean=row.recovery_time_slots_mean,
        saturation_knee_window=knee_str,
        dd_vs_vanilla_mean=dd_vanilla[0],
        dd_vs_vanilla_ci_lower=dd_vanilla[1],
        dd_vs_vanilla_ci_upper=dd_vanilla[2],
        dd_vs_salad_cqi_mean=dd_salad_cqi[0],
        dd_vs_salad_cqi_ci_lower=dd_salad_cqi[1],
        dd_vs_salad_cqi_ci_upper=dd_salad_cqi[2],
        g1_pass=g1,
        g2_pass=g2,
        cube_gap=row.cube_gap,
        note=row.note,
    )


def _table_1_cube_gap(channel: str, family_key: str, operator: str) -> str | None:
    """Return the cube-gap reason string for a (channel, family, operator)
    block, or ``None`` if the block IS in cube scope.

    The three documented gaps:

    1. ``cdl_a_rt`` -- no v1 scenarios (reserved for SRK-RT).
    2. ``urban_canyon_multiue x targeted_tail`` -- Sprint 9.5
       superseded the lockstep targeted_tail with the per-UE
       selective-attacker convention.
    3. ``urban_canyon_multiue_mimo x {cqi_sinr_bias, oscillatory,
       targeted_tail}`` -- the rank-2 MIMO channel exists for the
       spatial RI/PMI surface; CSI-only attacks add no new signal.

    Additionally: the spatial_harq_ri row is meaningful only on
    rank-2 channels (urban_canyon_multiue_mimo); on Tier-B SISO
    channels and the rank-1 multi-UE channel it's a no-op anchor.

    Sprint 10 Phase D.1.d -- urban_canyon_multiue_mimo x spatial_harq_ri
    -------------------------------------------------------------------
    Returns ``None`` so :func:`build_table_1_rows` renders real data
    from the D.1.a selective per-attack-metrics emit path. Pre-patch
    archives (where the selective cells were emitted with
    ``n_seeds=0`` and NaN means) fall through to the same code path;
    :func:`build_table_1_rows` injects a defensive note on those
    empty rows pointing the reader to Table 3 for the RUE evidence
    path. The cube-gap function is deliberately silent here so the
    post-patch behavior is "render real data" rather than "render an
    out-of-scope marker". See :data:`_MIMO_SPATIAL_HARQ_RI_NOTE` for
    the defensive text.
    """
    if channel == "cdl_a_rt":
        return "cdl_a_rt is reserved for SRK-RT integration; no v1 scenarios"
    if channel == "urban_canyon_multiue":
        if family_key == "targeted_tail":
            return (
                "Sprint 9.5 superseded lockstep targeted_tail "
                "with per-UE selective-attacker convention"
            )
        if family_key == "spatial_harq_ri":
            return "rank-1 SISO channel; ri_inflate degenerates to siso_rank_invariant no-op"
    if channel == "urban_canyon_multiue_mimo":
        if family_key in ("cqi_sinr_bias", "oscillatory", "targeted_tail"):
            return (
                "rank-2 MIMO channel exists for spatial RI/PMI "
                "surface; CSI-only attacks not exercised"
            )
        if family_key == "spatial_harq_harq":
            return "harq_tamper covered on rank-1 multi-UE channel (Table 2); MIMO row not in cube"
        # family_key == "spatial_harq_ri" falls through to None on
        # purpose: Sprint 10 Phase D.1.a populates these cells with
        # the selective per-UE per-attack-metrics path. See
        # :data:`_MIMO_SPATIAL_HARQ_RI_NOTE` for the defensive
        # fallback applied when the cell is still empty (pre-patch
        # archive emitted before D.1.a was applied).
    if channel != "urban_canyon_multiue_mimo" and family_key == "spatial_harq_ri":
        # spatial_harq_ri only emits for the rank-2 MIMO channel.
        return "ri_inflate only exercised on rank-2 urban_canyon_multiue_mimo"
    return None


# Sprint 10 Phase D.1.d -- defensive note text for the MIMO
# spatial_harq_ri rows. Surfaces in :func:`build_table_1_rows` only
# when the loaded cell is empty (``n_seeds == 0`` or all-NaN). Once
# D.1.a's selective per-attack-metrics emit lands and the archive is
# regenerated, the rows carry real numbers and this note is
# suppressed.
_MIMO_SPATIAL_HARQ_RI_NOTE: str = (
    "rank-2 MIMO spatial RI coverage; see Table 3 for RUE evidence path"
)


def _as_float(value: Any) -> float:
    """Coerce an unknown value to float, returning nan on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# Table 2 -- multi-UE Jain fairness (lockstep + selective)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiUEJainRow:
    """One row of Table 2 -- multi-UE Jain fairness cell.

    Two regimes: ``lockstep`` (read from ``jain_fairness.json``) and
    ``selective`` (read from ``jain_fairness_selective.json``). The
    ``target_ue_id`` field is populated only on selective rows; on
    lockstep rows it is ``None`` and renders as ``--``.
    """

    regime: str
    channel: str
    allocator: str
    attack: str
    target_ue_id: int | None
    n_shards: int
    throughput_jain_mean: float
    throughput_jain_ci_lower: float
    throughput_jain_ci_upper: float
    prb_jain_mean: float
    prb_jain_ci_lower: float
    prb_jain_ci_upper: float
    spared_jain_mean: float
    spared_jain_ci_lower: float
    spared_jain_ci_upper: float


def _resolve_selective_channel(shard_ids: list[str]) -> str:
    """Recover the channel name from a selective shard_id prefix.

    The selective JSON emits its cells without a ``channel`` field
    (the lockstep emit also leaves it implicit for the same reason).
    The first shard_id's ``ch_<channel>`` segment is the reference.
    Returns ``"urban_canyon_multiue_mimo"`` when no shard_ids are
    present (the spec's default for the selective spatial block).
    """
    for sid in shard_ids:
        # shard_id pattern: tierA__ch_<channel>__atk_...
        parts = sid.split("__")
        for p in parts:
            if p.startswith("ch_"):
                return p[len("ch_") :]
    return "urban_canyon_multiue_mimo"


def _jain_ci_triple(ci_block: Any) -> tuple[float, float, float]:
    """Pull (mean, lower, upper) from a Jain CI block, NaN-safe."""
    if not isinstance(ci_block, dict):
        return float("nan"), float("nan"), float("nan")
    return (
        _as_float(ci_block.get("mean")),
        _as_float(ci_block.get("lower")),
        _as_float(ci_block.get("upper")),
    )


def build_table_2_rows(
    *,
    jain_payload: dict[str, Any],
    jain_selective_payload: dict[str, Any] | None = None,
) -> list[MultiUEJainRow]:
    """Build Table 2 rows from the loaded Jain tables.

    Lockstep cells come from ``jain_fairness.json``; selective cells
    come from ``jain_fairness_selective.json`` (Sprint 9.5 Phase B/C).
    When the selective payload is missing, only the lockstep rows are
    emitted -- the selective block is optional in older archives.

    Rows are emitted lockstep-first, then selective; inside each
    regime, sorted by (channel, allocator, attack, target_ue_id).
    """
    rows: list[MultiUEJainRow] = []

    # -- Lockstep block ------------------------------------------------
    for cell in jain_payload.get("cells", []):
        channel = _resolve_selective_channel(cell.get("shard_ids", []))
        tjm, tjlo, tjhi = _jain_ci_triple(cell.get("headline_ci"))
        pjm, pjlo, pjhi = _jain_ci_triple(cell.get("prb_jain_ci"))
        rows.append(
            MultiUEJainRow(
                regime="lockstep",
                channel=channel,
                allocator=str(cell.get("allocator", "")),
                attack=str(cell.get("attack", "")),
                target_ue_id=None,
                n_shards=int(cell.get("n_shards", 0)),
                throughput_jain_mean=tjm,
                throughput_jain_ci_lower=tjlo,
                throughput_jain_ci_upper=tjhi,
                prb_jain_mean=pjm,
                prb_jain_ci_lower=pjlo,
                prb_jain_ci_upper=pjhi,
                spared_jain_mean=float("nan"),
                spared_jain_ci_lower=float("nan"),
                spared_jain_ci_upper=float("nan"),
            )
        )

    # -- Selective block ----------------------------------------------
    if jain_selective_payload is not None:
        for cell in jain_selective_payload.get("cells", []):
            channel = _resolve_selective_channel(cell.get("shard_ids", []))
            cjm, cjlo, cjhi = _jain_ci_triple(cell.get("cell_jain_ci"))
            sjm, sjlo, sjhi = _jain_ci_triple(cell.get("spared_jain_ci"))
            target = cell.get("target_ue_id")
            try:
                target_int = int(target) if target is not None else None
            except (TypeError, ValueError):
                target_int = None
            rows.append(
                MultiUEJainRow(
                    regime="selective",
                    channel=channel,
                    allocator=str(cell.get("allocator", "")),
                    attack=str(cell.get("attack", "")),
                    target_ue_id=target_int,
                    n_shards=int(cell.get("n_shards", 0)),
                    throughput_jain_mean=cjm,
                    throughput_jain_ci_lower=cjlo,
                    throughput_jain_ci_upper=cjhi,
                    prb_jain_mean=float("nan"),
                    prb_jain_ci_lower=float("nan"),
                    prb_jain_ci_upper=float("nan"),
                    spared_jain_mean=sjm,
                    spared_jain_ci_lower=sjlo,
                    spared_jain_ci_upper=sjhi,
                )
            )

    # Stable sort: lockstep-first by (regime DESC), then (channel,
    # allocator, attack, target_ue_id).
    rows.sort(
        key=lambda r: (
            0 if r.regime == "lockstep" else 1,
            r.channel,
            r.allocator,
            r.attack,
            -1 if r.target_ue_id is None else int(r.target_ue_id),
        )
    )
    return rows


# ---------------------------------------------------------------------------
# Table 3 -- RUE-waste across threats (Boccuzzi anchor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RUEAcrossThreatsRow:
    """One row of Table 3 -- per-(channel, operator, baseline) RUE.

    The MIMO channel rows can carry one of two shapes depending on
    whether the Sprint-10 rue_emitter fix has been applied:

    * Pre-fix archive: every MIMO row is ``mimo_unsupported=True``
      and renders as ``NA_MIMO_RUE_PHASE_5`` in every RUE column.
    * Post-fix archive: the rue_emitter's
      :func:`compute_per_cell_rue_selective_multiue` populates every
      MIMO row; ``mimo_unsupported`` is ``False`` and the columns
      carry the per-UE-aggregated RUE values.

    The table emitter checks ``mimo_unsupported`` to decide which
    representation to render so the same builder works against both
    archives.
    """

    channel: str
    attack_operator: str
    strength_field: str
    strength_value: float
    baseline: str
    rue_sched_mean: float
    rue_sched_ci_lower: float
    rue_sched_ci_upper: float
    rue_good_mean: float
    rue_good_ci_lower: float
    rue_good_ci_upper: float
    rue_waste_mean: float
    rue_waste_ci_lower: float
    rue_waste_ci_upper: float
    delta_rue_good_mean: float
    waste_share_of_sched_pct: float

    mimo_unsupported: bool = False
    cube_gap: bool = False
    note: str = ""


def _resolve_table_3_cell(
    by_cell: dict[Any, dict[str, Any]],
    *,
    channel: str,
    attack: str,
    baseline: str,
    strength_field: str,
    strength_value: float,
) -> dict[str, Any] | None:
    """Find the rue_table per_cell record for a Table 3 row.

    For the MIMO channel, multiple rows can share the 5-tuple
    coordinate (one per allocator). When that happens this helper
    returns the arithmetic mean across allocators so the Table 3 row
    is the "PF/RR average" the spec calls for. Single-allocator and
    single-UE/lockstep cells round-trip unchanged.
    """
    # Try the canonical (no-allocator) key first; this hits every
    # pre-Sprint-10 single-UE / lockstep row.
    canonical_key = (channel, attack, baseline, strength_field, strength_value, None)
    if canonical_key in by_cell:
        return by_cell[canonical_key]
    # Collect any allocator-keyed rows (Sprint 10 selective MIMO).
    collected: list[dict[str, Any]] = []
    for key, cell in by_cell.items():
        if not (isinstance(key, tuple) and len(key) >= 6):
            continue
        k_ch, k_atk, k_bl, k_sf, k_sv, k_alloc = key[0], key[1], key[2], key[3], key[4], key[5]
        if k_ch != channel or k_atk != attack or k_bl != baseline:
            continue
        if k_sf != strength_field:
            continue
        try:
            if abs(float(k_sv) - float(strength_value)) > 1e-9:
                continue
        except (TypeError, ValueError):
            continue
        if k_alloc is None:
            continue
        collected.append(cell)
    if not collected:
        return None
    if len(collected) == 1:
        return collected[0]

    # Multi-allocator MIMO -- average across PF/RR. We compute the
    # mean of the per-allocator means; CI is widened to the union
    # bounding box so the column reflects the combined uncertainty.
    keys = (
        "rue_sched_mean",
        "rue_good_mean",
        "rue_waste_mean",
        "delta_rue_good_mean",
    )
    avg: dict[str, Any] = dict(collected[0])
    for k in keys:
        vals = [_as_float(c.get(k)) for c in collected]
        vals = [v for v in vals if not math.isnan(v)]
        avg[k] = sum(vals) / len(vals) if vals else float("nan")
    # CI bounds: take min(lower) and max(upper) across allocators.
    for stem in ("rue_sched", "rue_good", "rue_waste"):
        lows = [_as_float(c.get(f"{stem}_ci_lower")) for c in collected]
        highs = [_as_float(c.get(f"{stem}_ci_upper")) for c in collected]
        lows = [v for v in lows if not math.isnan(v)]
        highs = [v for v in highs if not math.isnan(v)]
        avg[f"{stem}_ci_lower"] = min(lows) if lows else float("nan")
        avg[f"{stem}_ci_upper"] = max(highs) if highs else float("nan")
    avg["allocator"] = "pf_rr_mean"
    return avg


def build_table_3_rows(
    *,
    rue_bundle: dict[str, Any],
    channels: tuple[str, ...] = TABLE_3_CHANNELS,
    operators: tuple[str, ...] = TABLE_3_OPERATORS,
    baselines: tuple[str, ...] = TABLE_1_BASELINES,
) -> list[RUEAcrossThreatsRow]:
    """Build Table 3 rows from the loaded rue_table bundle.

    For each (channel, attack_operator, baseline) tuple at the
    operator's canonical headline strength, this looks up the cell
    in the rue_bundle ``by_cell`` map and constructs the row. Cells
    that are absent (cube gaps) emit ``cube_gap=True`` placeholder
    rows so the table layout is stable across archives.

    The MIMO channel rows special-case the
    ``mimo_unsupported=True`` shape when ``n_seeds == 0`` and the
    cell's ``allocator`` field is ``None`` (the pre-Sprint-10 NaN
    bug shape); Sprint-10-post-fix archives populate ``allocator``
    and ``mimo_unsupported`` defaults to ``False``.
    """
    by_cell = rue_bundle.get("by_cell", {})
    rows: list[RUEAcrossThreatsRow] = []

    for channel in channels:
        for op in operators:
            sf, sv = TABLE_3_HEADLINE_STRENGTH.get(op, ("strength_db", 0.0))
            for baseline in baselines:
                cell = _resolve_table_3_cell(
                    by_cell,
                    channel=channel,
                    attack=op,
                    baseline=baseline,
                    strength_field=sf,
                    strength_value=sv,
                )

                if cell is None:
                    cube_gap_reason = _table_3_cube_gap(channel, op)
                    rows.append(
                        RUEAcrossThreatsRow(
                            channel=channel,
                            attack_operator=op,
                            strength_field=sf,
                            strength_value=sv,
                            baseline=baseline,
                            rue_sched_mean=float("nan"),
                            rue_sched_ci_lower=float("nan"),
                            rue_sched_ci_upper=float("nan"),
                            rue_good_mean=float("nan"),
                            rue_good_ci_lower=float("nan"),
                            rue_good_ci_upper=float("nan"),
                            rue_waste_mean=float("nan"),
                            rue_waste_ci_lower=float("nan"),
                            rue_waste_ci_upper=float("nan"),
                            delta_rue_good_mean=float("nan"),
                            waste_share_of_sched_pct=float("nan"),
                            cube_gap=cube_gap_reason is not None,
                            note=cube_gap_reason or "",
                        )
                    )
                    continue

                # Sprint-10 selective MIMO detection: if the channel
                # is the MIMO one AND the cell has allocator==None
                # AND n_seeds==0, this is the pre-fix NaN bug shape;
                # render the mimo_unsupported placeholder.
                mimo_unsupported = (
                    channel == "urban_canyon_multiue_mimo"
                    and cell.get("allocator") is None
                    and int(cell.get("n_seeds", 0)) == 0
                )

                rs = _as_float(cell.get("rue_sched_mean"))
                rw = _as_float(cell.get("rue_waste_mean"))
                pct = float("nan")
                if not math.isnan(rs) and not math.isnan(rw) and rs > 0:
                    pct = 100.0 * rw / rs

                rows.append(
                    RUEAcrossThreatsRow(
                        channel=channel,
                        attack_operator=op,
                        strength_field=sf,
                        strength_value=sv,
                        baseline=baseline,
                        rue_sched_mean=rs,
                        rue_sched_ci_lower=_as_float(cell.get("rue_sched_ci_lower")),
                        rue_sched_ci_upper=_as_float(cell.get("rue_sched_ci_upper")),
                        rue_good_mean=_as_float(cell.get("rue_good_mean")),
                        rue_good_ci_lower=_as_float(cell.get("rue_good_ci_lower")),
                        rue_good_ci_upper=_as_float(cell.get("rue_good_ci_upper")),
                        rue_waste_mean=rw,
                        rue_waste_ci_lower=_as_float(cell.get("rue_waste_ci_lower")),
                        rue_waste_ci_upper=_as_float(cell.get("rue_waste_ci_upper")),
                        delta_rue_good_mean=_as_float(cell.get("delta_rue_good_mean")),
                        waste_share_of_sched_pct=pct,
                        mimo_unsupported=mimo_unsupported,
                    )
                )
    return rows


def _table_3_cube_gap(channel: str, operator: str) -> str | None:
    """Return a cube-gap reason string for a Table 3 (channel, op) row,
    or ``None`` if the absence is unexpected (a true missing cell that
    the caller should investigate).
    """
    if channel == "cdl_a_rt":
        return "cdl_a_rt is reserved for SRK-RT integration; no v1 scenarios"
    if channel == "urban_canyon_multiue" and operator in (
        "under_report",
        "oscillatory",
        "targeted_tail",
        "pmi_randomize",
        "ri_deflate",
    ):
        return f"{operator} not exercised on lockstep multi-UE channel"
    # The rank-2 MIMO channel only carries the selective spatial
    # surface (ri_inflate, pmi_randomize). The CSI-only attacks
    # (over_report, under_report, oscillatory, targeted_tail) and
    # the lockstep null leg are out of cube scope on this channel
    # -- the null leg is replaced by the strength=0 no-op anchor
    # of the same selective attack (see rue_emitter's
    # compute_per_cell_rue_selective_multiue).
    if channel == "urban_canyon_multiue_mimo" and operator in (
        "null",
        "over_report",
        "under_report",
        "oscillatory",
        "targeted_tail",
        "harq_tamper",
    ):
        return (
            "rank-2 MIMO channel exercises only the selective "
            "spatial surface (ri_inflate / pmi_randomize)"
        )
    if channel in ("awgn", "tdl_c", "tdl_d", "cdl_a") and operator in (
        "ri_inflate",
        "ri_deflate",
        "pmi_randomize",
    ):
        return f"{operator} not exercised on single-UE Tier-A/B channel"
    return None


# ---------------------------------------------------------------------------
# Per-format emitters (LaTeX / CSV / Markdown)
# ---------------------------------------------------------------------------


def _to_ascii(s: str) -> str:
    """Coerce a header / cell string to ASCII.

    The bit-equality contract requires ASCII-only output; non-ASCII
    characters in caption text would round-trip non-deterministically
    through some LaTeX engines. The fallback replaces non-ASCII with
    a question mark, which is loud enough to surface in review.
    """
    return s.encode("ascii", errors="replace").decode("ascii")


def _table_1_header_columns() -> list[tuple[str, str]]:
    """Return (column_id, header_label) for Table 1 in emit order."""
    return [
        ("channel", "Channel"),
        ("attack_family", "Family"),
        ("attack_operator", "Operator"),
        ("strength", "Strength"),
        ("baseline", "Baseline"),
        ("bler", "BLER (mean [CI])"),
        ("outage", "Outage"),
        ("mcs_variance", "MCS var"),
        ("recovery_time", "Recov. slots"),
        ("saturation_knee", "OLLA knee"),
        ("dd_vs_vanilla", "DD vs vanilla SALAD"),
        ("dd_vs_salad_cqi", "DD vs SALAD-CQI"),
        ("g1_pass", "G1"),
        ("g2_pass", "G2"),
    ]


def _table_2_header_columns() -> list[tuple[str, str]]:
    return [
        ("regime", "Regime"),
        ("channel", "Channel"),
        ("allocator", "Allocator"),
        ("attack", "Attack"),
        ("target_ue_id", "Target UE"),
        ("n_shards", "n_shards"),
        ("throughput_jain", "Throughput Jain (mean [CI])"),
        ("prb_jain", "PRB Jain (mean [CI])"),
        ("spared_jain", "Spared Jain (mean [CI])"),
    ]


def _table_3_header_columns() -> list[tuple[str, str]]:
    return [
        ("channel", "Channel"),
        ("attack_operator", "Operator"),
        ("strength", "Strength"),
        ("baseline", "Baseline"),
        ("rue_sched", "rue_sched (mean [CI])"),
        ("rue_good", "rue_good (mean [CI])"),
        ("rue_waste", "rue_waste (mean [CI])"),
        ("delta_rue_good", "delta_rue_good"),
        ("waste_share_pct", "Waste share (% of sched)"),
    ]


def _table_1_row_cells(row: AttackSuccessContrastRow) -> list[str]:
    """Render one Table 1 row's cells. Cube-gap rows render as
    sparsely-populated single-column lines."""
    if row.cube_gap:
        return [
            row.channel,
            row.attack_family,
            row.attack_operator,
            _strength_string(row.strength_field, row.strength_value),
            NA_OUT_OF_CUBE_SCOPE + f" ({row.note})" if row.note else NA_OUT_OF_CUBE_SCOPE,
            *([NA_CELL] * 9),
        ]
    strength_str = _strength_string(row.strength_field, row.strength_value)
    bler_cell = (
        f"{format_float(row.bler_mean)} {format_ci_bracket(row.bler_ci_lower, row.bler_ci_upper)}"
    )
    if format_float(row.bler_mean) == NA_CELL:
        bler_cell = NA_CELL

    if row.baseline == "olla":
        dd_v = (
            f"{format_float(row.dd_vs_vanilla_mean)} "
            f"{format_ci_bracket(row.dd_vs_vanilla_ci_lower, row.dd_vs_vanilla_ci_upper)}"
        )
        if format_float(row.dd_vs_vanilla_mean) == NA_CELL:
            dd_v = NA_CELL
        dd_c = (
            f"{format_float(row.dd_vs_salad_cqi_mean)} "
            f"{format_ci_bracket(row.dd_vs_salad_cqi_ci_lower, row.dd_vs_salad_cqi_ci_upper)}"
        )
        if format_float(row.dd_vs_salad_cqi_mean) == NA_CELL:
            dd_c = NA_CELL
        g1 = format_bool(row.g1_pass)
        g2 = format_bool(row.g2_pass)
        knee = row.saturation_knee_window or NA_CELL
    else:
        dd_v = NA_CELL
        dd_c = NA_CELL
        g1 = NA_CELL
        g2 = NA_CELL
        knee = NA_CELL

    return [
        row.channel,
        row.attack_family,
        row.attack_operator,
        strength_str,
        row.baseline,
        bler_cell,
        format_float(row.outage_mean),
        format_float(row.mcs_variance, precision=2),
        format_float(row.recovery_time_slots_mean, precision=1),
        knee,
        dd_v,
        dd_c,
        g1,
        g2,
    ]


def _strength_string(strength_field: str, strength_value: float) -> str:
    """Render a (strength_field, strength_value) into a compact label."""
    if not strength_field:
        return format_float(strength_value, precision=2)
    return f"{strength_field}={format_float(strength_value, precision=2)}"


def _table_2_row_cells(row: MultiUEJainRow) -> list[str]:
    target = NA_CELL if row.target_ue_id is None else str(int(row.target_ue_id))
    thr = (
        f"{format_float(row.throughput_jain_mean)} "
        f"{format_ci_bracket(row.throughput_jain_ci_lower, row.throughput_jain_ci_upper)}"
    )
    if format_float(row.throughput_jain_mean) == NA_CELL:
        thr = NA_CELL
    prb = (
        f"{format_float(row.prb_jain_mean)} "
        f"{format_ci_bracket(row.prb_jain_ci_lower, row.prb_jain_ci_upper)}"
    )
    if format_float(row.prb_jain_mean) == NA_CELL:
        prb = NA_CELL
    spared = (
        f"{format_float(row.spared_jain_mean)} "
        f"{format_ci_bracket(row.spared_jain_ci_lower, row.spared_jain_ci_upper)}"
    )
    if format_float(row.spared_jain_mean) == NA_CELL:
        spared = NA_CELL
    return [
        row.regime,
        row.channel,
        row.allocator,
        row.attack,
        target,
        format_int(row.n_shards),
        thr,
        prb,
        spared,
    ]


def _table_3_row_cells(row: RUEAcrossThreatsRow) -> list[str]:
    strength_str = _strength_string(row.strength_field, row.strength_value)
    if row.cube_gap:
        return [
            row.channel,
            row.attack_operator,
            strength_str,
            row.baseline,
            *([NA_OUT_OF_CUBE_SCOPE] * 4),
            NA_CELL,
        ]
    if row.mimo_unsupported:
        return [
            row.channel,
            row.attack_operator,
            strength_str,
            row.baseline,
            *([NA_MIMO_RUE_PHASE_5] * 4),
            NA_CELL,
        ]
    sched = (
        f"{format_float(row.rue_sched_mean)} "
        f"{format_ci_bracket(row.rue_sched_ci_lower, row.rue_sched_ci_upper)}"
    )
    if format_float(row.rue_sched_mean) == NA_CELL:
        sched = NA_CELL
    good = (
        f"{format_float(row.rue_good_mean)} "
        f"{format_ci_bracket(row.rue_good_ci_lower, row.rue_good_ci_upper)}"
    )
    if format_float(row.rue_good_mean) == NA_CELL:
        good = NA_CELL
    waste = (
        f"{format_float(row.rue_waste_mean)} "
        f"{format_ci_bracket(row.rue_waste_ci_lower, row.rue_waste_ci_upper)}"
    )
    if format_float(row.rue_waste_mean) == NA_CELL:
        waste = NA_CELL
    return [
        row.channel,
        row.attack_operator,
        strength_str,
        row.baseline,
        sched,
        good,
        waste,
        format_float(row.delta_rue_good_mean),
        format_pct(row.waste_share_of_sched_pct),
    ]


# ---------------------------------------------------------------------------
# CSV / Markdown / LaTeX writers (shared between all three tables)
# ---------------------------------------------------------------------------


def emit_table_csv(
    rows: list[list[str]],
    *,
    headers: list[str],
    output_path: Path,
) -> Path:
    """Write a byte-stable CSV file.

    Uses ``\\n`` line endings (the ``newline=""`` plus explicit
    ``lineterminator`` combination is what produces this on every
    platform). Cell values are passed through ``_to_ascii``; every
    field is quoted only when it contains the delimiter or a quote
    character (the csv module's QUOTE_MINIMAL default).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([_to_ascii(h) for h in headers])
    for r in rows:
        writer.writerow([_to_ascii(c) for c in r])
    output_path.write_text(buf.getvalue(), encoding="ascii", newline="\n")
    return output_path


def emit_table_markdown(
    rows: list[list[str]],
    *,
    headers: list[str],
    output_path: Path,
    title: str = "",
    caption: str = "",
) -> Path:
    """Write a byte-stable Markdown table.

    The Markdown is GFM-flavored (pipe-delimited, header separator
    is ``| ---: | ---: | ...``). Caption appears below the table as
    plain text (no italics) so the byte stream contains no
    matplotlib-style markers that vary across renderers. Cells
    containing pipe characters are escaped with backslash.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    if title:
        out.append(f"# {_to_ascii(title)}")
        out.append("")
    cleaned_headers = [_to_ascii(h).replace("|", "\\|") for h in headers]
    out.append("| " + " | ".join(cleaned_headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        cleaned = [_to_ascii(c).replace("|", "\\|").replace("\n", " ") for c in r]
        out.append("| " + " | ".join(cleaned) + " |")
    if caption:
        out.append("")
        out.append(_to_ascii(caption))
    output_path.write_text("\n".join(out) + "\n", encoding="ascii", newline="\n")
    return output_path


def _latex_escape(s: str) -> str:
    """Escape LaTeX metacharacters in a cell string.

    Conservative: escapes ``& % $ # _ { } ~ ^ \\``. The output is
    not a fully general LaTeX cleaner (we do not handle math-mode
    contents specially) but it's sufficient for paper-table cells
    whose contents are numeric, channel names, and bracketed CIs.
    """
    out = []
    for ch in s:
        if ch in ("&", "%", "$", "#", "_", "{", "}"):
            out.append("\\" + ch)
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "^":
            out.append("\\textasciicircum{}")
        elif ch == "\\":
            out.append("\\textbackslash{}")
        else:
            out.append(ch)
    return "".join(out)


def emit_table_latex(
    rows: list[list[str]],
    *,
    headers: list[str],
    output_path: Path,
    label: str,
    caption: str,
    column_spec: str | None = None,
) -> Path:
    """Write a byte-stable LaTeX table.

    The table is wrapped in ``\\begin{table}[t] \\centering ...
    \\end{table}`` with a ``label`` argument so the paper can
    cross-reference it (``\\Cref{<label>}``). The ``column_spec``
    argument controls ``\\begin{tabular}{<column_spec>}``; default
    is ``l`` for every column (left-aligned) which is the most
    portable choice for mixed-content tables.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if column_spec is None:
        column_spec = "l" * len(headers)
    lines: list[str] = []
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\caption{" + _latex_escape(_to_ascii(caption)) + "}")
    lines.append("\\label{" + _latex_escape(_to_ascii(label)) + "}")
    lines.append("\\begin{tabular}{" + column_spec + "}")
    lines.append("\\toprule")
    lines.append(" & ".join(_latex_escape(_to_ascii(h)) for h in headers) + " \\\\")
    lines.append("\\midrule")
    lines.extend(" & ".join(_latex_escape(_to_ascii(c)) for c in r) + " \\\\" for r in rows)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    output_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return output_path


# ---------------------------------------------------------------------------
# High-level helpers that wire (builder, emitter) per table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableEmitResult:
    """Aggregated result of writing one table in three formats.

    Carries the absolute paths to the three emitted files plus their
    SHA-256 hex digests. Populated by :func:`write_table_three_formats`
    and consumed by :func:`scripts.11_make_paper_artifacts` to build
    ``tables_metadata.json``.
    """

    stem: str
    paths: dict[str, Path]
    sha256: dict[str, str]
    n_rows: int


def write_table_three_formats(
    *,
    stem: str,
    headers: list[tuple[str, str]],
    rendered_rows: list[list[str]],
    output_dir: Path,
    latex_caption: str,
    latex_label: str,
    md_title: str = "",
    md_caption: str = "",
    latex_column_spec: str | None = None,
) -> TableEmitResult:
    """Emit ``stem.{tex,csv,md}`` and return their on-disk SHA-256s."""
    import hashlib

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    header_labels = [h[1] for h in headers]
    paths: dict[str, Path] = {}
    paths["csv"] = emit_table_csv(
        rendered_rows,
        headers=header_labels,
        output_path=output_dir / f"{stem}.csv",
    )
    paths["md"] = emit_table_markdown(
        rendered_rows,
        headers=header_labels,
        output_path=output_dir / f"{stem}.md",
        title=md_title or latex_caption,
        caption=md_caption,
    )
    paths["tex"] = emit_table_latex(
        rendered_rows,
        headers=header_labels,
        output_path=output_dir / f"{stem}.tex",
        caption=latex_caption,
        label=latex_label,
        column_spec=latex_column_spec,
    )

    sha256: dict[str, str] = {}
    for fmt, p in paths.items():
        h = hashlib.sha256()
        h.update(p.read_bytes())
        sha256[fmt] = h.hexdigest()

    return TableEmitResult(
        stem=stem,
        paths=paths,
        sha256=sha256,
        n_rows=len(rendered_rows),
    )


def render_table_1(rows: list[AttackSuccessContrastRow]) -> list[list[str]]:
    """Return the per-row string-cell matrix for Table 1."""
    return [_table_1_row_cells(r) for r in rows]


def render_table_2(rows: list[MultiUEJainRow]) -> list[list[str]]:
    return [_table_2_row_cells(r) for r in rows]


def render_table_3(rows: list[RUEAcrossThreatsRow]) -> list[list[str]]:
    return [_table_3_row_cells(r) for r in rows]
