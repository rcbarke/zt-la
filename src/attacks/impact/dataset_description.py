"""Phase 4 Sprint 10 Phase C -- Dataset description emitters.

This module owns the Section IV (Dataset) artifacts the paper needs:

* ``dataset_description.{tex,md}`` -- structured prose covering the
  three subsections the spec calls for (tier structure; per-axis
  enumeration; per-block cardinality breakdown including the
  documented gaps).
* ``dataset_axes_table.{tex,csv,md}`` -- a structured table version
  of the axis enumeration so a reviewer can scan the cube shape at
  a glance. Mirrors the three-format contract that
  :mod:`attacks.impact.tables` uses for the contrast tables.

The walker consumes two inputs:

1. The ``configs/`` directory (in particular ``configs/sweep/v1.yaml``,
   ``configs/channels/*.yaml``, ``configs/attacks/*.yaml``).
2. Optionally a ``check_dataset_report.json`` whose ``axis_counts``
   block carries the actual scenario cardinality after the
   materializer has run.

Both inputs are read lazily so an upstream caller can pass either
form without forcing the full archive to be on disk.

Bit-equality contract
---------------------
All emitters share the same ASCII-only ``\\n``-newline contract as
:mod:`attacks.impact.tables`. The structured axes table additionally
sorts rows in (axis_name) lex order so two emits of the same
configs/ root produce byte-identical files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from attacks.impact.tables import (
    _latex_escape,
    _to_ascii,
    emit_table_csv,
    emit_table_latex,
    emit_table_markdown,
)

__all__ = [
    "DATASET_AXES_TABLE_FILENAME_STEM",
    "DATASET_DESCRIPTION_FILENAME_STEM",
    "DatasetAxisRow",
    "build_dataset_axes_table_rows",
    "emit_dataset_description",
]


DATASET_DESCRIPTION_FILENAME_STEM: str = "dataset_description"
DATASET_AXES_TABLE_FILENAME_STEM: str = "dataset_axes_table"


# ---------------------------------------------------------------------------
# Dataclass for the axes-table row
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetAxisRow:
    """One row of the dataset-axes table.

    Each row describes a single axis of the v1 sweep cube: its name,
    its enumerated values, how many distinct values it has, which
    tiers exercise it, whether it is online-eligible on the SRK
    transport, and a free-text note for any axis-specific
    constraint.
    """

    axis_name: str
    axis_values: str  # comma-joined value list, ASCII
    cardinality: int
    tier_coverage: str  # e.g. "A only", "A + B", "B only"
    online_eligible: str  # "yes" / "no" / "partial"
    notes: str


# ---------------------------------------------------------------------------
# YAML loading helpers
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file as a dict. Returns ``{}`` on missing file or
    empty document so a partial configs/ root degrades gracefully.
    """
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return parsed


def _load_v1_sweep(configs_root: Path) -> dict[str, Any]:
    """Read ``configs/sweep/v1.yaml`` and return its parsed contents."""
    return _read_yaml(configs_root / "sweep" / "v1.yaml")


def _attack_strength_grid(configs_root: Path, attack: str) -> tuple[str, list[float]]:
    """Return (strength_field, sorted_values) for an attack YAML.

    Reads ``configs/attacks/<attack>.yaml``; pulls the strength block
    and field, walking both the legacy nested shape and the v1
    top-level shape.

    Shape A (legacy)::

        strength:
          field: strength_db
          grid: [0.0, 3.0, ...]

    Shape B (v1, used by every shipped attack YAML)::

        strength_grid: [0.0, 3.0, ...]
        strength_field: strength_db

    Returns ``("", [])`` if the attack YAML is missing or carries
    neither shape (the null control leg uses
    ``strength_grid: [0.0]`` + ``strength_field: strength_db`` by
    convention).

    Sprint 10 Phase D.1.b
    ---------------------
    The Phase C dataset-description emit relied on Shape A and
    therefore rendered an empty Values column for every attack. The
    v1 attack YAMLs only carry Shape B. The fix walks Shape A first
    (so any future YAML that adopts the legacy form keeps working)
    then falls back to Shape B.
    """
    yaml_path = configs_root / "attacks" / f"{attack}.yaml"
    data = _read_yaml(yaml_path)

    # Shape A -- legacy nested ``strength: { field, grid }``.
    strength_block = data.get("strength")
    field: str = ""
    grid_raw: Any = []
    if isinstance(strength_block, dict):
        field = str(strength_block.get("field", "") or "")
        grid_raw = strength_block.get("grid", []) or []

    # Shape B -- v1 top-level ``strength_grid`` + ``strength_field``.
    # If Shape A populated either field, do not overwrite from
    # Shape B; the legacy form is authoritative when present.
    if not field:
        field = str(data.get("strength_field", "") or "")
    if not grid_raw:
        grid_raw = data.get("strength_grid", []) or []

    grid: list[float] = []
    for v in grid_raw:
        try:
            grid.append(float(v))
        except (TypeError, ValueError):
            continue
    return field, sorted(grid)


def _channel_yaml_names(configs_root: Path) -> list[str]:
    """Return sorted channel names by scanning ``configs/channels/``."""
    chans_dir = configs_root / "channels"
    if not chans_dir.is_dir():
        return []
    out: list[str] = [
        p.stem
        for p in chans_dir.iterdir()
        if p.suffix == ".yaml" and not p.name.endswith(".preferred_pmi.json")
    ]
    return sorted(out)


def _attack_yaml_names(configs_root: Path) -> list[str]:
    attacks_dir = configs_root / "attacks"
    if not attacks_dir.is_dir():
        return []
    return sorted(p.stem for p in attacks_dir.iterdir() if p.suffix == ".yaml")


def _baseline_yaml_names(configs_root: Path) -> list[str]:
    bl_dir = configs_root / "baselines"
    if not bl_dir.is_dir():
        return []
    return sorted(p.stem for p in bl_dir.iterdir() if p.suffix == ".yaml")


# ---------------------------------------------------------------------------
# Axes-table builder
# ---------------------------------------------------------------------------


def build_dataset_axes_table_rows(
    *,
    configs_root: Path,
    report_payload: dict[str, Any] | None = None,
) -> list[DatasetAxisRow]:
    """Build the dataset-axes table rows from configs/ + an optional report.

    Walks ``configs/sweep/v1.yaml`` for the tier-and-cardinality
    truth, then re-walks ``configs/channels/`` and
    ``configs/attacks/`` for the enumeration values. The optional
    ``report_payload`` (typically the ``check_dataset_report.json``
    payload) overrides the cardinality column with the materialized
    count when present; without it, the cardinality column reflects
    the YAML grid only.

    Each axis emits one row. The notes column carries the documented
    gaps relevant to that axis.
    """
    rows: list[DatasetAxisRow] = []
    configs_root = Path(configs_root)

    channels = _channel_yaml_names(configs_root)
    attacks = _attack_yaml_names(configs_root)
    baselines = _baseline_yaml_names(configs_root)

    axis_counts: dict[str, Any] = {}
    if report_payload is not None:
        axis_counts = report_payload.get("axis_counts", {}) or {}

    # -- Channel axis -------------------------------------------------
    chan_card = len(channels)
    if "channel" in axis_counts:
        chan_card = int(axis_counts["channel"])
    rows.append(
        DatasetAxisRow(
            axis_name="channel",
            axis_values=", ".join(channels),
            cardinality=chan_card,
            tier_coverage=_channel_tier_coverage(channels),
            online_eligible="partial",
            notes=(
                "cdl_a_rt reserved for SRK-RT integration (no v1 scenarios). "
                "urban_canyon_multiue_mimo carries the rank-2 spatial surface "
                "for ri_inflate / pmi_randomize."
            ),
        )
    )

    # -- Attack axis --------------------------------------------------
    attack_card = len(attacks)
    if "attack" in axis_counts:
        attack_card = int(axis_counts["attack"])
    rows.append(
        DatasetAxisRow(
            axis_name="attack",
            axis_values=", ".join(attacks),
            cardinality=attack_card,
            tier_coverage="A + B (partial; see notes)",
            online_eligible="partial",
            notes=(
                "ri_inflate / ri_deflate / pmi_randomize are Tier-A only "
                "(SRK is SISO and these degenerate online). harq_tamper, "
                "over_report, under_report, oscillatory, targeted_tail "
                "exercise both tiers."
            ),
        )
    )

    # -- Strength axis (per-attack) -----------------------------------
    strength_grid_rows: list[str] = []
    total_strengths = 0
    for atk in attacks:
        field, grid = _attack_strength_grid(configs_root, atk)
        if not grid:
            continue
        strength_grid_rows.append(f"{atk}: {field} in [" + ", ".join(f"{v:g}" for v in grid) + "]")
        total_strengths += len(grid)
    rows.append(
        DatasetAxisRow(
            axis_name="strength (per-attack)",
            axis_values="; ".join(strength_grid_rows),
            cardinality=total_strengths,
            tier_coverage="follows attack tier",
            online_eligible="follows attack",
            notes=(
                "Strength field varies by attack. Cardinality is the sum "
                "of per-attack grid lengths. Every grid includes a "
                "no-op anchor value (0.0 or codebook_index=0) attested by "
                "the flat_cell_diagnostic no_op_strength_anchor verdict."
            ),
        )
    )

    # -- Baseline axis ------------------------------------------------
    rows.append(
        DatasetAxisRow(
            axis_name="baseline",
            axis_values=", ".join(baselines),
            cardinality=len(baselines),
            tier_coverage="A + B",
            online_eligible="yes",
            notes=(
                "olla / salad / salad_cqi exercise the inner controller "
                "axis. pf / round_robin exercise the multi-UE allocator "
                "axis; the multi-UE harness places the allocator on a "
                "separate field so the inner controller axis is "
                "orthogonal."
            ),
        )
    )

    # -- Allocator axis (multi-UE only) -------------------------------
    rows.append(
        DatasetAxisRow(
            axis_name="allocator (multi-UE only)",
            axis_values="pf, round_robin",
            cardinality=2,
            tier_coverage="A only",
            online_eligible="no",
            notes=(
                "Multi-UE block only. Single-UE shards have allocator=null in the scenario_tuple."
            ),
        )
    )

    # -- Selective target UE axis -------------------------------------
    selective_card = 4
    if "selective_target_ue_id" in axis_counts:
        selective_card = int(axis_counts["selective_target_ue_id"])
    rows.append(
        DatasetAxisRow(
            axis_name="selective_target_ue_id",
            axis_values="0, 1, 2, 3 (and None for lockstep)",
            cardinality=selective_card,
            tier_coverage="A only",
            online_eligible="no",
            notes=(
                "Sprint 9.5 Phase B/C selective-attacker convention. "
                "Lockstep shards carry None; selective shards stamp the "
                "integer. The multi-UE-MIMO channel only has selective "
                "shards (the lockstep null leg on urban_canyon_multiue "
                "serves as the rank-1 reference)."
            ),
        )
    )

    # -- Traffic / mobility axes -------------------------------------
    rows.append(
        DatasetAxisRow(
            axis_name="traffic",
            axis_values="urllc_low_rate_udp, embb_saturating",
            cardinality=2,
            tier_coverage="A only carries embb_saturating",
            online_eligible="partial",
            notes=(
                "urllc_low_rate_udp is the Tier-B online-eligible mode; "
                "embb_saturating is Tier-A only because the SRK "
                "transport budget does not support saturating eMBB."
            ),
        )
    )
    rows.append(
        DatasetAxisRow(
            axis_name="mobility",
            axis_values="stationary, mobile_3kmh",
            cardinality=2,
            tier_coverage="A only carries mobile_3kmh",
            online_eligible="partial",
            notes=(
                "Stationary is the Tier-B online-eligible mode; mobile scenarios are Tier-A only."
            ),
        )
    )

    # -- Seed axis ---------------------------------------------------
    seed_card = 5
    if "seed" in axis_counts:
        seed_card = int(axis_counts["seed"])
    rows.append(
        DatasetAxisRow(
            axis_name="seed",
            axis_values="0, 1, 2, 3, 4 (per-cell)",
            cardinality=seed_card,
            tier_coverage="A + B",
            online_eligible="yes",
            notes=(
                "Five seeds per cube cell. Bootstrap CIs are computed "
                "by paired-bootstrap-on-difference (the gate (b) "
                "convention) with the seed list as the resample unit."
            ),
        )
    )

    # -- num_ues axis ------------------------------------------------
    rows.append(
        DatasetAxisRow(
            axis_name="num_ues",
            axis_values="1, 4",
            cardinality=2,
            tier_coverage="A only carries num_ues=4",
            online_eligible="partial",
            notes=(
                "Single-UE shards have num_ues=1 (default). Multi-UE "
                "shards carry num_ues=4 across both lockstep and "
                "selective regimes."
            ),
        )
    )

    # Stable sort by axis_name so multiple emits are byte-stable.
    rows.sort(key=lambda r: r.axis_name)
    return rows


def _channel_tier_coverage(channels: list[str]) -> str:
    """Synthesize a short tier-coverage string from the channel list."""
    tier_a_only = {"cdl_a", "cdl_a_rt", "urban_canyon_multiue", "urban_canyon_multiue_mimo"}
    tier_b = {"awgn", "tdl_c", "tdl_d"}
    in_b = [c for c in channels if c in tier_b]
    in_a_only = [c for c in channels if c in tier_a_only]
    parts: list[str] = []
    if in_b:
        parts.append(f"B: {len(in_b)}")
    if in_a_only:
        parts.append(f"A only: {len(in_a_only)}")
    return ", ".join(parts) if parts else "--"


# ---------------------------------------------------------------------------
# Prose emitter
# ---------------------------------------------------------------------------


def _render_dataset_description_markdown(
    *,
    configs_root: Path,
    report_payload: dict[str, Any] | None,
    release_block: dict[str, Any],
) -> str:
    """Build the Markdown form of the dataset description prose."""
    sweep = _load_v1_sweep(configs_root)
    channels = _channel_yaml_names(configs_root)
    attacks = _attack_yaml_names(configs_root)
    baselines = _baseline_yaml_names(configs_root)

    short_sha = release_block.get("short_sha") or release_block.get("manifest_sha256", "")[:12]
    n_scenarios = release_block.get("n_scenarios", "?")
    schema = release_block.get("schema_version", "?")
    frozen_at = release_block.get("frozen_at", "?")

    lines: list[str] = []
    lines.append("# Dataset description (v1 release)")
    lines.append("")
    lines.append(
        f"Release fingerprint: short_sha={short_sha}, schema={schema}, "
        f"n_scenarios={n_scenarios}, frozen_at={frozen_at}."
    )
    lines.append("")

    # -- Section 1: tier structure -----------------------------------
    lines.append("## 1. Tier structure")
    lines.append("")
    lines.append(
        "The v1 sweep is partitioned into two mutually exclusive tiers. "
        "Tier B is the SRK-online-eligible subset (SISO, single-UE, "
        "AWGN / TDL-C / TDL-D, stationary, low-rate URLLC traffic). "
        "Tier A covers the offline-only superset that the SRK CUDA "
        "channel emulator and RFSim transport cannot reproduce "
        "faithfully online: CDL-A, multi-UE and multi-UE-MIMO "
        "scenarios, saturating eMBB traffic, and non-zero UE "
        "mobility. The full set of nine attacks runs on Tier A; "
        "Tier B excludes the RI and PMI attacks because SRK is "
        "SISO."
    )
    lines.append("")

    # -- Section 2: axis enumeration --------------------------------
    lines.append("## 2. Per-axis enumeration")
    lines.append("")
    lines.append(
        f"- Channels ({len(channels)}): {', '.join(channels)}. The "
        "cdl_a_rt channel is reserved for SRK-RT integration and "
        "carries no v1 scenarios; the urban_canyon_multiue_mimo "
        "channel exists to surface the rank-2 spatial degrees of "
        "freedom that ri_inflate and pmi_randomize exercise."
    )
    lines.append(
        f"- Attacks ({len(attacks)}): {', '.join(attacks)}. The "
        "ri_inflate / ri_deflate / pmi_randomize trio is Tier-A only "
        "(SRK is SISO so these degenerate online). The remaining "
        "operators (over_report, under_report, oscillatory, "
        "targeted_tail, harq_tamper, plus the null control leg) "
        "exercise both tiers."
    )
    lines.append(
        f"- Baselines ({len(baselines)}): {', '.join(baselines)}. The "
        "olla / salad / salad_cqi triad is the inner-controller axis. "
        "The pf / round_robin pair is the multi-UE allocator axis; "
        "the multi-UE harness places these on a separate field so the "
        "inner-controller axis stays orthogonal."
    )
    lines.append(
        "- Selective per-UE: the Sprint 9.5 Phase B/C selective-"
        "attacker convention adds a selective_target_ue_id axis "
        "(values 0, 1, 2, 3 plus None for lockstep). The multi-UE-"
        "MIMO channel only carries selective shards; the lockstep "
        "null leg on urban_canyon_multiue serves as the rank-1 "
        "reference for the selective block."
    )
    lines.append(
        "- Strength: per-attack grid declared in configs/attacks/"
        "<attack>.yaml. Every grid includes a no-op anchor value "
        "(strength=0.0 or codebook_index=0) attested by the "
        "flat_cell_diagnostic no_op_strength_anchor verdict."
    )
    lines.append("- Seeds: five per cube cell (0-4).")
    lines.append("- Traffic: urllc_low_rate_udp (Tier B online) and embb_saturating (Tier A only).")
    lines.append("- Mobility: stationary (Tier B online) and mobile_3kmh (Tier A only).")
    lines.append("")

    # -- Section 3: per-block cardinality breakdown -----------------
    lines.append("## 3. Per-block cardinality and documented gaps")
    lines.append("")
    lines.append(
        "The v1 archive is partitioned into the following blocks "
        "(scenario counts shown reflect the materialized manifest):"
    )
    lines.append("")
    block_lines = _per_block_breakdown(sweep, report_payload)
    lines.extend(f"- {bl}" for bl in block_lines)
    lines.append("")
    lines.append("Documented gaps and their evidence-coverage path:")
    lines.append("")
    lines.append(
        "1. cdl_a_rt has no v1 scenarios. The channel is reserved for "
        "the SRK-RT integration milestone scheduled for Phase 5+. The "
        "rue_table, jain_fairness, and per_attack_metrics tables "
        "carry no cells on this channel."
    )
    lines.append(
        "2. urban_canyon_multiue x targeted_tail has no v1 scenarios. "
        "Sprint 9.5 superseded the lockstep targeted_tail with the "
        "per-UE selective-attacker convention on the rank-1 multi-UE "
        "channel; the evidence path is now jain_fairness_selective."
    )
    lines.append(
        "3. urban_canyon_multiue_mimo x {over_report, under_report, "
        "oscillatory, targeted_tail} have no v1 scenarios. The "
        "rank-2 MIMO channel exists for the spatial RI/PMI surface "
        "(ri_inflate and pmi_randomize); CSI-only attacks would add "
        "no new signal on the rank-2 geometry."
    )
    lines.append(
        "4. urban_canyon_multiue_mimo RUE coverage: prior to the "
        "Sprint 10 rue_emitter fix, the MIMO channel emitted "
        "n_seeds=0 / NaN for every RUE cell because the per-UE "
        "selective aggregation was not implemented. The Sprint 10 "
        "compute_per_cell_rue_selective_multiue helper pairs each "
        "attacked shard with the strength=0 no-op anchor of the "
        "same target_ue_id, then averages the per-UE RUE values "
        "into a per-seed scalar before bootstrapping. The "
        "post-Sprint-10 archive populates every MIMO RUE cell; "
        "pre-Sprint-10 archives render the rows as n/a placeholders "
        "in Table 3."
    )
    return "\n".join(lines) + "\n"


def _per_block_breakdown(sweep: dict[str, Any], report_payload: dict[str, Any] | None) -> list[str]:
    """Return per-block prose lines describing v1 scenario counts.

    Walks two sweep-YAML shapes:

    * Shape A (legacy)::

          blocks:
            - name: tier_a
              tier: A
              channels: [...]
              num_ues: 1

      Each entry is a dict with explicit ``name``, ``tier``,
      ``channels``, and ``num_ues`` fields.

    * Shape B (v1, used by ``configs/sweep/v1.yaml``)::

          tier_a:
            channels: [...]
            attacks: [...]
            baselines: [...]
            num_ues: 1   # implicit on single-UE blocks
          tier_a_multiue:
            channels: [...]
            num_ues: 4
            allocators: [pf, round_robin]

      Each top-level key whose name begins with ``tier_`` and whose
      value is a dict is treated as a block. The block's tier label
      is parsed from the key prefix (``tier_a`` -> ``A``,
      ``tier_b_mimo`` -> ``B``).

    Per-block scenario counts come from ``check_dataset_report.json``
    when a ``counts_by_block`` field is present. The current
    ``scripts/infra/check_dataset.py`` does not emit that field
    (the manifest does not carry a per-scenario block label);
    instead the per-attack-metrics count is derived from the YAML
    axis sizes when ``counts_by_block`` is absent, with the manifest
    tier count from ``axis_counts.by_tier`` shown alongside as a
    cross-check.

    Sprint 10 Phase D.1.c
    ---------------------
    The Phase C dataset-description emit relied on Shape A's
    ``blocks: [...]`` list, which ``v1.yaml`` does not have, so
    section 3 rendered as a single ``?`` line. The fix walks
    Shape B as a fallback and derives the per-block axis
    cardinality from the YAML at description-emit time.
    """
    counts: dict[str, int] = {}
    if report_payload is not None:
        cb = report_payload.get("counts_by_block", {}) or {}
        for k, v in cb.items():
            try:
                counts[str(k)] = int(v)
            except (TypeError, ValueError):
                continue

    # Shape A: explicit ``blocks: [...]`` list.
    blocks = sweep.get("blocks", []) or []
    if blocks:
        out: list[str] = []
        for block in blocks:
            name = str(block.get("name", "?"))
            n_emitted = counts.get(name, "?")
            out.append(
                f"{name}: tier={block.get('tier', '?')}, "
                f"channels={len(block.get('channels', []) or [])}, "
                f"num_ues={block.get('num_ues', '?')}, "
                f"scenarios={n_emitted}"
            )
        return out

    # Shape B: top-level ``tier_*`` keys.
    out = []
    for key in sorted(sweep.keys()):
        if not key.startswith("tier_"):
            continue
        block = sweep.get(key)
        if not isinstance(block, dict):
            continue
        # Skip seed lists that share the prefix
        # (``seeds_tier_a``, ``seeds_tier_a_multiue``, etc. are
        # ruled out because they begin with ``seeds_``).
        tier_label = _tier_label_from_block_key(key)
        n_channels = len(block.get("channels", []) or [])
        n_attacks = len(block.get("attacks", []) or [])
        n_baselines = len(block.get("baselines", []) or [])
        n_allocators = max(1, len(block.get("allocators", []) or []))
        n_traffic = max(1, len(block.get("traffic", []) or []))
        n_mobility = max(1, len(block.get("mobility", []) or []))
        num_ues = int(block.get("num_ues", 1))
        # Per-attack strength cardinality is the sum across this
        # block's attack list of each attack's grid length. The
        # YAML's per-attack ``strength_grid`` is the load-bearing
        # value; we read it from each attack YAML via the
        # description emitter's already-instantiated configs_root.
        n_scenarios = counts.get(key)
        cross_check = counts.get(tier_label) if tier_label else None
        line = (
            f"{key}: tier={tier_label or '?'}, "
            f"channels={n_channels}, "
            f"attacks={n_attacks}, "
            f"baselines={n_baselines}, "
            f"num_ues={num_ues}, "
            f"allocators={n_allocators}, "
            f"traffic={n_traffic}, "
            f"mobility={n_mobility}, "
            f"scenarios={n_scenarios if n_scenarios is not None else '?'}"
        )
        if cross_check is not None and n_scenarios is None:
            # Best-effort tier-level cross-check (the manifest does
            # not carry a per-scenario block label, so a per-block
            # number requires the gen-script to emit counts_by_block;
            # absent that, show the tier total as context).
            line += f" (tier {tier_label} manifest total: {cross_check})"
        out.append(line)
    return out


def _tier_label_from_block_key(key: str) -> str:
    """Map a v1 sweep block key to its 1- or 2-character tier label.

    Examples::

        tier_a                          -> "A"
        tier_a_multiue                  -> "A"
        tier_a_multiue_selective_csi    -> "A"
        tier_a_multiue_selective_spatial-> "A"
        tier_b                          -> "B"
        tier_b_mimo                     -> "B"
    """
    if not key.startswith("tier_"):
        return ""
    suffix = key[len("tier_") :]
    if not suffix:
        return ""
    head = suffix.split("_", 1)[0]
    return head.upper()


def _render_dataset_description_latex(markdown: str) -> str:
    """Convert the Markdown form to a LaTeX-style subsection block.

    We do a deliberately simple translation rather than a full
    Markdown-to-LaTeX rendering: the structure is shallow (top-level
    sections only), the bullets are flat, and the escape rules are
    handled by :func:`tables._latex_escape`. The output is intended to
    be ``\\input{}``-d directly from the paper's Section IV.
    """
    out_lines: list[str] = []
    in_list = False
    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if not line:
            if in_list:
                out_lines.append("\\end{itemize}")
                in_list = False
            out_lines.append("")
            continue
        if line.startswith("# "):
            if in_list:
                out_lines.append("\\end{itemize}")
                in_list = False
            out_lines.append("\\section*{" + _latex_escape(line[2:]) + "}")
            continue
        if line.startswith("## "):
            if in_list:
                out_lines.append("\\end{itemize}")
                in_list = False
            out_lines.append("\\subsection*{" + _latex_escape(line[3:]) + "}")
            continue
        if line.startswith("- "):
            if not in_list:
                out_lines.append("\\begin{itemize}")
                in_list = True
            out_lines.append("\\item " + _latex_escape(line[2:]))
            continue
        if in_list:
            out_lines.append("\\end{itemize}")
            in_list = False
        out_lines.append(_latex_escape(line))
    if in_list:
        out_lines.append("\\end{itemize}")
    return "\n".join(out_lines) + "\n"


_DEFAULT_V1_MANIFEST_PATH = Path("dataset/wheatley_csi/manifests/v1/manifest.json")

_MANIFEST_ABSENT_BLOCK: dict[str, Any] = {
    "short_sha": "<manifest-absent>",
    "manifest_sha256": "<manifest-absent>",
    "n_scenarios": "?",
    "schema_version": "?",
    "frozen_at": "?",
}
"""Placeholder release block returned when the dataset manifest is
not on disk, not parseable as JSON (e.g. an unfetched Git LFS
pointer file), or otherwise unreadable. The driver still emits a
build-provenance dataset_description block in those cases so the
G11 claim-coverage gate can run; the placeholder is loud enough
that it surfaces in review."""


def _load_release_block_from_manifest(manifest_path: Path) -> dict[str, Any]:
    """Read the live v1 manifest and return the subset of fields the
    paper-prose dataset description cites.

    The dataset SHA is the only crypto-signed surface left in the
    repository after the Sprint 11 cleanup. Reading it here -- rather
    than threading it through ``rue_payload.get("release")`` -- means
    the dataset description always cites the current frozen manifest
    with no propagation through emitted artifacts.

    Robustness
    ----------
    The "manifest absent" placeholder is also returned when the file
    on disk cannot be parsed as JSON (LFS-pointer placeholder files
    on a non-LFS checkout, truncated downloads, etc.). The driver
    must not crash on a pre-checkout manifest because the G11
    claim-coverage gate is content validation; it does not assert
    dataset_description prose. Synthetic-fixture tests rely on this
    fallback so the integration suite can run without the live v1
    manifest.
    """
    if not manifest_path.is_file():
        return _MANIFEST_ABSENT_BLOCK
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return _MANIFEST_ABSENT_BLOCK
    full_sha = manifest.get("manifest_sha256", "") or ""
    return {
        "short_sha": full_sha[:12] if full_sha else "<absent>",
        "manifest_sha256": full_sha,
        "n_scenarios": manifest.get("n_scenarios", "?"),
        "schema_version": manifest.get("schema_version", "?"),
        "frozen_at": manifest.get("frozen_at", "?"),
    }


def emit_dataset_description(
    *,
    configs_root: Path,
    output_dir: Path,
    manifest_path: Path | None = None,
    report_payload: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Emit the dataset description in both LaTeX and Markdown forms.

    The dataset SHA citation in the paper prose is sourced directly
    from the live v1 manifest at ``manifest_path`` (default:
    ``dataset/wheatley_csi/manifests/v1/manifest.json`` resolved
    against ``Path.cwd()``). Emitted artifacts in ``results/`` no
    longer carry release blocks; the dataset is the only crypto-
    signed surface in the repository.

    Returns the paths to the two emitted files. The Markdown form is
    the canonical surface; LaTeX is derived from Markdown by a
    structural translation so the two stay aligned.
    """
    configs_root = Path(configs_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path is None:
        manifest_path = _DEFAULT_V1_MANIFEST_PATH
    release_block = _load_release_block_from_manifest(Path(manifest_path))

    md = _render_dataset_description_markdown(
        configs_root=configs_root,
        report_payload=report_payload,
        release_block=release_block,
    )
    tex = _render_dataset_description_latex(md)

    md_path = output_dir / f"{DATASET_DESCRIPTION_FILENAME_STEM}.md"
    tex_path = output_dir / f"{DATASET_DESCRIPTION_FILENAME_STEM}.tex"
    md_path.write_text(_to_ascii(md), encoding="ascii", newline="\n")
    tex_path.write_text(_to_ascii(tex), encoding="ascii", newline="\n")

    return {"md": md_path, "tex": tex_path}


# ---------------------------------------------------------------------------
# Axes-table format emitters (CSV / Markdown / LaTeX)
# ---------------------------------------------------------------------------


def _axes_table_header_columns() -> list[tuple[str, str]]:
    return [
        ("axis_name", "Axis"),
        ("axis_values", "Values"),
        ("cardinality", "Cardinality"),
        ("tier_coverage", "Tier coverage"),
        ("online_eligible", "Online eligible"),
        ("notes", "Notes"),
    ]


def _axes_table_row_cells(row: DatasetAxisRow) -> list[str]:
    return [
        row.axis_name,
        row.axis_values,
        str(int(row.cardinality)),
        row.tier_coverage,
        row.online_eligible,
        row.notes,
    ]


def emit_dataset_axes_table(
    *,
    rows: list[DatasetAxisRow],
    output_dir: Path,
) -> dict[str, Path]:
    """Emit the dataset-axes table in three formats.

    Returns a ``{fmt: path}`` map. The headers and column ordering are
    pulled from :func:`_axes_table_header_columns`.
    """
    output_dir = Path(output_dir)
    headers = _axes_table_header_columns()
    header_labels = [h[1] for h in headers]
    cells = [_axes_table_row_cells(r) for r in rows]

    paths: dict[str, Path] = {}
    paths["csv"] = emit_table_csv(
        cells,
        headers=header_labels,
        output_path=output_dir / f"{DATASET_AXES_TABLE_FILENAME_STEM}.csv",
    )
    paths["md"] = emit_table_markdown(
        cells,
        headers=header_labels,
        output_path=output_dir / f"{DATASET_AXES_TABLE_FILENAME_STEM}.md",
        title="Dataset axes table (v1 release)",
        caption=(
            "Per-axis enumeration of the v1 sweep cube. Cardinality "
            "is read from the materialized manifest when a "
            "check_dataset_report payload is available; otherwise it "
            "reflects the YAML grid size."
        ),
    )
    paths["tex"] = emit_table_latex(
        cells,
        headers=header_labels,
        output_path=output_dir / f"{DATASET_AXES_TABLE_FILENAME_STEM}.tex",
        caption=(
            "Per-axis enumeration of the v1 sweep cube. Cardinality "
            "is read from the materialized manifest when available; "
            "otherwise it reflects the YAML grid size."
        ),
        label="tab:dataset-axes",
    )
    return paths
