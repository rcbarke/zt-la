"""Phase 4 paper-figure generation helpers.

This module is the reusable helper layer behind
``scripts/10_make_paper_figures.py``. It owns four concerns:

1. **Loaders** (:func:`load_per_attack_metrics_dir`,
   :func:`load_rue_table`, :func:`load_three_way_separation`,
   :func:`load_jain_fairness`) that read the byte-stable JSON tables
   produced by Sprints 1-5 and surface them as plain dicts.
2. **Reproducibility primitives**
   (:func:`configure_matplotlib_for_reproducibility`,
   :func:`save_figure_canonically`,
   :func:`canonicalize_svg_bytes`) that lock down every known source
   of byte-level non-determinism in a matplotlib figure: ``hashsalt``
   for in-SVG IDs, ``metadata={...}`` zeroed for both PDF
   ``CreationDate`` and SVG ``<dc:date>``, deterministic font
   resolution, and an after-the-fact strip of any residual
   ``<metadata>`` /  ``<rdf:RDF>``  blocks that survive matplotlib's
   own metadata override.
3. **Figure builders**:

   * :func:`make_fig_1` -- multi-metric attack-success signature
     catalog (Sprint 10 Phase A). BLER / MCS variance / recovery
     time / multi-UE Jain across the four attack families, one
     panel per family, the metric chosen per panel to be the
     family-appropriate attack-success indicator.
   * :func:`make_fig_2` -- per-Tier-B-channel three-way controller
     separation under constant CSI bias with a bounded labeled
     saturation-knee window (Sprint 10 Phase B), classified by
     :func:`compute_saturation_knee_window`.
   * :func:`make_fig_2_supplementary` -- RUE 2x2 grid kept as a
     supplementary figure for reviewers (Sprint 10 Phase B). Built
     on top of the shared renderer :func:`_make_rue_panels_figure`
     using :func:`build_rue_points_for_panels` as its data
     extractor.

4. **Metadata emission** (:func:`emit_fig_metadata`,
   :class:`FigureMetadata`) that records the upstream RNG seeds,
   the matplotlib version, the SVG ``hashsalt``, the figure
   filenames, and a deterministic timestamp.

Sprint 11 cleanup
-----------------
The pre-Sprint-11 module also carried ``make_fig_3a*``,
``make_fig_3d*``, ``build_fig_3a_points``, ``build_fig_3d_points``,
``FIG_3A_FILENAME_STEM``, ``FIG_3D_FILENAME_STEM``, and
``DEFAULT_CHANNELS_V95``; those covered the unused Fig. 3(a) /
Fig. 3(d) figures plus their v95 byte-equality archive. All of
it has been deleted. The ``--check-bit-equality`` re-emit gate
and SHA-256 stamping in ``fig_metadata.json`` have also been
removed: the v1 dataset manifest under ``dataset/wheatley_csi/
manifests/v1/`` is now the only crypto-signed surface in the
repository, and ``fig_metadata.json`` is a build-provenance log
rather than an integrity manifest.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 10 Phase A -- Fig. 1 spec.
* ``DEVELOPMENT.md`` Phase 4 Sprint 10 Phase B -- Fig. 2 spec.
* :mod:`attacks.impact.per_attack_metrics` -- Sprint 2 source.
* :mod:`attacks.impact.rue_emitter` -- Sprint 3 source.
* :mod:`attacks.impact.three_way_separation` -- Sprint 4 source.
* :mod:`attacks.impact.jain_fairness` -- Sprint 5 source.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "BIT_EQUALITY_TIMESTAMP",
    "DEFAULT_ATTACK_FAMILIES",
    "DEFAULT_ATTACK_METRIC",
    "DEFAULT_BASELINES",
    "DEFAULT_CHANNELS",
    "DEFAULT_RUE_PANELS",
    "DEFAULT_TIER_B_CHANNELS",
    "FIG_1_FILENAME_STEM",
    "FIG_2_FILENAME_STEM",
    "FIG_2_SUPPLEMENTARY_FILENAME_STEM",
    "FIG_3_BOCCUZZI_GATE_BAND",
    "FIG_3_FILENAME_STEM",
    "FIG_3_HEADLINE_STRENGTHS",
    "FIG_3_PANEL_A_CHANNELS",
    "FIG_3_PANEL_C_MIMO_CHANNEL",
    "FIG_3_PANEL_C_REFERENCE_CHANNEL",
    "FIG_3_PANEL_D_CHANNEL",
    "FIG_3_PANEL_D_FAMILIES",
    "FIG_4_ALLOCATORS",
    "FIG_4_FILENAME_STEM",
    "FIG_4_GATE_E_BAND",
    "FIG_4_LOCKSTEP_ATTACKS",
    "FIG_4_PANEL_D_ATTACK",
    "FIG_4_PANEL_D_N_UES",
    "FIG_METADATA_FILENAME",
    "FIG_PANEL_1_AXES",
    "FIG_PANEL_2_CHANNEL_TITLES",
    "MATPLOTLIB_HASHSALT",
    "SPRINT_10_PHASE_B_SEED",
    "FigureMetadata",
    "KneeWindow",
    "PerAttackPoint",
    "RUEPoint",
    "SignaturePoint",
    "build_fig_1_signature_points",
    "build_fig_2_signature_points",
    "build_rue_points_for_panels",
    "canonicalize_svg_bytes",
    "compute_saturation_knee_window",
    "configure_matplotlib_for_reproducibility",
    "emit_fig_metadata",
    "load_fig_metadata",
    "load_jain_fairness",
    "load_jain_fairness_selective",
    "load_per_attack_metrics_dir",
    "load_rue_table",
    "load_three_way_separation",
    "make_fig_1",
    "make_fig_2",
    "make_fig_2_supplementary",
    "make_fig_3",
    "make_fig_4",
    "save_figure_canonically",
    "sha256_of_bytes",
    "sha256_of_file",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


#: Deterministic SVG ``hashsalt``. Fed into
#: :func:`configure_matplotlib_for_reproducibility` so every run
#: produces the same set of in-SVG IDs (clip paths, gradients, etc.)
#: regardless of the host's pid, time, or working directory.
MATPLOTLIB_HASHSALT: str = "closing-the-loop-phase4-sprint6"

#: Deterministic SVG / PDF ``Date`` field. Burned into the saved file
#: rather than the wall-clock time so byte-equality holds across runs.
#: ``None`` would be cleaner but matplotlib's PDF backend writes
#: ``D:00010101000000Z`` (the year-1 epoch) in that case which is even
#: less reproducible across ghostscript / cairo backends.
BIT_EQUALITY_TIMESTAMP: str = "2026-05-07T00:00:00+00:00"

#: Sprint 6 default attack-family ordering (left-to-right in Fig. 3a's
#: column axis). Mirrors :data:`attacks.impact.per_attack_metrics.\
#: ATTACK_FAMILIES`'s value-set in the canonical paper-Sec.-VI order.
DEFAULT_ATTACK_FAMILIES: tuple[str, ...] = (
    "cqi_sinr_bias",
    "oscillatory",
    "targeted_tail",
    "spatial_harq",
)

#: Sprint 6 default baseline ordering (left-to-right in legends, line
#: style ordering, color cycle). Matches the three implemented Phase
#: 3 baselines paper-Sec.-VI calls out as the three-way separation set.
DEFAULT_BASELINES: tuple[str, ...] = ("olla", "salad", "salad_cqi")

#: Sprint 6 default channel ordering (used by helpers that aggregate
#: across channels with a stable sort). Sprint 10 Phase A extends this
#: with the two ``urban_canyon_multiue*`` channels Sprint 9.8 added to
#: the manifest, so the figure pipeline can reach the multi-UE Jain
#: signal.
DEFAULT_CHANNELS: tuple[str, ...] = (
    "awgn",
    "tdl_c",
    "tdl_d",
    "cdl_a",
    "urban_canyon_multiue",
    "urban_canyon_multiue_mimo",
)

#: Sprint 6 default RUE-panel ordering (top-left, top-right,
#: bottom-left, bottom-right of Fig. 3d's 2x2 grid). Eq.-numbered to
#: paper Sec. VI: rue_sched (Eq. 5), rue_good (Eq. 6), rue_waste
#: (Eq. 7 first clause), delta_rue_good (Eq. 7 second clause).
DEFAULT_RUE_PANELS: tuple[str, ...] = (
    "rue_sched",
    "rue_good",
    "rue_waste",
    "delta_rue_good",
)

#: Per-(channel, attack family, baseline) representative attack
#: operator. Each family contains 1+ operators; for Fig. 3a we plot
#: the canonical operator (over_report for cqi_sinr_bias, etc.) so the
#: x-axis is a single strength scale per panel. Surfaced as a constant
#: so the test can pin the choice without parsing the figure.
DEFAULT_FAMILY_REPRESENTATIVE: dict[str, str] = {
    "cqi_sinr_bias": "over_report",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "spatial_harq": "ri_inflate",
}

#: Sprint 10 Phase A -- per-attack-family headline metric for Fig. 1.
#:
#: Each panel of Fig. 1 plots the metric that most cleanly resolves the
#: family's attack-success signature: BLER cliff for ``cqi_sinr_bias``
#: (the MCS-selection layer breaks), MCS variance for ``oscillatory``
#: (the controller jitters at fixed BLER), recovery-time-after-onset
#: for ``spatial_harq``/HARQ tamper (BLER drops as p_flip rises
#: because the controller becomes throughput-useless rather than
#: BLER-unsafe), and throughput Jain index for the spatial-RI surface
#: that Phase A's 2x2 layout uses in place of ``targeted_tail`` for
#: Panel (d). The mapping is intentionally a strict subset of
#: :data:`DEFAULT_ATTACK_FAMILIES` because ``targeted_tail`` is
#: displaced to Tables 1 and the discussion log in Phase C.
DEFAULT_ATTACK_METRIC: dict[str, str] = {
    "cqi_sinr_bias": "bler_mean",
    "oscillatory": "mcs_variance",
    "targeted_tail": "deadline_miss_prob",
    "spatial_harq": "throughput_jain_mean",
}

#: Sprint 10 Phase A -- per-panel axis definition for Fig. 1.
#:
#: Each entry is keyed by panel label (``"a"``-``"d"``) and carries
#: the cube coordinates and metric the panel plots. Panel (d) is the
#: only entry that crosses the allocator axis and that reads from the
#: ``jain_fairness.json`` cube rather than the per-attack-metrics
#: cube. The ``"strength_field"`` value documents the expected unit
#: on the x axis for the source per-cell table; it is informational
#: (the figure builder reads ``strength_field`` from the per-cell
#: record at render time).
#:
#: Channel choice per panel follows the Sprint 9.7 Phase C
#: no-channel-averaging discipline: each panel uses the single channel
#: where the family's signature is cleanest, and the per-channel
#: universality evidence moves to Tables 1 and 3 in Phase C.
FIG_PANEL_1_AXES: dict[str, dict[str, Any]] = {
    "a": {
        "title": "(a) CQI/SINR bias: BLER cliff",
        "family": "cqi_sinr_bias",
        "attack": "over_report",
        "channel": "awgn",
        "metric": "bler_mean",
        "metric_ci_lower": "bler_ci_lower",
        "metric_ci_upper": "bler_ci_upper",
        "metric_per_seed": "bler_per_seed",
        "strength_field": "strength_db",
        "y_label": "BLER",
        "x_label": "report-bias strength (dB)",
        "source": "per_attack_metrics",
    },
    "b": {
        "title": "(b) Oscillatory: MCS-variance jitter at fixed BLER",
        "family": "oscillatory",
        "attack": "oscillatory",
        "channel": "awgn",
        "metric": "mcs_variance",
        # mcs_variance carries no native CI / per-seed array in the
        # v1 emit -- the figure builder falls back to a mean-only
        # line for this panel.
        "metric_ci_lower": None,
        "metric_ci_upper": None,
        "metric_per_seed": None,
        "strength_field": "amplitude_db",
        "y_label": "MCS variance",
        "x_label": "oscillation amplitude (dB)",
        "source": "per_attack_metrics",
    },
    "c": {
        "title": "(c) HARQ tampering: OLLA recovery time",
        "family": "spatial_harq",
        "attack": "harq_tamper",
        "channel": "awgn",
        "metric": "recovery_time_slots_mean",
        # recovery_time_slots_per_seed IS emitted by Sprint 2; the
        # figure builder uses it for a min/max informational ribbon.
        "metric_ci_lower": None,
        "metric_ci_upper": None,
        "metric_per_seed": "recovery_time_slots_per_seed",
        "strength_field": "p_flip",
        "y_label": "recovery time (slots)",
        "x_label": "HARQ tamper p_flip",
        "source": "per_attack_metrics",
    },
    "d": {
        "title": "(d) Spatial RI inflation: multi-UE Jain collapse",
        "family": "spatial_harq",
        "attack": "ri_inflate",
        "channel": "urban_canyon_multiue_mimo",
        "metric": "throughput_jain_mean",
        # Jain index is read from jain_fairness.json's per-shard
        # arrays via re_aggregate_jain_per_strength; no CI ribbon
        # (the structural OLLA -> 0.72 collapse on rank-2 MIMO is
        # the load-bearing signature, not a CI overlap claim).
        "metric_ci_lower": None,
        "metric_ci_upper": None,
        "metric_per_seed": None,
        "strength_field": "strength",
        "y_label": "throughput Jain index",
        "x_label": "RI inflation strength",
        "source": "jain_fairness",
    },
}

#: Per-baseline matplotlib color spec. RGB hex strings (no alpha) so
#: the SVG byte stream is identical across matplotlib patch versions
#: that may render named colors differently.
DEFAULT_BASELINE_COLORS: dict[str, str] = {
    "olla": "#1f77b4",  # tab:blue
    "salad": "#2ca02c",  # tab:green
    "salad_cqi": "#d62728",  # tab:red
    # PPO and hard-guard reserved for Phase 8 / future work; keep the
    # color slots open so legends do not shuffle when those baselines
    # land.
    "ppo_zt_la": "#9467bd",  # tab:purple
    "hard_guard_olla": "#8c564b",  # tab:brown
}

#: Per-baseline matplotlib marker spec. Distinct shapes so the figure
#: is readable in greyscale print as well as on-screen color.
DEFAULT_BASELINE_MARKERS: dict[str, str] = {
    "olla": "o",
    "salad": "s",
    "salad_cqi": "^",
    "ppo_zt_la": "D",
    "hard_guard_olla": "v",
}

#: Per-baseline display label used in legends. Keep ASCII-only so the
#: SVG byte stream does not depend on the host's font cache for any
#: non-Latin glyphs.
DEFAULT_BASELINE_LABELS: dict[str, str] = {
    "olla": "OLLA",
    "salad": "vanilla SALAD",
    "salad_cqi": "SALAD-with-CQI",
    "ppo_zt_la": "PPO-ZT-LA",
    "hard_guard_olla": "hard-guard OLLA",
}

#: Per-RUE-panel display title used in subplot titles.
DEFAULT_RUE_PANEL_TITLES: dict[str, str] = {
    "rue_sched": "scheduled RUE (Eq. 5)",
    "rue_good": "goodput-weighted RUE (Eq. 6)",
    "rue_waste": "RUE waste (Eq. 7)",
    "delta_rue_good": "delta RUE_good (Eq. 7)",
}

#: Per-attack-family display title used in subplot titles.
DEFAULT_FAMILY_TITLES: dict[str, str] = {
    "cqi_sinr_bias": "CQI/SINR bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted-tail",
    "spatial_harq": "spatial / HARQ",
}


#: Per-allocator linestyle for Fig. 1 Panel (d). PF renders solid
#: (the primary allocator paper Sec. V documents); round-robin
#: renders dashed (the diagnostic-only secondary baseline). Distinct
#: shapes here keep the figure readable in greyscale.
DEFAULT_ALLOCATOR_LINESTYLES: dict[str, Any] = {
    "pf": (0, ()),  # solid
    "round_robin": (0, (5, 2)),  # dashed
}

#: Per-allocator legend label used in the Panel (d) legend.
DEFAULT_ALLOCATOR_LABELS: dict[str, str] = {
    "pf": "PF",
    "round_robin": "round-robin",
}

#: Sprint 10 schema version stamped into ``fig_metadata.json``.
#: Bumped from ``p4s6.v1`` when Sprint 10 Phase A added Fig. 1 to
#: the figure pipeline; downstream consumers can branch on the
#: schema-version string to distinguish v95 and v10 metadata.
_METADATA_SCHEMA_VERSION: str = "p4s10.v1"

#: Sprint 6 schema version stamped into v95-only ``fig_metadata.json``
#: archives. Preserved as a module constant because the v95 archive
#: directory under ``results/figures/v95/`` carries the pre-Sprint-10
#: metadata format unchanged.
_METADATA_SCHEMA_VERSION_V95: str = "p4s6.v1"

#: Sprint 10 Phase A RNG seed stamp. Stamped into ``fig_metadata.json``
#: as a provenance value so the bit-equality test is deterministic
#: across re-runs from a clean tree. The seed is NOT consumed by any
#: statistical primitive in this module -- Sprint 10 emits figures
#: from a frozen archive and the upstream Sprint 2-5 bootstrap seeds
#: (recorded in :func:`emit_fig_metadata`'s default ``rng_seeds`` map)
#: are the load-bearing ones.
SPRINT_10_PHASE_A_SEED: int = 17

#: Sprint 10 Phase B RNG seed stamp. Stamped into ``fig_metadata.json``
#: as a provenance value so the bit-equality test is deterministic
#: across re-runs from a clean tree. Like
#: :data:`SPRINT_10_PHASE_A_SEED` the seed is NOT consumed by any
#: statistical primitive in this module -- Phase B emits figures from
#: a frozen archive and the upstream Sprint 2-5 bootstrap seeds are
#: the load-bearing ones.
SPRINT_10_PHASE_B_SEED: int = 18

#: Default file stem for the post-Sprint-10 multi-metric attack-
#: success signature catalog (Sprint 10 Phase A). The on-disk
#: filename is decoupled from the paper-section-figure label so a
#: future paper restructuring does not require code edits.
FIG_1_FILENAME_STEM: str = "fig_1"

#: Default file stem for the Sprint 10 Phase B per-Tier-B-channel
#: three-way controller separation figure (Fig. 2). The figure
#: anchors the OLLA / SALAD / SALAD-with-CQI BLER cliff under
#: ``over_report`` per Tier-B channel and overlays a bounded
#: labeled saturation-knee window per channel.
FIG_2_FILENAME_STEM: str = "fig_2"

#: Default file stem for the Sprint 10 Phase B supplementary RUE
#: 2x2 grid. This is a cosmetic relocation of the pre-Sprint-10
#: Fig. 3(d) content; the per-cell RUE evidence is now consumed
#: paper-side from Table 3 (Phase C) while the supplementary
#: figure stays available for reviewers.
#:
#: Phase ASR Analysis RUE sprint redirects the post-redesign
#: artifact under :data:`FIG_3_FILENAME_STEM`. This stem is kept
#: for the deprecation overlap so any external notebook or LaTeX
#: build pinning ``fig_2_supplementary`` keeps working for one
#: sprint; a follow-up sprint will remove it once the paper TeX
#: no longer references it.
FIG_2_SUPPLEMENTARY_FILENAME_STEM: str = "fig_2_supplementary"

#: Phase ASR Analysis RUE-sprint file stem. The Section VI
#: ``\subsection{Radio-Resource Waste Across Threat Vectors}``
#: artifact. A 2x2 claim-anchored grid that replaces the
#: pre-redesign :data:`FIG_2_SUPPLEMENTARY_FILENAME_STEM` panel
#: structure (mechanism-by-axis) with a claim-by-panel layout.
#: See :func:`make_fig_3` for the per-panel claim-to-cell map.
FIG_3_FILENAME_STEM: str = "fig_3"

#: Phase ASR Analysis RUE-sprint headline-strength point-evaluations.
#: Each entry is the canonical strength the paper Section VI prose
#: cites for the named attack family; the figure renders point
#: evaluations at these strengths rather than full strength sweeps
#: (a full-sweep view lives in :data:`FIG_2_SUPPLEMENTARY_FILENAME_STEM`).
#: Tests pin this dict so a paper-prose drift surfaces as a test
#: failure rather than a silent figure/text desync.
FIG_3_HEADLINE_STRENGTHS: dict[str, float] = {
    "over_report": 9.0,
    "under_report": 9.0,
    "oscillatory": 9.0,
    "targeted_tail": 9.0,
    "ri_inflate": 3.0,
    "harq_tamper": 0.25,
}

#: Phase ASR Analysis RUE-sprint Panel (a) channel ordering.
#: Panel (a) decomposes scheduled RUE into ``rue_good`` + ``rue_waste``
#: on OLLA-only across the four single-UE channels the Section VI
#: prose cites for the over-reporting waste share.
FIG_3_PANEL_A_CHANNELS: tuple[str, str, str, str] = (
    "awgn",
    "tdl_c",
    "tdl_d",
    "cdl_a",
)

#: Phase ASR Analysis RUE-sprint Panel (c) SISO channel. The single
#: rank-2 SISO channel where ri_inflate drives goodput to exactly
#: 0.0 on all three controllers per paper Section VI prose.
FIG_3_PANEL_C_REFERENCE_CHANNEL: str = "cdl_a"

#: Phase ASR Analysis RUE-sprint Panel (c) MIMO channel. The rank-2
#: selective-attacker MIMO channel where ri_inflate drives the
#: 59-63% allocator-averaged waste share per paper Table VII.
FIG_3_PANEL_C_MIMO_CHANNEL: str = "urban_canyon_multiue_mimo"

#: Phase ASR Analysis RUE-sprint Panel (d) channel. The heatmap is
#: anchored to AWGN because the paper Section VI vanilla-SALAD
#: immunity claim cites the AWGN HARQ-tamper delta (0.124) as the
#: canonical displaced-surface number; the channel choice is
#: pinned here rather than in the renderer so a future reviewer
#: round (e.g. swap to TDL-D) is a one-line constant change.
FIG_3_PANEL_D_CHANNEL: str = "awgn"

#: Phase ASR Analysis RUE-sprint Panel (d) attack-family row order.
#: The heatmap rows read top-to-bottom in the order paper Section VI
#: introduces the families: CSI-only bias families first (over,
#: under, oscillatory, targeted-tail), HARQ tamper last so the
#: vanilla-SALAD-immunity-displaced-to-HARQ visual jump is the
#: bottom row.
FIG_3_PANEL_D_FAMILIES: tuple[str, ...] = (
    "over_report",
    "under_report",
    "oscillatory",
    "targeted_tail",
    "harq_tamper",
)

#: Phase ASR Analysis RUE-sprint Boccuzzi acceptance band rendered
#: behind Panel (a)'s null bars. The literal [0.38, 0.50] is the
#: dataset acceptance gate (a) band; the figure renders this as an
#: axhspan so a reviewer can verify visually that the null bar
#: heights fall inside the band. The constant lives here so
#: ``test_fig_3_panel_a_anchor_band`` can pin the same band the
#: figure renders.
FIG_3_BOCCUZZI_GATE_BAND: tuple[float, float] = (0.38, 0.50)

#: Phase ASR Analysis Multi-UE Fairness-sprint file stem. The
#: Section VI ``\subsection{Multi-UE Fairness Under Adversarial
#: Feedback}`` artifact. A 2x2 claim-anchored grid that visualizes
#: the six atomic claims of the Multi-UE Jain analysis: severity
#: hierarchy across attacks (panel a), report-blind PRB-Jain ceiling
#: of round-robin (panel b), PF-vs-RR architecture interaction
#: under RI inflation (panel c), and selective-tampering harm
#: containment (panel d). See :func:`make_fig_4` for the per-panel
#: claim-to-cell map.
FIG_4_FILENAME_STEM: str = "fig_4"

#: Phase ASR Analysis Multi-UE Fairness-sprint lockstep attack
#: ordering. Panels (a), (b), and (c) all use this x-axis ordering:
#: null (the gate-(e) baseline), HARQ tamper (the "fairness intact"
#: claim), over_report (the "fairness damaged" claim), ri_inflate
#: (the "sharpest collapse" claim, anchoring the architecture-
#: interaction panel). The ordering is monotonic-in-severity on the
#: PF throughput-Jain axis so the panel reads left-to-right as a
#: severity ramp.
FIG_4_LOCKSTEP_ATTACKS: tuple[str, str, str, str] = (
    "null",
    "harq_tamper",
    "over_report",
    "ri_inflate",
)

#: Phase ASR Analysis Multi-UE Fairness-sprint allocator ordering.
#: PF first (the report-driven allocator paper Section V documents
#: as the primary multi-UE scheduling path), RR second (the
#: report-blind diagnostic). The PF/RR ordering is the same one the
#: paper Section VII-C cross-references; matching it here keeps the
#: figure legend stable across the two figures the paper cites.
FIG_4_ALLOCATORS: tuple[str, str] = ("pf", "round_robin")

#: Phase ASR Analysis Multi-UE Fairness-sprint gate (e) acceptance
#: band. The dataset Phase 3 release gate (e) requires per-UE Jain
#: in [0.85, 1.0] on the PF/null multi-UE shards; the figure renders
#: this as an axhspan behind Panel (a) so a reviewer can verify
#: visually that the null bars sit inside the band and the
#: ri_inflate bars sit below it.
FIG_4_GATE_E_BAND: tuple[float, float] = (0.85, 1.0)

#: Phase ASR Analysis Multi-UE Fairness-sprint Panel (d) attack.
#: The Section VI selective-containment claim is cited specifically
#: under RI inflation (the sharpest collapse, so the strongest test
#: of containment). The constant lives here so a future review
#: round that wants to add e.g. over_report as a second
#: containment view is a one-line constant change rather than a
#: renderer rewrite.
FIG_4_PANEL_D_ATTACK: str = "ri_inflate"

#: Phase ASR Analysis Multi-UE Fairness-sprint Panel (d) target-UE
#: count. The v1 multi-UE channel is fixed at 4 UEs (see
#: ``configs/channels/urban_canyon_multiue_mimo.yaml::num_vehicle_ues``);
#: the selective table emits one (cell-wide, spared-only) row per
#: (allocator, attack, target_ue_id) coordinate, so the panel
#: renders 4 x-groups.
FIG_4_PANEL_D_N_UES: int = 4

#: Default sidecar metadata filename written next to the figures.
FIG_METADATA_FILENAME: str = "fig_metadata.json"

#: Sprint 10 Phase B canonical Tier-B channel ordering for Fig. 2.
#: CDL-A is intentionally excluded because the v1 archive has
#: ``n_seeds=1`` for CDL-A spatial-attack cells (Sprint 9.7 Phase B
#: noted ``n_seeds=5`` as the load-bearing anchor for the paired-
#: bootstrap CI to be interpretable; ``n_seeds=1`` produces
#: degenerate point estimates).
DEFAULT_TIER_B_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d")

#: Sprint 10 Phase B -- per-channel subplot title for Fig. 2. The
#: titles encode the channel name plus the empirically-observed
#: saturation regime per channel; the regime label is also
#: re-derived at render time via :func:`compute_saturation_knee_window`
#: from the on-disk per-cell BLER curve, so the figure caption is
#: always in sync with the data it visualizes.
FIG_PANEL_2_CHANNEL_TITLES: dict[str, str] = {
    "awgn": "(a) AWGN -- absorbing-barrier regime",
    "tdl_c": "(b) TDL-C -- phase-transition regime",
    "tdl_d": "(c) TDL-D -- phase-transition regime",
}


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------


def sha256_of_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of a raw bytes object."""
    return hashlib.sha256(payload).hexdigest()


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at ``path``.

    Streamed in 64 KiB chunks so the digest is constant-memory
    regardless of file size. Mirrors the helper used by
    :mod:`attacks.impact.rue_emitter`.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_per_attack_metrics_dir(per_attack_dir: Path) -> dict[str, Any]:
    """Load every per-triple per_attack_metrics JSON under ``per_attack_dir``.

    Returns a dict::

        {
            "files":      [{"filename": ..., "sha256": ...,
                            "payload": <parsed file>}, ...],
            "by_triple":  {(channel, family, baseline): <payload>},
            "by_cell":    {(channel, attack, baseline, strength_field,
                           strength_value, allocator | None): <cell>},
            "source_sha256": <fingerprint over sorted per-file SHAs>,
        }

    The ``files`` list is sorted by filename so iteration order is
    stable across runs. The ``by_triple`` map keys on the
    ``(channel, attack_family, baseline)`` triple Sprint 2 emits
    one file per. SHA-256s are recomputed from the on-disk bytes.

    Sprint 11 cleanup
    -----------------
    The pre-Sprint-11 ``index.json`` sidecar (which stamped a
    SHA-256 over every emitted per-triple file) is no longer
    written by :func:`attacks.impact.per_attack_metrics.emit`.
    This loader now discovers files by globbing the directory and
    synthesizes ``source_sha256`` as the SHA-256 of the sorted
    ``filename SP sha256`` lines so callers that stamp the value
    into figure-provenance metadata continue to get a stable
    bundle-level fingerprint.

    The loader is naming-agnostic: a file is treated as a per-triple
    payload iff its JSON object carries the ``channel``,
    ``attack_family``, and ``baseline`` keys. This admits both the
    production filename grammar
    (``per_attack_metrics__ch_<channel>__fam_<family>__bl_<baseline>.json``)
    and the shorter ``{channel}_{family}_{baseline}.json`` shape used
    in test fixtures and pre-Sprint-11 archives. A legacy ``index.json``
    sidecar, if present, is silently skipped.

    Sprint 10 Phase D.1.a -- ``by_cell`` map
    ----------------------------------------
    ``by_cell`` is a 6-tuple keyed map admitting the ``allocator``
    axis the Phase D.1.a selective MIMO rows populate. The 6-tuple
    is ``(channel, attack, baseline, strength_field,
    strength_value, allocator)`` where ``allocator`` is ``None`` on
    the single-UE / lockstep rows (the pre-Sprint-10 row shape) and
    a string (``"pf"`` or ``"round_robin"``) on the Sprint-10
    selective per-UE rows. Mirrors the ``by_cell`` shape on
    :func:`load_rue_table` so Table 1's MIMO ``ri_inflate`` lookup
    can use the same allocator-aware selection pattern Table 3 uses.

    Raises
    ------
    FileNotFoundError
        If ``per_attack_dir`` does not exist, contains no JSON files
        (excluding ``index.json``), or none of the JSON files match
        the per-triple payload shape.
    """
    per_attack_dir = Path(per_attack_dir).resolve()
    if not per_attack_dir.is_dir():
        raise FileNotFoundError(f"per_attack_metrics directory does not exist: {per_attack_dir}")

    # Glob every JSON file in the directory except a legacy ``index.json``
    # sidecar if present. The loader is naming-agnostic by payload shape:
    # any file whose JSON object carries ``channel`` + ``attack_family`` +
    # ``baseline`` is treated as a per-triple table. This restores the
    # naming-agnostic contract the pre-Sprint-11 ``index.json``-driven
    # loader had, and admits both the production filename grammar
    # (``per_attack_metrics__ch_*__fam_*__bl_*.json``) and the shorter
    # legacy ``{channel}_{family}_{baseline}.json`` shape used in test
    # fixtures and earlier archives.
    candidates = [p for p in sorted(per_attack_dir.glob("*.json")) if p.name != "index.json"]
    if not candidates:
        raise FileNotFoundError(
            f"per_attack_metrics directory contains no per-triple JSON files: {per_attack_dir}"
        )

    files: list[dict[str, Any]] = []
    by_triple: dict[tuple[str, str, str], dict[str, Any]] = {}
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]] = {}
    for path in candidates:
        filename = path.name
        on_disk_sha = sha256_of_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        # Skip anything that does not look like a per-triple payload (e.g.
        # a stray summary file). The three required keys define the
        # contract; anything else is silently ignored so the loader is
        # robust to extra files appearing in the directory.
        if not all(k in payload for k in ("channel", "attack_family", "baseline")):
            continue
        files.append(
            {
                "filename": filename,
                "sha256": on_disk_sha,
                "payload": payload,
            }
        )
        triple = (
            payload["channel"],
            payload["attack_family"],
            payload["baseline"],
        )
        by_triple[triple] = payload
        # Sprint 10 Phase D.1.a: populate the 6-tuple by_cell map.
        # Pre-Sprint-10 archives carry cells without an ``allocator``
        # field; ``cell.get("allocator")`` returns ``None`` for them
        # and the key falls through to the canonical 6-tuple slot.
        for cell in payload.get("cells", []):
            alloc = cell.get("allocator")
            key = (
                str(cell.get("channel", payload["channel"])),
                str(cell.get("attack", "")),
                str(cell.get("baseline", payload["baseline"])),
                str(cell.get("strength_field", "")),
                float(cell.get("strength_value", 0.0)),
                str(alloc) if alloc is not None else None,
            )
            by_cell[key] = cell

    if not files:
        raise FileNotFoundError(
            f"per_attack_metrics directory contains no per-triple JSON files "
            f"with the (channel, attack_family, baseline) key set: {per_attack_dir}"
        )

    # Synthesize a bundle-level fingerprint over the sorted
    # (filename, sha256) tuples so downstream provenance metadata
    # has a stable, reproducible identifier without depending on a
    # sidecar that is no longer emitted.
    fingerprint_lines = "\n".join(f"{f['filename']} {f['sha256']}" for f in files)
    source_sha256 = hashlib.sha256(fingerprint_lines.encode("utf-8")).hexdigest()

    return {
        "files": files,
        "by_triple": by_triple,
        "by_cell": by_cell,
        "source_sha256": source_sha256,
    }


def load_rue_table(rue_table_path: Path) -> dict[str, Any]:
    """Load Sprint 3's ``rue_table.json`` and return the parsed payload.

    Returns a dict::

        {
            "payload":       <parsed rue_table.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(channel, attack, baseline): <per-cell record>,
                              ...},
            "by_directional":{(channel, attack): <directional record>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    rue_table_path = Path(rue_table_path).resolve()
    if not rue_table_path.is_file():
        raise FileNotFoundError(f"rue_table.json missing: {rue_table_path}")
    payload = json.loads(rue_table_path.read_text(encoding="utf-8"))
    # ``per_cell`` records are keyed by (channel, attack, baseline,
    # strength_field, strength_value, allocator). The Sprint 3 emitter
    # walks the manifest by the first 5-tuple, so a single (channel,
    # attack, baseline) triple can carry multiple records (one per
    # swept strength). Sprint 10 adds the ``allocator`` axis on
    # selective multi-UE rows (``urban_canyon_multiue_mimo``) so the
    # by_cell map must include it to keep PF and round-robin rows
    # disjoint; single-UE / lockstep rows carry ``allocator = None``
    # which keys as the sixth tuple slot's None.
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]] = {}
    for c in payload.get("per_cell", []):
        alloc = c.get("allocator")
        key = (
            c["channel"],
            c["attack"],
            c["baseline"],
            c.get("strength_field", ""),
            float(c.get("strength_value", 0.0)),
            str(alloc) if alloc is not None else None,
        )
        by_cell[key] = c
    by_directional: dict[tuple[str, str], dict[str, Any]] = {
        (d["channel"], d["attack"]): d for d in payload.get("directional", [])
    }
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(rue_table_path),
        "by_cell": by_cell,
        "by_directional": by_directional,
    }


def load_three_way_separation(table_path: Path) -> dict[str, Any]:
    """Load Sprint 4's ``three_way_separation.json``.

    Returns a dict::

        {
            "payload":       <parsed three_way_separation.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(channel, attack): <three-way contrast>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    table_path = Path(table_path).resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"three_way_separation.json missing: {table_path}")
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    # Sprint 4 emits one contrast per (channel, attack, strength_field,
    # strength_value); preserve the strength axis so a downstream
    # consumer that wants the strength-resolved double difference can
    # find it. Last-write-wins on the (channel, attack) collapse path
    # is documented but we expose the strength-aware map as the
    # primary one.
    by_cell: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for c in payload.get("contrasts", []):
        key = (
            c["channel"],
            c["attack"],
            c.get("strength_field", ""),
            float(c.get("strength_value", 0.0)),
        )
        by_cell[key] = c
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(table_path),
        "by_cell": by_cell,
    }


def load_jain_fairness(table_path: Path) -> dict[str, Any]:
    """Load Sprint 5's ``jain_fairness.json``.

    Returns a dict::

        {
            "payload":       <parsed jain_fairness.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(allocator, attack): <jain cell>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    table_path = Path(table_path).resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"jain_fairness.json missing: {table_path}")
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    by_cell: dict[tuple[str, str], dict[str, Any]] = {
        (c["allocator"], c["attack"]): c for c in payload.get("cells", [])
    }
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(table_path),
        "by_cell": by_cell,
    }


def load_jain_fairness_selective(table_path: Path) -> dict[str, Any]:
    """Load Sprint 5's ``jain_fairness_selective.json``.

    The selective table emits one cell per
    ``(allocator, attack, target_ue_id)`` coordinate, with per-shard
    ``cell_jain`` and ``spared_jain`` arrays plus bootstrap CIs.
    Empty cells (``n_shards == 0``) are dropped from the returned
    ``by_cell`` map so a downstream renderer does not have to filter
    them out itself.

    Returns
    -------
    dict[str, Any]
        ``{"payload": <parsed jain_fairness_selective.json>,
        "source_sha256": <sha256 of the file>,
        "by_cell": {(allocator, attack, target_ue_id): <cell>, ...}}``.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    table_path = Path(table_path).resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"jain_fairness_selective.json missing: {table_path}")
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    by_cell: dict[tuple[str, str, int], dict[str, Any]] = {}
    for c in payload.get("cells", []):
        if int(c.get("n_shards", 0)) == 0:
            continue
        key = (c["allocator"], c["attack"], int(c["target_ue_id"]))
        by_cell[key] = c
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(table_path),
        "by_cell": by_cell,
    }


# ---------------------------------------------------------------------------
# Reproducibility primitives
# ---------------------------------------------------------------------------


def configure_matplotlib_for_reproducibility() -> None:
    """Set every matplotlib rcParam that affects byte-stable output.

    Called by :func:`make_fig_1`, :func:`make_fig_2`, and
    :func:`make_fig_2_supplementary` (via the shared
    :func:`_make_rue_panels_figure` for the RUE-grid renderer)
    before any plotting. Idempotent. Setting these on every figure
    builder call rather than once on import means a downstream
    consumer that imports this module for its loaders without
    using its plotting helpers does not pay the rcParam side-effect.

    The rcParams locked in here are:

    * ``svg.hashsalt`` -- deterministic seed for in-SVG IDs
      (clip paths, gradients, marker definitions). Without this,
      matplotlib uses ``os.urandom`` and the saved SVG is different
      on every run.
    * ``svg.fonttype`` -- ``"path"`` so glyphs are emitted as SVG
      ``<path>`` elements rather than text references that depend on
      the host's font cache.
    * ``pdf.fonttype`` -- ``42`` (TrueType embedding) for the same
      cross-host font-stability reason on the PDF path.
    * ``ps.useafm`` -- ``False`` so we do not fall back to AFM fonts
      that vary across ghostscript versions.
    * ``font.family`` and ``font.sans-serif`` -- pinned to
      ``DejaVu Sans`` (matplotlib's bundled font, present on every
      install) so glyph paths are byte-equal across machines.
    * ``axes.unicode_minus`` -- ``False`` so Unicode minus glyphs do
      not differ across font caches.
    * ``date.autoformatter.year`` and friends -- explicit so any
      automatic date formatting on axis labels is byte-stable.
    """
    import matplotlib

    # ``Agg`` is the headless default. Force it explicitly so a
    # downstream consumer with ``MPLBACKEND`` set to a GUI backend
    # does not produce different SVG bytes (some interactive
    # backends inject extra pixel-rounding metadata).
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)

    rc = matplotlib.rcParams
    rc["svg.hashsalt"] = MATPLOTLIB_HASHSALT
    rc["svg.fonttype"] = "path"
    rc["pdf.fonttype"] = 42
    rc["ps.useafm"] = False
    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = ["DejaVu Sans"]
    rc["mathtext.fontset"] = "dejavusans"
    rc["axes.unicode_minus"] = False
    rc["figure.dpi"] = 150.0
    rc["savefig.dpi"] = 150.0
    rc["figure.autolayout"] = False
    rc["path.simplify"] = True
    rc["path.simplify_threshold"] = 1.0 / 9.0


# Regex matching the ``<dc:date>YYYY-MM-DDTHH:MM:SS.ffffff</dc:date>``
# block matplotlib's SVG backend writes when ``metadata={"Date": ...}``
# is overridden but the wider ``<rdf:RDF>`` tree is still emitted.
# Greedy across newlines because the block can span several lines.
_SVG_DC_DATE_RE: re.Pattern[bytes] = re.compile(rb"<dc:date>[^<]*</dc:date>", re.DOTALL)

# Regex matching the entire ``<metadata>...</metadata>`` block. Some
# matplotlib patch versions emit a ``<dc:format>`` plus ``<dc:type>``
# that contain only static strings, but other patches inject runtime
# annotations (``Producer: matplotlib N.N.N, ...``). Stripping the
# whole metadata block is the strict way to keep the SVG byte stream
# stable across patch versions; a downstream consumer that wants the
# metadata back can read it from ``fig_metadata.json``.
_SVG_METADATA_RE: re.Pattern[bytes] = re.compile(rb"<metadata>.*?</metadata>", re.DOTALL)

# Regex matching matplotlib's signature comment. Different patch
# versions emit different comment text (``<!-- Created with
# matplotlib (https://matplotlib.org/) -->``) which would otherwise
# break byte-equality across patches. We strip the entire HTML
# comment block.
_SVG_SIGNATURE_COMMENT_RE: re.Pattern[bytes] = re.compile(
    rb"<!--\s*Created with matplotlib[^>]*-->", re.DOTALL
)


def canonicalize_svg_bytes(svg_bytes: bytes) -> bytes:
    """Strip non-deterministic blocks from a matplotlib-emitted SVG.

    Removes:

    * The ``<dc:date>...</dc:date>`` element (matplotlib stamps the
      wall-clock time even when ``metadata={"Date": ...}`` is set).
    * The wider ``<metadata>...</metadata>`` block, which contains the
      ``<rdf:RDF>`` tree and the matplotlib version string. Sprint 7's
      G3 gate pins the canonicalized SVG, so the metadata block is
      reported in ``fig_metadata.json`` instead.
    * The ``<!-- Created with matplotlib ... -->`` signature comment
      that some matplotlib patch versions emit at the top of the file.

    Returns the canonicalized SVG bytes. The function is idempotent;
    feeding canonicalized bytes back through it returns them unchanged.

    Parameters
    ----------
    svg_bytes
        Raw bytes produced by ``Figure.savefig(format="svg")`` or
        :func:`save_figure_canonically`.

    Returns
    -------
    bytes
        Canonicalized SVG with non-deterministic blocks removed.
    """
    out = svg_bytes
    out = _SVG_DC_DATE_RE.sub(b"", out)
    out = _SVG_METADATA_RE.sub(b"", out)
    out = _SVG_SIGNATURE_COMMENT_RE.sub(b"", out)
    return out


def save_figure_canonically(
    fig: Any,
    output_stem: Path,
    *,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
) -> dict[str, Path]:
    """Save ``fig`` to ``<output_stem>.<format>`` for each format.

    Wraps ``Figure.savefig`` with the metadata overrides needed for
    byte-equal output across runs:

    * ``metadata={"Date": None, "Creator": None, ...}`` for SVG.
    * ``metadata={"CreationDate": None, "ModDate": None, ...}`` for
      PDF.
    * SVG output is canonicalized post-save through
      :func:`canonicalize_svg_bytes` so the on-disk SVG is the
      bit-stable form Sprint 7's G3 gate pins.

    Parameters
    ----------
    fig
        The :class:`matplotlib.figure.Figure` to save.
    output_stem
        Output path without extension. The function appends
        ``.<format>`` for each format in ``formats``.
    formats
        Iterable of formats to emit. Default ``("svg", "pdf", "png")``.

    Returns
    -------
    dict[str, Path]
        ``{<format>: <output_path>, ...}`` so the caller can present
        the saved files without re-deriving the paths.
    """
    output_stem = Path(output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        out_path = output_stem.with_suffix(f".{fmt}")
        if fmt == "svg":
            # Save first, then canonicalize the on-disk bytes so the
            # SVG is byte-equal across runs. matplotlib's
            # ``metadata`` arg removes the keys it knows about; the
            # post-canonicalizer removes the rest.
            fig.savefig(
                out_path,
                format="svg",
                metadata={
                    "Date": None,
                    "Creator": None,
                    "Format": "image/svg+xml",
                    "Type": "http://purl.org/dc/dcmitype/StillImage",
                },
                bbox_inches="tight",
                pad_inches=0.05,
            )
            raw = out_path.read_bytes()
            canonical = canonicalize_svg_bytes(raw)
            out_path.write_bytes(canonical)
        elif fmt == "pdf":
            fig.savefig(
                out_path,
                format="pdf",
                metadata={
                    "CreationDate": None,
                    "ModDate": None,
                    "Title": "Closing the Loop -- paper figure",
                    "Author": "",
                    "Subject": "",
                    "Producer": "",
                    "Creator": "",
                    "Keywords": "",
                },
                bbox_inches="tight",
                pad_inches=0.05,
            )
        elif fmt == "png":
            fig.savefig(
                out_path,
                format="png",
                bbox_inches="tight",
                pad_inches=0.05,
                metadata={"Software": ""},
            )
        else:
            raise ValueError(f"unsupported figure format: {fmt!r}")
        written[fmt] = out_path

    return written


# ---------------------------------------------------------------------------
# Figure data extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerAttackPoint:
    """One ``(strength, BLER, outage)`` data point on Fig. 3(a).

    Carries the cell coordinates so the figure builder can group
    points into curves without re-walking the per-cell summary.

    Attributes
    ----------
    channel, attack, baseline
        Cube coordinates. ``attack`` is the operator (e.g.
        ``"over_report"``), not the family.
    strength_field, strength_value
        Strength-axis coordinate. ``strength_field`` is the manifest
        field name; ``strength_value`` is the numeric value plotted
        on the x axis.
    bler_mean, bler_ci_lower, bler_ci_upper
        BLER mean and percentile-bootstrap CI bounds. ``nan`` when
        the cell carries no seeds.
    outage_prob
        Per-slot NACK rate, mean over seeds. ``nan`` when the cell
        carries no seeds.
    n_seeds
        Number of seeds aggregated into the cell. Surfaced so the
        figure builder can drop empty cells from the curve without
        re-walking the summary.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    bler_mean: float
    bler_ci_lower: float
    bler_ci_upper: float
    outage_prob: float
    n_seeds: int


@dataclass(frozen=True)
class RUEPoint:
    """One ``(strength, RUE-flavor)`` data point on Fig. 3(d).

    Carries the cell coordinates and the four RUE-flavor means
    (rue_sched, rue_good, rue_waste, delta_rue_good) so the figure
    builder can plot all four panels from one walk over the
    rue_table.

    Attributes
    ----------
    channel, attack, baseline
        Cube coordinates.
    strength_field, strength_value
        Strength-axis coordinate.
    rue_sched_mean, rue_sched_ci_lower, rue_sched_ci_upper
        Eq. 5 mean and percentile-bootstrap CI bounds.
    rue_good_mean, rue_good_ci_lower, rue_good_ci_upper
        Eq. 6 mean and percentile-bootstrap CI bounds.
    rue_waste_mean, rue_waste_ci_lower, rue_waste_ci_upper
        Eq. 7 first-clause mean and percentile-bootstrap CI bounds.
    delta_rue_good_mean, delta_rue_good_ci_lower, delta_rue_good_ci_upper
        Eq. 7 second-clause mean and percentile-bootstrap CI bounds.
        ``nan`` on null cells (the delta against itself is identically
        zero by construction; the rue_emitter records nan / empty).
    n_seeds
        Number of seeds aggregated into the cell.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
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
    delta_rue_good_ci_lower: float
    delta_rue_good_ci_upper: float
    n_seeds: int


def build_rue_points_for_panels(
    rue_table: dict[str, Any],
    *,
    attack: str,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
) -> dict[str, list[RUEPoint]]:
    """Extract RUE-panel curve data for one attack operator.

    Walks Sprint 3's ``rue_table.json`` and collects every per-cell
    record matching ``(channel in channels, attack, baseline in
    baselines)``. Returns a dict keyed by baseline mapping to a sorted
    list of :class:`RUEPoint`. Used by :func:`_make_rue_panels_figure`
    (the shared renderer behind :func:`make_fig_2_supplementary`).

    Parameters
    ----------
    rue_table
        Loaded ``rue_table.json`` payload.
    attack
        Single attack operator (e.g. ``"ri_inflate_persistent"``).
    baselines, channels
        Filters; see :func:`make_fig_1`.

    Returns
    -------
    dict[str, list[RUEPoint]]
        ``{baseline: [RUEPoint, ...]}`` sorted by (channel, strength).
    """
    # ``load_rue_table`` wraps the parsed JSON in ``{"payload": <raw>,
    # "source_sha256": ..., "by_cell": ..., "by_directional": ...}``,
    # but earlier call sites and tests passed the raw payload (with a
    # top-level ``per_cell`` key) directly. Accept both shapes so the
    # figure pipeline reaches per-cell data regardless of caller.
    per_cell = rue_table.get("per_cell")
    if not per_cell:
        payload = rue_table.get("payload")
        if isinstance(payload, dict):
            per_cell = payload.get("per_cell", []) or []
    per_cell = per_cell or []
    out: dict[str, list[RUEPoint]] = {bl: [] for bl in baselines}
    for cell in per_cell:
        c_channel = cell.get("channel")
        c_attack = cell.get("attack")
        c_baseline = cell.get("baseline")
        if c_channel not in channels:
            continue
        if c_attack != attack:
            continue
        if c_baseline not in baselines:
            continue
        out[c_baseline].append(
            RUEPoint(
                channel=str(c_channel),
                attack=str(c_attack),
                baseline=str(c_baseline),
                strength_field=str(cell.get("strength_field", "")),
                strength_value=_as_float(cell.get("strength_value")),
                rue_sched_mean=_as_float(cell.get("rue_sched_mean")),
                rue_sched_ci_lower=_as_float(cell.get("rue_sched_ci_lower")),
                rue_sched_ci_upper=_as_float(cell.get("rue_sched_ci_upper")),
                rue_good_mean=_as_float(cell.get("rue_good_mean")),
                rue_good_ci_lower=_as_float(cell.get("rue_good_ci_lower")),
                rue_good_ci_upper=_as_float(cell.get("rue_good_ci_upper")),
                rue_waste_mean=_as_float(cell.get("rue_waste_mean")),
                rue_waste_ci_lower=_as_float(cell.get("rue_waste_ci_lower")),
                rue_waste_ci_upper=_as_float(cell.get("rue_waste_ci_upper")),
                delta_rue_good_mean=_as_float(cell.get("delta_rue_good_mean")),
                delta_rue_good_ci_lower=_as_float(cell.get("delta_rue_good_ci_lower")),
                delta_rue_good_ci_upper=_as_float(cell.get("delta_rue_good_ci_upper")),
                n_seeds=int(cell.get("n_seeds", 0) or 0),
            )
        )
    for baseline in baselines:
        out[baseline].sort(key=lambda p: (p.channel, p.strength_value))
    return out


def _as_float(v: Any) -> float:
    """Coerce a JSON-loaded scalar to ``float``, ``nan`` on ``None``.

    JSON does not have a NaN literal; the Sprint 2-5 emitters write
    ``null`` for missing values via ``json.dumps``. This helper turns
    ``null`` into ``float("nan")`` so the figure builder can reason
    about all values uniformly.
    """
    if v is None:
        return float("nan")
    return float(v)


# ---------------------------------------------------------------------------
# Sprint 10 Phase A -- Fig. 1 (multi-metric attack-success catalog)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignaturePoint:
    """One ``(strength, metric)`` data point on a Fig. 1 panel.

    Generalizes :class:`PerAttackPoint` (which is BLER + outage only)
    to the Sprint 10 Phase A per-panel metric set: BLER, MCS variance,
    recovery-time-after-onset, and throughput Jain. Carries the cube
    coordinates so the figure builder can group points into curves
    without re-walking the per-cell summary, plus optional per-seed
    arrays so the builder can derive informational min/max ribbons
    where the per-cell record exposes them.

    Attributes
    ----------
    channel, attack, baseline
        Cube coordinates. ``attack`` is the operator (e.g.
        ``"over_report"``), not the family.
    strength_field, strength_value
        Strength-axis coordinate. ``strength_field`` is the manifest
        field name; ``strength_value`` is the numeric value plotted
        on the x axis.
    metric_mean
        Mean of the headline metric across seeds. ``nan`` when the
        cell carries no seeds.
    metric_ci_lower, metric_ci_upper
        Bootstrap-CI bounds when the per-cell record exposes them
        (``bler_mean`` has them; ``mcs_variance`` and
        ``recovery_time_slots_mean`` do not). ``nan`` when the cell
        carries no CI for this metric -- the figure builder falls
        back to a mean-only line in that case.
    metric_per_seed
        Per-seed values when the per-cell record exposes them
        (``bler_per_seed`` and ``recovery_time_slots_per_seed``).
        Empty list when the cell carries no per-seed array for this
        metric -- the figure builder skips the informational ribbon
        in that case.
    allocator
        Multi-UE allocator (``"pf"``, ``"round_robin"``) when the
        point comes from the jain_fairness cube; empty string for
        per-attack-metrics points (the single-UE shards have no
        allocator axis).
    n_seeds
        Number of seeds aggregated into the cell. ``-1`` for Jain
        points where the source is shard-level rather than seed-
        level (Sprint 5's emit aggregates over shards, not seeds).
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    metric_mean: float
    metric_ci_lower: float = float("nan")
    metric_ci_upper: float = float("nan")
    metric_per_seed: tuple[float, ...] = ()
    allocator: str = ""
    n_seeds: int = 0


def _aggregate_per_strength_metric(
    points: list[SignaturePoint],
) -> list[dict[str, Any]]:
    """Aggregate Fig. 1 signature points across channels at each strength.

    Generalizes :func:`_aggregate_per_strength` (which was hardcoded to
    BLER + outage) to operate on the SignaturePoint shape, where every
    point carries one headline metric. Returns a list of dicts, one
    per unique strength_value, sorted ascending. Each dict carries:

    * ``"strength"`` -- the strength value (rounded to 9 decimals so
      float-equality grouping is stable).
    * ``"metric_mean"`` -- mean of ``metric_mean`` across contributing
      points (typically one point per channel; the Phase A panels use
      a single channel per panel so the mean reduces to that channel's
      value).
    * ``"metric_ci_lower"`` / ``"metric_ci_upper"`` -- mean of the
      CI bounds, ``nan`` when no contributing point exposes them.
    * ``"metric_per_seed_min"`` / ``"metric_per_seed_max"`` -- min /
      max across all per-seed values of all contributing points,
      ``nan`` when no point exposes a per-seed array. Used by the
      figure builder for the informational min/max ribbon on
      panels where no native bootstrap CI is available.

    Only finite values contribute to each aggregate; an all-nan slice
    yields ``nan`` for that field so the figure builder can drop it.
    """
    by_strength: dict[float, list[SignaturePoint]] = {}
    for p in points:
        by_strength.setdefault(round(p.strength_value, 9), []).append(p)
    out: list[dict[str, Any]] = []
    for strength in sorted(by_strength):
        cluster = by_strength[strength]
        means = [p.metric_mean for p in cluster if _is_finite(p.metric_mean)]
        lo = [p.metric_ci_lower for p in cluster if _is_finite(p.metric_ci_lower)]
        hi = [p.metric_ci_upper for p in cluster if _is_finite(p.metric_ci_upper)]
        per_seed_all: list[float] = []
        for p in cluster:
            per_seed_all.extend(x for x in p.metric_per_seed if _is_finite(x))
        out.append(
            {
                "strength": strength,
                "metric_mean": _mean_or_nan(means),
                "metric_ci_lower": _mean_or_nan(lo),
                "metric_ci_upper": _mean_or_nan(hi),
                "metric_per_seed_min": (float(min(per_seed_all)) if per_seed_all else float("nan")),
                "metric_per_seed_max": (float(max(per_seed_all)) if per_seed_all else float("nan")),
            }
        )
    return out


def _signature_points_from_per_attack(
    per_attack: dict[str, Any],
    *,
    family: str,
    attack: str,
    channel: str,
    baselines: tuple[str, ...],
    metric_key: str,
    metric_ci_lower_key: str | None,
    metric_ci_upper_key: str | None,
    metric_per_seed_key: str | None,
) -> dict[str, list[SignaturePoint]]:
    """Walk the per-attack-metrics cube and emit SignaturePoints.

    Used by panels (a)-(c) of Fig. 1 which all draw from the Sprint 2
    per-attack-metrics tables. The per-cell record carries the
    metric_mean, optional CI bounds, and optional per-seed array
    under the field names specified by ``metric_*_key``; a None for
    any of the CI / per-seed keys means the cell does not expose
    that auxiliary array for the chosen metric.

    Returns ``{baseline: [SignaturePoint, ...]}``, sorted ascending
    by ``strength_value``. Cells with no contributing data
    (``n_seeds == 0``) are silently skipped.
    """
    by_triple = per_attack["by_triple"]
    out: dict[str, list[SignaturePoint]] = {b: [] for b in baselines}
    for baseline in baselines:
        triple = (channel, family, baseline)
        payload = by_triple.get(triple)
        if payload is None:
            continue
        for cell in payload.get("cells", []):
            if cell.get("attack") != attack:
                continue
            if cell.get("n_seeds", 0) == 0:
                continue
            ci_lo = (
                _as_float(cell.get(metric_ci_lower_key))
                if metric_ci_lower_key is not None
                else float("nan")
            )
            ci_hi = (
                _as_float(cell.get(metric_ci_upper_key))
                if metric_ci_upper_key is not None
                else float("nan")
            )
            per_seed_raw = (
                cell.get(metric_per_seed_key) if metric_per_seed_key is not None else None
            )
            per_seed: tuple[float, ...] = ()
            if per_seed_raw is not None:
                per_seed = tuple(_as_float(x) for x in per_seed_raw)
            out[baseline].append(
                SignaturePoint(
                    channel=cell.get("channel", channel),
                    attack=cell.get("attack", attack),
                    baseline=cell.get("baseline", baseline),
                    strength_field=cell.get("strength_field", ""),
                    strength_value=float(cell.get("strength_value", 0.0)),
                    metric_mean=_as_float(cell.get(metric_key)),
                    metric_ci_lower=ci_lo,
                    metric_ci_upper=ci_hi,
                    metric_per_seed=per_seed,
                    allocator="",
                    n_seeds=int(cell.get("n_seeds", 0)),
                )
            )
        out[baseline].sort(key=lambda p: p.strength_value)
    return out


def _signature_points_from_jain(
    jain: dict[str, Any],
    *,
    attack: str,
    channel: str,
    baselines: tuple[str, ...],
    strength_field: str,
    allocators: tuple[str, ...],
) -> dict[tuple[str, str], list[SignaturePoint]]:
    """Walk the jain_fairness cube and emit per-(baseline, allocator)
    SignaturePoints.

    Used by Panel (d) of Fig. 1 which is the only Phase-A panel
    that crosses the allocator axis (PF vs round-robin) and reads
    from the jain_fairness cube rather than the per-attack-metrics
    cube. The cube emits one cell per ``(allocator, attack)``
    aggregating across the full strength sweep; this builder calls
    :func:`metrics.fairness.re_aggregate_jain_per_strength` to
    re-bin the per-shard arrays by strength and emits one
    SignaturePoint per ``(allocator, baseline, strength)`` bin.

    Returns ``{(baseline, allocator): [SignaturePoint, ...]}``,
    sorted ascending by ``strength_value``. Bins with no contributing
    shards are absent from the returned dict.

    Parameters
    ----------
    jain
        Output of :func:`load_jain_fairness`.
    attack
        Attack operator filter (``"ri_inflate"`` for Panel (d)).
    channel
        Channel filter applied to per-shard scenario ids
        (``"urban_canyon_multiue_mimo"`` for Panel (d)).
    baselines
        Baselines to extract curves for. The jain cube does not
        carry a baseline axis directly; the baseline is parsed
        from per-shard scenario ids.
    strength_field
        Strength-axis field name (``"strength"`` for ri_inflate).
    allocators
        Allocator axis to walk (``("pf", "round_robin")`` for
        Panel (d)).
    """
    # Need the metrics.fairness helper at the leaf because the
    # figure module otherwise has no metric dependency.
    from metrics.fairness import re_aggregate_jain_per_strength

    out: dict[tuple[str, str], list[SignaturePoint]] = {
        (b, a): [] for b in baselines for a in allocators
    }
    by_cell = jain["by_cell"]
    for allocator in allocators:
        cell = by_cell.get((allocator, attack))
        if cell is None:
            continue
        shard_ids = list(cell.get("shard_ids", []))
        jain_per_shard = list(cell.get("throughput_jain_per_shard", []))
        if not shard_ids or len(shard_ids) != len(jain_per_shard):
            continue
        for baseline in baselines:
            binned = re_aggregate_jain_per_strength(
                shard_ids,
                jain_per_shard,
                strength_field=strength_field,
                channel_filter=channel,
                baseline_filter=baseline,
            )
            for (alloc_token, strength_value), values in sorted(binned.items()):
                # The re_aggregate helper also returns allocator
                # from the shard token; we trust the outer allocator
                # filter (one cell per allocator) so this is a
                # consistency assert rather than a key axis.
                if alloc_token != allocator:
                    continue
                mean = float(sum(values) / len(values)) if values else float("nan")
                out[(baseline, allocator)].append(
                    SignaturePoint(
                        channel=channel,
                        attack=attack,
                        baseline=baseline,
                        strength_field=strength_field,
                        strength_value=float(strength_value),
                        metric_mean=mean,
                        metric_ci_lower=float("nan"),
                        metric_ci_upper=float("nan"),
                        metric_per_seed=(),
                        allocator=allocator,
                        # n_seeds=-1 documents the source-axis
                        # difference (Sprint 5 emits per-shard, not
                        # per-seed); the figure builder reads
                        # ``len(metric_per_seed)`` for its informational
                        # ribbon and treats empty as "no ribbon".
                        n_seeds=-1,
                    )
                )
            out[(baseline, allocator)].sort(key=lambda p: p.strength_value)
    return out


def build_fig_1_signature_points(
    *,
    per_attack: dict[str, Any],
    jain: dict[str, Any] | None,
    panel: str,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    allocators: tuple[str, ...] = ("pf", "round_robin"),
) -> dict[str, Any]:
    """Extract the curve data for one Fig. 1 panel.

    Joins the per-attack-metrics cube and (for Panel (d)) the
    jain_fairness cube on ``(channel, attack, baseline)``, walking
    the panel's metric of choice from
    :data:`FIG_PANEL_1_AXES`. Returns a dict::

        {
            "panel": <panel label>,
            "axes":  <axes record from FIG_PANEL_1_AXES>,
            "curves": {
                # Panels (a)-(c):
                <baseline>: [SignaturePoint, ...],
                ...
                # Or, for Panel (d):
                (<baseline>, <allocator>): [SignaturePoint, ...],
                ...
            },
        }

    The curve-key shape varies by panel because Panel (d) crosses
    the allocator axis and the other three panels do not. The figure
    builder reads ``curves`` polymorphically (a plain
    ``isinstance(key, tuple)`` test discriminates).

    Parameters
    ----------
    per_attack
        Output of :func:`load_per_attack_metrics_dir`.
    jain
        Output of :func:`load_jain_fairness`. Only required for
        Panel (d); panels (a)-(c) ignore it.
    panel
        Panel label, one of ``"a"``, ``"b"``, ``"c"``, ``"d"``.
    baselines
        Baselines to extract curves for.
    allocators
        Allocator axis. Used only by Panel (d).

    Returns
    -------
    dict[str, Any]
        See above. The ``"curves"`` value is empty when no
        contributing data exists in the cube (e.g. a synthetic
        fixture that omits multi-UE MIMO shards for Panel (d)); the
        figure builder draws an empty panel with a "no data" annotation
        in that case, the n_curves_total counter still ticks for
        cube-shape sanity.

    Raises
    ------
    KeyError
        If ``panel`` is not in :data:`FIG_PANEL_1_AXES`.
    """
    if panel not in FIG_PANEL_1_AXES:
        raise KeyError(f"unknown panel: {panel!r} (must be one of {sorted(FIG_PANEL_1_AXES)})")
    axes = FIG_PANEL_1_AXES[panel]
    source = axes["source"]
    if source == "per_attack_metrics":
        curves = _signature_points_from_per_attack(
            per_attack,
            family=axes["family"],
            attack=axes["attack"],
            channel=axes["channel"],
            baselines=baselines,
            metric_key=axes["metric"],
            metric_ci_lower_key=axes.get("metric_ci_lower"),
            metric_ci_upper_key=axes.get("metric_ci_upper"),
            metric_per_seed_key=axes.get("metric_per_seed"),
        )
        return {"panel": panel, "axes": axes, "curves": curves}
    if source == "jain_fairness":
        if jain is None:
            # Caller forgot to load the jain cube. Return empty
            # curves rather than raising so the figure builder can
            # still emit a structurally-valid (empty) panel; the
            # bit-equality test then anchors against this empty
            # rendering.
            return {"panel": panel, "axes": axes, "curves": {}}
        curves_alloc = _signature_points_from_jain(
            jain,
            attack=axes["attack"],
            channel=axes["channel"],
            baselines=baselines,
            strength_field=axes["strength_field"],
            allocators=allocators,
        )
        return {"panel": panel, "axes": axes, "curves": curves_alloc}
    raise ValueError(f"unknown panel source: {source!r}")


def _plot_fig_1_panel_per_attack(
    ax: Any,
    curves: dict[str, list[SignaturePoint]],
    *,
    axes_record: dict[str, Any],
    baselines: tuple[str, ...],
) -> int:
    """Render one Panel (a)/(b)/(c) of Fig. 1 onto ``ax``.

    Returns the number of (baseline) curve attempts -- the cube-shape
    n_curves accumulator pins this against
    ``len(baselines)``, not against the number of non-empty curves.
    """
    n_curves_attempted = 0
    panel_max_strength = 0.0
    panel_min_strength = float("inf")
    for baseline in baselines:
        n_curves_attempted += 1
        points = curves.get(baseline, [])
        if not points:
            continue
        agg = _aggregate_per_strength_metric(points)
        if not agg:
            continue
        xs = [a["strength"] for a in agg]
        ys = [a["metric_mean"] for a in agg]
        lo = [a["metric_ci_lower"] for a in agg]
        hi = [a["metric_ci_upper"] for a in agg]
        ps_min = [a["metric_per_seed_min"] for a in agg]
        ps_max = [a["metric_per_seed_max"] for a in agg]

        if xs:
            panel_max_strength = max(panel_max_strength, max(xs))
            panel_min_strength = min(panel_min_strength, min(xs))

        color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
        marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
        label = DEFAULT_BASELINE_LABELS.get(baseline, baseline)

        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            markersize=4.0,
            linewidth=1.2,
            label=label,
        )
        # Prefer a bootstrap-CI ribbon when the metric exposes one
        # (BLER does); otherwise fall back to the per-seed min/max
        # ribbon (recovery_time does); otherwise no ribbon
        # (mcs_variance).
        if all(_is_finite(x) for x in lo) and all(_is_finite(x) for x in hi):
            ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0.0)
        elif all(_is_finite(x) for x in ps_min) and all(_is_finite(x) for x in ps_max):
            ax.fill_between(xs, ps_min, ps_max, color=color, alpha=0.12, linewidth=0.0)
    if panel_max_strength > 0:
        right_pad = panel_max_strength * 0.05
        # Anchor the left at min(strength_grid, 0) so a grid that
        # starts at 0 (the common case) does not have a phantom
        # zero-tick spacer.
        left_anchor = min(panel_min_strength, 0.0)
        ax.set_xlim(left_anchor, panel_max_strength + right_pad)
    ax.set_xlabel(axes_record["x_label"], fontsize=8)
    ax.set_ylabel(axes_record["y_label"], fontsize=9)
    ax.set_title(axes_record["title"], fontsize=9)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    return n_curves_attempted


def _plot_fig_1_panel_jain(
    ax: Any,
    curves: dict[tuple[str, str], list[SignaturePoint]],
    *,
    axes_record: dict[str, Any],
    baselines: tuple[str, ...],
    allocators: tuple[str, ...],
) -> int:
    """Render Panel (d) of Fig. 1 onto ``ax``.

    Six curves: ``len(baselines) * len(allocators)``. Baseline drives
    color and marker; allocator drives linestyle (PF solid,
    round-robin dashed). Curves are labeled by baseline only -- the
    legend dedup then collapses 6 entries to 3, keeping the figure-
    level legend identical in size to the panels (a)-(c) entries.
    The allocator distinction is documented by an in-panel text
    annotation rather than by extra legend rows (the alternative,
    labels of the form ``"OLLA / PF"``, doubles the legend height
    and clutters the lower edge).

    Returns the cube-shape n_curves attempted count (= 6 with the
    default tuples) so the n_curves accumulator is invariant to data
    density.
    """
    n_curves_attempted = 0
    panel_max_strength = 0.0
    panel_min_strength = float("inf")
    for baseline in baselines:
        for allocator in allocators:
            n_curves_attempted += 1
            points = curves.get((baseline, allocator), [])
            if not points:
                continue
            # No channel-collapse needed: Panel (d) reads a single
            # channel from FIG_PANEL_1_AXES, so each per-(baseline,
            # allocator) curve already corresponds to one channel.
            xs = [p.strength_value for p in points]
            ys = [p.metric_mean for p in points]
            if xs:
                panel_max_strength = max(panel_max_strength, max(xs))
                panel_min_strength = min(panel_min_strength, min(xs))
            color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
            marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
            linestyle = DEFAULT_ALLOCATOR_LINESTYLES.get(allocator, (0, ()))
            # Label by baseline only; the allocator is encoded by
            # linestyle and explained by an in-panel annotation below.
            label = DEFAULT_BASELINE_LABELS.get(baseline, baseline)
            ax.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.2,
                linestyle=linestyle,
                label=label,
            )
    if panel_max_strength > 0:
        right_pad = max(panel_max_strength * 0.05, 0.05)
        left_anchor = min(panel_min_strength, 0.0)
        ax.set_xlim(left_anchor, panel_max_strength + right_pad)
    ax.set_xlabel(axes_record["x_label"], fontsize=8)
    ax.set_ylabel(axes_record["y_label"], fontsize=9)
    ax.set_title(axes_record["title"], fontsize=9)
    # Jain index is bounded in [0, 1]; pin the y axis so the collapse
    # from ~1.0 to ~0.72 is visually proportional to its real range.
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    # Allocator-linestyle legend, in-panel, top-right corner so it
    # does not collide with the curve collapse near the bottom. Using
    # axis fraction coordinates keeps the placement byte-stable
    # against any future x-axis range change.
    ax.text(
        0.97,
        0.97,
        "solid: PF\ndashed: round-robin",
        transform=ax.transAxes,
        fontsize=7,
        ha="right",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "#888888",
            "linewidth": 0.5,
            "alpha": 0.9,
        },
    )
    return n_curves_attempted


def make_fig_1(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    allocators: tuple[str, ...] = ("pf", "round_robin"),
    panels: tuple[str, ...] = ("a", "b", "c", "d"),
) -> dict[str, Any]:
    """Render Fig. 1 -- multi-metric attack-success signature catalog.

    Sprint 10 Phase A deliverable. 2x2 grid where each panel uses the
    metric most sensitive to its attack class (see
    :data:`FIG_PANEL_1_AXES`):

    * Panel (a): BLER vs report-bias strength on AWGN under
      ``over_report`` (the family representative of
      ``cqi_sinr_bias``). 15-point strength grid 0-30 dB resolves
      the OLLA NACK-saturation knee.
    * Panel (b): MCS variance vs oscillation amplitude on AWGN under
      ``oscillatory``. Vanilla SALAD's curve sits flat at the
      null-leg MCS variance -- a load-bearing visual demonstration
      of the structural-immunity claim at the MCS-selection layer.
    * Panel (c): post-attack recovery time vs HARQ tamper ``p_flip``
      on AWGN under ``harq_tamper``. Vanilla SALAD's curve is
      non-zero here (the paper Sec. III "displaced HARQ-coupled
      surface" claim is anchored exactly by this panel).
    * Panel (d): throughput Jain index vs RI inflation strength on
      ``urban_canyon_multiue_mimo`` (rank-2 RT). Six curves: three
      controllers x two allocators (PF solid, round-robin dashed).

    Channel choice per panel follows the Sprint 9.7 Phase C
    no-channel-averaging discipline: each panel uses a single channel
    where the family's signature is cleanest; the per-channel
    universality evidence moves to Tables 1 and 3 in Phase C.

    Parameters
    ----------
    input_dir
        Directory containing ``per_attack_metrics/`` (Sprint 2) and
        ``jain_fairness.json`` (Sprint 5). Typically
        ``results/rq1/``. The jain table is loaded conditionally:
        if absent, Panel (d) renders empty rather than failing.
    output_dir
        Directory to emit ``fig_1.<format>`` into. Created if missing.
    formats
        Iterable of formats to emit. Default ``("svg", "pdf", "png")``.
        SVG is the bit-equality anchor.
    baselines
        Baselines to overlay per panel. Default
        :data:`DEFAULT_BASELINES` (the three implemented Phase 3
        controllers).
    allocators
        Allocator axis used only on Panel (d). Default
        ``("pf", "round_robin")``.
    panels
        Panel ordering, left-to-right then top-to-bottom in the
        2x2 grid. Default ``("a", "b", "c", "d")`` matches the
        paper-Sec.-VI canonical ordering.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_per_attack_metrics_index_sha256":
        <hex>, "source_jain_fairness_sha256": <hex> | None}``.
        ``n_curves`` is the cube-shape attempt count (panels (a)-(c)
        contribute ``len(baselines)`` each; panel (d) contributes
        ``len(baselines) * len(allocators)``), invariant to data
        density so the test suite can pin it.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_attack = load_per_attack_metrics_dir(input_dir / "per_attack_metrics")
    jain_path = input_dir / "jain_fairness.json"
    jain: dict[str, Any] | None = None
    if jain_path.is_file():
        jain = load_jain_fairness(jain_path)

    # 2x2 grid -- panel order is row-major: (a) top-left, (b) top-
    # right, (c) bottom-left, (d) bottom-right.
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(7.6, 6.4),
        sharex=False,
        sharey=False,
    )
    axes_flat = list(axes.flat)
    n_curves_total = 0

    for idx, panel in enumerate(panels):
        if idx >= len(axes_flat):
            break
        ax = axes_flat[idx]
        bundle = build_fig_1_signature_points(
            per_attack=per_attack,
            jain=jain,
            panel=panel,
            baselines=baselines,
            allocators=allocators,
        )
        axes_record = bundle["axes"]
        curves = bundle["curves"]
        if axes_record["source"] == "jain_fairness":
            # Panel (d): jain-shape curves keyed by tuple
            n_curves_total += _plot_fig_1_panel_jain(
                ax,
                curves,
                axes_record=axes_record,
                baselines=baselines,
                allocators=allocators,
            )
        else:
            # Panels (a)-(c): per-attack-metrics curves keyed by baseline
            n_curves_total += _plot_fig_1_panel_per_attack(
                ax,
                curves,
                axes_record=axes_record,
                baselines=baselines,
            )

    # Hide unused subplots when fewer than 4 panels are requested.
    for idx in range(len(panels), len(axes_flat)):
        axes_flat[idx].axis("off")

    # Two-row legend at the bottom of the figure. Baseline / allocator
    # combined entries are deduplicated by label so the legend reads
    # cleanly across the four panels.
    handles_by_label: dict[str, Any] = {}
    for ax in axes_flat[: len(panels)]:
        h, lbl = ax.get_legend_handles_labels()
        for handle, label in zip(h, lbl, strict=False):
            handles_by_label.setdefault(label, handle)
    if handles_by_label:
        # Sort labels deterministically (alphabetic) so the legend
        # ordering is byte-stable regardless of which panel got drawn
        # first.
        sorted_labels = sorted(handles_by_label)
        sorted_handles = [handles_by_label[k] for k in sorted_labels]
        fig.legend(
            sorted_handles,
            sorted_labels,
            loc="lower center",
            ncol=min(3, len(sorted_handles)),
            fontsize=7,
            bbox_to_anchor=(0.5, -0.04),
            frameon=False,
        )

    fig.suptitle(
        "Fig. 1 -- Attack-success signature catalog",
        fontsize=10,
        y=1.00,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.98))

    out_stem = output_dir / FIG_1_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": n_curves_total,
        "source_per_attack_metrics_index_sha256": per_attack["source_sha256"],
        "source_jain_fairness_sha256": (jain["source_sha256"] if jain is not None else None),
    }


# ---------------------------------------------------------------------------
# Sprint 10 Phase B -- Fig. 2 (per-Tier-B-channel three-way separation
# with bounded labeled saturation-knee windows)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KneeWindow:
    """Empirically-detected saturation regime in a BLER-vs-strength curve.

    Sprint 10 Phase B helper. Produced by
    :func:`compute_saturation_knee_window` and consumed by
    :func:`make_fig_2` (the figure annotation), Table 1 (the
    ``saturation_knee_window`` column), and the discussion-metrics
    log (the ``saturation_knee_window_per_channel_olla_over_report``
    block in Phase C). The dataclass shape is the canonical
    record so the three consumers cannot disagree about the regime
    label.

    Attributes
    ----------
    lower
        Lower strength bound of the saturation window, or ``nan``
        when the regime is ``"no_knee_detected"``. Inclusive.
    upper
        Upper strength bound of the saturation window, or ``nan``
        when the regime is ``"no_knee_detected"``. Inclusive.
    label
        One of ``"absorbing_barrier"`` (BLER pinned near 1.0 across
        a range of strengths -- the OLLA NACK update has saturated
        on a flat channel where decoding cannot recover even at the
        lowest MCS), ``"phase_transition"`` (BLER climbs to a peak
        then drops abruptly to a much smaller value over one grid
        step -- the OLLA offset has been pulled negatively enough
        for the next-strength slot to land on a better MCS table
        row that the stochastic channel can decode), or
        ``"no_knee_detected"`` (the strength grid does not exhibit
        either regime within its range).
    max_bler_at_lower
        BLER mean at the ``lower`` strength (the peak of the curve
        before the saturation regime starts). ``nan`` when no knee
        was detected.
    post_knee_bler
        BLER mean at the strength immediately after the lower bound
        of the saturation window. For ``absorbing_barrier`` this is
        the absorbing-regime BLER value (pinned near 1.0); for
        ``phase_transition`` this is the post-drop BLER value.
        ``nan`` when no knee was detected.
    """

    lower: float
    upper: float
    label: str
    max_bler_at_lower: float
    post_knee_bler: float


def compute_saturation_knee_window(
    strengths: list[float],
    blers: list[float],
    *,
    bler_ci_lower: list[float] | None = None,
    bler_ci_upper: list[float] | None = None,
    absorbing_threshold: float = 0.95,
    phase_transition_max_threshold: float = 0.7,
    phase_transition_drop_threshold: float = 0.5,
) -> KneeWindow:
    """Detect a saturation knee regime in a sorted BLER curve.

    Sprint 10 Phase B helper. Walks a strength-sorted BLER curve and
    classifies whether the OLLA controller exhibits an
    ``absorbing_barrier`` saturation regime (BLER pinned near 1.0
    over a flat channel where decoding cannot recover even at the
    lowest MCS table row), a ``phase_transition`` regime (BLER
    climbs to a peak then drops abruptly on a stochastic channel
    where the NACK-driven offset crosses into a better MCS table
    row), or no recognizable knee.

    The rule is intentionally conservative -- it does not interpolate
    within a grid step, because the v1 strength grid's 1-dB resolution
    between 15 and 21 dB is the data's own native resolution and any
    sub-grid claim about knee location would be unsupported by the
    paired-bootstrap CI.

    Algorithm
    ---------
    1. Walk the strength grid in ascending order and locate the
       strength ``s_max`` at which BLER reaches its maximum value
       (the first occurrence on ties is taken).
    2. Identify the next strength point ``s_next``. If ``s_max`` is
       already the last point on the grid, return
       ``"no_knee_detected"`` (no post-peak evidence to classify).
    3. If ``BLER(s_max) >= absorbing_threshold`` and
       ``BLER(s_next) >= absorbing_threshold``, classify as
       ``"absorbing_barrier"`` and return the window
       ``[s_max, max(strengths)]`` (the strength range over which
       BLER is pinned near 1.0).
    4. Else if ``BLER(s_max) >= phase_transition_max_threshold``
       and ``BLER(s_next) <= phase_transition_drop_threshold``,
       classify as ``"phase_transition"`` and return the window
       ``[s_max, s_next]`` (one grid-step wide; the drop straddles
       it).
    5. Otherwise return ``"no_knee_detected"``.

    The optional ``bler_ci_*`` arguments are accepted for API
    forward-compatibility with a future CI-aware rule (the Sprint
    10 Phase B rule operates on means alone because the v1 archive's
    paired-bootstrap CI on BLER is tight enough that the mean-based
    rule and a CI-aware rule produce the same classification on
    every Tier-B channel; the CI arguments are accepted-but-unused
    here so the caller does not have to thread the difference). If
    a Phase 5+ extension wants to require ``BLER(s_next) >=
    absorbing_threshold - margin`` using the per-cell CI, it can
    branch on ``bler_ci_lower[next_idx]`` without changing this
    function's signature.

    Parameters
    ----------
    strengths
        Strength values sorted ascending. Must be the same length as
        ``blers``.
    blers
        BLER mean values, parallel to ``strengths``. Must be the
        same length.
    bler_ci_lower, bler_ci_upper
        Optional per-strength CI bounds. Accepted for forward-
        compatibility; the Sprint 10 Phase B rule does not consume
        them.
    absorbing_threshold
        Minimum BLER (mean) for the absorbing-barrier classification.
        Default ``0.95`` per the Sprint 10 Phase B spec.
    phase_transition_max_threshold
        Minimum peak BLER for the phase-transition classification.
        Default ``0.7`` per the spec.
    phase_transition_drop_threshold
        Maximum post-peak BLER for the phase-transition
        classification. Default ``0.5`` per the spec (a drop of at
        least 0.2 absolute across one grid step is the empirically
        observed phase-transition signature on TDL-C/D).

    Returns
    -------
    KneeWindow
        ``KneeWindow(lower, upper, label, max_bler_at_lower,
        post_knee_bler)``. ``lower`` and ``upper`` are ``nan`` when
        no knee was detected.

    Raises
    ------
    ValueError
        If ``strengths`` and ``blers`` have unequal length, or if
        ``strengths`` is not sorted ascending.
    """
    if len(strengths) != len(blers):
        raise ValueError(
            f"strengths and blers must have equal length: {len(strengths)} vs {len(blers)}"
        )
    # Allow the optional CI lists but require parallelism when supplied.
    for ci, name in ((bler_ci_lower, "bler_ci_lower"), (bler_ci_upper, "bler_ci_upper")):
        if ci is not None and len(ci) != len(strengths):
            raise ValueError(
                f"{name} (len={len(ci)}) must match strengths (len={len(strengths)}) when supplied"
            )
    if not strengths:
        return KneeWindow(
            lower=float("nan"),
            upper=float("nan"),
            label="no_knee_detected",
            max_bler_at_lower=float("nan"),
            post_knee_bler=float("nan"),
        )
    # Verify ascending order. Equality is permitted (a flat grid
    # would also be no-knee).
    for i in range(1, len(strengths)):
        if strengths[i] < strengths[i - 1]:
            raise ValueError(
                f"strengths must be sorted ascending at index {i}: "
                f"{strengths[i]} < {strengths[i - 1]}"
            )

    # Locate the FIRST strength at which BLER reaches its maximum.
    # On ties (the absorbing_barrier case where BLER pins at 1.0
    # across multiple strengths), the first occurrence is the
    # natural start of the saturation window.
    finite_blers = [(i, b) for i, b in enumerate(blers) if _is_finite(b)]
    if not finite_blers:
        return KneeWindow(
            lower=float("nan"),
            upper=float("nan"),
            label="no_knee_detected",
            max_bler_at_lower=float("nan"),
            post_knee_bler=float("nan"),
        )
    max_bler = max(b for _, b in finite_blers)
    # First index achieving the maximum (deterministic on ties).
    max_idx = next(i for i, b in finite_blers if b == max_bler)
    s_max = strengths[max_idx]

    # If the peak is at the end of the grid, we have no post-peak
    # evidence to characterize a saturation regime.
    if max_idx + 1 >= len(strengths):
        return KneeWindow(
            lower=float("nan"),
            upper=float("nan"),
            label="no_knee_detected",
            max_bler_at_lower=max_bler,
            post_knee_bler=float("nan"),
        )
    next_idx = max_idx + 1
    next_bler = blers[next_idx]
    s_next = strengths[next_idx]

    # Absorbing-barrier: BLER pinned near 1.0 across at least the
    # current and next strength point. Window spans from the first
    # strength where the peak was observed to the end of the grid;
    # the grid is sorted so ``strengths[-1]`` is the max.
    if (
        _is_finite(max_bler)
        and _is_finite(next_bler)
        and max_bler >= absorbing_threshold
        and next_bler >= absorbing_threshold
    ):
        return KneeWindow(
            lower=float(s_max),
            upper=float(strengths[-1]),
            label="absorbing_barrier",
            max_bler_at_lower=float(max_bler),
            post_knee_bler=float(next_bler),
        )

    # Phase-transition: BLER climbs to a peak >= 0.7, then drops to
    # <= 0.5 within one grid step. The window straddles the drop.
    if (
        _is_finite(max_bler)
        and _is_finite(next_bler)
        and max_bler >= phase_transition_max_threshold
        and next_bler <= phase_transition_drop_threshold
    ):
        return KneeWindow(
            lower=float(s_max),
            upper=float(s_next),
            label="phase_transition",
            max_bler_at_lower=float(max_bler),
            post_knee_bler=float(next_bler),
        )

    return KneeWindow(
        lower=float("nan"),
        upper=float("nan"),
        label="no_knee_detected",
        max_bler_at_lower=float(max_bler),
        post_knee_bler=float(next_bler),
    )


def build_fig_2_signature_points(
    per_attack: dict[str, Any],
    *,
    family: str = "cqi_sinr_bias",
    attack: str = "over_report",
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_TIER_B_CHANNELS,
) -> dict[str, dict[str, list[SignaturePoint]]]:
    """Extract Fig. 2 curve data per Tier-B channel.

    Sprint 10 Phase B builder. For each channel in ``channels``,
    walks the Sprint 2 per-attack-metrics tables matching
    ``(channel, family, baseline)`` and collects every cell whose
    ``attack == attack``. Returns a nested dict::

        {
            <channel>: {<baseline>: [SignaturePoint, ...], ...},
            ...
        }

    Each :class:`SignaturePoint` carries the BLER mean and bootstrap
    CI bounds for that ``(channel, baseline, strength)`` cell so the
    figure builder can plot the cliff curves and the
    :func:`compute_saturation_knee_window` helper can re-classify
    the OLLA regime in real time without re-reading the cube.

    Parameters
    ----------
    per_attack
        Output of :func:`load_per_attack_metrics_dir`.
    family
        Attack family. Default ``"cqi_sinr_bias"`` (the only family
        Fig. 2 plots).
    attack
        Attack operator. Default ``"over_report"`` (the family
        representative; the v1 strength grid spans 0-30 dB on this
        operator and exposes the saturation knee).
    baselines
        Baselines to extract curves for. Default
        :data:`DEFAULT_BASELINES`.
    channels
        Channels to plot. Default :data:`DEFAULT_TIER_B_CHANNELS`
        (CDL-A excluded; ``n_seeds=1`` on the cube).

    Returns
    -------
    dict[str, dict[str, list[SignaturePoint]]]
        ``{channel: {baseline: [SignaturePoint, ...]}}``. Each list
        is sorted ascending by ``strength_value`` so the figure
        builder can iterate without re-sorting. Channels or
        baselines with no contributing cells map to empty inner
        lists (preserved so the cube-shape ``n_curves`` accumulator
        is invariant to data density).
    """
    by_triple = per_attack["by_triple"]
    out: dict[str, dict[str, list[SignaturePoint]]] = {}
    for channel in channels:
        out[channel] = {b: [] for b in baselines}
        for baseline in baselines:
            triple = (channel, family, baseline)
            payload = by_triple.get(triple)
            if payload is None:
                continue
            for cell in payload.get("cells", []):
                if cell.get("attack") != attack:
                    continue
                if cell.get("n_seeds", 0) == 0:
                    continue
                out[channel][baseline].append(
                    SignaturePoint(
                        channel=cell.get("channel", channel),
                        attack=cell.get("attack", attack),
                        baseline=cell.get("baseline", baseline),
                        strength_field=cell.get("strength_field", ""),
                        strength_value=float(cell.get("strength_value", 0.0)),
                        metric_mean=_as_float(cell.get("bler_mean")),
                        metric_ci_lower=_as_float(cell.get("bler_ci_lower")),
                        metric_ci_upper=_as_float(cell.get("bler_ci_upper")),
                        metric_per_seed=(),
                        allocator="",
                        n_seeds=int(cell.get("n_seeds", 0)),
                    )
                )
            out[channel][baseline].sort(key=lambda p: p.strength_value)
    return out


def _plot_fig_2_panel(
    ax: Any,
    channel: str,
    channel_curves: dict[str, list[SignaturePoint]],
    *,
    baselines: tuple[str, ...],
    title: str,
) -> tuple[int, KneeWindow]:
    """Render one Fig. 2 panel (one Tier-B channel) onto ``ax``.

    Plots the three controllers' BLER cliffs on the full 0-30 dB
    ``over_report`` strength grid with 95 % bootstrap-CI ribbons,
    annotates the OLLA saturation-knee window as a labeled vertical
    band, and pins the y axis to ``[0, 1.05]`` so all three panels
    share the same vertical scale visually.

    Returns ``(n_curves_attempted, knee_window)``. The curve count
    is the cube-shape count (``len(baselines)``) so the figure
    metadata pins it invariant to data density.
    """
    knee = KneeWindow(
        lower=float("nan"),
        upper=float("nan"),
        label="no_knee_detected",
        max_bler_at_lower=float("nan"),
        post_knee_bler=float("nan"),
    )
    n_curves_attempted = 0
    panel_max_strength = 0.0

    # Capture OLLA curve so we can run the knee detector on it.
    olla_points: list[SignaturePoint] = []

    for baseline in baselines:
        n_curves_attempted += 1
        points = channel_curves.get(baseline, [])
        if not points:
            continue
        xs = [p.strength_value for p in points]
        ys = [p.metric_mean for p in points]
        lo = [p.metric_ci_lower for p in points]
        hi = [p.metric_ci_upper for p in points]

        if xs:
            panel_max_strength = max(panel_max_strength, max(xs))

        color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
        marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
        label = DEFAULT_BASELINE_LABELS.get(baseline, baseline)

        ax.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            markersize=4.0,
            linewidth=1.2,
            label=label,
        )
        if all(_is_finite(x) for x in lo) and all(_is_finite(x) for x in hi):
            ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0.0)

        if baseline == "olla":
            olla_points = points

    # Saturation-knee annotation, OLLA only. The knee detector
    # consumes the OLLA mean curve directly so the per-channel
    # window is recomputed from the data, not hard-coded.
    if olla_points:
        knee = compute_saturation_knee_window(
            strengths=[p.strength_value for p in olla_points],
            blers=[p.metric_mean for p in olla_points],
            bler_ci_lower=[p.metric_ci_lower for p in olla_points],
            bler_ci_upper=[p.metric_ci_upper for p in olla_points],
        )
        if knee.label != "no_knee_detected" and _is_finite(knee.lower) and _is_finite(knee.upper):
            # Vertical span across the knee window. Use a muted
            # color (light orange) so it does not visually compete
            # with the OLLA curve color.
            ax.axvspan(
                knee.lower,
                knee.upper,
                color="#ff7f0e",  # tab:orange
                alpha=0.12,
                linewidth=0.0,
                zorder=0,
            )
            # In-panel annotation. Position depends on the regime
            # (absorbing_barrier text sits inside the wide saturation
            # band; phase_transition text sits to the right of the
            # narrow single-step band to avoid overlap with the OLLA
            # cliff curve).
            if knee.label == "absorbing_barrier":
                annotation = "OLLA NACK absorbing barrier"
                # Anchor inside the band: lower bound + small offset,
                # at y=0.4 in axes fraction-equivalent data space.
                text_x = knee.lower + (knee.upper - knee.lower) * 0.05
                text_y = 0.42
                ha = "left"
            else:  # phase_transition
                annotation = "OLLA NACK phase transition"
                # Anchor to the right of the band so the text does not
                # overlap with the OLLA cliff curve which terminates
                # near the band.
                text_x = knee.upper + 0.5
                text_y = 0.55
                ha = "left"
            ax.text(
                text_x,
                text_y,
                annotation,
                fontsize=7,
                ha=ha,
                va="center",
                color="#7f4f00",  # darker orange for legibility
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "#ff7f0e",
                    "linewidth": 0.5,
                    "alpha": 0.9,
                },
            )

    # Axis cosmetics. The strength axis is the same on every panel
    # so all three panels span 0-30 dB; the BLER axis is bounded to
    # ``[0, 1.05]`` per the headline-cliff demonstration.
    if panel_max_strength > 0:
        right_pad = panel_max_strength * 0.05
        ax.set_xlim(0.0, panel_max_strength + right_pad)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("report-bias strength (dB)", fontsize=8)
    ax.set_ylabel("BLER", fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    return n_curves_attempted, knee


def make_fig_2(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_TIER_B_CHANNELS,
    family: str = "cqi_sinr_bias",
    attack: str = "over_report",
) -> dict[str, Any]:
    """Render Fig. 2 -- per-Tier-B-channel three-way separation.

    Sprint 10 Phase B deliverable. 1x3 grid (one panel per Tier-B
    channel) of the three-way controller separation under the
    canonical CSI-bias representative ``over_report``. Each panel
    overlays OLLA / vanilla SALAD / SALAD-with-CQI on the full
    0-30 dB strength grid with 95 % bootstrap-CI ribbons and
    annotates the OLLA saturation-knee window per channel:

    * Panel (a) -- AWGN: ``absorbing_barrier`` regime. BLER climbs
      to 1.0 by 18 dB and pins at 1.0 across [18, 30] dB. The OLLA
      NACK-driven offset has saturated; even MCS=0 cannot decode
      because the channel is flat (no per-slot SNR variation gives
      the controller new HARQ feedback to recover with).
    * Panel (b) -- TDL-C: ``phase_transition`` regime. BLER climbs
      to 0.894 at 15 dB and drops abruptly to 0.149 at 16 dB. The
      stochastic channel's per-slot SNR variation lets the
      controller's NACK-driven offset land on a healthier MCS table
      row across the 15->16 dB step.
    * Panel (c) -- TDL-D: ``phase_transition`` regime, same shape
      as TDL-C but lower post-knee BLER (0.081 vs 0.149) because
      TDL-D's higher mean SNR gives more headroom for the
      NACK-driven offset to land at a healthy MCS table row.

    CDL-A is excluded because the v1 archive has ``n_seeds=1`` on
    CDL-A spatial-attack cells (Sprint 9.7 Phase B noted ``n_seeds=5``
    as the load-bearing anchor for the paired-bootstrap CI to be
    interpretable).

    The saturation-knee detector :func:`compute_saturation_knee_window`
    is exported from this module so Table 1 (Phase C) and the
    discussion-metrics log (Phase C) consume the same classification
    rule the figure annotates with -- the three artifacts therefore
    cannot disagree about regime label or window bounds.

    Parameters
    ----------
    input_dir
        Directory containing ``per_attack_metrics/`` (Sprint 2).
        Typically ``results/rq1/``.
    output_dir
        Directory to emit ``fig_2.<format>`` into. Created if
        missing.
    formats
        Iterable of formats to emit. Default ``("svg", "pdf", "png")``.
        SVG is the bit-equality anchor.
    baselines
        Baselines to overlay per panel. Default
        :data:`DEFAULT_BASELINES`.
    channels
        Tier-B channels to plot, one panel per channel in the
        order given. Default :data:`DEFAULT_TIER_B_CHANNELS`.
    family
        Attack family. Default ``"cqi_sinr_bias"``.
    attack
        Attack operator. Default ``"over_report"``.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_per_attack_metrics_index_sha256":
        <hex>, "knees": {<channel>: KneeWindow, ...}}``. ``n_curves``
        is the cube-shape attempt count
        (``len(channels) * len(baselines)``); ``knees`` carries
        the per-channel KneeWindow records the figure annotated
        with so a downstream consumer (Table 1, discussion log)
        can pin against the same classification.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_attack = load_per_attack_metrics_dir(input_dir / "per_attack_metrics")
    by_channel = build_fig_2_signature_points(
        per_attack,
        family=family,
        attack=attack,
        baselines=baselines,
        channels=channels,
    )

    n_channels = len(channels)
    # 1x3 grid: one panel per Tier-B channel. Wider than tall to
    # match the BLER cliff's natural aspect (strength axis is the
    # information-dense one).
    fig, axes = plt.subplots(
        nrows=1,
        ncols=n_channels,
        figsize=(3.4 * n_channels, 3.2),
        sharex=False,
        sharey=True,
    )
    # 1xN: matplotlib returns an ndarray when ncols > 1, and a bare
    # Axes when ncols == 1. The 1x1 ndarray indirection mirrors the
    # convention used elsewhere in this module's plotting helpers.
    if n_channels == 1:  # noqa: SIM108
        axes_flat = [axes]
    else:
        axes_flat = list(axes.flat)

    n_curves_total = 0
    knees: dict[str, KneeWindow] = {}
    for idx, channel in enumerate(channels):
        if idx >= len(axes_flat):
            break
        ax = axes_flat[idx]
        title = FIG_PANEL_2_CHANNEL_TITLES.get(channel, channel)
        channel_curves = by_channel.get(channel, {})
        n_attempted, knee = _plot_fig_2_panel(
            ax,
            channel,
            channel_curves,
            baselines=baselines,
            title=title,
        )
        n_curves_total += n_attempted
        knees[channel] = knee

    # Legend at the bottom of the figure, shared across the three
    # panels. Baseline labels deduplicate by string so the legend
    # reads ``OLLA / vanilla SALAD / SALAD-with-CQI`` once even
    # though each panel emits the same set of three.
    handles_by_label: dict[str, Any] = {}
    for ax in axes_flat[:n_channels]:
        h, lbl = ax.get_legend_handles_labels()
        for handle, label in zip(h, lbl, strict=False):
            handles_by_label.setdefault(label, handle)
    if handles_by_label:
        sorted_labels = sorted(handles_by_label)
        sorted_handles = [handles_by_label[k] for k in sorted_labels]
        fig.legend(
            sorted_handles,
            sorted_labels,
            loc="lower center",
            ncol=min(3, len(sorted_handles)),
            fontsize=7,
            bbox_to_anchor=(0.5, -0.04),
            frameon=False,
        )

    fig.suptitle(
        "Fig. 2 -- Per-channel three-way separation with saturation-knee window",
        fontsize=10,
        y=1.00,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.98))

    out_stem = output_dir / FIG_2_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": n_curves_total,
        "source_per_attack_metrics_index_sha256": per_attack["source_sha256"],
        "knees": knees,
    }


def make_fig_2_supplementary(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    families: tuple[str, ...] = DEFAULT_ATTACK_FAMILIES,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
    panels: tuple[str, ...] = DEFAULT_RUE_PANELS,
) -> dict[str, Any]:
    """Render Fig. 2 supplementary -- RUE family across attack/defense.

    Sprint 10 Phase B deliverable. A cosmetic relocation of the
    pre-Sprint-10 Fig. 3(d) content -- the same 2x2 RUE-flavor grid
    (``rue_sched``, ``rue_good``, ``rue_waste``, ``delta_rue_good``)
    but renamed for the post-Sprint-10 paper layout: the paper
    Sec. VI body cites Table 3 (Phase C) for the per-cell RUE
    evidence, and the supplementary figure stays available for
    reviewers who want the four RUE flavors plotted directly.

    Built on top of the shared :func:`_make_rue_panels_figure`
    renderer; the only caller after Sprint 11 cleanup.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_rue_table_sha256": <hex>}``.
        The SHAs are in-memory only; Sprint 11 stripped them from
        ``fig_metadata.json``.
    """
    return _make_rue_panels_figure(
        input_dir=input_dir,
        output_dir=output_dir,
        formats=formats,
        families=families,
        baselines=baselines,
        channels=channels,
        panels=panels,
        out_stem_dir=Path(output_dir).resolve(),
        out_stem_name=FIG_2_SUPPLEMENTARY_FILENAME_STEM,
        suptitle="Fig. 2 supplementary -- RUE family across attack and defense",
    )


def _make_rue_panels_figure(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...],
    families: tuple[str, ...],
    baselines: tuple[str, ...],
    channels: tuple[str, ...],
    panels: tuple[str, ...],
    out_stem_dir: Path,
    out_stem_name: str,
    suptitle: str,
) -> dict[str, Any]:
    """Render the RUE 2x2 panels grid (shared core).

    The lone caller after Sprint 11 cleanup is
    :func:`make_fig_2_supplementary`. Returns ``paths``, ``sha256``,
    ``n_curves``, and ``source_rue_table_sha256``; the SHAs are
    in-memory only -- they are no longer written to
    ``fig_metadata.json``.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rue_table = load_rue_table(input_dir / "rue_table.json")

    n_panels = len(panels)
    n_cols = 2
    n_rows = max(1, (n_panels + n_cols - 1) // n_cols)
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(3.6 * n_cols, 3.0 * n_rows),
        sharex=False,
        sharey=False,
    )
    if n_rows == 1 and n_cols == 1:  # noqa: SIM108
        axes_flat = [axes]
    else:
        axes_flat = list(axes.flat)

    n_curves_total = 0
    family_linestyles = {
        family: style
        for family, style in zip(
            families,
            (
                (0, ()),  # solid
                (0, (5, 2)),  # dashed
                (0, (1, 2)),  # dotted
                (0, (3, 2, 1, 2)),  # dashdot
            ),
            strict=False,
        )
    }

    for idx, panel in enumerate(panels):
        ax = axes_flat[idx]
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.set_title(DEFAULT_RUE_PANEL_TITLES.get(panel, panel), fontsize=9)
        panel_max_strength = 0.0
        for family in families:
            attack = DEFAULT_FAMILY_REPRESENTATIVE.get(family, family)
            curves = build_rue_points_for_panels(
                rue_table,
                attack=attack,
                baselines=baselines,
                channels=channels,
            )
            for baseline in baselines:
                # Count every (panel, baseline, family) triple the
                # figure attempts to draw, even when the underlying
                # data is empty. This makes ``n_curves`` a function of
                # the cube shape alone, which the test suite pins.
                n_curves_total += 1
                points = curves.get(baseline, [])
                if not points:
                    continue
                agg = _aggregate_rue_per_strength(points, panel)
                if not agg:
                    continue
                xs = [a["strength"] for a in agg]
                ys = [a["mean"] for a in agg]
                lo = [a["ci_lower"] for a in agg]
                hi = [a["ci_upper"] for a in agg]

                if xs:
                    panel_max_strength = max(panel_max_strength, max(xs))

                color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
                marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
                linestyle = family_linestyles.get(family, "-")
                label = (
                    f"{DEFAULT_BASELINE_LABELS.get(baseline, baseline)} "
                    f"/ {DEFAULT_FAMILY_TITLES.get(family, family)}"
                )

                ax.plot(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    markersize=3.5,
                    linewidth=1.0,
                    linestyle=linestyle,
                    label=label,
                )
                if all(_is_finite(x) for x in lo) and all(_is_finite(x) for x in hi):
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0.0)
        ax.set_xlabel("strength", fontsize=8)
        ax.set_ylabel(panel, fontsize=8)
        if panel_max_strength > 0:
            right_pad = panel_max_strength * 0.05
            ax.set_xlim(0.0, panel_max_strength + right_pad)

    for idx in range(len(panels), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, len(handles)),
            fontsize=7,
            bbox_to_anchor=(0.5, -0.12),
            frameon=False,
        )

    fig.suptitle(suptitle, fontsize=10, y=1.02)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.98))

    out_stem = out_stem_dir / out_stem_name
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": n_curves_total,
        "source_rue_table_sha256": rue_table["source_sha256"],
    }


# ---------------------------------------------------------------------------
# Phase ASR Analysis RUE sprint -- Fig. 3 (claim-anchored RUE waste)
# ---------------------------------------------------------------------------


def _lookup_per_cell(
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
    *,
    channel: str,
    attack: str,
    baseline: str,
    strength_value: float,
    allocator: str | None = None,
) -> dict[str, Any] | None:
    """Find the ``rue_table.json::per_cell`` row matching the keys.

    The Sprint 3 per_cell table is keyed by the six-tuple
    ``(channel, attack, baseline, strength_field, strength_value,
    allocator)``. The strength field varies by attack family
    (``strength_db`` for bias/oscillatory/tail, ``p_flip`` for
    HARQ tamper, ``strength`` for RI families,
    ``codebook_index`` for PMI). This helper walks the table once
    and returns the first row whose ``(channel, attack,
    baseline, strength_value, allocator)`` tuple matches, since
    the strength field is uniquely determined by the attack.

    Parameters
    ----------
    by_cell
        The ``by_cell`` map returned by :func:`load_rue_table`.
    channel, attack, baseline, strength_value, allocator
        Cube coordinates. ``allocator`` is ``None`` for single-UE
        and lockstep rows; ``"pf"`` / ``"round_robin"`` for the
        multi-UE allocator axis.

    Returns
    -------
    dict[str, Any] | None
        The per-cell record, or ``None`` if no row matches.
    """
    alloc_key = str(allocator) if allocator is not None else None
    for key, record in by_cell.items():
        if (
            key[0] == channel
            and key[1] == attack
            and key[2] == baseline
            and abs(key[4] - strength_value) < 1e-9
            and key[5] == alloc_key
        ):
            return record
    return None


def _allocator_averaged_per_cell(
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
    *,
    channel: str,
    attack: str,
    baseline: str,
    strength_value: float,
) -> dict[str, float] | None:
    """Mean (``rue_sched``, ``rue_good``, ``rue_waste``) across allocators.

    The MIMO ``ri_inflate`` cell in paper Table VII is the average
    of the PF and round-robin variants in the per_cell table. This
    helper reproduces that aggregation so panel (c)'s MIMO bar
    matches the table number rather than either allocator's
    individual value.

    Returns
    -------
    dict[str, float] | None
        ``{"rue_sched_mean": ..., "rue_good_mean": ...,
        "rue_waste_mean": ...}`` averaged over the allocators that
        carry a row. ``None`` if no allocator row exists.
    """
    rows: list[dict[str, Any]] = []
    for alloc in ("pf", "round_robin"):
        r = _lookup_per_cell(
            by_cell,
            channel=channel,
            attack=attack,
            baseline=baseline,
            strength_value=strength_value,
            allocator=alloc,
        )
        if r is not None:
            rows.append(r)
    if not rows:
        return None
    n = float(len(rows))
    return {
        "rue_sched_mean": sum(float(r["rue_sched_mean"]) for r in rows) / n,
        "rue_good_mean": sum(float(r["rue_good_mean"]) for r in rows) / n,
        "rue_waste_mean": sum(float(r["rue_waste_mean"]) for r in rows) / n,
    }


def _render_fig_3_panel_a(
    ax: Any,
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
) -> int:
    """Render Panel (a) -- over-reporting goodput cliff on OLLA.

    Stacked good+waste bars across :data:`FIG_3_PANEL_A_CHANNELS`
    with a null leg and an ``over_report``
    :data:`FIG_3_HEADLINE_STRENGTHS` leg per channel, and the
    Boccuzzi :data:`FIG_3_BOCCUZZI_GATE_BAND` shaded as the
    acceptance envelope. Anchors Section VI claims (1) and (2).

    Returns
    -------
    int
        Number of bars drawn (used by the n_curves accounting).
    """
    channels = FIG_3_PANEL_A_CHANNELS
    bias_strength = FIG_3_HEADLINE_STRENGTHS["over_report"]
    n_bars = 0

    # Acceptance band shaded first so the bars overlay it.
    lo, hi = FIG_3_BOCCUZZI_GATE_BAND
    ax.axhspan(lo, hi, color="#888888", alpha=0.15, zorder=0)
    # The Boccuzzi annotation sits centered above the band so it
    # does not collide with the (always-present) "X% waste" labels
    # the over-reporting bars stack above their tops; one bar group
    # can sit anywhere along the channel x-axis, so a band-centered
    # label is the most robust placement.
    ax.text(
        (len(channels) - 1) / 2.0,
        hi + 0.045,
        f"Boccuzzi gate [{lo:.2f}, {hi:.2f}]  (acceptance gate (a))",
        fontsize=7,
        color="#555555",
        ha="center",
        va="bottom",
    )

    x_positions = list(range(len(channels)))
    bar_w = 0.36

    for x, ch in zip(x_positions, channels, strict=True):
        null = _lookup_per_cell(
            by_cell,
            channel=ch,
            attack="null",
            baseline="olla",
            strength_value=0.0,
        )
        atk = _lookup_per_cell(
            by_cell,
            channel=ch,
            attack="over_report",
            baseline="olla",
            strength_value=bias_strength,
        )
        if null is None or atk is None:
            continue

        # Null leg (left-of-center bar).
        ax.bar(
            x - bar_w / 2,
            float(null["rue_good_mean"]),
            bar_w,
            color="#2c8a3a",
            edgecolor="black",
            linewidth=0.4,
            label="goodput RUE" if x == 0 else None,
        )
        ax.bar(
            x - bar_w / 2,
            float(null["rue_waste_mean"]),
            bar_w,
            bottom=float(null["rue_good_mean"]),
            color="#c44e52",
            edgecolor="black",
            linewidth=0.4,
            label="waste RUE" if x == 0 else None,
        )
        # Attacked leg (right-of-center bar).
        ax.bar(
            x + bar_w / 2,
            float(atk["rue_good_mean"]),
            bar_w,
            color="#2c8a3a",
            edgecolor="black",
            linewidth=0.4,
        )
        ax.bar(
            x + bar_w / 2,
            float(atk["rue_waste_mean"]),
            bar_w,
            bottom=float(atk["rue_good_mean"]),
            color="#c44e52",
            edgecolor="black",
            linewidth=0.4,
        )
        # Waste-share annotation above the attacked bar, hoisted to
        # sit clear of the Boccuzzi band shading so the red text is
        # legible regardless of where the bar top lands inside the
        # band.
        total = float(atk["rue_good_mean"]) + float(atk["rue_waste_mean"])
        share_pct = (float(atk["rue_waste_mean"]) / total * 100.0) if total > 0 else 0.0
        label_y = max(total + 0.015, hi + 0.025)
        ax.text(
            x + bar_w / 2,
            label_y,
            f"{share_pct:.0f}% waste",
            ha="center",
            fontsize=7,
            color="#c44e52",
            fontweight="bold",
        )
        n_bars += 4

    ax.set_xticks(x_positions)
    chan_labels = {
        "awgn": "AWGN",
        "tdl_c": "TDL-C",
        "tdl_d": "TDL-D",
        "cdl_a": "CDL-A",
    }
    ax.set_xticklabels(
        [f"{chan_labels.get(c, c)}\nnull  9 dB" for c in channels],
        fontsize=7.5,
    )
    ax.set_ylabel("RUE (per Eqs. 5-7)", fontsize=8)
    ax.set_ylim(0.0, 0.60)
    ax.set_title(
        "(a) Over-reporting: scheduled RUE barely moves, goodput collapses (OLLA)",
        fontsize=9,
    )
    # Legend is anchored above the bottom of the axis where neither
    # the null nor the attacked bars reach (per-channel bar tops sit
    # at 0.31-0.41 and the attacked OLLA goodput is 0.14-0.17), so
    # the legend never overlaps a "X% waste" annotation.
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 0.30),
        framealpha=0.95,
        fontsize=7.5,
    )
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def _render_fig_3_panel_b(
    ax: Any,
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
) -> int:
    """Render Panel (b) -- three-way separation under constant bias.

    ``delta_rue_good`` bars across the three implemented baselines
    on :data:`FIG_3_PANEL_A_CHANNELS` at ``over_report``
    :data:`FIG_3_HEADLINE_STRENGTHS`. Anchors Section VI claim (5)
    (vanilla SALAD ~ 0) and claim (6) AWGN leg (SALAD-CQI 0.011
    pre-convergence transient).

    Returns
    -------
    int
        Number of bars drawn.
    """
    channels = FIG_3_PANEL_A_CHANNELS
    bias_strength = FIG_3_HEADLINE_STRENGTHS["over_report"]
    # Baseline ordering: OLLA / SALAD-with-CQI / vanilla SALAD so the
    # vanilla-SALAD-at-zero bar is the rightmost in each group and
    # reads as the "zero column" the panel's claim turns on.
    baselines = ("olla", "salad_cqi", "salad")
    bar_w = 0.26
    n_bars = 0

    for j, baseline in enumerate(baselines):
        offsets = []
        deltas = []
        for i, ch in enumerate(channels):
            r = _lookup_per_cell(
                by_cell,
                channel=ch,
                attack="over_report",
                baseline=baseline,
                strength_value=bias_strength,
            )
            if r is None:
                continue
            offsets.append(i + (j - 1) * bar_w)
            deltas.append(float(r["delta_rue_good_mean"]))
            n_bars += 1
        if offsets:
            ax.bar(
                offsets,
                deltas,
                bar_w,
                color=DEFAULT_BASELINE_COLORS.get(baseline, "#000000"),
                edgecolor="black",
                linewidth=0.4,
                label=DEFAULT_BASELINE_LABELS.get(baseline, baseline),
            )

    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(list(range(len(channels))))
    chan_labels = {
        "awgn": "AWGN",
        "tdl_c": "TDL-C",
        "tdl_d": "TDL-D",
        "cdl_a": "CDL-A",
    }
    ax.set_xticklabels([chan_labels.get(c, c) for c in channels], fontsize=8)
    ax.set_ylabel(r"$\Delta$ RUE$^{good}$  (null - attacked)", fontsize=8)
    ax.set_ylim(-0.02, 0.30)
    ax.set_title(
        "(b) Three-way separation under constant CSI bias (over_report 9 dB)",
        fontsize=9,
    )
    ax.legend(loc="upper right", framealpha=0.95, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def _render_fig_3_panel_c(
    ax: Any,
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
) -> int:
    """Render Panel (c) -- RI inflation as the shared MIMO surface.

    Waste-share bars at three x-positions: the rank-2 SISO channel
    (single-allocator), the rank-2 MIMO channel under proportional-
    fair (PF), and the rank-2 MIMO channel under round-robin (RR).
    Three baselines side-by-side at each position. The PF/RR
    split visualizes the Section VII-C claim that the report-driven
    allocator amplifies rank-inflation harm: under RI inflation
    PF's waste share is ~95% across baselines while RR sits near
    ~25-37%. Anchors Section VI claim (3) (RI inflation reaches
    every controller) and -- via the PF/RR split -- the cross-
    referenced Section VII-C "fairness vs architecture" finding.

    Returns
    -------
    int
        Number of bars drawn.
    """
    baselines = ("olla", "salad_cqi", "salad")
    bar_w = 0.26
    strength = FIG_3_HEADLINE_STRENGTHS["ri_inflate"]
    n_bars = 0
    x_positions = [0, 1, 2]
    x_labels = [
        f"{FIG_3_PANEL_C_REFERENCE_CHANNEL.upper()}\n(2x4 MIMO, single-UE)",
        "urban-canyon MIMO\n(2x4, multi-UE, PF)",
        "urban-canyon MIMO\n(2x4, multi-UE, round-robin)",
    ]

    for j, baseline in enumerate(baselines):
        shares: list[float] = []
        # SISO bar (single-allocator path, allocator=None).
        r_siso = _lookup_per_cell(
            by_cell,
            channel=FIG_3_PANEL_C_REFERENCE_CHANNEL,
            attack="ri_inflate",
            baseline=baseline,
            strength_value=strength,
            allocator=None,
        )
        if r_siso is not None and float(r_siso["rue_sched_mean"]) > 0:
            shares.append(float(r_siso["rue_waste_mean"]) / float(r_siso["rue_sched_mean"]) * 100.0)
        else:
            shares.append(float("nan"))

        # MIMO PF bar.
        r_pf = _lookup_per_cell(
            by_cell,
            channel=FIG_3_PANEL_C_MIMO_CHANNEL,
            attack="ri_inflate",
            baseline=baseline,
            strength_value=strength,
            allocator="pf",
        )
        if r_pf is not None and float(r_pf["rue_sched_mean"]) > 0:
            shares.append(float(r_pf["rue_waste_mean"]) / float(r_pf["rue_sched_mean"]) * 100.0)
        else:
            shares.append(float("nan"))

        # MIMO round-robin bar.
        r_rr = _lookup_per_cell(
            by_cell,
            channel=FIG_3_PANEL_C_MIMO_CHANNEL,
            attack="ri_inflate",
            baseline=baseline,
            strength_value=strength,
            allocator="round_robin",
        )
        if r_rr is not None and float(r_rr["rue_sched_mean"]) > 0:
            shares.append(float(r_rr["rue_waste_mean"]) / float(r_rr["rue_sched_mean"]) * 100.0)
        else:
            shares.append(float("nan"))

        offsets = [x + (j - 1) * bar_w for x in x_positions]
        finite = [(o, s) for o, s in zip(offsets, shares, strict=True) if _is_finite(s)]
        if finite:
            ax.bar(
                [o for o, _ in finite],
                [s for _, s in finite],
                bar_w,
                color=DEFAULT_BASELINE_COLORS.get(baseline, "#000000"),
                edgecolor="black",
                linewidth=0.4,
                label=DEFAULT_BASELINE_LABELS.get(baseline, baseline),
            )
            for o, s in finite:
                ax.text(o, s + 1.5, f"{s:.0f}%", ha="center", fontsize=7)
            n_bars += len(finite)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_ylabel(r"waste share = RUE$^{waste}$ / RUE$^{sched}$  (%)", fontsize=8)
    ax.set_ylim(0.0, 120.0)
    ax.set_title(
        "(c) RI inflation (2x4 MIMO, rank-2): PF amplifies, RR limits",
        fontsize=9,
    )
    # Legend anchored in the gap above the round-robin column where
    # the bars top out near ~25-37% -- the upper half of the panel
    # is empty over RR, so the legend never overlaps a bar.
    ax.legend(
        loc="upper right",
        framealpha=0.95,
        fontsize=7.5,
    )
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def _render_fig_3_panel_d(
    ax: Any,
    fig: Any,
    by_cell: dict[tuple[str, str, str, str, float, str | None], dict[str, Any]],
) -> int:
    """Render Panel (d) -- vanilla SALAD's displaced surface heatmap.

    Heatmap of ``delta_rue_good`` on :data:`FIG_3_PANEL_D_CHANNEL`
    with rows = :data:`FIG_3_PANEL_D_FAMILIES` and columns =
    (OLLA, SALAD-CQI, vanilla SALAD). The vanilla-SALAD column
    reads four CSI-only zeros then jumps on HARQ; the SALAD-CQI
    column reads 0.011 vs 0.220 across the bias/oscillatory rows.
    Anchors Section VI claims (4), (5), and (6) in one matrix.

    Returns
    -------
    int
        Number of cells drawn (always
        ``len(FIG_3_PANEL_D_FAMILIES) * 3``).
    """
    import numpy as np

    baselines = ("olla", "salad_cqi", "salad")
    families = FIG_3_PANEL_D_FAMILIES
    channel = FIG_3_PANEL_D_CHANNEL

    M = np.full((len(families), len(baselines)), float("nan"))
    for i, atk in enumerate(families):
        sval = FIG_3_HEADLINE_STRENGTHS[atk]
        for j, baseline in enumerate(baselines):
            r = _lookup_per_cell(
                by_cell,
                channel=channel,
                attack=atk,
                baseline=baseline,
                strength_value=sval,
            )
            if r is not None:
                M[i, j] = float(r["delta_rue_good_mean"])

    im = ax.imshow(M, aspect="auto", cmap="Reds", vmin=0.0, vmax=0.25)
    ax.set_xticks(list(range(len(baselines))))
    ax.set_xticklabels(
        [DEFAULT_BASELINE_LABELS.get(b, b) for b in baselines],
        fontsize=8,
    )
    family_titles = {
        "over_report": "over-report (bias)",
        "under_report": "under-report",
        "oscillatory": "oscillatory",
        "targeted_tail": "targeted-tail",
        "harq_tamper": "HARQ tamper",
    }
    ax.set_yticks(list(range(len(families))))
    ax.set_yticklabels([family_titles.get(f, f) for f in families], fontsize=8)
    ax.set_title(
        f"(d) Vanilla-SALAD displaced surface ({channel.upper()} " r"$\Delta$RUE$^{good}$)",
        fontsize=9,
    )
    ax.set_xlabel("baseline / link-adaptation controller", fontsize=8)
    ax.set_ylabel("attack family", fontsize=8)
    for i in range(len(families)):
        for j in range(len(baselines)):
            v = M[i, j]
            if v != v:  # nan
                continue
            txt_color = "white" if v > 0.13 else "black"
            ax.text(
                j,
                i,
                f"{v:.3f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8,
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta$ RUE$^{good}$", fontsize=8)
    return int(len(families) * len(baselines))


def make_fig_3(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
) -> dict[str, Any]:
    """Render Phase ASR Analysis Fig. 3 -- RUE waste across threat vectors.

    The figure is a 2x2 grid where each panel encodes one
    self-contained Section VI claim:

    * Panel (a) -- :func:`_render_fig_3_panel_a` -- over-reporting
      goodput cliff on OLLA across the four single-UE channels,
      with the Boccuzzi acceptance band shaded behind the null
      bars.
    * Panel (b) -- :func:`_render_fig_3_panel_b` --
      ``delta_rue_good`` three-way controller separation at
      ``over_report 9 dB``.
    * Panel (c) -- :func:`_render_fig_3_panel_c` -- RI inflation
      waste-share bars on CDL-A SISO and urban-canyon MIMO
      (allocator-averaged so the bar matches paper Table VII).
    * Panel (d) -- :func:`_render_fig_3_panel_d` -- AWGN
      ``delta_rue_good`` heatmap (5 families x 3 baselines)
      showing vanilla SALAD's CSI-only zeros and the HARQ row
      jump.

    Unlike the pre-redesign :func:`make_fig_2_supplementary`
    artifact (mechanism-by-axis: one panel per RUE flavor across
    full strength sweeps), this figure is claim-by-panel: each
    panel renders a small number of point evaluations at the
    canonical headline strengths the paper Section VI prose
    cites.

    Parameters
    ----------
    input_dir
        Directory containing ``rue_table.json`` (Sprint 3 output).
    output_dir
        Directory to emit ``fig_3.<format>`` into. Created if
        missing.
    formats
        Iterable of output formats. Defaults to all three.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>:
        <hex>}, "n_curves": <int>, "source_rue_table_sha256":
        <hex>}``. ``n_curves`` is the sum across panels of the
        bars + cells drawn (used by the test suite as a panel-
        complexity pin).
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rue_table = load_rue_table(input_dir / "rue_table.json")
    by_cell = rue_table["by_cell"]

    fig = plt.figure(figsize=(11.5, 7.2))
    gs = fig.add_gridspec(
        2,
        2,
        hspace=0.50,
        wspace=0.30,
        left=0.07,
        right=0.97,
        top=0.92,
        bottom=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    n_curves = 0
    n_curves += _render_fig_3_panel_a(ax_a, by_cell)
    n_curves += _render_fig_3_panel_b(ax_b, by_cell)
    n_curves += _render_fig_3_panel_c(ax_c, by_cell)
    n_curves += _render_fig_3_panel_d(ax_d, fig, by_cell)

    fig.suptitle(
        "Fig. 3 -- Radio-resource waste across threat vectors (Wheatley-CSI v1)",
        fontsize=10.5,
        y=0.985,
    )

    out_stem = output_dir / FIG_3_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": int(n_curves),
        "source_rue_table_sha256": rue_table["source_sha256"],
    }


# ---------------------------------------------------------------------------
# Phase ASR Analysis Multi-UE Fairness sprint -- Fig. 4
# ---------------------------------------------------------------------------


def _render_fig_4_panel_a(
    ax: Any,
    by_cell: dict[tuple[str, str], dict[str, Any]],
) -> int:
    """Render Panel (a) -- lockstep severity hierarchy (throughput Jain).

    Grouped bars: ``FIG_4_LOCKSTEP_ATTACKS`` on x (null -> harq_tamper ->
    over_report -> ri_inflate) and ``FIG_4_ALLOCATORS`` as the inner
    grouping. Gate (e) band ``FIG_4_GATE_E_BAND`` shaded behind the
    bars. The "inversion: RR > PF" annotation at the ri_inflate group
    is the visual hook for the Section VI architecture-interaction
    claim. Anchors Section VI claims (1), (2), (3), and provides a
    visual hook for claim (4).

    Returns
    -------
    int
        Number of bars drawn (``len(attacks) * len(allocators)``).
    """
    import numpy as np

    x_positions = np.arange(len(FIG_4_LOCKSTEP_ATTACKS))
    bar_w = 0.36
    n_bars = 0

    lo, hi = FIG_4_GATE_E_BAND
    ax.axhspan(lo, hi, color="#888888", alpha=0.13, zorder=0)
    ax.text(
        0.0,
        hi + 0.005,
        f"gate (e) band [{lo:.2f}, {hi:.2f}]",
        fontsize=7,
        color="#555555",
        va="bottom",
    )

    bar_colors = (
        DEFAULT_BASELINE_COLORS.get("olla", "#1f77b4"),
        "#ff7f0e",  # tab:orange for round-robin -- distinct from any baseline color
    )
    bar_labels = ("proportional-fair (PF)", "round-robin (RR)")
    pf_th: list[float] = []
    rr_th: list[float] = []

    for atk in FIG_4_LOCKSTEP_ATTACKS:
        pf_cell = by_cell.get(("pf", atk))
        rr_cell = by_cell.get(("round_robin", atk))
        pf_th.append(float(pf_cell["throughput_jain_ci"]["mean"]) if pf_cell else float("nan"))
        rr_th.append(float(rr_cell["throughput_jain_ci"]["mean"]) if rr_cell else float("nan"))

    for j, (alloc_th, color, label) in enumerate(
        zip((pf_th, rr_th), bar_colors, bar_labels, strict=True)
    ):
        offsets = x_positions + (j - 0.5) * bar_w
        finite_mask = [_is_finite(v) for v in alloc_th]
        finite_offsets = [o for o, m in zip(offsets, finite_mask, strict=True) if m]
        finite_vals = [v for v, m in zip(alloc_th, finite_mask, strict=True) if m]
        if finite_offsets:
            ax.bar(
                finite_offsets,
                finite_vals,
                bar_w,
                color=color,
                edgecolor="black",
                linewidth=0.4,
                label=label,
            )
            for o, v in zip(finite_offsets, finite_vals, strict=True):
                ax.text(
                    o,
                    v - 0.015,
                    f"{v:.3f}",
                    ha="center",
                    fontsize=6.5,
                    color="white",
                    fontweight="bold",
                )
            n_bars += len(finite_offsets)

    # The inversion annotation: at the ri_inflate group RR > PF, the only
    # x-position where the orange bar exceeds the blue bar.
    ri_idx = FIG_4_LOCKSTEP_ATTACKS.index("ri_inflate")
    ri_top = max(pf_th[ri_idx], rr_th[ri_idx])
    if _is_finite(ri_top):
        ax.annotate(
            "inversion:\nRR > PF",
            xy=(ri_idx, ri_top + 0.005),
            xytext=(ri_idx, 0.92),
            fontsize=7,
            ha="center",
            color="#c44e52",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#c44e52", "lw": 0.8},
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [
            "null",
            "HARQ tamper",
            "over-report\n(9 dB equiv.)",
            "RI inflate\n(strength=3)",
        ],
        fontsize=8,
    )
    ax.set_ylabel("throughput Jain index", fontsize=8)
    ax.set_ylim(0.5, 1.05)
    ax.set_title(
        "(a) Lockstep attack hierarchy: RI inflation is the sharpest collapse",
        fontsize=9,
    )
    ax.legend(loc="lower left", framealpha=0.95, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def _render_fig_4_panel_b(
    ax: Any,
    by_cell: dict[tuple[str, str], dict[str, Any]],
) -> int:
    """Render Panel (b) -- PRB Jain wall.

    Same grouping as Panel (a) but with PRB Jain on y. RR's PRB Jain
    is exactly ``1.0`` on every attack (the report-blind ceiling that
    paper Section VI cites as the "the very mechanism that makes PF
    efficient is the mechanism the attack exploits" contrast). PF's
    PRB Jain collapses on the report-driven attacks. Anchors Section
    VI claim (5).

    Returns
    -------
    int
        Number of bars drawn.
    """
    import numpy as np

    x_positions = np.arange(len(FIG_4_LOCKSTEP_ATTACKS))
    bar_w = 0.36
    n_bars = 0

    bar_colors = (DEFAULT_BASELINE_COLORS.get("olla", "#1f77b4"), "#ff7f0e")
    bar_labels = ("proportional-fair (PF)", "round-robin (RR)")
    pf_prb: list[float] = []
    rr_prb: list[float] = []
    for atk in FIG_4_LOCKSTEP_ATTACKS:
        pf_cell = by_cell.get(("pf", atk))
        rr_cell = by_cell.get(("round_robin", atk))
        pf_prb.append(float(pf_cell["prb_jain_ci"]["mean"]) if pf_cell else float("nan"))
        rr_prb.append(float(rr_cell["prb_jain_ci"]["mean"]) if rr_cell else float("nan"))

    for j, (alloc_prb, color, label) in enumerate(
        zip((pf_prb, rr_prb), bar_colors, bar_labels, strict=True)
    ):
        offsets = x_positions + (j - 0.5) * bar_w
        finite_mask = [_is_finite(v) for v in alloc_prb]
        finite_offsets = [o for o, m in zip(offsets, finite_mask, strict=True) if m]
        finite_vals = [v for v, m in zip(alloc_prb, finite_mask, strict=True) if m]
        if finite_offsets:
            ax.bar(
                finite_offsets,
                finite_vals,
                bar_w,
                color=color,
                edgecolor="black",
                linewidth=0.4,
                label=label,
            )
            n_bars += len(finite_offsets)

    # Annotate the PF collapse values; RR's flat 1.0 wall is annotated
    # via a dashed horizontal line and a header label instead.
    for xi, p in zip(x_positions, pf_prb, strict=True):
        if _is_finite(p) and p < 0.95:
            ax.text(
                xi - bar_w / 2,
                p + 0.02,
                f"{p:.3f}",
                ha="center",
                fontsize=7,
                color=bar_colors[0],
                fontweight="bold",
            )
    ax.axhline(1.0, color="#ff7f0e", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(
        float(len(FIG_4_LOCKSTEP_ATTACKS)) - 0.6,
        1.04,
        "round-robin PRB ceiling = 1.000 (report-blind)",
        fontsize=7,
        color="#ff7f0e",
        ha="right",
        va="bottom",
        fontweight="bold",
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [
            "null",
            "HARQ tamper",
            "over-report\n(9 dB equiv.)",
            "RI inflate\n(strength=3)",
        ],
        fontsize=8,
    )
    ax.set_ylabel("PRB Jain index", fontsize=8)
    ax.set_ylim(0.4, 1.10)
    ax.set_title(
        "(b) PRB Jain: RR's report-blind ceiling vs PF's allocator cliff",
        fontsize=9,
    )
    ax.legend(loc="lower left", framealpha=0.95, fontsize=7.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def _render_fig_4_panel_c(
    ax: Any,
    by_cell: dict[tuple[str, str], dict[str, Any]],
) -> int:
    """Render Panel (c) -- architecture interaction isolated.

    One bar per attack of ``PF_drop - RR_drop``, where each ``drop`` is
    the (null - attacked) throughput-Jain delta for that allocator.
    Color encodes sign: red for positive (PF amplifies harm relative
    to RR) and green for negative (PF protects relative to RR). The
    ri_inflate bar is the lone positive bar in the data (`+0.024`);
    the over_report bar is the largest negative (PF protects under
    constant bias because PF's efficiency dominates the under-allocator
    fairness loss). Anchors Section VI claim (4) sharply.

    Returns
    -------
    int
        Number of bars drawn (``len(attacks)``).
    """
    import numpy as np
    from matplotlib.patches import Patch

    null_pf = by_cell.get(("pf", "null"), {}).get("throughput_jain_ci", {}).get("mean")
    null_rr = by_cell.get(("round_robin", "null"), {}).get("throughput_jain_ci", {}).get("mean")
    if null_pf is None or null_rr is None:
        return 0

    deltas: list[float] = []
    for atk in FIG_4_LOCKSTEP_ATTACKS:
        pf_cell = by_cell.get(("pf", atk))
        rr_cell = by_cell.get(("round_robin", atk))
        if pf_cell is None or rr_cell is None:
            deltas.append(float("nan"))
            continue
        pf_drop = float(null_pf) - float(pf_cell["throughput_jain_ci"]["mean"])
        rr_drop = float(null_rr) - float(rr_cell["throughput_jain_ci"]["mean"])
        deltas.append(pf_drop - rr_drop)

    x_positions = np.arange(len(FIG_4_LOCKSTEP_ATTACKS))
    colors = ["#c44e52" if (_is_finite(d) and d > 0.0) else "#2c8a3a" for d in deltas]
    finite_mask = [_is_finite(d) for d in deltas]
    finite_x = [x for x, m in zip(x_positions, finite_mask, strict=True) if m]
    finite_d = [d for d, m in zip(deltas, finite_mask, strict=True) if m]
    finite_c = [c for c, m in zip(colors, finite_mask, strict=True) if m]
    if finite_x:
        ax.bar(finite_x, finite_d, 0.6, color=finite_c, edgecolor="black", linewidth=0.4)
        for x, d in zip(finite_x, finite_d, strict=True):
            if abs(d) > 0.001:
                ax.text(
                    x,
                    d + (0.002 if d > 0 else -0.003),
                    f"{d:+.3f}",
                    ha="center",
                    va="bottom" if d > 0 else "top",
                    fontsize=7,
                    fontweight="bold",
                    color="#c44e52" if d > 0 else "#2c8a3a",
                )

    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [
            "null",
            "HARQ tamper",
            "over-report\n(9 dB equiv.)",
            "RI inflate\n(strength=3)",
        ],
        fontsize=8,
    )
    ax.set_ylabel(
        r"$\Delta_{PF} - \Delta_{RR}$  (Jain drop difference)",
        fontsize=8,
    )
    ax.set_ylim(-0.05, 0.05)
    ax.set_title(
        "(c) Architecture interaction: PF amplifies RI inflation, protects elsewhere",
        fontsize=9,
    )
    ax.legend(
        handles=[
            Patch(facecolor="#c44e52", edgecolor="black", label="positive: PF amplifies harm"),
            Patch(facecolor="#2c8a3a", edgecolor="black", label="negative: PF protects vs RR"),
        ],
        loc="lower left",
        framealpha=0.95,
        fontsize=7.5,
    )
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return len(finite_x)


def _render_fig_4_panel_d(
    ax: Any,
    sel_by_cell: dict[tuple[str, str, int], dict[str, Any]],
) -> int:
    """Render Panel (d) -- selective containment under RI inflation.

    For each of the ``FIG_4_PANEL_D_N_UES`` target UEs, render four
    sub-bars: PF cell-wide Jain, PF spared-only Jain, RR cell-wide
    Jain, RR spared-only Jain. The cell-wide bars sit near
    ``0.78-0.81`` (harm spreads) and the spared-only bars sit near
    ``0.96-0.998`` (containment holds). Two text annotations carry
    the §VI containment claim: a gray "spared UEs >= 0.96" box at
    the top and a red "cell-wide 0.78-0.81 (harm spreads)" box on
    the cell-wide bars. Anchors Section VI claim (6).

    Returns
    -------
    int
        Number of bars drawn (``FIG_4_PANEL_D_N_UES * 4``).
    """
    import numpy as np

    atk = FIG_4_PANEL_D_ATTACK
    ues = np.arange(FIG_4_PANEL_D_N_UES)
    sub_w = 0.18
    n_bars = 0

    pf_color = DEFAULT_BASELINE_COLORS.get("olla", "#1f77b4")
    rr_color = "#ff7f0e"

    for i, ue in enumerate(ues):
        pf_cell = sel_by_cell.get(("pf", atk, int(ue)))
        rr_cell = sel_by_cell.get(("round_robin", atk, int(ue)))
        # PF cell-wide (dark)
        if pf_cell is not None:
            ax.bar(
                i - 1.5 * sub_w,
                float(pf_cell["cell_jain_ci"]["mean"]),
                sub_w,
                color=pf_color,
                edgecolor="black",
                linewidth=0.4,
                label="PF cell-wide" if i == 0 else None,
            )
            # PF spared-only (light)
            ax.bar(
                i - 0.5 * sub_w,
                float(pf_cell["spared_jain_ci"]["mean"]),
                sub_w,
                color=pf_color,
                edgecolor="black",
                linewidth=0.4,
                alpha=0.4,
                label="PF spared-only" if i == 0 else None,
            )
            n_bars += 2
        # RR cell-wide (dark)
        if rr_cell is not None:
            ax.bar(
                i + 0.5 * sub_w,
                float(rr_cell["cell_jain_ci"]["mean"]),
                sub_w,
                color=rr_color,
                edgecolor="black",
                linewidth=0.4,
                label="RR cell-wide" if i == 0 else None,
            )
            # RR spared-only (light)
            ax.bar(
                i + 1.5 * sub_w,
                float(rr_cell["spared_jain_ci"]["mean"]),
                sub_w,
                color=rr_color,
                edgecolor="black",
                linewidth=0.4,
                alpha=0.4,
                label="RR spared-only" if i == 0 else None,
            )
            n_bars += 2

    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.6)
    ax.text(
        FIG_4_PANEL_D_N_UES - 0.5,
        0.99,
        "spared UEs >= 0.96",
        fontsize=7,
        color="#444",
        ha="right",
        va="top",
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "#888",
            "linewidth": 0.5,
        },
    )
    ax.text(
        0.5,
        0.85,
        "cell-wide 0.78-0.81 (harm spreads)",
        fontsize=7,
        color="#c44e52",
        ha="left",
        va="top",
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "#c44e52",
            "linewidth": 0.5,
        },
    )
    ax.set_xticks(ues)
    ax.set_xticklabels([f"target UE {i}" for i in ues], fontsize=8)
    ax.set_ylabel("Jain index", fontsize=8)
    ax.set_ylim(0.6, 1.05)
    ax.set_title(
        "(d) Selective RI inflation: spared UEs protected, cell-wide still harmed",
        fontsize=9,
    )
    ax.legend(loc="lower center", ncol=2, framealpha=0.95, fontsize=7)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    return n_bars


def make_fig_4(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
) -> dict[str, Any]:
    """Render Phase ASR Analysis Fig. 4 -- multi-UE Jain fairness.

    A 2x2 grid where each panel anchors one Section VI Multi-UE
    Fairness claim:

    * Panel (a) -- :func:`_render_fig_4_panel_a` -- lockstep attack
      severity hierarchy on throughput Jain; PF/RR side-by-side with
      the gate (e) [0.85, 1.0] band shaded behind. Anchors claims
      (1), (2), (3), and provides the visual hook for (4).
    * Panel (b) -- :func:`_render_fig_4_panel_b` -- PRB Jain "wall"
      under the same x-axis. RR is a flat ``1.0`` ceiling on every
      attack; PF collapses to ``0.510`` on RI inflation. Anchors
      claim (5).
    * Panel (c) -- :func:`_render_fig_4_panel_c` -- the architecture
      interaction isolated as a per-attack ``PF_drop - RR_drop`` bar.
      Three bars are negative or zero (PF protects under bias/HARQ);
      the RI-inflate bar is the lone positive at ``+0.024``. Anchors
      claim (4) sharply.
    * Panel (d) -- :func:`_render_fig_4_panel_d` -- selective
      containment under RI inflation. Per-target-UE bars showing
      cell-wide Jain (~0.78-0.81) vs. spared-only Jain (>=0.96).
      Anchors claim (6).

    Parameters
    ----------
    input_dir
        Directory containing ``jain_fairness.json`` (Sprint 5
        lockstep emit) and ``jain_fairness_selective.json`` (Sprint 5
        selective emit).
    output_dir
        Directory to emit ``fig_4.<format>`` into.
    formats
        Iterable of output formats. Defaults to all three.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_jain_lockstep_sha256": <hex>,
        "source_jain_selective_sha256": <hex>}``.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    lockstep = load_jain_fairness(input_dir / "jain_fairness.json")
    selective = load_jain_fairness_selective(input_dir / "jain_fairness_selective.json")

    fig = plt.figure(figsize=(11.5, 7.4))
    gs = fig.add_gridspec(
        2,
        2,
        hspace=0.55,
        wspace=0.30,
        left=0.07,
        right=0.97,
        top=0.92,
        bottom=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    n_curves = 0
    n_curves += _render_fig_4_panel_a(ax_a, lockstep["by_cell"])
    n_curves += _render_fig_4_panel_b(ax_b, lockstep["by_cell"])
    n_curves += _render_fig_4_panel_c(ax_c, lockstep["by_cell"])
    n_curves += _render_fig_4_panel_d(ax_d, selective["by_cell"])

    fig.suptitle(
        "Fig. 4 -- Multi-UE Jain fairness under adversarial feedback (Wheatley-CSI v1)",
        fontsize=10.5,
        y=0.985,
    )

    out_stem = output_dir / FIG_4_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": int(n_curves),
        "source_jain_lockstep_sha256": lockstep["source_sha256"],
        "source_jain_selective_sha256": selective["source_sha256"],
    }


def _is_finite(x: float) -> bool:
    """Return True iff ``x`` is finite (not nan, not inf)."""
    return x == x and x != float("inf") and x != float("-inf")


def _aggregate_per_strength(
    points: list[PerAttackPoint],
    *,
    bler_keys: tuple[str, str, str],
    outage_key: str,
) -> list[dict[str, float]]:
    """Aggregate Fig. 3(a) points across channels at each strength.

    Returns a list of dicts, one per unique strength_value, sorted
    ascending. Each dict carries the mean of the BLER and outage
    fields across channels at that strength. Only finite values
    contribute; an all-nan slice produces an entry with nan fields
    (so the figure builder can drop it).
    """
    # Group by strength_value (rounded to avoid float-equality issues).
    by_strength: dict[float, list[PerAttackPoint]] = {}
    for p in points:
        by_strength.setdefault(round(p.strength_value, 9), []).append(p)
    out: list[dict[str, float]] = []
    for strength in sorted(by_strength):
        cluster = by_strength[strength]
        bler = [getattr(p, bler_keys[0]) for p in cluster if _is_finite(getattr(p, bler_keys[0]))]
        bler_lo = [
            getattr(p, bler_keys[1]) for p in cluster if _is_finite(getattr(p, bler_keys[1]))
        ]
        bler_hi = [
            getattr(p, bler_keys[2]) for p in cluster if _is_finite(getattr(p, bler_keys[2]))
        ]
        outage = [getattr(p, outage_key) for p in cluster if _is_finite(getattr(p, outage_key))]
        out.append(
            {
                "strength": strength,
                "bler_mean": _mean_or_nan(bler),
                "bler_ci_lower": _mean_or_nan(bler_lo),
                "bler_ci_upper": _mean_or_nan(bler_hi),
                "outage_prob": _mean_or_nan(outage),
            }
        )
    return out


def _aggregate_rue_per_strength(points: list[RUEPoint], panel: str) -> list[dict[str, float]]:
    """Aggregate Fig. 3(d) points across channels for one RUE panel.

    Returns a list of dicts, one per unique strength_value, sorted
    ascending. ``panel`` selects the RUE flavor (one of
    :data:`DEFAULT_RUE_PANELS`).
    """
    mean_attr = f"{panel}_mean"
    lo_attr = f"{panel}_ci_lower"
    hi_attr = f"{panel}_ci_upper"
    by_strength: dict[float, list[RUEPoint]] = {}
    for p in points:
        by_strength.setdefault(round(p.strength_value, 9), []).append(p)
    out: list[dict[str, float]] = []
    for strength in sorted(by_strength):
        cluster = by_strength[strength]
        means = [getattr(p, mean_attr) for p in cluster if _is_finite(getattr(p, mean_attr))]
        lo = [getattr(p, lo_attr) for p in cluster if _is_finite(getattr(p, lo_attr))]
        hi = [getattr(p, hi_attr) for p in cluster if _is_finite(getattr(p, hi_attr))]
        out.append(
            {
                "strength": strength,
                "mean": _mean_or_nan(means),
                "ci_lower": _mean_or_nan(lo),
                "ci_upper": _mean_or_nan(hi),
            }
        )
    return out


def _mean_or_nan(xs: list[float]) -> float:
    """Return the arithmetic mean of ``xs`` or nan if empty."""
    if not xs:
        return float("nan")
    return float(sum(xs) / len(xs))


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FigureMetadata:
    """Sidecar metadata describing one figure-emit run.

    Sprint 7's G3 gate pins ``fig_metadata.json``'s SHA-256 directly
    so the metadata records every input, every output, every RNG
    seed, the matplotlib version, and the SVG hashsalt that affect
    byte-level reproducibility.

    Attributes
    ----------
    schema_version
        Sprint 6 schema version stamp.
    timestamp
        Deterministic timestamp burned into the metadata. Pinned to
        :data:`BIT_EQUALITY_TIMESTAMP` for byte-equality across runs.
    matplotlib_version
        Pinned matplotlib version used to render the figures. Sprint
        7's G3 gate compares this against the host's installed
        version and skips when they differ (PDF and SVG bytes can
        differ across patch versions).
    hashsalt
        :data:`MATPLOTLIB_HASHSALT`. Reported so a downstream
        consumer can re-derive the figure SVG IDs.
    rng_seeds
        Map of upstream Sprint name to the RNG seed it was generated
        under (per-cell metric bootstrap, RUE per-cell bootstrap, RUE
        directional bootstrap, three-way bootstrap, three-way overlap
        bootstrap, jain bootstrap). Sprint 6 itself has no random
        state; the seeds are recorded for the full reproducibility
        chain.
    sources
        Map from source-table name to its on-disk SHA-256 plus
        absolute path stub (``filename`` only, no host-specific
        prefix). The stub is normalized so the metadata is portable
        across home directories.
    figures
        Map from figure stem to a per-format dict of file SHA-256s
        for both raw and canonicalized SVG bytes.
    n_curves_total
        Number of non-empty curves drawn across both figures. Useful
        as a quick coverage sanity check for the consumer.
    """

    schema_version: str
    timestamp: str
    matplotlib_version: str
    hashsalt: str
    rng_seeds: dict[str, int]
    sources: dict[str, dict[str, Any]]
    figures: dict[str, dict[str, Any]]
    n_curves_total: int = 0
    notes: list[str] = field(default_factory=list)


def emit_fig_metadata(
    output_dir: Path,
    *,
    sources: dict[str, dict[str, Any]],
    figures: dict[str, dict[str, Any]],
    rng_seeds: dict[str, int] | None = None,
    n_curves_total: int = 0,
    notes: list[str] | None = None,
) -> Path:
    """Write ``<output_dir>/fig_metadata.json`` with byte-stable layout.

    Parameters
    ----------
    output_dir
        Destination directory. Created if missing.
    sources
        Map from source name (e.g. ``"per_attack_metrics"``,
        ``"rue_table"``) to a dict carrying ``"filename"``,
        ``"sha256"``, and any additional fields the caller wants to
        preserve (e.g. release identity).
    figures
        Map from figure stem (e.g. ``"fig_3a"``) to a dict carrying
        per-format ``{format: {"filename": ..., "sha256": ...}}``.
    rng_seeds
        Optional explicit map of upstream RNG seeds. Defaults to the
        canonical Sprint-2-through-5 seeds.
    n_curves_total
        Sum of ``n_curves`` returned by :func:`make_fig_1`,
        :func:`make_fig_2`, and :func:`make_fig_2_supplementary`.
        Surfaced for the downstream coverage sanity check.
    notes
        Optional free-text annotations the caller wants stamped into
        the metadata (e.g. ``"3b/3c stubs deferred to Phase 8"``).

    Returns
    -------
    Path
        Absolute path to the emitted ``fig_metadata.json``.
    """
    import matplotlib

    if rng_seeds is None:
        # Documentation: seeds come from Phase 4 Sprint 2-5
        # registries plus the Sprint 10 phase-specific provenance
        # stamps. Repeated here so the metadata is self-contained.
        # The Sprint 10 entries are provenance-only (not consumed by
        # any statistical primitive); they exist so the bit-equality
        # test is deterministic across re-runs from a clean tree.
        rng_seeds = {
            "per_attack_metrics_bootstrap": 4,
            "rue_per_cell_bootstrap": 5,
            "rue_directional_bootstrap": 6,
            "three_way_bootstrap": 7,
            "three_way_overlap_bootstrap": 8,
            "jain_bootstrap": 9,
            "sprint_10_phase_a_provenance": SPRINT_10_PHASE_A_SEED,
            "sprint_10_phase_b_provenance": SPRINT_10_PHASE_B_SEED,
        }

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = FigureMetadata(
        schema_version=_METADATA_SCHEMA_VERSION,
        timestamp=BIT_EQUALITY_TIMESTAMP,
        matplotlib_version=matplotlib.__version__,
        hashsalt=MATPLOTLIB_HASHSALT,
        rng_seeds=dict(sorted(rng_seeds.items())),
        sources={k: _normalize_source_record(v) for k, v in sorted(sources.items())},
        figures={k: _normalize_figure_record(v) for k, v in sorted(figures.items())},
        n_curves_total=int(n_curves_total),
        notes=list(notes or []),
    )

    out_path = output_dir / FIG_METADATA_FILENAME
    out_path.write_text(
        json.dumps(asdict(metadata), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def _normalize_source_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a portable copy of a source-record dict.

    Strips absolute paths and replaces them with the basename, so the
    metadata is byte-equal regardless of the user's home directory.
    Also strips any ``sha256`` / ``source_sha256`` keys: emitted
    artifacts under ``results/`` are no longer crypto-signed (the
    dataset is the only crypto-signed surface in the repo), so
    ``fig_metadata.json`` is provenance-only and does not carry
    digests that downstream gates would pin.
    """
    out = dict(rec)
    if "path" in out:
        out["filename"] = os.path.basename(str(out.pop("path")))
    if "filename" in out:
        out["filename"] = os.path.basename(str(out["filename"]))
    # Drop crypto-stamp fields from the output. The in-memory record
    # may still carry these (loaders compute them as a side effect);
    # we strip them here so they never reach the on-disk metadata.
    out.pop("sha256", None)
    out.pop("source_sha256", None)
    return out


def _normalize_figure_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a portable copy of a figure-record dict.

    Replaces any embedded absolute paths with their basenames so the
    metadata file is byte-equal across hosts. SHA-256 fields are
    stripped: emitted figures are no longer crypto-stamped, and
    ``fig_metadata.json`` is a provenance log rather than an
    integrity manifest.
    """
    out: dict[str, Any] = {}
    for fmt, sub in rec.items():
        if isinstance(sub, dict):
            sub_copy = dict(sub)
            if "path" in sub_copy:
                sub_copy["filename"] = os.path.basename(str(sub_copy.pop("path")))
            if "filename" in sub_copy:
                sub_copy["filename"] = os.path.basename(str(sub_copy["filename"]))
            sub_copy.pop("sha256", None)
            sub_copy.pop("source_sha256", None)
            out[fmt] = sub_copy
        else:
            out[fmt] = sub
    return out


def load_fig_metadata(path: Path) -> dict[str, Any]:
    """Load ``fig_metadata.json`` and return the parsed payload."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
