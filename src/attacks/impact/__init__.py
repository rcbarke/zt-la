"""Phase 4 -- Attack-impact analysis on the frozen Wheatley-CSI v1 release.

This package is replay-only: it does not generate new traces. It loads
the frozen Wheatley-CSI v1 release archive produced by Phase 3 and
emits the per-attack-class metric tables, the directional CI
contrasts, and the paper figure inputs that paper Sec. VI calls out as
the headline RQ1 result.

Sprint-by-sprint surface
------------------------
Phase 4 lands in seven gated sprints; each sprint adds one or two
modules to this package:

* Sprint 1 -- :mod:`attacks.impact.replay`. Frozen-release loader
  with manifest-rehash integrity check and paired-leg iterator. This
  is the foundation every later sprint binds to.
* Sprint 2 -- :mod:`attacks.impact.per_attack_metrics`. BLER, outage,
  MCS variance, deadline-miss probability, recovery time per
  ``(channel, attack, strength, baseline)`` cell.
* Sprint 3 -- :mod:`attacks.impact.rue_emitter`. Full RUE family
  (``rue_sched``, ``rue_good``, ``rue_waste``, ``delta_rue_good``)
  with paired-bootstrap CIs.
* Sprint 4 -- :mod:`attacks.impact.three_way_separation`. The
  OLLA / vanilla SALAD / SALAD-with-CQI three-way contrast that
  paper Sec. III highlights, plus the SALAD-with-CQI 5-10 slot
  transient metric and the vanilla-SALAD MCS-layer immunity claim.
* Sprint 5 -- :mod:`attacks.impact.jain_fairness`. Multi-UE Jain
  fairness curve under attack strength.
* Sprint 6 -- :mod:`attacks.impact.figures` plus
  ``scripts/10_make_paper_figures.py``. Paper-figure builders and
  loaders for Fig. 3(a) (BLER / outage vs strength) and Fig. 3(d)
  (RUE family). Fig. 3(b) and Fig. 3(c) are Phase 8 deliverables.
* Sprint 7 -- Phase 4 acceptance gates (G1 / G2 / G3) wired through
  ``scripts/02_run_attack_impact.py --gates g1,g2,g3``.

Out of scope for Phase 4
------------------------
* Verifier (RQ2 / Phase 5).
* PPO-ZT-LA (RQ3 / Phase 7).
* Resilient LA evaluation under defenses (Phase 8).
* Online SRK (Phase 9).
* RQ5 timing/compute study (deferred to future work in the paper).
* Hard-guard OLLA evaluation (deferred to future work in the paper).
"""

from __future__ import annotations

from attacks.impact.figures import (
    BIT_EQUALITY_TIMESTAMP,
    DEFAULT_ATTACK_FAMILIES,
    DEFAULT_BASELINES,
    DEFAULT_CHANNELS,
    DEFAULT_RUE_PANELS,
    FIG_3A_FILENAME_STEM,
    FIG_3D_FILENAME_STEM,
    FIG_METADATA_FILENAME,
    MATPLOTLIB_HASHSALT,
    FigureMetadata,
    PerAttackPoint,
    RUEPoint,
    build_fig_3a_points,
    build_fig_3d_points,
    canonicalize_svg_bytes,
    configure_matplotlib_for_reproducibility,
    emit_fig_metadata,
    load_fig_metadata,
    load_jain_fairness,
    load_per_attack_metrics_dir,
    load_rue_table,
    load_three_way_separation,
    make_fig_3a,
    make_fig_3d,
    save_figure_canonically,
    sha256_of_bytes,
    sha256_of_file,
)
from attacks.impact.jain_fairness import (
    DEFAULT_JAIN_ALLOCATORS,
    DEFAULT_JAIN_ATTACKS,
    DEFAULT_JAIN_RNG_SEED,
    JainFairnessSummary,
    PerCellJain,
    compute_per_cell_jain,
    emit_jain_fairness_table,
    per_ue_allocated_re,
    prb_jain_index,
)
from attacks.impact.per_attack_metrics import (
    ATTACK_FAMILIES,
    DEFAULT_PER_ATTACK_RNG_SEED,
    PerCellMetrics,
    PerCellSummary,
    attack_family_for,
    bler_observed_column,
    compute_per_cell_metrics,
    emit_per_attack_metrics_table,
)
from attacks.impact.replay import (
    FrozenRelease,
    PairedLegResult,
    iter_paired_legs,
    load_frozen_release,
)
from attacks.impact.rue_emitter import (
    DEFAULT_RUE_DIRECTIONAL_RNG_SEED,
    DEFAULT_RUE_RNG_SEED,
    DirectionalContrast,
    PerCellRUE,
    RUETableSummary,
    compute_directional_contrast,
    compute_per_cell_rue,
    emit_rue_table,
)
from attacks.impact.three_way_separation import (
    DEFAULT_OVERLAP_RNG_SEED,
    DEFAULT_THREE_WAY_RNG_SEED,
    DEFAULT_TRANSIENT_WINDOW_END,
    DEFAULT_TRANSIENT_WINDOW_START,
    GATE_B_RNG_SEED_OLLA_VS_SALAD,
    GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD,
    MCS_LAYER_IMMUNITY_ATTACKS,
    MCSDivergenceClaim,
    OverlapTestResult,
    ThreeWayContrast,
    ThreeWaySeparationSummary,
    TransientWindowMetric,
    compute_mcs_divergence_claim,
    compute_overlap_test,
    compute_three_way_contrast,
    compute_transient_window_metric,
    emit_three_way_separation_table,
)

__all__ = [
    "ATTACK_FAMILIES",
    "BIT_EQUALITY_TIMESTAMP",
    "DEFAULT_ATTACK_FAMILIES",
    "DEFAULT_BASELINES",
    "DEFAULT_CHANNELS",
    "DEFAULT_JAIN_ALLOCATORS",
    "DEFAULT_JAIN_ATTACKS",
    "DEFAULT_JAIN_RNG_SEED",
    "DEFAULT_OVERLAP_RNG_SEED",
    "DEFAULT_PER_ATTACK_RNG_SEED",
    "DEFAULT_RUE_DIRECTIONAL_RNG_SEED",
    "DEFAULT_RUE_PANELS",
    "DEFAULT_RUE_RNG_SEED",
    "DEFAULT_THREE_WAY_RNG_SEED",
    "DEFAULT_TRANSIENT_WINDOW_END",
    "DEFAULT_TRANSIENT_WINDOW_START",
    "FIG_3A_FILENAME_STEM",
    "FIG_3D_FILENAME_STEM",
    "FIG_METADATA_FILENAME",
    "GATE_B_RNG_SEED_OLLA_VS_SALAD",
    "GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD",
    "MATPLOTLIB_HASHSALT",
    "MCS_LAYER_IMMUNITY_ATTACKS",
    "DirectionalContrast",
    "FigureMetadata",
    "FrozenRelease",
    "JainFairnessSummary",
    "MCSDivergenceClaim",
    "OverlapTestResult",
    "PairedLegResult",
    "PerAttackPoint",
    "PerCellJain",
    "PerCellMetrics",
    "PerCellRUE",
    "PerCellSummary",
    "RUEPoint",
    "RUETableSummary",
    "ThreeWayContrast",
    "ThreeWaySeparationSummary",
    "TransientWindowMetric",
    "attack_family_for",
    "bler_observed_column",
    "build_fig_3a_points",
    "build_fig_3d_points",
    "canonicalize_svg_bytes",
    "compute_directional_contrast",
    "compute_mcs_divergence_claim",
    "compute_overlap_test",
    "compute_per_cell_jain",
    "compute_per_cell_metrics",
    "compute_per_cell_rue",
    "compute_three_way_contrast",
    "compute_transient_window_metric",
    "configure_matplotlib_for_reproducibility",
    "emit_fig_metadata",
    "emit_jain_fairness_table",
    "emit_per_attack_metrics_table",
    "emit_rue_table",
    "emit_three_way_separation_table",
    "iter_paired_legs",
    "load_fig_metadata",
    "load_frozen_release",
    "load_jain_fairness",
    "load_per_attack_metrics_dir",
    "load_rue_table",
    "load_three_way_separation",
    "make_fig_3a",
    "make_fig_3d",
    "per_ue_allocated_re",
    "prb_jain_index",
    "save_figure_canonically",
    "sha256_of_bytes",
    "sha256_of_file",
]
