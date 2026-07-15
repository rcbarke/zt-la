"""Phase 4 Sprint 10 Phase C -- Paper-artifact driver.

CLI entry point that loads the Sprint 1-9 result tables under
``results/rq1/`` and emits the Phase-4 Phase-C paper-artifact set:

* ``table_1_attack_success_contrasts.{tex,csv,md}``
* ``table_2_multiue_jain_fairness.{tex,csv,md}``
* ``table_3_rue_waste_across_threats.{tex,csv,md}``
* ``dataset_description.{tex,md}``
* ``dataset_axes_table.{tex,csv,md}``
* ``discussion_metrics.json``
* ``tables_metadata.json`` -- non-crypto provenance index for the above

Sprint 11 cleanup: SHA-256 stamping has been removed from the paper-
artifact tree. The dataset itself (under ``dataset/wheatley_csi/
manifests/v1/``) is the only crypto-signed surface in the repository;
``tables_metadata.json`` is now a build-provenance log listing emitted
filenames, not an integrity manifest.

Phase 8 Sprint 8.4 adds the OPT-IN ``--defense`` mode, which emits ONLY
the Section V defense artifacts into ``--defense-output-dir`` and exits
(the frozen rq1 pipeline above is never entered in that mode):

* ``table_4_zt_csi_verifier.{tex,csv,md}`` -- the ONE defense table
* ``algorithm_ppo_zt_la.tex`` -- the ONE defense algorithm float
* ``defense_metrics.json`` -- the DEF-G5 claim-anchor surface
* ``defense_{ladder_summary,detection_summary,compute_envelope}.tex``
  -- non-float Section V body snippets
* ``defense_artifacts_metadata.json`` -- provenance log

The ONE defense figure is emitted by ``scripts/10_make_paper_figures.py
--fig-defense`` (same Sprint 8.4 float budget).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

SPRINT_10_PHASE_C_SEED: int = 19
"""Bootstrap RNG seed allocated to Sprint 10 Phase C provenance.

Sprint 6 / Sprint 10 Phase A and Phase B claimed seeds 17 and 18
(see :data:`attacks.impact.figures.SPRINT_10_PHASE_A_SEED` and
:data:`attacks.impact.figures.SPRINT_10_PHASE_B_SEED`); Phase C
takes the next slot. This seed is recorded in
``tables_metadata.json`` for provenance only -- the table emitters
themselves do not draw randomness (no bootstrap on the writer
side; everything is pre-computed in the Sprint 1-9 result tables).
"""


_LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/11_make_paper_artifacts.py",
        description=(
            "Phase 4 Sprint 10 Phase C paper-artifact driver. Emits the "
            "three contrast tables, the dataset description block, and the "
            "discussion-metrics JSON from the Sprint 1-9 result tables."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/rq1"),
        help="Directory containing the Sprint 1-9 result tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/rq1"),
        help="Destination for the Phase C artifacts. Created if absent.",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=Path("configs"),
        help="Path to the configs/ directory used by the dataset-description emitter.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=None,
        help=(
            "Path to the live v1 dataset manifest. The dataset description "
            "renders the dataset SHA from this file. Defaults to "
            "dataset/wheatley_csi/manifests/v1/manifest.json relative to "
            "the working directory."
        ),
    )
    parser.add_argument(
        "--no-emit",
        action="store_true",
        help=(
            "Parse args and walk inputs, but skip writes. Useful for "
            "validating the input tree without producing files."
        ),
    )
    parser.add_argument(
        "--skip-table-1",
        action="store_true",
        help="Skip Table 1 (attack-success contrasts).",
    )
    parser.add_argument(
        "--skip-table-2",
        action="store_true",
        help="Skip Table 2 (multi-UE Jain fairness).",
    )
    parser.add_argument(
        "--skip-table-3",
        action="store_true",
        help="Skip Table 3 (RUE waste across threats).",
    )
    parser.add_argument(
        "--skip-discussion",
        action="store_true",
        help="Skip the discussion-metrics JSON emit.",
    )
    parser.add_argument(
        "--skip-dataset-description",
        action="store_true",
        help="Skip the dataset description and axes table emit.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce stderr noise to errors only.",
    )
    parser.add_argument(
        "--defense",
        action="store_true",
        help=(
            "Phase 8 Sprint 8.4 mode: emit ONLY the Section V defense "
            "artifacts (Table 4 CSI Verifier, defense_metrics.json, the "
            "PPO-ZT-LA algorithm float, and the non-float body snippets) "
            "into --defense-output-dir, then exit. The frozen Phase-4 "
            "rq1 pipeline is never touched in this mode, so the default "
            "(no-flag) invocation stays byte-identical."
        ),
    )
    parser.add_argument(
        "--detection-metrics",
        type=Path,
        default=Path("results/rq2/detection_metrics.json"),
        help="Sprint 6.2 detection surface (Table 4 + RQ2 findings).",
    )
    parser.add_argument(
        "--defended-rue-metrics",
        type=Path,
        default=Path("results/rq4/defended_rue_metrics.json"),
        help="Sprint 8.2 defended-RUE surface (ladder findings).",
    )
    parser.add_argument(
        "--timing-metrics",
        type=Path,
        default=Path("results/rq5/timing_compute_metrics.json"),
        help="Sprint 8.3 timing surface (RQ5 compute envelope).",
    )
    parser.add_argument(
        "--defense-output-dir",
        type=Path,
        default=Path("results/defense"),
        help="Destination for the Sprint 8.4 defense artifacts.",
    )
    parser.add_argument(
        "--split-kind",
        type=str,
        default="blocked_kfold",
        help=(
            "Detection split kind for Table 4 and the RQ2 findings "
            "(default: blocked_kfold, the held-out test partition; "
            "ood_by_attack_family is the OOD split, whose story stays "
            "in prose)."
        ),
    )
    parser.add_argument(
        "--rl-kpi",
        action="store_true",
        help=(
            "Sprint R2.4 mode: emit ONLY the Part II RL KPI artifacts "
            "(Table IV RL constraint & intervention economy + its "
            "claim-anchor sidecar, and -- when --training-diagnostics "
            "paths are given -- the K5/K6 training-diagnostics table) "
            "into --rl-output-dir, then exit. OPT-IN, mirroring "
            "--defense, so the frozen rq1 and Sprint-8.4 pipelines are "
            "untouched by default."
        ),
    )
    parser.add_argument(
        "--resilient-la-metrics",
        type=Path,
        default=Path("results/rq3/resilient_la_metrics.json"),
        help=(
            "Sprint 8.1 + R2.1 stratified RQ3 surface (the Table IV "
            "source; producer: scripts/06_eval_resilient_la.py)."
        ),
    )
    parser.add_argument(
        "--training-diagnostics",
        type=Path,
        nargs="*",
        default=[],
        help=(
            "One training_diagnostics.json per learner run (Sprint R2.2 "
            "trainer emits) for the K5/K6 table. Omit to emit Table IV "
            "only (the diagnostics table needs the R3.4 training runs)."
        ),
    )
    parser.add_argument(
        "--rl-output-dir",
        type=Path,
        default=Path("results/rl_kpi"),
        help="Destination for the Sprint R2.4 RL KPI artifacts.",
    )
    parser.add_argument(
        "--rl-baseline",
        type=str,
        default="olla",
        help=(
            "Host baseline_controller stratum for Table IV (default: "
            "olla, matching the defense figure)."
        ),
    )
    parser.add_argument(
        "--rl-strength",
        type=float,
        default=9.0,
        help="Canonical operating strength (dB) for Table IV (default: 9.0).",
    )
    parser.add_argument(
        "--rl-traffic",
        type=str,
        default="urllc_low_rate_udp",
        help=(
            "Traffic-profile stratum for Table IV (default: "
            "urllc_low_rate_udp; the builder fails loudly listing the "
            "profiles present on an ambiguous or empty filter)."
        ),
    )
    parser.add_argument(
        "--rl-controllers",
        type=str,
        default=",".join(
            (
                "nominal_no_defense",
                "hard_guard",
                "direct_mcs_rl",
                "dqn",
                "full_ppo_zt_la_9d",
                "full_ppo_zt_la_fch",
            )
        ),
        help=(
            "Comma-separated controller legs for Table IV rows. Default "
            "is the Part II six-controller set; the builder fails "
            "loudly listing the legs present when a requested leg is "
            "absent from any selected cell."
        ),
    )
    parser.add_argument(
        "--rl-headline-controller",
        type=str,
        default="full_ppo_zt_la_fch",
        help=(
            "Controller whose K4 range is pinned as the Table IV "
            "sidecar headline (the Sec. VI-B 'recovers goodput above "
            "quarantine' range; default: the Run-5 f_ch residual)."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Input-loading helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file. Raises FileNotFoundError if absent."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"missing input table: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _maybe_load_json(path: Path) -> dict[str, Any] | None:
    """Like :func:`_load_json` but returns ``None`` on missing file."""
    p = Path(path).resolve()
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase 8 Sprint 8.4 -- Section V defense pipeline (opt-in; rq1 untouched)
# ---------------------------------------------------------------------------


def _run_defense_pipeline(args: argparse.Namespace) -> int:
    """Emit the Sprint 8.4 Section V defense artifacts and return.

    The Phase-8 float budget lands here minus the figure (which lives in
    ``scripts/10_make_paper_figures.py --fig-defense``): Table 4 (the
    Zero-Trust CSI Verifier ablation grid, three formats), the PPO-ZT-LA
    algorithm float, ``defense_metrics.json`` (the DEF-G5 claim-anchor
    surface), the three non-float body snippets, and a
    ``defense_artifacts_metadata.json`` provenance log. All writes are
    byte-stable; ``--no-emit`` walks the inputs without writing.
    """
    from attacks.impact.defense_artifacts import (
        DefenseArtifactError,
        build_defense_metrics,
        build_verifier_table_rows,
        emit_defense_body_snippets,
        emit_ppo_zt_la_algorithm,
        emit_verifier_table,
        load_algorithm_params,
        load_defended_rue_metrics,
        load_detection_metrics,
        load_timing_metrics,
        write_defense_metrics,
    )

    defense_output_dir = Path(args.defense_output_dir).resolve()
    try:
        detection_payload = load_detection_metrics(Path(args.detection_metrics).resolve())
        rue_payload = load_defended_rue_metrics(Path(args.defended_rue_metrics).resolve())
        timing_payload = load_timing_metrics(Path(args.timing_metrics).resolve())
        algorithm_params = load_algorithm_params(Path(args.configs_root).resolve())
        table_rows = build_verifier_table_rows(detection_payload, split_kind=str(args.split_kind))
        defense_metrics = build_defense_metrics(
            rue_payload=rue_payload,
            detection_payload=detection_payload,
            timing_payload=timing_payload,
            split_kind=str(args.split_kind),
        )
    except DefenseArtifactError as exc:
        _LOG.error("defense pipeline failed: %s", exc)
        return 2

    if args.no_emit:
        _LOG.info(
            "--no-emit: defense inputs validated (%d table rows, %d headline findings); "
            "no files written.",
            len(table_rows),
            len(defense_metrics.get("headline_defense_findings", {})),
        )
        return 0

    table_result = emit_verifier_table(
        table_rows, output_dir=defense_output_dir, split_kind=str(args.split_kind)
    )
    metrics_path = write_defense_metrics(defense_metrics, output_dir=defense_output_dir)
    algorithm_path = emit_ppo_zt_la_algorithm(defense_output_dir, params=algorithm_params)
    snippet_paths = emit_defense_body_snippets(defense_metrics, output_dir=defense_output_dir)

    metadata = {
        "schema_version": defense_metrics["schema_version"],
        "phase": 8,
        "sprint": "8.4",
        "task": "section_v_defense_artifacts",
        "float_budget": {
            "figure": "fig_5_defense_ladder (scripts/10_make_paper_figures.py --fig-defense)",
            "table": table_result.stem,
            "algorithm": algorithm_path.name,
        },
        "artifacts": {
            "table_4": {fmt: p.name for fmt, p in table_result.paths.items()},
            "defense_metrics": metrics_path.name,
            "algorithm": algorithm_path.name,
            "body_snippets": {k: p.name for k, p in sorted(snippet_paths.items())},
        },
        "sources": {
            "detection_metrics": Path(args.detection_metrics).name,
            "defended_rue_metrics": Path(args.defended_rue_metrics).name,
            "timing_compute_metrics": Path(args.timing_metrics).name,
        },
        "split_kind": str(args.split_kind),
        "notes": [
            "Sprint 8.4: everything beyond the one-figure/one-table/one-"
            "algorithm float budget is emitted as non-float body snippets.",
            "Verifier evidence is oracle-mediated on the v1 release; the "
            "RQ5 numbers are a compute envelope only (no wall-clock claim).",
            "DEF-G5 claim anchors: configs/paper/claim_anchor_map.yaml "
            "defense_claims -> defense_metrics.json (gate wired in Sprint 8.5).",
        ],
    }
    meta_path = defense_output_dir / "defense_artifacts_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(metadata, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
        newline="\n",
    )
    _LOG.info(
        "defense artifacts emitted -> %s (table rows=%d, snippets=%d)",
        defense_output_dir,
        len(table_rows),
        len(snippet_paths),
    )
    return 0


# ---------------------------------------------------------------------------
# Sprint R2.4 -- Part II RL KPI pipeline (opt-in; rq1 + Sprint-8.4 untouched)
# ---------------------------------------------------------------------------


def _run_rl_kpi_pipeline(args: argparse.Namespace) -> int:
    """Emit the Sprint R2.4 RL KPI artifacts and return.

    Table IV (RL constraint & intervention economy: the Part II
    six-controller x K1-K4 grid at the canonical operating point, three
    formats + the ``table_rl_kpi_metrics.json`` claim-anchor sidecar)
    and, when ``--training-diagnostics`` paths are provided, the K5/K6
    training-diagnostics table + sidecar. All writes are byte-stable;
    ``--no-emit`` walks/validates the inputs without writing. The
    ``rl_kpi_claims:`` block of ``configs/paper/claim_anchor_map.yaml``
    binds against the emitted sidecars (the R3.5 Gate-5 walk).
    """
    from attacks.impact.defense_artifacts import (
        DefenseArtifactError,
        build_table_rl_kpi_rows,
        build_table_training_diag_rows,
        load_resilient_la_metrics,
        make_table_rl_kpi,
        make_table_training_diagnostics,
    )

    rl_output_dir = Path(args.rl_output_dir).resolve()
    controllers = tuple(tok.strip() for tok in str(args.rl_controllers).split(",") if tok.strip())
    diag_sources = [Path(p) for p in args.training_diagnostics]

    try:
        payload = load_resilient_la_metrics(Path(args.resilient_la_metrics).resolve())
        rows = build_table_rl_kpi_rows(
            payload,
            controllers=controllers,
            baseline_controller=str(args.rl_baseline),
            strength_value=float(args.rl_strength),
            traffic_profile=str(args.rl_traffic),
        )
        diag_rows = build_table_training_diag_rows(diag_sources) if diag_sources else []
    except DefenseArtifactError as exc:
        _LOG.error("RL KPI pipeline failed: %s", exc)
        return 2

    if args.no_emit:
        _LOG.info(
            "--no-emit: RL KPI inputs validated (%d Table IV rows, %d "
            "training-diagnostics runs); no files written.",
            len(rows),
            len(diag_rows),
        )
        return 0

    try:
        table_result = make_table_rl_kpi(
            resilient_source=Path(args.resilient_la_metrics).resolve(),
            output_dir=rl_output_dir,
            controllers=controllers,
            baseline_controller=str(args.rl_baseline),
            strength_value=float(args.rl_strength),
            traffic_profile=str(args.rl_traffic),
            headline_controller=str(args.rl_headline_controller),
        )
        diag_result: dict[str, Any] | None = None
        if diag_sources:
            diag_result = make_table_training_diagnostics(
                diagnostics_sources=diag_sources,
                output_dir=rl_output_dir,
            )
    except DefenseArtifactError as exc:
        _LOG.error("RL KPI pipeline failed: %s", exc)
        return 2

    metadata: dict[str, Any] = {
        "schema_version": "r24.v1",
        "sprint": "R2.4",
        "task": "part_ii_rl_kpi_artifacts",
        "artifacts": {
            "table_rl_kpi": {fmt: Path(p).name for fmt, p in table_result["paths"].items()},
        },
        "sources": {
            "resilient_la_metrics": Path(args.resilient_la_metrics).name,
            "training_diagnostics": [Path(p).name for p in diag_sources],
        },
        "selection": {
            "baseline_controller": str(args.rl_baseline),
            "strength_value": float(args.rl_strength),
            "traffic_profile": str(args.rl_traffic),
            "controllers": list(controllers),
            "headline_controller": str(args.rl_headline_controller),
        },
        "headline": table_result["headline"],
        "notes": [
            "Sprint R2.4: Table IV (K1-K4) + training-diagnostics (K5/K6) "
            "per the Part II RL-KPI contract; every cell binds to the "
            "rl_kpi_claims block of configs/paper/claim_anchor_map.yaml.",
            "K4/K8 headline bands are PROVISIONAL (seeded from the Run-4 "
            "committed range) until the R3.4 decision-gate re-pin; "
            "requirements relax to fit real data, never the reverse.",
        ],
    }
    if diag_result is not None:
        metadata["artifacts"]["table_training_diagnostics"] = {
            fmt: Path(p).name for fmt, p in diag_result["paths"].items()
        }
    meta_path = rl_output_dir / "rl_kpi_artifacts_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(metadata, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
        newline="\n",
    )
    _LOG.info(
        "RL KPI artifacts emitted -> %s (Table IV rows=%d, diagnostics runs=%d)",
        rl_output_dir,
        table_result["n_rows"],
        len(diag_rows),
    )
    return 0


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.ERROR if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.rl_kpi:
        # Sprint R2.4 opt-in: the RL KPI emitters run alone so neither the
        # frozen Phase-4 rq1 pipeline nor the Sprint-8.4 defense mode can
        # be perturbed by this mode.
        return _run_rl_kpi_pipeline(args)

    if args.defense:
        # Sprint 8.4 opt-in: the defense emitters run alone so the frozen
        # Phase-4 rq1 pipeline below cannot be perturbed by this mode.
        return _run_defense_pipeline(args)

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    configs_root = Path(args.configs_root).resolve()

    if not input_dir.is_dir():
        _LOG.error("input dir does not exist: %s", input_dir)
        return 2

    # Defer imports until after argparse so --help is fast.
    from attacks.impact.dataset_description import (
        build_dataset_axes_table_rows,
        emit_dataset_axes_table,
        emit_dataset_description,
    )
    from attacks.impact.discussion import (
        extract_discussion_metrics,
        write_discussion_metrics,
    )
    from attacks.impact.figures import load_per_attack_metrics_dir, load_rue_table
    from attacks.impact.tables import (
        TABLE_1_FILENAME_STEM,
        TABLE_2_FILENAME_STEM,
        TABLE_3_FILENAME_STEM,
        TABLE_SCHEMA_VERSION,
        _table_1_header_columns,
        _table_2_header_columns,
        _table_3_header_columns,
        build_table_1_rows,
        build_table_2_rows,
        build_table_3_rows,
        render_table_1,
        render_table_2,
        render_table_3,
        write_table_three_formats,
    )

    _LOG.info("loading result tables from %s", input_dir)
    rue_payload = _load_json(input_dir / "rue_table.json")
    jain_payload = _load_json(input_dir / "jain_fairness.json")
    jain_sel_payload = _maybe_load_json(input_dir / "jain_fairness_selective.json")
    three_way_payload = _load_json(input_dir / "three_way_separation.json")
    flat_cell_payload = _load_json(input_dir / "flat_cell_attestation.json")
    per_attack_bundle = load_per_attack_metrics_dir(input_dir / "per_attack_metrics")
    rue_bundle = load_rue_table(input_dir / "rue_table.json")
    check_dataset_report = _maybe_load_json(input_dir / "check_dataset_report.json")

    output_dir.mkdir(parents=True, exist_ok=True)
    emit_results: dict[str, Any] = {}

    # -- Table 1 ------------------------------------------------------
    if not args.skip_table_1:
        rows = build_table_1_rows(
            per_attack_bundle=per_attack_bundle,
            three_way_payload=three_way_payload,
        )
        cells = render_table_1(rows)
        result = write_table_three_formats(
            stem=TABLE_1_FILENAME_STEM,
            headers=_table_1_header_columns(),
            rendered_rows=cells,
            output_dir=output_dir,
            latex_caption=(
                "Attack-success contrast across channels at canonical "
                "headline strengths. Three rows per (channel, family) "
                "block: OLLA, vanilla SALAD, SALAD-CQI. Double-difference "
                "CIs and G1/G2 gate-pass flags populate the OLLA row only."
            ),
            latex_label="tab:attack-success-contrasts",
        )
        emit_results["table_1"] = result
        _LOG.info("Table 1: %d rows emitted to %s", result.n_rows, output_dir)

    # -- Table 2 ------------------------------------------------------
    if not args.skip_table_2:
        rows = build_table_2_rows(
            jain_payload=jain_payload,
            jain_selective_payload=jain_sel_payload,
        )
        cells = render_table_2(rows)
        result = write_table_three_formats(
            stem=TABLE_2_FILENAME_STEM,
            headers=_table_2_header_columns(),
            rendered_rows=cells,
            output_dir=output_dir,
            latex_caption=(
                "Multi-UE Jain fairness. Lockstep block (single per-allocator "
                "Jain CI per attack on the rank-1 multi-UE channel) followed "
                "by selective block (per-target-UE cell-wide and spared-only "
                "Jain CIs on the rank-2 MIMO channel)."
            ),
            latex_label="tab:multiue-jain-fairness",
        )
        emit_results["table_2"] = result
        _LOG.info("Table 2: %d rows emitted to %s", result.n_rows, output_dir)

    # -- Table 3 ------------------------------------------------------
    if not args.skip_table_3:
        rows = build_table_3_rows(rue_bundle=rue_bundle)
        cells = render_table_3(rows)
        result = write_table_three_formats(
            stem=TABLE_3_FILENAME_STEM,
            headers=_table_3_header_columns(),
            rendered_rows=cells,
            output_dir=output_dir,
            latex_caption=(
                "RUE-waste analysis across threat vectors at canonical "
                "headline strengths. Per (channel, attack operator, "
                "baseline). Anchored to the AWGN OLLA null cell "
                "(rue_sched approx 0.409). For "
                "urban_canyon_multiue_mimo, pre-Sprint-10 archives "
                "render n/a (per-UE aggregation; Phase 5+ work); "
                "post-Sprint-10 archives populate every cell via "
                "compute_per_cell_rue_selective_multiue."
            ),
            latex_label="tab:rue-waste-across-threats",
        )
        emit_results["table_3"] = result
        _LOG.info("Table 3: %d rows emitted to %s", result.n_rows, output_dir)

    # -- Dataset description ----------------------------------------
    if not args.skip_dataset_description:
        manifest_path = args.manifest_path
        desc_paths = emit_dataset_description(
            configs_root=configs_root,
            output_dir=output_dir,
            manifest_path=manifest_path,
            report_payload=check_dataset_report,
        )
        axes_rows = build_dataset_axes_table_rows(
            configs_root=configs_root,
            report_payload=check_dataset_report,
        )
        axes_paths = emit_dataset_axes_table(rows=axes_rows, output_dir=output_dir)
        emit_results["dataset_description"] = {
            "paths": {**desc_paths, **axes_paths},
            "n_axes": len(axes_rows),
        }
        _LOG.info(
            "Dataset description: %d axes emitted to %s",
            len(axes_rows),
            output_dir,
        )

    # -- Discussion metrics -----------------------------------------
    if not args.skip_discussion:
        # Sprint 6.3: the saturation-knee window block has been
        # retired from the discussion-metrics schema and replaced
        # with ``bias_headroom_threshold_per_channel`` (the lowest
        # OLLA over_report strength at which BLER first exceeds
        # 0.5 per Tier-B channel). The pre-Sprint-6.3 driver passed
        # ``saturation_knees=None`` to populate an empty stub;
        # Sprint 6.3 removed both the parameter and the
        # ``KneeWindow`` / ``compute_saturation_knee_window``
        # helpers in figures.py. The new block is computed
        # automatically from the per_attack_bundle.
        dm = extract_discussion_metrics(
            rue_payload=rue_payload,
            jain_payload=jain_payload,
            flat_cell_payload=flat_cell_payload,
            three_way_payload=three_way_payload,
            per_attack_bundle=per_attack_bundle,
        )
        dm_path = write_discussion_metrics(dm, output_dir=output_dir)
        emit_results["discussion_metrics"] = {
            "path": dm_path,
        }
        _LOG.info("Discussion metrics emitted to %s", dm_path)

    # -- tables_metadata.json ---------------------------------------
    metadata = _build_metadata(
        emit_results=emit_results,
        seed=SPRINT_10_PHASE_C_SEED,
        schema_version=TABLE_SCHEMA_VERSION,
    )
    metadata_path = output_dir / "tables_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, sort_keys=True, indent=2, separators=(",", ": "), ensure_ascii=True)
        + "\n",
        encoding="ascii",
        newline="\n",
    )
    _LOG.info("Wrote tables_metadata.json: %s", metadata_path)

    if args.no_emit:
        # Summarize what would have been emitted.
        for name in emit_results:
            _LOG.info("  emitted: %s", name)

    return 0


def _build_metadata(
    *,
    emit_results: dict[str, Any],
    seed: int,
    schema_version: str,
) -> dict[str, Any]:
    """Build the ``tables_metadata.json`` payload from per-emit results.

    Sprint 11 cleanup: ``tables_metadata.json`` no longer carries
    SHA-256 stamps or a ``release`` block. It is a non-crypto
    provenance log listing the emitted filenames. The ``files`` block
    records the on-disk filename (e.g. ``discussion_metrics.json``),
    not the in-memory dict key (e.g. ``discussion_metrics``).
    """
    files: dict[str, dict[str, str]] = {}
    for name, result in emit_results.items():
        if hasattr(result, "stem") and hasattr(result, "paths"):
            for fmt, p in result.paths.items():
                fname = Path(p).name if p else f"{result.stem}.{fmt}"
                files[fname] = {}
        elif isinstance(result, dict):
            p = result.get("path")
            if p:
                files[Path(p).name] = {}
            for fmt, fp in (result.get("paths") or {}).items():
                fname = Path(fp).name if fp else f"{name}.{fmt}"
                files[fname] = {}
    return {
        "schema_version": schema_version,
        "sprint_10_phase_c_provenance_seed": int(seed),
        "files": dict(sorted(files.items())),
    }


if __name__ == "__main__":
    sys.exit(main())
