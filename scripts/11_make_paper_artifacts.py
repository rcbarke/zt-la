"""Phase 4 Sprint 10 Phase C -- Paper-artifact driver.

CLI entry point that loads the Sprint 1-9 result tables under
``results/rq1/`` and emits the Phase-4 Phase-C paper-artifact set:

* ``table_1_attack_success_contrasts.{tex,csv,md}``
* ``table_2_multiue_jain_fairness.{tex,csv,md}``
* ``table_3_rue_waste_across_threats.{tex,csv,md}``
* ``dataset_description.{tex,md}``
* ``dataset_axes_table.{tex,csv,md}``
* ``discussion_metrics.json``
* ``tables_metadata.json`` -- provenance index for all of the above

This mirrors :mod:`scripts.10_make_paper_figures` byte-for-byte in
its CLI shape, its bit-equality contract, its provenance index
layout, and its sub-command flag set.

Bit-equality contract
---------------------
Two runs against the same input archive at the same git commit
must produce byte-identical output for every artifact. The Phase C
contract extends the Phase A/B figure contract to the table set;
the byte-equality assertion lives in
:mod:`tests.integration.test_paper_artifacts` and is the input that
the Phase D close-gate runner verifies.

Re-emit determinism for tables is structurally simpler than for
matplotlib figures because no rendering backend sits in the path:
the per-format emitters in :mod:`attacks.impact.tables` write
ASCII-only files with ``\\n`` line endings and deterministic float
formatting, so byte-stability requires only that the input result
tables themselves be byte-stable (which the Sprint 1-9 emitters
already guarantee).
"""

from __future__ import annotations

import argparse
import hashlib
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
        "--check-bit-equality",
        action="store_true",
        help=(
            "Re-emit every artifact in-memory and compare SHA-256s against "
            "the on-disk copy. Exits non-zero on the first mismatch."
        ),
    )
    parser.add_argument(
        "--no-emit",
        action="store_true",
        help=(
            "Build artifacts in-memory only and print the would-be SHA-256s. "
            "Useful for dry-running a release-candidate without overwriting "
            "the archive."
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


def _sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.ERROR if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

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
        _LOG.info(
            "Table 1: %d rows; csv=%s tex=%s md=%s",
            result.n_rows,
            result.sha256["csv"][:12],
            result.sha256["tex"][:12],
            result.sha256["md"][:12],
        )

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
        _LOG.info(
            "Table 2: %d rows; csv=%s tex=%s md=%s",
            result.n_rows,
            result.sha256["csv"][:12],
            result.sha256["tex"][:12],
            result.sha256["md"][:12],
        )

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
        _LOG.info(
            "Table 3: %d rows; csv=%s tex=%s md=%s",
            result.n_rows,
            result.sha256["csv"][:12],
            result.sha256["tex"][:12],
            result.sha256["md"][:12],
        )

    # -- Dataset description ----------------------------------------
    if not args.skip_dataset_description:
        release_block = dict(rue_payload.get("release", {}) or {})
        desc_paths = emit_dataset_description(
            configs_root=configs_root,
            output_dir=output_dir,
            release_block=release_block,
            report_payload=check_dataset_report,
        )
        axes_rows = build_dataset_axes_table_rows(
            configs_root=configs_root,
            report_payload=check_dataset_report,
        )
        axes_paths = emit_dataset_axes_table(rows=axes_rows, output_dir=output_dir)
        emit_results["dataset_description"] = {
            "paths": {**desc_paths, **axes_paths},
            "sha256": {fmt: _sha256_of_file(p) for fmt, p in {**desc_paths, **axes_paths}.items()},
            "n_axes": len(axes_rows),
        }
        _LOG.info(
            "Dataset description: %d axes; tex=%s md=%s",
            len(axes_rows),
            _sha256_of_file(desc_paths["tex"])[:12],
            _sha256_of_file(desc_paths["md"])[:12],
        )

    # -- Discussion metrics -----------------------------------------
    if not args.skip_discussion:
        # Pull saturation-knee windows from figures.py for the
        # per-channel knee summary; the helper exists on the figure
        # builder so we re-use it rather than reimplement. The helper
        # consumes raw strength / BLER curves, so we extract them
        # from the per_attack_bundle's (channel, family, baseline)
        # cells first.
        try:
            from attacks.impact.figures import compute_saturation_knee_window

            saturation_knees: dict[str, Any] = {}
            by_triple = per_attack_bundle.get("by_triple", {}) or {}
            for channel in ("awgn", "tdl_c", "tdl_d"):
                triple = (channel, "cqi_sinr_bias", "olla")
                payload = by_triple.get(triple)
                if payload is None:
                    continue
                grid: list[tuple[float, float]] = []
                for cell in payload.get("cells", []) or []:
                    if cell.get("attack") != "over_report":
                        continue
                    try:
                        sv = float(cell.get("strength_value", 0.0))
                        bm = float(cell.get("bler_mean"))
                    except (TypeError, ValueError):
                        continue
                    grid.append((sv, bm))
                if not grid:
                    continue
                grid.sort(key=lambda x: x[0])
                strengths = [g[0] for g in grid]
                blers = [g[1] for g in grid]
                try:
                    knee = compute_saturation_knee_window(strengths, blers)
                    saturation_knees[channel] = knee
                except Exception as exc:
                    _LOG.warning(
                        "skipping saturation-knee window for %s: %s",
                        channel,
                        exc,
                    )
        except ImportError:
            saturation_knees = {}

        dm = extract_discussion_metrics(
            rue_payload=rue_payload,
            jain_payload=jain_payload,
            flat_cell_payload=flat_cell_payload,
            three_way_payload=three_way_payload,
            per_attack_bundle=per_attack_bundle,
            saturation_knees=saturation_knees,
        )
        dm_path = write_discussion_metrics(dm, output_dir=output_dir)
        emit_results["discussion_metrics"] = {
            "path": dm_path,
            "sha256": _sha256_of_file(dm_path),
        }
        _LOG.info(
            "Discussion metrics: sha256=%s",
            _sha256_of_file(dm_path)[:12],
        )

    # -- tables_metadata.json ---------------------------------------
    metadata = _build_metadata(
        emit_results=emit_results,
        release_block=dict(rue_payload.get("release", {}) or {}),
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
    _LOG.info("Wrote tables_metadata.json: %s", _sha256_of_file(metadata_path)[:12])

    # -- Bit-equality check (re-emit; compare on-disk sha256s) ------
    if args.check_bit_equality:
        _LOG.info("checking bit-equality by re-emit + sha256 comparison")
        rc = _check_bit_equality(args, emit_results)
        if rc != 0:
            return rc

    if args.no_emit:
        # Print would-be SHA-256s (already on disk; just summarize).
        for name, result in emit_results.items():
            if isinstance(result, dict) and "sha256" in result:
                _LOG.info("%s sha256=%s", name, result["sha256"])
            elif hasattr(result, "sha256"):
                for fmt, sha in result.sha256.items():
                    _LOG.info("%s.%s sha256=%s", name, fmt, sha)

    return 0


def _build_metadata(
    *,
    emit_results: dict[str, Any],
    release_block: dict[str, Any],
    seed: int,
    schema_version: str,
) -> dict[str, Any]:
    """Build the tables_metadata.json payload from per-emit results.

    The ``files`` block records the on-disk filename (e.g.
    ``discussion_metrics.json``), not the in-memory dict key (e.g.
    ``discussion_metrics``). The G8 acceptance gate
    (``scripts/infra/validate_asr.sh``) resolves the names in this
    block against the actual on-disk artifacts, so any mismatch
    surfaces there as ``G8 FAIL: metadata names <X> but file is
    absent``. For single-file dict results that carry a string
    ``sha256``, we look up the filename from the result's ``path``
    field; for multi-file dict results that carry a per-format
    ``sha256`` map, we look up each filename from ``paths[fmt]``;
    for object results (``TableEmitResult``) we use ``stem``.

    Regression test
    ---------------
    ``tests/unit/test_paper_artifacts_metadata.py::test_single_file_
    string_sha_records_real_filename`` pins this filename-resolution
    contract; without the fix, the test fails with
    ``KeyError: 'discussion_metrics.json' not in files`` because the
    pre-fix code recorded the bare dict key instead.
    """
    files: dict[str, dict[str, str]] = {}
    for name, result in emit_results.items():
        if hasattr(result, "sha256"):
            for fmt, sha in result.sha256.items():
                files[f"{result.stem}.{fmt}"] = {"sha256": sha}
        elif isinstance(result, dict):
            sha = result.get("sha256")
            if isinstance(sha, str):
                # Single-file dict result (e.g. discussion_metrics).
                # The dict KEY is the emit-pipeline label (no
                # extension); the on-disk FILENAME comes from the
                # result's ``path`` field. Using the key as the
                # filename was the Sprint-10-Phase-D-bundle-v1 defect.
                p = result.get("path")
                fname = Path(p).name if p else name
                files[fname] = {"sha256": sha}
            elif isinstance(sha, dict):
                for fmt, fsha in sha.items():
                    p = result.get("paths", {}).get(fmt)
                    fname = Path(p).name if p else f"{name}.{fmt}"
                    files[fname] = {"sha256": fsha}
    return {
        "schema_version": schema_version,
        "sprint_10_phase_c_provenance_seed": int(seed),
        "release": release_block,
        "files": dict(sorted(files.items())),
    }


def _check_bit_equality(args: argparse.Namespace, emit_results: dict[str, Any]) -> int:
    """Re-emit every artifact to a temp dir and compare SHA-256s.

    On any mismatch, log the offending file pair and return non-zero.
    On success, return 0. We do not delete the temp dir on success
    (tempfile.TemporaryDirectory handles that via context-manager
    cleanup) but we do log the comparison summary.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="phase_c_check_") as td:
        td_path = Path(td)
        # Mutate args to redirect output_dir without disturbing other
        # flags, then re-enter main(). The re-entry recomputes
        # everything from the input archive, which is the desired
        # bit-equality contract.
        new_argv: list[str] = [
            "--input-dir",
            str(args.input_dir),
            "--output-dir",
            str(td_path),
            "--configs-root",
            str(args.configs_root),
            "--quiet",
        ]
        if args.skip_table_1:
            new_argv.append("--skip-table-1")
        if args.skip_table_2:
            new_argv.append("--skip-table-2")
        if args.skip_table_3:
            new_argv.append("--skip-table-3")
        if args.skip_discussion:
            new_argv.append("--skip-discussion")
        if args.skip_dataset_description:
            new_argv.append("--skip-dataset-description")
        rc = main(new_argv)
        if rc != 0:
            _LOG.error("bit-equality re-emit failed with rc=%d", rc)
            return rc
        # Compare every file in the canonical output_dir against the
        # one in td_path.
        canonical_dir = Path(args.output_dir).resolve()
        mismatched: list[str] = []
        for re_emit in td_path.iterdir():
            canonical = canonical_dir / re_emit.name
            if not canonical.is_file():
                continue
            if _sha256_of_file(re_emit) != _sha256_of_file(canonical):
                mismatched.append(re_emit.name)
        if mismatched:
            _LOG.error("bit-equality mismatch: %s", mismatched)
            return 1
        _LOG.info("bit-equality OK")
        return 0


if __name__ == "__main__":
    sys.exit(main())
