# `results/logs/`

Validation and evaluation logs. Per-run logs land in `<rq>/<run_id>/` subdirectories with a `seeds.json` file recording the channel / attack / traffic seed triple so any reported number can be re-derived from the same v1 trace.

Phase 4 (RQ1 — attack-impact analysis) is closed, so the `validate_v1.sh --mode close-phase-4` and `validate_asr.sh` runs that gated the close write their logs here; the `rq1/` logs correspond to the Phase-4 result tables in `results/rq1/`. The `rq2/` … `rq5/` log subdirectories are created by the Phase 5+ evaluation runs and are not yet populated.

Camera-ready release: `results/logs/v1/` is the directory that carries the evaluation logs sufficient to regenerate every paper figure (see `docs/reproducing_results.md` §7).

Git-ignored.
