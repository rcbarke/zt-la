# `results/logs/`

Validation, training, and evaluation logs. Per-run logs land in `<rq>/<run_id>/` subdirectories with a `seeds.json` file recording the channel / attack / traffic seed triple so any reported number can be re-derived from the same v1 trace.

All phases are closed, so every RQ log surface is populated: the `rq1/` logs correspond to the Phase-4 result tables (`validate_v1.sh --mode close-phase-4` / `validate_asr.sh`); the `rq2/` logs to the Phase-5/6 verifier training and stratified detection eval; the `rq3/`–`rq5/` logs to the Phase-7 PPO training dispatches (tmux sessions with timestamped tee logging; Runs 1–4) and the Phase-8 defended-eval / RUE / timing runs; and the defense-close logs to `validate_v1.sh --mode close-defense` (`validate_asr.sh` + `validate_defense.sh`), including the advisory byte-equality rerun reports.

Camera-ready release: `results/logs/v1/` is the directory that carries the evaluation logs sufficient to regenerate every paper figure (see `docs/reproducing_results.md` §7).

Git-ignored.
