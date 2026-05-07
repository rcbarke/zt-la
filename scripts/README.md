# `scripts/`

CLI entry points for Closing the Loop. Numbered to match the development phases (`DEVELOPMENT.md`) and the research questions in §VI of the paper. Implementation status as of the Phase 3 close:

| Script | Phase | RQ | Status | Purpose |
|---|---|---|---|---|
| `00_build_environment.sh` | 1 | — | ✅ | Bootstrap `wheatley-csi` venv + pip install Sionna 2.0.1 stack + submodule init |
| `01_generate_wheatley_csi.py` | 3 | — | ✅ | Hydra sweep → per-scenario HDF5 shards + `provenance.json` + manifest aggregation |
| `02_run_attack_impact.py` | 4 | RQ1 | ⏳ stub | Replay v1 manifest → BLER / outage / MCS-stability / RUE figures (Fig. 3a) |
| `03_train_verifier.py` | 5 | RQ2 | ⏳ stub | Verifier training across the four feature-fusion ablations |
| `04_eval_detection.py` | 6 | RQ2 | ⏳ stub | FA/FR, ROC, PR, calibration error, detection-delay distributions |
| `05_train_ppo_zt_la.py` | 7 | RQ3 | ⏳ stub | PPO actor-critic training over the verifier-aware Gymnasium env |
| `06_eval_resilient_la.py` | 8 | RQ3 | ⏳ stub | Throughput–BLER, MCS/rank stability under defenses (Fig. 3b, 3c) |
| `07_eval_rue.py` | 8 | RQ4 | ⏳ stub | RUE_sched / RUE_good / RUE_waste / ΔRUE_good per attack and defense (Fig. 3d) |
| `08_eval_timing_compute.py` | 8 | RQ5 | ⏳ stub | Detector + PPO inference latency, GPU/CPU utilization, slot-level control delay |
| `09_run_srk_online.sh` | 9 | — | ⏳ stub | Online SRK end-to-end (Tier-B subset only; CIR translator + MAC injector required) |
| `10_make_paper_figures.py` | 10 | — | ⏳ stub | Regenerate every figure and table in the paper |

`infra/` holds the build/validation/profiling/freeze tooling (`verify_environment.py`, `check_dataset.py`, `validate_v1.sh`, `freeze_v1_release.py`, `preflight_v1.py`, `extrapolate_tier_a.py`, `profile_olla.py`, `translate_cir_batch.py`, `probe_srk_passthrough.py`, `probe_generation_checkpoint.py`, `sync_third_party.sh`).

The canonical Phase 3 entry point is `bash scripts/infra/validate_v1.sh`. The script is idempotent and auto-detects build vs accept mode based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk. From a clean clone it runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 7 acceptance gates → freeze. After a schema patch (or any subsequent run) it runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 7 gates → freeze. Both modes converge on the same gate suite and the same release archive.
