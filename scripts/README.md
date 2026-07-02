# `scripts/`

CLI entry points for Closing the Loop. Numbered to match the development phases (`DEVELOPMENT.md`) and the research questions in §VI of the paper. Implementation status as of the **Phase 4 close**:

| Script | Phase | RQ | Status | Purpose |
|---|---|---|---|---|
| `00_build_environment.sh` | 1 | — | ✅ | Bootstrap `wheatley-csi` env + pip install Sionna 2.0.1 stack + submodule init |
| `01_generate_wheatley_csi.py` | 3 | — | ✅ | Hydra sweep → per-scenario HDF5 shards + `provenance.json` + manifest aggregation |
| `02_run_attack_impact.py` | 4 | RQ1 | ✅ | Replay-only Phase-4 attack-impact driver; loads the frozen v1 release archive and dispatches to the six `src/attacks/impact/` emitters |
| `03_train_verifier.py` | 5 | RQ2 | done (5.3) | Verifier training across the six feature-fusion ablations (MoE anomaly-detection ensemble). `--manifest`/`--vignette-dir`, `--config`, `--ablation <name\|all>`, `--seeds N` |
| `04_eval_detection.py` | 6 | RQ2 | ⏳ stub | FA/FR, ROC, PR, calibration error, detection-delay distributions |
| `05_train_ppo_zt_la.py` | 7 | RQ3 | ⏳ stub | PPO actor-critic training over the verifier-aware Gymnasium env |
| `06_eval_resilient_la.py` | 8 | RQ3 | ⏳ stub | Throughput–BLER, MCS/rank stability under defenses (defended successors of the early-draft Fig. 3b/3c) |
| `07_eval_rue.py` | 8 | RQ4 | ⏳ stub | RUE_sched / RUE_good / RUE_waste / ΔRUE_good per attack and defense |
| `08_eval_timing_compute.py` | 8 | RQ5 | ⏳ stub | Detector + PPO inference latency, GPU/CPU utilization, slot-level control delay |
| `09_run_srk_online.sh` | 9 | — | ⏳ stub | Online SRK end-to-end (Tier-B SISO subset only; CIR translator + MAC injector required) |
| `10_make_paper_figures.py` | 4 | — | ✅ | Render the Phase-4 paper figures (Fig. 1, Fig. 2, Fig. 2 supplementary) from the `results/rq1/` tables |
| `11_make_paper_artifacts.py` | 4 | — | ✅ | Render the Phase-4 paper tables (Tables 1–3), dataset description, and `discussion_metrics.json` |

Stages 1–2 and 10–11 are implemented and closed; stages 3–9 exist as stubs with a stable CLI surface and are Phase 5+ deliverables.

## Phase-4 driver — `02_run_attack_impact.py`

`02_run_attack_impact.py` is replay-only: it loads the frozen Wheatley-CSI v1 release archive, verifies its integrity, and dispatches to the six attack-impact emitters in `src/attacks/impact/`. There is no model training and no defense in this stage. The `--smoke` path reproduces Phase-3 gates (a) and (b) from the frozen release; `--emit <subset>` (or `--emit all`) walks the release through the emitters and writes the result tables to `results/rq1/`:

- `per_attack_metrics` — `results/rq1/per_attack_metrics/` (one JSON per (channel, attack family, baseline) triple)
- `rue_table` — `results/rq1/rue_table.json`
- `three_way_separation` — `results/rq1/three_way_separation.json`
- `jain_fairness` — `results/rq1/jain_fairness.json`
- `flat_cell_diagnostic` — `results/rq1/flat_cell_attestation.json`
- `jain_fairness_selective` — `results/rq1/jain_fairness_selective.json`

`10_make_paper_figures.py` and `11_make_paper_artifacts.py` consume those tables. Sprint 11 cleanup removed the `--check-bit-equality` flag and SHA-256 stamping from all paper-artifact outputs; the v1 dataset manifest under `dataset/wheatley_csi/manifests/v1/` is the only crypto-signed surface in the repository.

## `infra/`

`infra/` holds the build, validation, gating, profiling, and freeze tooling — `verify_environment.py`, `check_dataset.py`, `validate_v1.sh`, `validate_asr.sh`, `freeze_v1_release.py`, `preflight_v1.py`, `attest_flat_cells.py`, the `diagnose_*.py` root-cause-analysis scripts, the `build_sprint_9_*_regen_list.py` helpers, `extrapolate_tier_a.py`, `profile_olla.py`, `translate_cir_batch.py`, `probe_srk_passthrough.py`, `probe_generation_checkpoint.py`, and `sync_third_party.sh`. See `scripts/infra/README.md`.

## Entry points

The canonical dataset entry point is `bash scripts/infra/validate_v1.sh`. It is idempotent and auto-detects build vs accept mode based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk. From a clean clone it runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 13 acceptance gates (a–m) → freeze. After a schema patch (or any subsequent run) it runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 13 gates → freeze.

To close Phase 4, invoke the composite gate:

```bash
bash scripts/infra/validate_v1.sh --mode close-phase-4
```

This chains `validate_v1.sh --mode accept` (the 13 dataset gates) and `validate_asr.sh --mode accept` (the Phase-4 paper-artifact G11 claim-coverage gate). Phase 4 closes when the dataset gates and G11 are simultaneously green.
