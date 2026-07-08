# `scripts/`

CLI entry points for Closing the Loop. Numbered to match the development phases (`DEVELOPMENT.md`) and the research questions in §VI of the paper. Implementation status as of the **Phase-8 defense close** — every offline entry point is wired and closed; only the online follow-on stub remains:

| Script | Phase | RQ | Status | Purpose |
|---|---|---|---|---|
| `00_build_environment.sh` | 1 | — | ✅ | Bootstrap `wheatley-csi` env + pip install Sionna 2.0.1 stack + submodule init |
| `01_generate_wheatley_csi.py` | 3 | — | ✅ | Hydra sweep → per-scenario HDF5 shards + `provenance.json` + manifest aggregation |
| `02_run_attack_impact.py` | 4 | RQ1 | ✅ | Replay-only Phase-4 attack-impact driver; loads the frozen v1 release archive and dispatches to the six `src/attacks/impact/` emitters |
| `03_train_verifier.py` | 5 | RQ2 | ✅ | Verifier training across the six feature-fusion ablations (MoE anomaly-detection ensemble). `--manifest`/`--vignette-dir`, `--config`, `--ablation <name\|all>`, `--seeds N`; mirrors the `02_*` dispatch pattern; emits checkpoints + frozen calibration + byte-stable provenance |
| `04_eval_detection.py` | 6 | RQ2 | ✅ | Stratified detection eval on held-out blocked folds + the OOD-attack split: FA/FR, ROC/PR AUC, ECE, detection delay, event-window targeted-tail miss. Emits `results/rq2/detection_metrics.json` with the ablation grid as the outer axis; per-cell CIs; `nan` + `insufficient_n` flags below the verdict floor |
| `05_train_ppo_zt_la.py` | 7 | RQ3 | ✅ | PPO-Lagrangian training over the verifier-aware Gymnasium env; trains the ladder's trainable rungs (`residual_lut_fixed`, `full_ppo_zt_la`) with per-rung env/reward YAMLs; deterministic, resumable, dry-run gated. Mirrors the `03_*` dispatch pattern |
| `06_eval_resilient_la.py` | 8 | RQ3 | ✅ | Defended three-controller replay (nominal / hard_guard / PPO-ZT-LA) through the frozen verifier thresholds; per-stratum, per-seed, bootstrapped. Emits `results/rq3/resilient_la_metrics.json` — the §V defense-figure inputs and the per-stratum Pareto adjudication surface |
| `07_eval_rue.py` | 8 | RQ4 | ✅ | Defended RUE family (`RUEwaste_reduction`, `ΔRUEgood`) per ladder rung vs nominal, reusing the `rue_emitter` machinery. Emits `results/rq4/defended_rue_metrics.json` — the §V table inputs |
| `08_eval_timing_compute.py` | 8 | RQ5 | ✅ | Compute envelope only: feature-extraction, verifier, and policy per-slot latency. Emits `results/rq5/timing_compute_metrics.json` with explicit no-wall-clock-slot-fidelity disclaimers; live timing deferred to Foresight/ACAR (LOLLA cited) |
| `09_run_srk_online.sh` | — | — | ⏳ stub | Online SRK end-to-end. Explicit non-goal of the offline MVP (`OFFLINE_DEFENSE.md` §11); the entirety of the `FORESIGHT_ACAR_ONLINE.md` follow-on |
| `10_make_paper_figures.py` | 4/8 | — | ✅ | Render the Phase-4 paper figures (Fig. 1–4) plus the Sprint-8.4 defense-figure builder from `results/rq3/` |
| `11_make_paper_artifacts.py` | 4/8 | — | ✅ | Render Tables 1–3, dataset description, `discussion_metrics.json`, plus the Sprint-8.4 defense artifacts: Table 4 (verifier ablations), `defense_metrics.json` (the DEF-G5 anchor surface), the §V algorithm float, and the ladder / detection / compute-envelope prose snippets |
| `12_make_vignette_figures.py` | 4-supp | — | ✅ | Phase-ASR: emit (optionally) and render the 9 per-shard mechanism vignettes + paper-figure overlays |

## Phase-4 driver — `02_run_attack_impact.py`

`02_run_attack_impact.py` is replay-only: it loads the frozen Wheatley-CSI v1 release archive, verifies its integrity, and dispatches to the six attack-impact emitters in `src/attacks/impact/`. There is no model training and no defense in this stage. The `--smoke` path reproduces Phase-3 gates (a) and (b) from the frozen release; `--emit <subset>` (or `--emit all`) walks the release through the emitters and writes the result tables to `results/rq1/`:

- `per_attack_metrics` — `results/rq1/per_attack_metrics/` (one JSON per (channel, attack family, baseline) triple)
- `rue_table` — `results/rq1/rue_table.json`
- `three_way_separation` — `results/rq1/three_way_separation.json`
- `jain_fairness` — `results/rq1/jain_fairness.json`
- `flat_cell_diagnostic` — `results/rq1/flat_cell_attestation.json`
- `jain_fairness_selective` — `results/rq1/jain_fairness_selective.json`

`10_make_paper_figures.py` and `11_make_paper_artifacts.py` consume those tables. The v1 dataset manifest under `dataset/wheatley_csi/manifests/v1/` is the only crypto-signed surface in the repository.

## Phase 5–8 drivers — `03_*` through `08_*`

The defense drivers inherit the ASR reproducibility spine verbatim (`OFFLINE_DEFENSE.md` §9): frozen-release replay only, paired legs with shared upstream RNG, per-seed paired-bootstrap CIs, stratified (never pooled) emission, byte-stable single-emit JSON, claim-anchor provenance, and `oracle_mediated: true` flags on every channel-reference-dependent metric. Known caveat: non-dry `--vignette-dir` training in `scripts/05` hits a missing-columns `DriverError` on materialized mechanism vignettes (they carry detection-side artifacts only, not the full schema-1.4 replay columns); `--manifest` and dry-run dispatch are unaffected.

## `infra/`

`infra/` holds the build, validation, gating, profiling, and freeze tooling — `verify_environment.py`, `check_dataset.py`, `validate_v1.sh`, `validate_asr.sh`, `validate_asr_vignettes.sh`, `validate_defense.sh`, `freeze_v1_release.py`, `preflight_v1.py`, `attest_flat_cells.py`, the `diagnose_*.py` root-cause-analysis scripts, the `build_sprint_9_*_regen_list.py` helpers, `extrapolate_tier_a.py`, `profile_olla.py`, `translate_cir_batch.py`, `probe_srk_passthrough.py`, `probe_generation_checkpoint.py`, and `sync_third_party.sh`. See `scripts/infra/README.md`.

## Entry points

The canonical dataset entry point is `bash scripts/infra/validate_v1.sh`. It is idempotent and auto-detects build vs accept mode based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk. From a clean clone it runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 13 acceptance gates (a–m) → freeze. After a schema patch (or any subsequent run) it runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 13 gates → freeze.

The composite closing gates, in phase order:

```bash
bash scripts/infra/validate_v1.sh --mode close-phase-4     # a–m + G8–G11
bash scripts/infra/validate_v1.sh --mode close-phase-asr   # + ASR-G1–G5
bash scripts/infra/validate_v1.sh --mode close-defense     # validate_asr.sh + validate_defense.sh
```

`--mode close-defense` (Sprint 8.5) returns exit 0 iff `validate_asr.sh --mode accept` passes and every RQ2 (RQ2-G1..G4) and DEF (DEF-G1..G5) gate passes. Whole-emit byte-equality re-runs are retained as report-only advisories (PASS/DIVERGED, never fatal); within-emit determinism and the DEF-G2 per-trace passthrough byte-identity remain enforced.
