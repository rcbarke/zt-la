# `results/`

Generated artifacts from `scripts/02_*` through `scripts/12_*`. Git-ignored except for manifests, the Phase-4 RQ1 result tables, and the Phase 6/8 defense result surfaces (JSON/tex, LFS-tracked); checkpoints, figures, and raw logs are not committed.

```
results/
├── rq1/            # Phase 4 attack-impact tables + paper artifacts (POPULATED)
├── rq2/            # Phase 6 detection metrics + RQ2 gate report (POPULATED)
├── rq3/            # Phase 8 defended replay + PPO training record (POPULATED)
├── rq4/            # Phase 8 defended RUE metrics (POPULATED)
├── rq5/            # Phase 8 timing/compute envelope (POPULATED)
├── defense/        # Sprint 8.4/8.5 §V defense artifacts + DEF gate report (POPULATED)
├── figures/        # Paper figures (LFS / git-ignored)
├── tables/         # Paper tables (Phase 4)
├── checkpoints/    # Verifier (six ablations) + PPO-ZT-LA weights, calibration, provenance
├── archive/        # Superseded PPO run artifacts (Runs 1–3; "train once" lineage)
└── logs/           # Validation, training, and evaluation logs
```

## Status as of the Phase-8 defense close

All five research questions have populated result surfaces:

- **`rq1/`** — the six attack-impact emitter outputs and the Phase-4 paper artifacts: `per_attack_metrics/` + `index.json`, `rue_table.json`, `three_way_separation.json`, `jain_fairness*.json`, `flat_cell_attestation.json`, Tables 1–3 (CSV/MD/LaTeX), `dataset_description.*`, `dataset_axes_table.*`, `discussion_metrics.json` (G11 anchors), and the emit provenance indices.
- **`rq2/`** — `detection_metrics.json` (stratified per-cell FA/FR/ROC/PR/ECE/detection-delay/targeted-tail-miss with the ablation grid as the outer axis; per-cell CIs; `oracle_mediated` provenance on every channel-ref-dependent cell), `rq2_gate_report.json` (RQ2-G1–G4 all green), `verifier_preview_report.json`, `baseline_train_loop.md`, and `emit_summary.json`.
- **`rq3/`** — `resilient_la_metrics.json` (the canonical PPO Run-4 defended three-controller replay: nominal / hard_guard / full_ppo_zt_la over 78 stratified cells, per-seed, paired-bootstrapped), the `_cells/` per-cell verdict JSONs, and the training/adjudication records `RL_TRAINING.md` (Runs 1–4) and `RL_OPTIMIZATION.md` (the fading-observability boundary, pre-registered outcome tree resolved to structural).
- **`rq4/`** — `defended_rue_metrics.json` (`RUEwaste_reduction`, `ΔRUEgood` for each ladder rung vs nominal on the canonical strengths, per-stratum).
- **`rq5/`** — `timing_compute_metrics.json` (feature-extraction / verifier / policy per-slot compute envelope with the mandated no-wall-clock-slot-fidelity disclaimers; live timing deferred to Foresight/ACAR and cited to LOLLA).
- **`defense/`** — the Sprint 8.4/8.5 §V assembly: `defense_metrics.json` (the single source of truth the DEF-G5 claim anchors bind to), `table_4_zt_csi_verifier.*` (the §V table), `algorithm_ppo_zt_la.tex` (the §V algorithm float), the prose snippets `defense_ladder_summary.tex` / `defense_detection_summary.tex` / `defense_compute_envelope.tex`, `defense_artifacts_metadata.json`, and `def_gate_report.json` (DEF-G1–G5 green; advisory byte-equality rerun verdicts logged, never fatal).

`archive/` retains superseded PPO run artifacts (e.g. `ppo_zt_la_run2_*`) so the "train once" re-dispatch lineage — each re-dispatch justified and hashed — stays auditable; the canonical run is Run 4 (`configs/ppo/ppo_zt_la_run4.yaml`).

For the v1 dataset these scripts read, see `dataset/README.md`. For the regeneration commands see `docs/reproducing_results.md`. For the composite closing gate see `scripts/infra/README.md` (`validate_v1.sh --mode close-defense`).
