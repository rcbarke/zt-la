# `results/`

Generated artifacts from `scripts/02_*` through `scripts/11_*`. Git-ignored except for manifests and the Phase-4 RQ1 result tables; checkpoints, figures, and logs are not committed.

```
results/
├── rq1/            # Phase 4 attack-impact tables + paper artifacts (POPULATED)
├── figures/        # Paper figures — Fig. 1, Fig. 2, Fig. 2 supplementary (LFS / git-ignored)
├── tables/         # Paper tables (Phase 4)
├── checkpoints/    # Verifier (Phase 5) + PPO (Phase 7) weights
└── logs/           # Validation and evaluation logs
```

## Status as of the Phase-4 close

Phase 4 (RQ1 — replay-only attack-impact analysis) is closed, so `rq1/` is populated. It carries the six attack-impact emitter outputs and the paper artifacts:

- `per_attack_metrics/` + `index.json` — per-(channel, attack family, baseline) BLER / outage / MCS-stability tables
- `rue_table.json` — per-cell RUE family + directional double-difference contrasts
- `three_way_separation.json` — paired-bootstrap CI on OLLA vs vanilla-SALAD vs SALAD-with-CQI
- `jain_fairness.json`, `jain_fairness_selective.json` (+ `jain_fairness_selective_index.json`) — per-UE Jain fairness, lockstep and selective-attacker
- `flat_cell_attestation.json` — eight-class flat-cell verdict attestation
- `table_1_attack_success_contrasts.*`, `table_2_multiue_jain_fairness.*`, `table_3_rue_waste_across_threats.*` — paper Tables 1–3 in CSV / Markdown / LaTeX
- `dataset_description.*`, `dataset_axes_table.*` — Section V dataset-description input
- `discussion_metrics.json` — claim-anchored metrics consumed by the G11 claim-coverage gate
- `tables_metadata.json`, `emit_summary.json`, `smoke_summary.json` — emit provenance and SHA-256 indices

The `rq2/` … `rq5/` subdirectories are created by the Phase 5+ evaluation scripts and are not yet populated; `checkpoints/`, `figures/`, and `logs/` carry only placeholder READMEs until Phase 5 begins.

For the v1 dataset that these scripts read, see `dataset/README.md`. For the regeneration commands see `docs/reproducing_results.md`.
