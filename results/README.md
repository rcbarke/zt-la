# `results/`

Generated artifacts from `scripts/02_*` through `scripts/10_*`. Git-ignored except for manifests; checkpoints, figures, and logs are not committed.

```
results/
├── figures/        # Paper figures (Phase 4+)
├── tables/         # Paper tables (Phase 4+)
├── checkpoints/    # Verifier (Phase 5) + PPO (Phase 7) weights
└── logs/           # Training and evaluation logs
```

Phase 4+ scripts will populate `rq1/` … `rq5/` subdirectories under each of these to mirror the §VI research-question structure. As of the Phase 3 close, this tree is intentionally empty.

For the v1 dataset that these scripts read, see `dataset/README.md`.
