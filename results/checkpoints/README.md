# `results/checkpoints/`

Trained model weights.

```
checkpoints/
├── verifier/       # Phase 5: anomaly-detector checkpoints, one per ablation
│                   #   - reported_only.pt
│                   #   - harq_only.pt
│                   #   - srs_dmrs_only.pt
│                   #   - fused.pt
└── ppo/            # Phase 7: PPO actor-critic checkpoints
                    #   - best.pt
                    #   - last.pt
                    #   - replay_buffer.pkl
```

Git-ignored. Verifier disk budget ≈ 1 GB; PPO disk budget ≈ 6 GB (see `docs/reproducing_results.md` §3.1). Empty until Phase 5/7 start.
