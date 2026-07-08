# `results/checkpoints/`

Trained model weights, frozen calibrations, and byte-stable training provenance. Populated by the Phase-5 verifier training (`scripts/03_train_verifier.py`) and the Phase-7 PPO-ZT-LA training (`scripts/05_train_ppo_zt_la.py`).

```
checkpoints/
├── verifier/                       # Phase 5: MoE anomaly-detector checkpoints, one directory per ablation
│   ├── reported_only/              #   <name>__seed<k>.pt + *.provenance.json + frozen *.calibration.json
│   ├── harq_only/
│   ├── srs_dmrs_only/
│   ├── four_stage_spatial_only/
│   ├── olla_salad_state_only/
│   ├── full_fusion/                #   the detector the paper reports (theta_trust ~= 0.47)
│   └── emit_summary.json           #   dispatch parameters for the training run
└── ppo_zt_la/                      # Phase 7: PPO-Lagrangian actor-critic checkpoints per ladder rung
    ├── <rung>__seed<k>.pt          #   best (feasibility-first deterministic-eval selection)
    ├── <rung>__seed<k>.last.pt     #   resume snapshot (config-hash drift rejection)
    ├── <rung>__seed<k>.provenance.json
    └── emit_summary.json           #   dispatch record; experiment hash pins the config
```

Weights are git-ignored / LFS; the provenance and calibration JSONs are byte-stable (sorted keys, trailing newline) so two uninterrupted fixed-seed runs produce byte-identical provenance — the Sprint 5.3 / 7.4 re-run discipline. The Welford observation-normalization statistics ride the PPO `state_dict` and are frozen at export for train/deploy parity. The frozen verifier checkpoints + calibration are the inputs the Phase-7 `FrozenVerifierScorer` and the Phase-8 defended replay consume; the verifier is never co-trained with the policy.

Superseded PPO runs (Runs 1–3) are moved to `results/archive/` under the "train once" re-dispatch discipline; the canonical run is Run 4. Verifier disk budget ≈ 1 GB; PPO disk budget ≈ 6 GB (see `docs/reproducing_results.md` §3.1).
