# ZT-LA: Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI

Zero-Trust framework for trustworthy 5G NR link adaptation under adversarial CSI and retransmission feedback. Separates a multi-evidence CSI verifier from mitigation via a thresholded hard guard or a distrust-scaled bounded residual controller (PPO-ZT-LA). Evaluated in an offline harness built on NVIDIA Sionna and Sionna RT against OLLA, vanilla SALAD, and SALAD-with-CQI baselines using reliability, URLLC tail-risk, Radio-resource Utilization Efficiency (RUE), stability, and fairness metrics. SRK integration remains a follow-on.

**Accepted to IEEE INFOCOM 2027.** This repository implements the evaluation pipeline described in *Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI*.

**Authors (paper order):**

- Ryan Barker — Clemson University
- Alireza Ebrahimi Dorcheh — Clemson University
- Fatemeh Afghah — Clemson University
- Clifton Paul Robinson — Wentworth Institute of Technology
- Tolunay Seyfi — Clemson University
- Julia Boone — Clemson University
- Joseph Boccuzzi — NVIDIA Corporation

If you use, extend, or build upon this work in research, please [cite the accepted paper](#citation).

---

## Wheatley-CSI Dataset

**[Download the complete Wheatley-CSI v1 dataset on Kaggle](https://www.kaggle.com/datasets/rcbarke/wheatley-csi-v1-cd0bf4a889c0/data)** (5.02 GB; 28,695 scenarios, schema v1.5, release `cd0bf4a889c0`). Wheatley-CSI stands for *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation*. The dataset includes paired honest and attacked traces, per-scenario provenance, and the frozen manifest.

The GitHub repository is the code distribution; committed dataset metadata is stored as Git LFS pointers, and the full HDF5 corpus is not included in a standard repository ZIP or pointer-only checkout. Use Kaggle for the complete dataset rather than treating LFS pointer files as data. To use the repository's loaders and replay scripts:

1. Download and extract the full Kaggle dataset.
2. Place its HDF5 shards, provenance JSON files, `manifest.json`, and `release/` directory under `dataset/wheatley_csi/manifests/v1/`, preserving their relative paths and replacing any LFS pointers with the actual files. Avoid an extra nested `v1/` directory.
3. From the repository root, validate the restored inventory and shard checksums:

   ```bash
   python validate_wheatley_csi.py --checksums
   ```

The expected inventory is 28,695 manifest-matched HDF5/provenance pairs. The frozen release archive is `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json`. See [dataset/README.md](dataset/README.md) for the dataset layout and release history. Please [cite the paper](#citation) when using the dataset or code.

---

## Implementation Status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment bootstrap (`wheatley-csi` env, Sionna 2.0.1 + Sionna RT + SALAD) | ✅ Complete |
| 2 | Sionna + Sionna RT adversarial-CSI link-adaptation harness (ILLA, OLLA, vanilla SALAD, SALAD-CQI) | ✅ Complete |
| 3 | Wheatley-CSI v1.5 dataset generation (frozen manifest; 9 attack operators across 4 threat families; multi-UE urban canyon) | ✅ Complete |
| 4 | RQ1 attack-impact analysis on frozen v1.2 — replay → per-attack metrics, RUE telemetry, three-way separation, multi-UE Jain fairness, paper figures + tables | ✅ Complete |
| 4-supp | Phase ASR Analysis — per-shard mechanism vignettes (`data_samples/`), Section V.A numerology consolidation, Sprint-6.x figure refactor and `VII.A.olla_offset_clip_threshold` claim | ✅ Complete |
| 5 | Zero-Trust CSI Verifier training (RQ2; MoE anomaly-detection ensemble, six evidence-stream ablations, frozen calibration) | ✅ Complete |
| 6 | Verifier offline evaluation (stratified FA/FR, ROC, PR, ECE, detection delay, targeted-tail miss; RQ2-G1–G4 gates) | ✅ Complete |
| 7 | PPO-ZT-LA training (PPO-Lagrangian actor-critic over the verifier-aware Gymnasium env; LUT-preserving bounded residual; ladder rungs) | ✅ Complete |
| 8 | Defended offline evaluation — per-stratum Pareto adjudication, defended RUE, compute envelope, §V figure/table/algorithm, DEF-G1–G5 gates | ✅ Complete |

**The ZT-LA offline scope is closed.** The public paper release is the frozen Wheatley-CSI v1.5 archive `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json` (schema 1.5, **28,695 scenarios** across two tiers and six materializer blocks). The earlier development-phase closures (Phases 1–8, RQ1–RQ5) are documented here for historical context. The Phase-4 / Phase-ASR closes ran through `validate_v1.sh --mode close-phase-4` / `--mode close-phase-asr` (G1–G11 + ASR-G1–G5); the defense close runs through the Sprint-8.5 composite

```bash
bash scripts/infra/validate_v1.sh --mode close-defense
```

which chains `validate_asr.sh --mode accept` (unchanged) with `validate_defense.sh --mode accept` — the RQ2 detection gates (RQ2-G1 finiteness, RQ2-G2 ablation monotonicity, RQ2-G3 targeted-tail integrity, RQ2-G4 oracle provenance) plus the RQ3/RQ4/RQ5 defense gates (DEF-G1 finiteness+provenance, DEF-G2 LUT-preservation attestation with bit-exact `δ_ZT=0` passthrough, DEF-G3 no self-inflicted DoS, DEF-G4 goodput non-fabrication, DEF-G5 claim coverage pinned to the adjudicated §V bands). Whole-emit byte-equality re-runs for Phase 6/8 are advisory (report-only) because the materializer blocks were regenerated during RL/AD tuning; within-emit determinism and the DEF-G2 per-trace byte-identity remain enforced. See `DEVELOPMENT.md` for the full sprint history, `HARNESS_BUGS.md` for the v1.1→v1.5 root-cause record, `OFFLINE_DEFENSE.md` for the executed defense spec (§8.1-OUTCOME, §12 stance), and `results/rq3/RL_OPTIMIZATION.md` / `RL_TRAINING.md` for the PPO Run 1–4 record.

**Accepted-paper findings.** The verifier is separated from mitigation, and the hard guard and bounded residual are evaluated as independent wrappers in an offline, oracle-mediated harness; the offline Pareto adjudication is not an online hybrid selector. Full fusion achieves median FAR 0.000 for CQI/SINR bias, oscillation, targeted-tail and RI manipulation, aggregate median FRR 0.000, and zero median and worst targeted-tail miss. PMI/HARQ and isolated honest-cell tails remain. Across 978 evaluable configurations, a post-hoc envelope over five learned candidates Pareto-dominates both unprotected link adaptation and the hard guard in 505 cells; bounded-residual versus guard adjudication assigns 273 cells to the residual and 705 to the guard. Residual-dominant cells recover up to 0.209 RUEgood over the guard. Schema v1.5 adds six channel-selectivity features (`f_ch`), but their inclusion does not resolve the empirical wideband-action limitation under frequency-selective fading; RB/PRG-indexed control remains future work. Oracle and post-outcome features make the reported results upper bounds on deployable performance. Forward-compute measurements are host-specific and do not establish end-to-end real-time operation.

The phase/sprint descriptions below preserve implementation history; refer to the accepted paper for the final experimental protocol and claims.

---

## Repository Layout

```
zt-la/
├── README.md                            # This file
├── DEVELOPMENT.md                       # Full phase/sprint history (auth. status of record)
├── OFFLINE_DEFENSE.md                   # Executed Phase 5–8 defense spec (§8.1-OUTCOME, §12 stance)
├── LICENSE
├── CITATION.cff
├── pyproject.toml                       # Python build/deps (Sionna, PyTorch, stable-baselines3)
├── requirements.txt                     # Pinned versions for reproducibility
├── environment.yml                      # Conda env for CUDA/Sionna stack
│
├── docs/
│   ├── architecture.md                  # ZT-LA control-loop diagram + narrative
│   ├── architecture.svg                 # Source SVG for the §IV control-model figure
│   ├── threat_model.md                  # Five attack classes (4 CSI + 1 HARQ) formalized
│   ├── metrics.md                       # BLER, outage, deadline-miss, RUE; Phase 4 metric/table schemas
│   ├── srk_notes.md                     # SRK/OAI/RFSim limitations and CIR translation notes
│   ├── reproducing_results.md           # End-to-end replication instructions
│   └── paper/                           # Source for the INFOCOM paper
│
├── configs/                             # Hydra YAML configs (sweep materializer reads these)
│   ├── channels/                        # awgn, tdl_c, tdl_d, cdl_a, cdl_a_rt, urban_canyon_multiue(_mimo)
│   ├── attacks/                         # 9 operators across 4 threat families + null
│   ├── baselines/                       # olla, salad, salad_cqi, pf, round_robin
│   ├── traffic/                         # urllc_low_rate_udp, embb_high_rate
│   ├── sweep/                           # smoke, dryrun_tier_a, dryrun_multiue, v1
│   ├── paper/                           # claim_anchor_map.yaml (G11 + DEF-G5 defense claims); detection_gate_map.yaml; vignettes.yaml
│   ├── verifier/                        # Phase 5/6 verifier HP surface: _base.yaml + six ablation cells
│   ├── ppo/                             # Phase 7/8 PPO-ZT-LA surface: trainer, env, reward YAMLs + ladder registry
│   └── srk/                             # Reserved (online follow-on; empty by design — see FORESIGHT_ACAR_ONLINE.md)
│
├── src/
│   ├── ctl/                             # Top-level project package + version + third-party loader
│   │
│   ├── channel/                         # Stage 1: channel-grounded state x_t
│   │   ├── sionna_models.py             # Sionna PHY: AWGN, TDL-A/C/D, CDL-A/B/C/D
│   │   ├── sionna_rt_scenes.py          # Sionna RT scene presets (urban canyon, indoor, free-space)
│   │   ├── numerology.py                # Single source of truth for OFDM-grid constants + 3GPP TS 38.211 mu/T_slot helpers (Phase ASR Sprint A)
│   │   ├── preferred_precoder.py        # Codebook-restricted ML PMI per RI (Sprint 9.2)
│   │   ├── cir_translator.py            # Sionna RT ↔ SRK binary CIR shim (Sprint 6)
│   │   └── cir_export.py                # Reserved for the online follow-on (empty stub)
│   │
│   ├── feedback/                        # Stage 2: reported state x̂_t
│   │   ├── csi_report.py                # HonestCSIReport: SINR → CQI/RI/PMI/LI quantization
│   │   ├── sinr_estimator.py            # 3GPP TS 38.214 CQI ↔ SINR inverse
│   │   └── uci_format.py                # Online-follow-on stub for PUCCH/PUSCH UCI bit layout
│   │
│   ├── attacks/                         # Stage 3: 9 adversarial operators across 4 families
│   │   ├── base.py                      # AttackOperator ABC
│   │   ├── null.py                      # Identity (control leg of paired experiments)
│   │   ├── over_report.py               # CQI/SINR-only optimistic bias
│   │   ├── under_report.py              # CQI/SINR-only pessimistic bias
│   │   ├── oscillatory.py               # Periodic optimistic↔pessimistic alternation
│   │   ├── targeted_tail.py             # Predicate-gated rare lies near deadlines
│   │   ├── ri_inflate.py                # RI shift upward (rank inflation)
│   │   ├── ri_deflate.py                # RI shift downward (rank deflation)
│   │   ├── pmi_randomize.py             # Uniform-random PMI from codebook
│   │   ├── harq_tamper.py               # Bernoulli ACK↔NACK flip (displaced threat surface)
│   │   ├── composite.py                 # Chain operators in declaration order
│   │   ├── injector.py                  # MAC/scheduler-input injection seam
│   │   └── impact/                      # Phase 4 RQ1 attack-impact analysis (replay-only)
│   │       ├── replay.py                # Frozen-release loader + paired-leg iterator
│   │       ├── per_attack_metrics.py    # Per-(channel×attack×strength×baseline) metric cube
│   │       ├── rue_emitter.py           # RUE family per cell + directional double-difference
│   │       ├── three_way_separation.py  # OLLA vs SALAD vs SALAD-CQI paired-bootstrap CIs
│   │       ├── jain_fairness.py         # Multi-UE Jain fairness (lockstep + selective)
│   │       ├── flat_cell_diagnostic.py  # 8-class flat-cell verdict taxonomy
│   │       ├── figures.py               # Fig. 1 (signature catalog), Fig. 2 (3×4 BLER grid; Sprint 6.1), Fig. 3 (RUE 2×2), Fig. 4 (multi-UE fairness) builders
│   │       ├── tables.py                # Table 1/2/3 row builders + LaTeX/CSV/MD emitters
│   │       ├── dataset_description.py   # Paper-ready dataset description + axis table
│   │       ├── discussion.py            # discussion_metrics.json extractor (G11 anchors)
│   │       ├── vignette_registry.py     # Phase-ASR vignette registry loader (frozen-dataclass) + claim-anchor cross-reference (Sprint A)
│   │       ├── vignette_loader.py       # Replay-only paired-leg loader for one vignette spec (Sprint A)
│   │       ├── vignette_emit.py         # Per-vignette JSON artifact emit + mechanism-predicate dispatch (Sprint B)
│   │       └── vignette_figures.py      # Per-family mechanism panels + paper-figure overlays (Sprint C)
│   │
│   ├── link_adaptation/                 # Stage 4: scheduler control loop
│   │   ├── inner_loop.py                # ILLA facade over sionna.sys.InnerLoopLinkAdaptation
│   │   ├── olla.py                      # OLLA facade over sionna.sys.OuterLoopLinkAdaptation
│   │   ├── salad.py                     # SALAD adapter (vanilla CQI-agnostic + SALAD-CQI)
│   │   ├── bler_curves.py               # SALAD sigmoid-fit + Sionna BLER tables + per-layer SINR
│   │   ├── rank_selector.py             # Stage 4a transmission-rank selection (Sprint 9.2)
│   │   ├── codebook.py                  # Stage 4b NR Type-I codebook (Sprint 9.2)
│   │   ├── precoder.py                  # Stage 4b precoder-mismatch penalty (Sprint 9.2)
│   │   └── hard_guard.py                # HardGuardLinkAdapter — verifier-gated quarantine rung (Sprint 7.5)
│   │
│   ├── metrics/                         # Stage 7: telemetry & KPIs (Sec. VI)
│   │   ├── bler_outage.py               # Sliding-window / worst-window BLER + cliffs + outage
│   │   ├── deadline.py                  # p50/p95/p99 deadline-miss accounting
│   │   ├── stability.py                 # MCS/rank variance, oscillation rate, recovery time
│   │   ├── rue.py                       # RUE_sched, RUE_good, RUE_waste, ΔRUE_good (Eqs. 5–7)
│   │   ├── fairness.py                  # Jain index over per-UE delivered bits
│   │   ├── paired_bootstrap.py          # Reusable paired-bootstrap CI primitive (Sprint 1)
│   │   ├── detection.py                 # Phase 6 detection KPIs: ROC/PR AUC, FA/FR, detection delay, ECE, targeted-tail miss (Sprint 6.1)
│   │   └── timing.py                    # Phase 8 compute envelope: feature-extraction / verifier / policy latency (Sprint 8.3)
│   │
│   ├── verifier/                        # Stage 5: ZT-LA intrusion detection (Phase 5–6, COMPLETE)
│   │   ├── features.py / gnb_evidence.py / models.py
│   │   ├── train.py / calibrate.py / ablations.py
│   │
│   ├── ppo_zt_la/                       # Stage 6: ZT-LA intrusion prevention (Phase 7–8, COMPLETE)
│   │   ├── env.py / actor_critic.py / reward.py
│   │   ├── train.py / policy_runtime.py
│   │
│   ├── validation/                      # Cross-cutting validation
│   │   ├── claim_coverage.py            # G11 claim-coverage gate (Phase 4 Sprint 10 D.3)
│   │   ├── vignette_coverage.py         # Phase-ASR inverse-coverage gate (Sprint D)
│   │   ├── detection_gates.py           # RQ2-G1..G4 detection gates (Sprint 6.3)
│   │   ├── defense_gates.py             # DEF-G1..G4 defense gates (Sprint 8.5)
│   │   └── defense_claims.py            # DEF-G5 banded defense-claim coverage (Sprint 8.5)
│   │
│   ├── harness/                         # Experiment orchestration
│   │   ├── schema.py                    # WheatleyCSIRecord, HDF5 r/w, integer-ID registries (v1.5; legacy shards round-trip cleanly)
│   │   ├── mcs_tables.py                # 3GPP TS 38.214 MCS Table 5.1.3.1-2
│   │   ├── offline_runner.py            # run_offline + run_offline_multiue + four-stage step() (Stage 4d Option B per-layer split, HARNESS_BUGS.md Bug 2)
│   │   ├── paired_experiment.py         # Honest-vs-attacked paired-trace harness
│   │   ├── sweep.py                     # Hydra sweep materializer → ScenarioSpec list
│   │   └── srk_runner.py                # Online-follow-on stub
│   │
│   └── srk_integration/                 # SRK/OAI bindings (online follow-on; out of scope for the offline MVP)
│       ├── mac_injector_patch/          # Scheduler-input injection patch (oai_srk.patch — empty)
│       ├── cuda_channel_hooks/          # CIR loader for SRK CUDA channel emulator (stub)
│       └── flexric_xapp/                # Optional FlexRIC xApp for online telemetry (stub)
│
├── dataset/                             # Wheatley-CSI generation
│   ├── README.md                        # Wheatley-CSI v1 overview, cardinality, 13 gates
│   ├── wheatley_csi/
│   │   ├── README.md                    # Schema/manifest contract (schema v1.5); loaders + splits
│   │   ├── manifests/                   # Released-trace manifests + checksums + release archives
│   │   ├── loaders.py                   # Verifier/PPO data surface: HDF5 + vignette-preview loaders → FeatureBundle (Sprint 5.3)
│   │   └── splits.py                    # Blocked K-fold (pair_group) + OOD-by-attack-family splits (Sprint 5.3)
│   └── manifests/                       # Top-level manifest pointer (release archives mirror here)
│
├── data_samples/                        # Phase-ASR run-level mechanism vignettes
│   ├── <vignette_id>.json               # 9 per-shard, per-slot mechanism vignettes (one per Section VII headline claim with mechanism_required: true)
│   ├── index.json                       # Sorted manifest of vignettes with predicate verdict + supplementary flag
│   ├── vignette_coverage.json           # Phase-ASR Sprint D forward+inverse coverage report
│   └── figures/                         # Per-family three-panel mechanism figures + paper-figure overlays + fig_metadata.json
│
├── scripts/                             # CLI entry points (numbered to match phases / RQs)
│   ├── 00_build_environment.sh          # Bootstrap wheatley-csi env + submodules
│   ├── 01_generate_wheatley_csi.py      # Phase 3 — Hydra sweep → HDF5 shards + provenance
│   ├── 02_run_attack_impact.py          # Phase 4 — RQ1 replay driver (6-emitter dispatch)
│   ├── 03_train_verifier.py             # RQ2 — verifier training across the six ablations (Phase 5)
│   ├── 04_eval_detection.py             # RQ2 — stratified FA/FR, ROC, PR, ECE, detection delay (Phase 6)
│   ├── 05_train_ppo_zt_la.py            # RQ3 — PPO-Lagrangian training + ladder rungs (Phase 7)
│   ├── 06_eval_resilient_la.py          # RQ3 — defended three-controller replay; §V figure inputs (Phase 8)
│   ├── 07_eval_rue.py                   # RQ4 — defended RUE family; §V table inputs (Phase 8)
│   ├── 08_eval_timing_compute.py        # RQ5 — compute envelope, disclaimered (Phase 8)
│   ├── 09_run_srk_online.sh             # Online SRK end-to-end (follow-on stub)
│   ├── 10_make_paper_figures.py         # Fig. 1–4 + the Phase-8 defense-figure builder
│   ├── 11_make_paper_artifacts.py       # Tables 1–3 + Table 4, defense_metrics.json, §V snippets/algorithm
│   ├── 12_make_vignette_figures.py      # Phase-ASR — emit (optionally) and render the per-shard mechanism vignettes + paper-figure overlays
│   └── infra/                           # Build, validation, gating, profiling, freeze, diagnostics
│       ├── verify_environment.py        # Sionna / Sionna RT / SALAD / Mitsuba import gate
│       ├── sync_third_party.sh          # third_party/ submodule wrapper
│       ├── check_dataset.py             # 13 acceptance gates (a–m) over a manifest
│       ├── preflight_v1.py              # Smoke + dryruns + smoke-gates → green-light v1
│       ├── attest_flat_cells.py         # Flat-cell verdict attestation CLI (Sprint 9.1)
│       ├── freeze_v1_release.py         # Stamp manifest as frozen + write release archive
│       ├── validate_v1.sh               # Phase 3 entry point + `close-phase-4` / `close-phase-asr` / `close-defense` composites
│       ├── validate_asr.sh              # Phase 4 paper-artifact (ASR) orchestrator — G8–G11
│       ├── validate_asr_vignettes.sh    # Phase-ASR vignette orchestrator — ASR-G1 through ASR-G5
│       ├── validate_defense.sh          # Phase 6/8 defense orchestrator — RQ2-G1..G4 + DEF-G1..G5 (byte-equality reruns advisory)
│       ├── validate_rt_sinr.py          # Pre-regen RT-SINR validation (HARNESS_BUGS.md Bug 3)
│       └── diagnose_*.py                # Per-sprint root-cause diagnostics (gate (c), RT SINR, ...)
│
├── tests/
│   ├── conftest.py                      # Pytest root; testpaths wired in pyproject.toml
│   ├── unit/                            # 71 unit-test modules
│   ├── integration/                     # 41 integration-test modules
│   └── srk/                             # SRK-specific harness tests (gated on hardware)
│
├── results/                             # Generated artifacts
│   ├── rq1/                             # Phase 4 RQ1 result tables, figure metadata, artifacts
│   ├── rq2/                             # Phase 6 detection_metrics.json + rq2_gate_report.json (all gates green)
│   ├── rq3/                             # Phase 8 resilient_la_metrics.json + per-cell verdicts + RL_OPTIMIZATION.md / RL_TRAINING.md
│   ├── rq4/                             # Phase 8 defended_rue_metrics.json
│   ├── rq5/                             # Phase 8 timing_compute_metrics.json (compute envelope, disclaimered)
│   ├── defense/                         # §V defense artifacts: defense_metrics.json, Table 4, algorithm + prose snippets, def_gate_report.json
│   ├── figures/                         # Paper figures (LFS / git-ignored)
│   ├── checkpoints/                     # Verifier (six ablations) + PPO-ZT-LA weights, calibration, provenance
│   ├── archive/                         # Superseded PPO run artifacts (Run 1–3)
│   └── logs/                            # Training and evaluation logs
│
└── third_party/                         # Pinned external refs (git submodules, read-only)
    ├── salad/                           # NVlabs/salad — SALAD link-adaptation algorithm
    ├── sionna/                          # NVlabs/sionna — informational reference (pip-installed)
    ├── sionna-rk/                       # NVlabs/sionna-rk — online follow-on reference
    └── aerial-cuda-accelerated-ran/     # NVIDIA/aerial-cuda-accelerated-ran — informational
```

---

## Stage-to-Section Mapping

The directory layout mirrors the paper's evaluation pipeline. Each stage is a self-contained module with its own configs, tests, and reproducibility scripts.

**`src/channel/` — Channel-Grounded State (§II, §V).** Generates the ground-truth state `x_t` using Sionna PHY models (AWGN, TDL-A/C/D, CDL-A/B/C/D) and Sionna RT ray-tracing scene presets (urban canyon for the 4-vehicle multi-UE Tier-A scenarios; indoor anechoic and free-space LoS for the SRK-mirroring presets). `cir_translator.py` (Sprint 6) resolves the format gap between Sionna RT's CIR export and SRK's binary CIR loader. `preferred_precoder.py` (Sprint 9.2) computes the codebook-restricted maximum-likelihood PMI per RI for the four-stage scheduler. `numerology.py` (Phase ASR Sprint A) is the single source of truth for the OFDM resource-grid constants and the closed-form 3GPP TS 38.211 Sec. 4.3.2 `mu` / slot-duration derivation; the generator script imports the constants and factory from this module so every v1.5 shard inherits identical numerology by construction (ASR-G1 makes this machine-attested). The urban-canyon SINR pipeline applies per-UE unit-power normalization, indexes a 5-variant LoS-preserving trajectory bank by sweep seed, and runs against `validate_rt_sinr.py`'s C1–C4 pre-regen contracts (`HARNESS_BUGS.md` Bug 3).

**`src/feedback/` — Reported State (§II).** Constructs the honest reported state `x̂_t` (CQI, RI, PMI, LI, derived SINR) from CSI-RS measurements via 4-bit CQI quantization (3GPP TS 38.214 Table 5.2.2.1-2), measurement-noise injection, and Shannon-bound inverse-spectral-efficiency reconstruction.

**`src/attacks/` — Adversarial Feedback Operators (§III, Table I).** Nine reproducible operators implementing four threat families: CQI/SINR bias (`over_report`, `under_report`), oscillatory tampering (`oscillatory`), targeted-tail (`targeted_tail`), and spatial/HARQ-coupled (`ri_inflate`, `ri_deflate`, `pmi_randomize`, `harq_tamper`, plus the `composite` chaining operator). The `injector.py` hook is the MAC/scheduler-input injection path; PUCCH-path injection is reserved for future work. **`src/attacks/impact/`** is the Phase 4 RQ1 analysis package: it replays the frozen v1.5 release archive and emits the per-attack metric cube, RUE telemetry, three-way controller separation, multi-UE Jain fairness, the flat-cell verdict attestation, and the paper figures, tables, dataset description, and discussion-metrics log. The Phase-ASR `vignette_*` modules (Sprints A–C) extend the package with the run-level mechanism-vignette pipeline.

**`src/link_adaptation/` — Scheduler Baselines + Quarantine Rung (§II, §IV, §V).** Three attack-study baselines wired behind a common `LinkAdapter.select_mcs(...)` Protocol: nominal OLLA (slow-to-compensate report-consuming controller), vanilla SALAD (CQI-agnostic, ACK/NACK-driven, structurally CSI-immune at the MCS layer), and SALAD-with-CQI (consumes the report as a `γ_rep + γ̃` offset and adaptively cancels constant report bias). Sprint 9.2 added the four-stage scheduler layer (`rank_selector.py`, `codebook.py`, `precoder.py`, plus `compute_per_layer_sinr_db` in `bler_curves.py`) so attacker-reported RI/PMI propagate to scheduler-visible BLER; the v1.5 regen restored the Stage 4d controller-input wiring (Option B per-layer split of the attacker-perturbed report — `HARNESS_BUGS.md` Bug 2). OLLA's `delta_up` is pinned to `1.0` dB (`HARNESS_BUGS.md` Bug 1). Sprint 7.5 shipped `hard_guard.py::HardGuardLinkAdapter` — the verifier-gated quarantine controller that clamps to the most conservative MCS/rank on `z_t ≥ θ_trust`. It entered Phase 8 as the ablation floor and exited as a **conservative mitigation candidate**; the accepted paper assigns the guard in 705 of 978 evaluable cells through offline adjudication (including ties and incomparable cells).

**`src/verifier/` — ZT-LA Intrusion Detection (§IV; Phases 5–6, complete).** Implements the trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)`. The central novelty is a Mixture-of-Experts anomaly-detection ensemble whose five shallow experts consume disjoint evidence streams (reported, HARQ/BLER, channel-reference oracle, four-stage spatial, controller state) behind a gating network, trained across six feature-fusion ablations on blocked K-fold and OOD-by-attack-family splits. The accepted evaluation freezes per-seed full-fusion thresholds (median 0.52; seed-0 replay 0.53). Full fusion achieves median FAR 0.000 on four attack surfaces, aggregate median FRR 0.000, and targeted-tail miss median and worst 0.000 on event-window slots; remaining PMI/HARQ tails are material. Channel-reference evidence is oracle-mediated on v1 and flagged `oracle_mediated: true` in every dependent metric — the concrete diff target for the Foresight cuSense DMRS swap.

**`src/ppo_zt_la/` — ZT-LA Intrusion Prevention (§IV; Phases 7–8, complete).** PPO-Lagrangian actor-critic emitting a bounded, LUT-preserving residual: the final MCS is always `LUT(γ̂_auth + δ_ZT)` with `δ_ZT ∈ [−δ↓(z_t), δ↑(z_t)]` under a monotone-nonincreasing `z_t`-dependent authority budget, never a raw MCS index (LOLLA residual formulation; Table III direct-MCS collapse is the cited LUT-bypass-unsafety evidence). The reward is the §III Lagrangian over RUEgood/RUEwaste with dual ascent on BLER, URLLC-tail, false-reject, and oscillation constraints; goodput non-fabrication is unit-proven (a lying report can inflate RUEsched, never decoded goodput). `policy_runtime.py::BoundedZTLAAdapter` (Sprint 7.5) satisfies the `LinkAdapter` Protocol and drops into the same offline runner the ASR study used, with the DEF-G2 invariant machine-attested: `δ_ZT=0` legs are byte-identical to the nominal host controller. Training ran as Runs 1–4 (`results/rq3/RL_TRAINING.md`); The accepted revision evaluates the bounded residual with and without `f_ch`, an unbounded residual, and DQN with and without `f_ch`; the observed fading limitation is consistent with insufficient wideband action granularity.

**`src/validation/` — Cross-cutting validation gates.** `claim_coverage.py` is the Phase 4 G11 gate; `vignette_coverage.py` the Phase-ASR Sprint-D gate (the two compose orthogonally with a Step-0b delegation rule). Phase 6 added `detection_gates.py` (RQ2-G1 finiteness, RQ2-G2 directional ablation monotonicity, RQ2-G3 event-window targeted-tail integrity, RQ2-G4 oracle provenance). Sprint 8.5 added `defense_gates.py` (DEF-G1 finiteness+provenance, DEF-G2 LUT-preservation + bit-exact passthrough attestation, DEF-G3 no-self-inflicted-DoS directional bootstrap on honest legs, DEF-G4 goodput non-fabrication) and `defense_claims.py` (DEF-G5 banded claim coverage against `results/defense/defense_metrics.json`, exact-pinned to the adjudicated ladder verdict counts).

**`src/metrics/` — Telemetry (§VI).** All KPIs reported in the paper, including the windowed RUE family from Eqs. 5–7, p50/p95/p99 URLLC tail metrics, per-UE Jain fairness, and the reusable `paired_bootstrap.py` CI primitive. `detection.py` (Sprint 6.1) carries the Phase-6 detection KPIs with manuscript-§VI FA/FR definitions encoded verbatim in the docstrings; `timing.py` (Sprint 8.3) carries the RQ5 compute-envelope measurements (feature-extraction, verifier, and policy latency) with the no-wall-clock-slot-fidelity disclaimers.

**`src/harness/` — Experiment Orchestration (§V, §VI).** `offline_runner.py` drives the differentiable Sionna pipeline through the Sprint 9.2 four-stage scheduler; `run_offline_multiue` is the multi-UE branch. `paired_experiment.py` enforces the honest-vs-attacked paired-trace methodology that holds `x_t` fixed across conditions — preserved inside PPO rollouts by `ZTLAEnv.reset`. `sweep.py` is the Hydra sweep materializer; `schema.py` is the canonical Wheatley-CSI per-slot record schema (v1.5). `srk_runner.py` remains an online-follow-on stub.

**`src/srk_integration/` — SRK/OAI Bindings.** Online integration is an explicit non-goal of the offline MVP (`OFFLINE_DEFENSE.md` §11) and the subject of the `FORESIGHT_ACAR_ONLINE.md` follow-on; the stubs and `docs/srk_notes.md` document the constraints that shaped the Tier-B design.

**`dataset/wheatley_csi/` — Wheatley-CSI Dataset.** *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* The frozen v1.5 manifest carries 28,695 scenarios across the two tiers; the schema records every field needed to retrain the verifier and PPO controller from scratch, and `loaders.py` / `splits.py` (Sprint 5.3) are the training-data surface both stages consumed. See `dataset/README.md` for the full v1 cardinality and gating story.

**`data_samples/` — Phase-ASR run-level mechanism vignettes.** Nine per-shard, per-slot mechanism vignettes carved out of the frozen v1.5 release archive, one per Section VII headline claim flagged `mechanism_required: true`. Each carries a `verifier_features` preview block that let Phase-5 unit tests train against the same JSON without the LFS archive.

**`scripts/` — Reproducibility Entry Points.** Numbered to match the research questions and phases; **all numbered offline entry points (`00`–`08`, `10`–`12`) are wired and closed** — only `09_run_srk_online.sh` remains a follow-on stub. `scripts/infra/validate_v1.sh` is the canonical dataset entry point and exposes the `--mode close-phase-4`, `--mode close-phase-asr`, and `--mode close-defense` composites. `validate_asr.sh` gates G8–G11; `validate_asr_vignettes.sh` gates ASR-G1–G5; `validate_defense.sh` gates RQ2-G1..G4 + DEF-G1..G5 with byte-equality re-runs demoted to advisory.

---

## Quickstart

Restore and validate the full Kaggle dataset as described above before running replay. The following commands retain the phase-oriented development workflow; they are not a complete camera-ready reproduction recipe. Dataset regeneration is optional when the frozen Kaggle release is already available. Some drivers retain earlier release defaults; pass the current release and `--dataset-short-sha cd0bf4a889c0` explicitly where supported.

```bash
# 1. Environment (creates wheatley-csi env and pulls submodules by default)
bash scripts/00_build_environment.sh
conda activate wheatley-csi
python scripts/infra/verify_environment.py

# 2. Smoke gate (12 scenarios; ~30 s on RTX 4090)
python scripts/01_generate_wheatley_csi.py --smoke

# 3. Optional full rebuild instead of downloading the frozen Kaggle release
# bash scripts/infra/validate_v1.sh

# 4. Phase 4 — RQ1 attack-impact analysis on frozen v1.5 (replay-only, CPU-bound)
python scripts/02_run_attack_impact.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json \
    --emit all
python scripts/10_make_paper_figures.py     # Fig. 1, Fig. 2 (3x4 grid), Fig. 3, Fig. 4
python scripts/11_make_paper_artifacts.py   # Tables 1-3, dataset description, discussion log

# 5. Phase ASR Analysis - emit and render the 9 mechanism vignettes + paper-figure overlays
python scripts/12_make_vignette_figures.py --emit-data-samples

# 6. Phase 5 — train the Zero-Trust CSI verifier (six ablations, 5 seeds)
python scripts/03_train_verifier.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json \
    --dataset-short-sha cd0bf4a889c0 --ablation all --seeds 5

# 7. Phase 6 — stratified detection eval (RQ2)
python scripts/04_eval_detection.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json \
    --dataset-short-sha cd0bf4a889c0

# 8. Phase 7 — PPO-ZT-LA + ladder rungs (frozen verifier; deterministic, resumable)
python scripts/05_train_ppo_zt_la.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json \
    --dataset-short-sha cd0bf4a889c0 --config configs/ppo/ppo_zt_la_run4.yaml

# 9. Phase 8 — defended eval, defended RUE, compute envelope, §V artifacts (RQ3/RQ4/RQ5)
python scripts/06_eval_resilient_la.py --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json --dataset-short-sha cd0bf4a889c0
python scripts/07_eval_rue.py --dataset-short-sha cd0bf4a889c0
python scripts/08_eval_timing_compute.py --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json --dataset-short-sha cd0bf4a889c0
python scripts/10_make_paper_figures.py     # + defense figure
python scripts/11_make_paper_artifacts.py   # + Table 4, defense_metrics.json, §V snippets

# 10. Composite closing gates
bash scripts/infra/validate_v1.sh --mode close-phase-asr   # G1-G11 + ASR-G1-G5
bash scripts/infra/validate_v1.sh --mode close-defense     # + RQ2-G1..G4 + DEF-G1..G5
```

`validate_v1.sh` is the canonical Phase 3 entry point. It is idempotent and auto-detects which workflow to run based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk: a checkout without a local manifest runs the full build (lint → tests → smoke → dryruns → preflight → v1 sweep → gates → freeze), and any subsequent run with a materialized manifest revalidates the existing build (lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → gates → freeze). `--mode close-phase-asr` chains the dataset acceptance leg (gates a–m), the paper-artifact leg (G8–G11), and the vignette leg (ASR-G1–G5). `--mode close-defense` (Sprint 8.5) chains `validate_asr.sh --mode accept` (unchanged) with `validate_defense.sh --mode accept` and returns exit 0 iff Step-0 sanity and every RQ2/DEF gate pass; the retained whole-emit byte-equality re-run modes are report-only (PASS/DIVERGED) and never affect the exit code, because the materializer blocks regenerated during RL/AD tuning void byte-comparisons against pre-regeneration emits. The predecessor modes are retained for incremental rebuilds.

---

## Citation

If you use this repository, the ZT-LA framework, the Wheatley-CSI dataset, or any derived work in your research, please cite our accepted IEEE INFOCOM 2027 paper. Contributors extending the project are encouraged to retain this citation in derivative research artifacts.

Ryan Barker, Alireza Ebrahimi Dorcheh, Fatemeh Afghah, Clifton Paul Robinson, Tolunay Seyfi, Julia Boone, and Joseph Boccuzzi, “Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI,” accepted to IEEE INFOCOM 2027 – IEEE Conference on Computer Communications, 2027.

```bibtex
@inproceedings{barker2027verifying,
  author    = {Barker, Ryan and Ebrahimi Dorcheh, Alireza and Afghah, Fatemeh and Robinson, Clifton Paul and Seyfi, Tolunay and Boone, Julia and Boccuzzi, Joseph},
  title     = {{Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI}},
  booktitle = {IEEE INFOCOM 2027 - IEEE Conference on Computer Communications},
  year      = {2027},
  note      = {Accepted for publication}
}
```

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff). DOI and page numbers will be added when the proceedings metadata is available.

## License

See `LICENSE`. Third-party submodules under `third_party/` retain their upstream licenses.
