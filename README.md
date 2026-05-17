# Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI

Zero-Trust framework for trustworthy 5G NR link adaptation under adversarial CSI feedback. Pairs an AI-based CSI verifier with a PPO actor-critic controller (PPO-ZT-LA) that bounds MCS/rank decisions when CQI/RI/PMI reports are tampered. Evaluated on NVIDIA Sionna, Sionna RT, and the Sionna Research Kit (SRK) against OLLA, vanilla SALAD, and SALAD-with-CQI baselines using URLLC tail-risk and Radio-resource Utilization Efficiency (RUE) metrics.

This repository implements the evaluation pipeline described in the INFOCOM 2026 submission *Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI for URLLC Zero-Trust RAN*.

---

## Implementation Status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment bootstrap (`wheatley-csi` env, Sionna 2.0.1 + Sionna RT + SALAD) | ✅ Complete |
| 2 | Sionna + Sionna RT adversarial-CSI link-adaptation harness (ILLA, OLLA, vanilla SALAD, SALAD-CQI) | ✅ Complete |
| 3 | Wheatley-CSI v1 dataset generation (frozen manifest; 9 attack operators across 4 threat families; multi-UE urban canyon) | ✅ Complete |
| 4 | RQ1 attack-impact analysis on frozen v1 — replay → per-attack metrics, RUE telemetry, three-way separation, multi-UE Jain fairness, paper figures + tables | ✅ Complete |
| 5 | Zero-Trust CSI Verifier training (RQ2; MoE anomaly-detection ensemble) | ⏳ **Next** |
| 6 | Verifier offline evaluation (FA/FR, ROC, PR, detection delay) | ⏳ Pending |
| 7 | PPO-ZT-LA training (PPO actor-critic over verifier-aware env) | ⏳ Pending |
| 8 | PPO-ZT-LA offline evaluation (defended Fig. 3b–3c, RUE, deadline-miss) | ⏳ Pending |
| 9 | Online SRK standup (CIR translator + MAC injector; Tier-B subset only) | ⏳ Pending (DGX Spark / Jetson Orin) |

**Phase 4 just closed.** The replay-only RQ1 analysis ran as Sprints 1–10 (with sub-sprints 7-RCA, 8, 9.1–9.9, and 10 Phase D.1–D.4). The Phase-4-close composite gate

```bash
bash scripts/infra/validate_v1.sh --mode close-phase-4
```

returns exit 0 with all eleven acceptance gates green simultaneously: G1–G3 (against the v1.1 release archive `wheatley_csi_v1__1b3778971f57.json`), G4–G7 (against the post-Sprint-9.8 archive `wheatley_csi_v1__5be11ad4dd29.json`), and G8–G11 (the Sprint-10 artifact-set, claim-coverage, and byte-equality gates). The frozen Wheatley-CSI v1 manifest carries **13,443 scenarios** across two tiers and passes all 13 dataset acceptance gates (a–m) in `check_dataset.py`. See `DEVELOPMENT.md` for the full sprint history and `dataset/README.md` for v1 cardinality and gating details.

**Phase 5 is next.** It trains the Zero-Trust CSI verifier on the frozen v1 archive plus the Phase 4 result tables (the latter give the verifier its calibration baseline for "what does benign attack-induced harm look like"). The verifier's central novelty contribution is a Mixture-of-Experts (MoE) anomaly-detection ensemble that defends against every threat vector in the dataset; the Phase 5 RI-plausibility head can train on real multi-rank Tier-A traces because of Sprint 8.3/9.2's MIMO schema and four-stage scheduler work.

---

## Repository Layout

```
closing-the-loop/
├── README.md                            # This file
├── DEVELOPMENT.md                       # Full phase/sprint history (auth. status of record)
├── LICENSE
├── CITATION.cff
├── pyproject.toml                       # Python build/deps (Sionna, PyTorch, stable-baselines3)
├── requirements.txt                     # Pinned versions for reproducibility
├── environment.yml                      # Conda env for CUDA/Sionna stack
│
├── docs/
│   ├── architecture.md                  # Closing the Loop control-loop diagram + narrative
│   ├── architecture.svg                 # Source SVG for the §IV control-model figure
│   ├── threat_model.md                  # Five attack classes (4 CSI + 1 HARQ) formalized
│   ├── metrics.md                       # BLER, outage, deadline-miss, RUE; Phase 4 metric/table schemas
│   ├── srk_notes.md                     # SRK/OAI/RFSim limitations and CIR translation notes
│   ├── reproducing_results.md           # End-to-end replication instructions
│   └── paper/                           # Source for the INFOCOM submission
│
├── configs/                             # Hydra YAML configs (sweep materializer reads these)
│   ├── channels/                        # awgn, tdl_c, tdl_d, cdl_a, cdl_a_rt, urban_canyon_multiue(_mimo)
│   ├── attacks/                         # 9 operators across 4 threat families + null
│   ├── baselines/                       # olla, salad, salad_cqi, pf, round_robin
│   ├── traffic/                         # urllc_low_rate_udp, embb_high_rate
│   ├── sweep/                           # smoke, dryrun_tier_a, dryrun_multiue, v1
│   ├── paper/                           # claim_anchor_map.yaml — G11 claim-coverage map (Phase 4)
│   ├── verifier/                        # Phase 5 stub
│   ├── ppo/                             # Phase 7 stub
│   └── srk/                             # Phase 9 stub
│
├── src/
│   ├── ctl/                             # Top-level "closing the loop" package + version + third-party loader
│   │
│   ├── channel/                         # Stage 1: channel-grounded state x_t
│   │   ├── sionna_models.py             # Sionna PHY: AWGN, TDL-A/C/D, CDL-A/B/C/D
│   │   ├── sionna_rt_scenes.py          # Sionna RT scene presets (urban canyon, indoor, free-space)
│   │   ├── preferred_precoder.py        # Codebook-restricted ML PMI per RI (Sprint 9.2)
│   │   ├── cir_translator.py            # Sionna RT ↔ SRK binary CIR shim (Sprint 6)
│   │   └── cir_export.py                # Reserved for Phase 9 SRK staging (empty stub)
│   │
│   ├── feedback/                        # Stage 2: reported state x̂_t
│   │   ├── csi_report.py                # HonestCSIReport: SINR → CQI/RI/PMI/LI quantization
│   │   ├── sinr_estimator.py            # 3GPP TS 38.214 CQI ↔ SINR inverse
│   │   └── uci_format.py                # Phase 9 stub for PUCCH/PUSCH UCI bit layout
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
│   │       ├── figures.py               # Fig. 1 / Fig. 2 builders + bit-stable SVG emit
│   │       ├── tables.py                # Table 1/2/3 row builders + LaTeX/CSV/MD emitters
│   │       ├── dataset_description.py   # Paper-ready dataset description + axis table
│   │       └── discussion.py            # discussion_metrics.json extractor (G11 anchors)
│   │
│   ├── link_adaptation/                 # Stage 4: scheduler control loop
│   │   ├── inner_loop.py                # ILLA facade over sionna.sys.InnerLoopLinkAdaptation
│   │   ├── olla.py                      # OLLA facade over sionna.sys.OuterLoopLinkAdaptation
│   │   ├── salad.py                     # SALAD adapter (vanilla CQI-agnostic + SALAD-CQI)
│   │   ├── bler_curves.py               # SALAD sigmoid-fit + Sionna BLER tables + per-layer SINR
│   │   ├── rank_selector.py             # Stage 4a transmission-rank selection (Sprint 9.2)
│   │   ├── codebook.py                  # Stage 4b NR Type-I codebook (Sprint 9.2)
│   │   ├── precoder.py                  # Stage 4b precoder-mismatch penalty (Sprint 9.2)
│   │   └── hard_guard.py                # Reserved for Phase 7 ZT-LA hard-guard (empty stub)
│   │
│   ├── metrics/                         # Stage 7: telemetry & KPIs (Sec. VI)
│   │   ├── bler_outage.py               # Sliding-window / worst-window BLER + cliffs + outage
│   │   ├── deadline.py                  # p50/p95/p99 deadline-miss accounting
│   │   ├── stability.py                 # MCS/rank variance, oscillation rate, recovery time
│   │   ├── rue.py                       # RUE_sched, RUE_good, RUE_waste, ΔRUE_good (Eqs. 5–7)
│   │   ├── fairness.py                  # Jain index over per-UE delivered bits
│   │   ├── paired_bootstrap.py          # Reusable paired-bootstrap CI primitive (Sprint 1)
│   │   ├── detection.py                 # Phase 5 stub (FA/FR, ROC, PR, detection delay)
│   │   └── timing.py                    # Phase 8 stub (verifier + PPO inference overhead)
│   │
│   ├── verifier/                        # Stage 5: ZT-LA intrusion detection (designed; Phase 5)
│   │   ├── features.py / gnb_evidence.py / models.py
│   │   ├── train.py / calibrate.py / ablations.py
│   │
│   ├── ppo_zt_la/                       # Stage 6: ZT-LA intrusion prevention (designed; Phase 7)
│   │   ├── env.py / actor_critic.py / reward.py
│   │   ├── train.py / policy_runtime.py
│   │
│   ├── validation/                      # Cross-cutting validation
│   │   └── claim_coverage.py            # G11 claim-coverage gate (Phase 4 Sprint 10 D.3)
│   │
│   ├── harness/                         # Experiment orchestration
│   │   ├── schema.py                    # WheatleyCSIRecord, HDF5 r/w, integer-ID registries (v1.4)
│   │   ├── mcs_tables.py                # 3GPP TS 38.214 MCS Table 5.1.3.1-2
│   │   ├── offline_runner.py            # run_offline + run_offline_multiue + four-stage step()
│   │   ├── paired_experiment.py         # Honest-vs-attacked paired-trace harness
│   │   ├── sweep.py                     # Hydra sweep materializer → ScenarioSpec list
│   │   └── srk_runner.py                # Phase 9 stub
│   │
│   └── srk_integration/                 # SRK/OAI bindings (Phase 9)
│       ├── mac_injector_patch/          # Scheduler-input injection patch (oai_srk.patch — empty)
│       ├── cuda_channel_hooks/          # CIR loader for SRK CUDA channel emulator (Phase 9 stub)
│       └── flexric_xapp/                # Optional FlexRIC xApp for online telemetry (Phase 9 stub)
│
├── dataset/                             # Wheatley-CSI generation
│   ├── README.md                        # Wheatley-CSI v1 overview, cardinality, 13 gates
│   ├── wheatley_csi/
│   │   ├── README.md                    # Schema/manifest contract (schema v1.4); Phase 5+ stubs
│   │   ├── manifests/                   # Released-trace manifests + checksums + release archives
│   │   ├── loaders.py                   # Phase 5 stub: PyTorch / TF data loaders
│   │   └── splits.py                    # Phase 5/7 stub: train/val/test, OOD attack splits
│   └── manifests/                       # Top-level manifest pointer (release archives mirror here)
│
├── scripts/                             # CLI entry points (numbered to match phases / RQs)
│   ├── 00_build_environment.sh          # Bootstrap wheatley-csi env + submodules
│   ├── 01_generate_wheatley_csi.py      # Phase 3 — Hydra sweep → HDF5 shards + provenance
│   ├── 02_run_attack_impact.py          # Phase 4 — RQ1 replay driver (6-emitter dispatch)
│   ├── 03_train_verifier.py             # RQ2 — verifier training (Phase 5, stub)
│   ├── 04_eval_detection.py             # RQ2 — FA/FR, ROC, detection delay (Phase 6, stub)
│   ├── 05_train_ppo_zt_la.py            # RQ3 — PPO training (Phase 7, stub)
│   ├── 06_eval_resilient_la.py          # RQ3 — defended Fig. 3(b), 3(c) (Phase 8, stub)
│   ├── 07_eval_rue.py                   # RQ4 — defended RUE family (Phase 8, stub)
│   ├── 08_eval_timing_compute.py        # RQ5 — runtime/compute envelope (Phase 8, stub)
│   ├── 09_run_srk_online.sh             # Online SRK end-to-end (Phase 9, stub)
│   ├── 10_make_paper_figures.py         # Phase 4 — Fig. 1 / Fig. 2 paper figures
│   ├── 11_make_paper_artifacts.py       # Phase 4 — Tables 1–3, dataset description, discussion log
│   └── infra/                           # Build, validation, gating, profiling, freeze, diagnostics
│       ├── verify_environment.py        # Sionna / Sionna RT / SALAD / Mitsuba import gate
│       ├── sync_third_party.sh          # third_party/ submodule wrapper
│       ├── check_dataset.py             # 13 acceptance gates (a–m) over a manifest
│       ├── preflight_v1.py              # Smoke + dryruns + smoke-gates → green-light v1
│       ├── attest_flat_cells.py         # Flat-cell verdict attestation CLI (Sprint 9.1)
│       ├── freeze_v1_release.py         # Stamp manifest as frozen + write release archive
│       ├── validate_v1.sh               # Phase 3 entry point + `--mode close-phase-4` composite
│       ├── validate_asr.sh              # Phase 4 paper-artifact (ASR) orchestrator — G8–G11
│       └── diagnose_*.py                # Per-sprint root-cause diagnostics (gate (c), RT SINR, ...)
│
├── notebooks/                           # Exploratory / diagnostic (author-facing)
│
├── tests/
│   ├── conftest.py                      # Pytest root; testpaths wired in pyproject.toml
│   ├── unit/                            # 43 unit-test modules
│   ├── integration/                     # 28 integration-test modules
│   └── srk/                             # SRK-specific harness tests (gated on hardware)
│
├── results/                             # Generated artifacts
│   ├── rq1/                             # Phase 4 RQ1 result tables, figure metadata, artifacts
│   ├── figures/                         # Paper figures (fig_1, fig_2, fig_2_supplementary; v95/ archive)
│   ├── tables/                          # Paper tables
│   ├── checkpoints/                     # Verifier (Phase 5) + PPO (Phase 7) weights
│   └── logs/                            # Training and evaluation logs
│
└── third_party/                         # Pinned external refs (git submodules, read-only)
    ├── salad/                           # NVlabs/salad — SALAD link-adaptation algorithm
    ├── sionna/                          # NVlabs/sionna — informational reference (pip-installed)
    ├── sionna-rk/                       # NVlabs/sionna-rk — Phase 9 SRK online integration
    └── aerial-cuda-accelerated-ran/     # NVIDIA/aerial-cuda-accelerated-ran — informational
```

---

## Stage-to-Section Mapping

The directory layout mirrors the paper's evaluation pipeline. Each stage is a self-contained module with its own configs, tests, and reproducibility scripts.

**`src/channel/` — Channel-Grounded State (§II, §V).** Generates the ground-truth state `x_t` using Sionna PHY models (AWGN, TDL-A/C/D, CDL-A/B/C/D) and Sionna RT ray-tracing scene presets (urban canyon for the 4-vehicle multi-UE Tier-A scenarios; indoor anechoic and free-space LoS for the SRK-mirroring presets). `cir_translator.py` (Sprint 6) resolves the format gap between Sionna RT's CIR export and SRK's binary CIR loader. `preferred_precoder.py` (Sprint 9.2) computes the codebook-restricted maximum-likelihood PMI per RI for the four-stage scheduler.

**`src/feedback/` — Reported State (§II).** Constructs the honest reported state `x̂_t` (CQI, RI, PMI, LI, derived SINR) from CSI-RS measurements via 4-bit CQI quantization (3GPP TS 38.214 Table 5.2.2.1-2), measurement-noise injection, and Shannon-bound inverse-spectral-efficiency reconstruction.

**`src/attacks/` — Adversarial Feedback Operators (§III, Table I).** Nine reproducible operators implementing four threat families: CQI/SINR bias (`over_report`, `under_report`), oscillatory tampering (`oscillatory`), targeted-tail (`targeted_tail`), and spatial/HARQ-coupled (`ri_inflate`, `ri_deflate`, `pmi_randomize`, `harq_tamper`, plus the `composite` chaining operator). The `injector.py` hook is the MAC/scheduler-input injection path; PUCCH-path injection is reserved for future work. **`src/attacks/impact/`** is the Phase 4 RQ1 analysis package: it replays the frozen v1 release archive and emits the per-attack metric cube, RUE telemetry, three-way controller separation, multi-UE Jain fairness, the flat-cell verdict attestation, and the paper figures, tables, dataset description, and discussion-metrics log.

**`src/link_adaptation/` — Scheduler Baselines (§II, §V).** Three implemented baselines wired behind a common `LinkAdapter.select_mcs(...)` Protocol: nominal OLLA (slow-to-compensate report-consuming controller), vanilla SALAD (CQI-agnostic, ACK/NACK-driven, structurally CSI-immune at the MCS layer), and SALAD-with-CQI (consumes the report as a `γ_rep + γ̃` offset and adaptively cancels constant report bias). Sprint 9.2 added the four-stage scheduler layer (`rank_selector.py`, `codebook.py`, `precoder.py`, plus `compute_per_layer_sinr_db` in `bler_curves.py`) so attacker-reported RI/PMI propagate to scheduler-visible BLER. The hard-guard and ZT-LA defensive baselines are designed in §IV but reserved for Phase 7+.

**`src/verifier/` — ZT-LA Intrusion Detection (§IV).** Designed in §IV for the trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)`. The verifier compares reported feedback against gNB-observable evidence (SRS, DMRS, HARQ, BLER history, OLLA/SALAD state). Implementation is Phase 5; module surface is stubbed.

**`src/ppo_zt_la/` — ZT-LA Intrusion Prevention (§IV).** Designed in §IV as a PPO actor-critic that bounds MCS/rank corrections under a reward penalizing BLER violations, outage, deadline misses, MCS oscillation, and RUE waste while rewarding goodput-weighted RUE. Implementation is Phase 7; module surface is stubbed.

**`src/validation/` — Claim-Coverage Gate.** `claim_coverage.py` is the Phase 4 Sprint 10 G11 gate: it walks `configs/paper/claim_anchor_map.yaml` and asserts every paper claim's numerical anchor resolves to a finite value (or expected band) in `discussion_metrics.json`, and that no discussion-metric finding goes unreferenced.

**`src/metrics/` — Telemetry (§VI).** All KPIs reported in the paper, including the windowed RUE family from Eqs. 5–7 (`rue_sched`, `rue_good`, `rue_waste`, `delta_rue_good`), p50/p95/p99 URLLC tail metrics, per-UE Jain fairness, and the reusable `paired_bootstrap.py` CI primitive promoted in Phase 4 Sprint 1. Detection (`detection.py`) and timing (`timing.py`) modules are reserved for Phase 5/7.

**`src/harness/` — Experiment Orchestration (§V, §VI).** `offline_runner.py` drives the differentiable Sionna pipeline through the Sprint 9.2 four-stage scheduler; `run_offline_multiue` is the multi-UE branch dispatched by `ScenarioSpec.num_ues > 1`. `paired_experiment.py` enforces the honest-vs-attacked paired-trace methodology that holds `x_t` fixed across conditions. `sweep.py` is the Hydra sweep materializer; `schema.py` is the canonical Wheatley-CSI per-slot record schema (v1.4). `srk_runner.py` is the Phase 9 online entry point.

**`src/srk_integration/` — SRK/OAI Bindings.** Will house the MAC-injector patch, CUDA-channel CIR hooks, and an optional FlexRIC xApp for online telemetry. SRK's current SISO/RFSim/single-CIR limitations are documented in `docs/srk_notes.md`. The implementation lands in Phase 9 once the SRK hardware is online.

**`dataset/wheatley_csi/` — Wheatley-CSI Dataset.** *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* The frozen v1 manifest carries 13,443 scenarios across the two tiers; the schema records every field needed to retrain the verifier and PPO controller from scratch. See `dataset/README.md` for the full v1 cardinality and gating story.

**`scripts/` — Reproducibility Entry Points.** Numbered to match the research questions and phases. `scripts/00_*`–`02_*` and `scripts/10_*`–`11_*` are wired (Phases 1–4); `scripts/03_*`–`09_*` are stubs that will be populated in Phases 5–9. `scripts/infra/validate_v1.sh` is the canonical Phase 3 entry point (build vs accept auto-detect) and also exposes `--mode close-phase-4`, the composite gate that chains the dataset acceptance pass and the Phase 4 paper-artifact pass. `scripts/infra/validate_asr.sh` is the Phase 4 attack-success-rate (ASR) orchestrator that emits the figures/tables/dataset-description/discussion artifacts and runs gates G8–G11.

---

## Quickstart

```bash
# 1. Environment (creates wheatley-csi env and pulls submodules by default)
bash scripts/00_build_environment.sh
conda activate wheatley-csi
python scripts/infra/verify_environment.py

# 2. Smoke gate (12 scenarios; ~30 s on RTX 4090)
python scripts/01_generate_wheatley_csi.py --smoke

# 3. Full Wheatley-CSI v1 build (~hours on RTX 4090; idempotent, --resume aware)
bash scripts/infra/validate_v1.sh

# 4. Phase 4 — RQ1 attack-impact analysis on frozen v1 (replay-only, CPU-bound)
python scripts/02_run_attack_impact.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__5be11ad4dd29.json \
    --emit all
python scripts/10_make_paper_figures.py     # Fig. 1, Fig. 2 (+ v95 archive)
python scripts/11_make_paper_artifacts.py   # Tables 1-3, dataset description, discussion log

# 5. Phase-4-close composite gate (G1-G11)
bash scripts/infra/validate_v1.sh --mode close-phase-4

# 6. Phase 5+ entry points (stubs as of the Phase 4 close)
python scripts/03_train_verifier.py           # RQ2 - Phase 5
python scripts/05_train_ppo_zt_la.py          # RQ3 - Phase 7
python scripts/08_eval_timing_compute.py      # RQ5 - Phase 8

# 7. Online SRK (requires SRK hardware/container; Phase 9)
bash scripts/09_run_srk_online.sh
```

`validate_v1.sh` is the canonical Phase 3 entry point. It is idempotent and auto-detects which workflow to run based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk: a fresh clone runs the full build (lint → tests → smoke → dryruns → preflight → v1 sweep → gates → freeze), and any subsequent run revalidates the existing build (lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → gates → freeze). The `--mode close-phase-4` invocation chains `validate_v1.sh --mode accept` (the dataset acceptance leg, G1–G7) with `validate_asr.sh --mode accept` (the paper-artifact leg, G8–G11) and closes Phase 4 only when both legs return exit 0.

---

## Contributors and Module Ownership

This repository is a multi-author effort. Module ownership follows the scope delineation proposed in April 2026: each subsystem has a primary lead and a secondary collaborator. The lead authors all changes and reviews PRs; the secondary collaborator co-designs and is the second reviewer. Evaluation, metrics, and the experimental harness are jointly owned and reviewed by all core contributors.

| Module | Primary | Secondary | Notes |
|---|---|---|---|
| `dataset/`, `dataset/wheatley_csi/` | Ryan Barker (`@rcbarke`) | Caroline Scott (`@caroline-scott`) | Wheatley-CSI schema, generation, splits, manifests |
| `src/attacks/impact/`, `src/metrics/` | Ryan Barker (`@rcbarke`) | All core contributors | Phase 4 RQ1 attack-impact analysis; RUE/fairness telemetry |
| `src/verifier/` | Ryan Barker (`@rcbarke`) | Julia Boone (`@jcboone`) | Anomaly-detector training, calibration, ablations |
| `src/ppo_zt_la/` | Ryan Barker (`@rcbarke`) | Alireza Ebrahimi Dorcheh (`@alirezalab134`) | PPO actor-critic, environment, reward shaping |
| `src/channel/`, `src/link_adaptation/` | Ryan Barker (`@rcbarke`) | Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) | Sionna PHY/SYS/RT wrappers, OLLA, SALAD wrap, four-stage scheduler |
| `src/srk_integration/` | Ryan Barker (`@rcbarke`) | Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) | MAC injector patch, CUDA-channel hooks, FlexRIC xApp |
| `src/metrics/rue.py` | Ryan Barker (`@rcbarke`) | Joseph Boccuzzi (`@jboccuzzi`, NVIDIA) | Windowed RUE_sched / RUE_good / RUE_waste extension |
| `src/harness/`, `src/validation/` | All core contributors | — | Joint ownership; any core contributor may merge |
| `scripts/`, `notebooks/` | All core contributors | — | Reproducibility surface; PRs require one reviewer outside the author |
| `docs/threat_model.md` | Ryan Barker (`@rcbarke`) | (R. R. Brooks, prospective co-author) | Threat model, attack-class formalization, IDS-evasion framing |
| `docs/architecture.md`, `docs/metrics.md`, `docs/srk_notes.md` | Ryan Barker (`@rcbarke`) | Module primaries above | Each doc is reviewed by the primary of the module(s) it describes |

**Advisor sign-off.** Fatemeh Afghah (`@fafghah`) has final review authority on all submissions and releases tied to this repository.

**Prospective co-author.** Once the implementation lands, R. R. Brooks (Clemson) is invited as a co-author and prospective reviewer of the threat model and IDS-evasion components, given the direct intellectual lineage of those sections to his DDoS-history and entropy-spoofing work.

**External collaboration.** Ryan to present the RUE / spectral-efficiency telemetry to Joseph Boccuzzi. Joe is the original author of the underlying 6G RUE formulation. Implementation of the windowed extension and its integration into the link-adaptation loop is located in this repo.

---

## Citation

If you use this code or the Wheatley-CSI dataset, please cite the INFOCOM 2026 paper (see `CITATION.cff`).

## License

See `LICENSE`. Third-party submodules under `third_party/` retain their upstream licenses.

## Acknowledgments

This work was supported, in part, at Clemson University by the State of South Carolina through funding for the Battelle Savannah River Alliance Workforce Development Program. It is also funded by the National Science Foundation under Grant Numbers CNS-2202972, CNS-2318726, and CNS-2232048.
