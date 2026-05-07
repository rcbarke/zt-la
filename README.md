# Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI

Zero-Trust framework for trustworthy 5G NR link adaptation under adversarial CSI feedback. Pairs an AI-based CSI verifier with a PPO actor-critic controller (PPO-ZT-LA) that bounds MCS/rank decisions when CQI/RI/PMI reports are tampered. Evaluated on NVIDIA Sionna, Sionna RT, and the Sionna Research Kit (SRK) against OLLA, vanilla SALAD, and SALAD-with-CQI baselines using URLLC tail-risk and Radio-resource Utilization Efficiency (RUE) metrics.

This repository implements the evaluation pipeline described in the INFOCOM 2026 submission *Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI for URLLC Zero-Trust RAN*.

---

## Implementation Status

| Phase | Description | Status |
|---|---|---|
| 1 | Environment bootstrap (`wheatley-csi` venv, Sionna 2.0.1 + Sionna RT + SALAD) | ✅ Complete |
| 2 | Sionna + Sionna RT adversarial-CSI link-adaptation harness (ILLA, OLLA, vanilla SALAD) | ✅ Complete |
| 3 | Wheatley-CSI v1 dataset generation (3,381 scenarios; 9 attack operators across 4 threat families; SALAD-CQI added; multi-UE urban canyon) | ✅ Complete |
| 4 | RQ1 attack-impact analysis (replay v1 → BLER/outage/MCS-stability/RUE figures) | ⏳ Next |
| 5 | Zero-Trust CSI Verifier training | ⏳ Pending |
| 6 | Verifier offline evaluation (FA/FR, ROC, PR, detection delay) | ⏳ Pending |
| 7 | PPO-ZT-LA training (PPO actor-critic over verifier-aware env) | ⏳ Pending |
| 8 | PPO-ZT-LA offline evaluation (Fig. 3b–3c, RUE, deadline-miss) | ⏳ Pending |
| 9 | Online SRK standup (CIR translator + MAC injector; Tier-B subset only) | ⏳ Pending (DGX Spark / Jetson Orin) |
| 10 | Paper figure regenerator | ⏳ Pending |

**Phase 3 just closed.** The frozen v1 manifest (3,381 scenarios — 1,872 Tier-A single-UE + 1,305 Tier-B SRK-eligible + 136 Tier-A multi-UE urban-canyon, plus 68 derived strength × allocator expansions; manifest sha256 `eca76accaeff`) is the input every downstream phase trains and evaluates against. See `DEVELOPMENT.md` for the full sprint history and `dataset/README.md` for v1 cardinality and gating details.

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
│   ├── metrics.md                       # BLER, outage, deadline-miss, RUE_sched/good/waste
│   ├── srk_notes.md                     # SRK/OAI/RFSim limitations and CIR translation notes
│   ├── reproducing_results.md           # End-to-end replication instructions
│   └── paper/                           # Source for the INFOCOM submission
│
├── configs/                             # Hydra YAML configs (sweep materializer reads these)
│   ├── channels/                        # awgn, tdl_c, tdl_d, cdl_a, cdl_a_rt, urban_canyon_multiue
│   ├── attacks/                         # 9 operators across 4 threat families + null
│   ├── baselines/                       # olla, salad, salad_cqi, pf, round_robin
│   ├── traffic/                         # urllc_low_rate_udp, embb_high_rate
│   ├── sweep/                           # smoke, dryrun_tier_a, dryrun_multiue, v1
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
│   │   └── injector.py                  # MAC/scheduler-input injection seam
│   │
│   ├── link_adaptation/                 # Stage 4: scheduler control loop
│   │   ├── inner_loop.py                # ILLA facade over sionna.sys.InnerLoopLinkAdaptation
│   │   ├── olla.py                      # OLLA facade over sionna.sys.OuterLoopLinkAdaptation
│   │   ├── salad.py                     # SALAD adapter (vanilla CQI-agnostic + SALAD-CQI)
│   │   ├── bler_curves.py               # SALAD sigmoid-fit + Sionna BLER tables
│   │   └── hard_guard.py                # Reserved for Phase 7 ZT-LA hard-guard (empty stub)
│   │
│   ├── metrics/                         # Stage 7: telemetry & KPIs (Sec. VI)
│   │   ├── bler_outage.py               # Sliding-window / worst-window BLER + cliffs + outage
│   │   ├── deadline.py                  # p50/p95/p99 deadline-miss accounting
│   │   ├── stability.py                 # MCS/rank variance, oscillation rate, recovery time
│   │   ├── rue.py                       # RUE_sched, RUE_good, RUE_waste, ΔRUE_good (Eqs. 5–7)
│   │   ├── fairness.py                  # Jain index over per-UE delivered bits (Sprint 8)
│   │   ├── detection.py                 # Phase 5 stub (FA/FR, ROC, PR, detection delay)
│   │   └── timing.py                    # Phase 7 stub (verifier + PPO inference overhead)
│   │
│   ├── verifier/                        # Stage 5: ZT-LA intrusion detection (designed; Phase 5)
│   │   ├── features.py                  # (stub)
│   │   ├── gnb_evidence.py              # (stub)
│   │   ├── models.py                    # (stub)
│   │   ├── train.py                     # (stub)
│   │   ├── calibrate.py                 # (stub)
│   │   └── ablations.py                 # (stub)
│   │
│   ├── ppo_zt_la/                       # Stage 6: ZT-LA intrusion prevention (designed; Phase 7)
│   │   ├── env.py                       # (stub)
│   │   ├── actor_critic.py              # (stub)
│   │   ├── reward.py                    # (stub)
│   │   ├── train.py                     # (stub)
│   │   └── policy_runtime.py            # (stub)
│   │
│   ├── harness/                         # Experiment orchestration
│   │   ├── schema.py                    # WheatleyCSIRecord, HDF5 r/w, integer-ID registries (v1.3)
│   │   ├── mcs_tables.py                # 3GPP TS 38.214 MCS Table 5.1.3.1-2
│   │   ├── offline_runner.py            # run_offline + run_offline_multiue + step()
│   │   ├── paired_experiment.py         # Honest-vs-attacked paired-trace harness
│   │   ├── sweep.py                     # Hydra sweep materializer → ScenarioSpec list
│   │   └── srk_runner.py                # Phase 9 stub
│   │
│   └── srk_integration/                 # SRK/OAI bindings
│       ├── mac_injector_patch/          # Scheduler-input injection patch (oai_srk.patch — empty)
│       ├── cuda_channel_hooks/          # CIR loader for SRK CUDA channel emulator (Phase 9 stub)
│       └── flexric_xapp/                # Optional FlexRIC xApp for online telemetry (Phase 9 stub)
│
├── dataset/                             # Wheatley-CSI generation
│   ├── README.md                        # Phase 3 close summary, v1 cardinality, gates
│   ├── wheatley_csi/
│   │   ├── README.md                    # Schema/manifest contract; Phase 5+ stubs
│   │   ├── manifests/                   # Released-trace manifests + checksums
│   │   ├── loaders.py                   # Phase 5 stub: PyTorch / TF data loaders
│   │   └── splits.py                    # Phase 5/7 stub: train/val/test, OOD attack splits
│   └── manifests/                       # Top-level manifest pointer (release archives land here)
│
├── scripts/                             # CLI entry points (numbered to match phases / RQs)
│   ├── 00_build_environment.sh          # Bootstrap wheatley-csi venv + submodules
│   ├── 01_generate_wheatley_csi.py      # Phase 3 — Hydra sweep → HDF5 shards + provenance
│   ├── 02_run_attack_impact.py          # RQ1 — Fig. 3(a) (Phase 4, stub)
│   ├── 03_train_verifier.py             # RQ2 — verifier training (Phase 5, stub)
│   ├── 04_eval_detection.py             # RQ2 — FA/FR, ROC, detection delay (Phase 6, stub)
│   ├── 05_train_ppo_zt_la.py            # RQ3 — PPO training (Phase 7, stub)
│   ├── 06_eval_resilient_la.py          # RQ3 — Fig. 3(b), 3(c) (Phase 8, stub)
│   ├── 07_eval_rue.py                   # RQ4 — Fig. 3(d) (Phase 8, stub)
│   ├── 08_eval_timing_compute.py        # RQ5 — runtime/compute envelope (Phase 8, stub)
│   ├── 09_run_srk_online.sh             # Online SRK end-to-end (Phase 9, stub)
│   ├── 10_make_paper_figures.py         # Regenerate all paper plots (stub)
│   └── infra/                           # Build, validation, gating, profiling, freeze tooling
│       ├── verify_environment.py        # Sionna / Sionna RT / SALAD / Mitsuba import gate
│       ├── sync_third_party.sh          # third_party/ submodule wrapper
│       ├── check_dataset.py             # 7 acceptance gates (a–g) over a manifest
│       ├── preflight_v1.py              # Smoke + dryruns + smoke-gates → green-light v1
│       ├── extrapolate_tier_a.py        # Tier-A wall-clock projection from dryrun
│       ├── profile_olla.py              # cProfile harness for OLLA select_mcs
│       ├── translate_cir_batch.py       # Batch SRK CIR translator (Sprint 6)
│       ├── probe_srk_passthrough.py     # SRK pass-through CIR layout diagnostic
│       ├── freeze_v1_release.py         # Stamp manifest as frozen + write release archive
│       └── validate_v1.sh               # Single Phase 3 entry point — auto-detects build vs accept mode (Sprint 8.4)
│
├── notebooks/                           # Exploratory / diagnostic (Phase 4+)
│   ├── 01_channel_visualization.ipynb
│   ├── 02_attack_traces.ipynb
│   ├── 03_verifier_calibration.ipynb
│   └── 04_ppo_training_curves.ipynb
│
├── tests/
│   ├── conftest.py                      # Pytest root; testpaths wired in pyproject.toml
│   ├── unit/                            # 21 unit-test modules (~9.4 kLOC)
│   ├── integration/                     # 10 integration-test modules (~6.4 kLOC)
│   └── srk/                             # SRK-specific harness tests (gated on hardware)
│
├── results/                             # Generated artifacts (git-ignored except manifests)
│   ├── figures/                         # Phase 4+ paper figures
│   ├── tables/                          # Phase 4+ paper tables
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

**`src/channel/` — Channel-Grounded State (§II, §V).** Generates the ground-truth state `x_t` using Sionna PHY models (AWGN, TDL-A/C/D, CDL-A/B/C/D) and Sionna RT ray-tracing scene presets (urban canyon for the 4-vehicle multi-UE Tier-A scenarios; indoor anechoic and free-space LoS for the SRK-mirroring presets). `cir_translator.py` (Sprint 6) resolves the format gap between Sionna RT's CIR export and SRK's binary CIR loader, enabling online channel-grounded evaluation on SRK's SISO CUDA channel emulator.

**`src/feedback/` — Reported State (§II).** Constructs the honest reported state `x̂_t` (CQI, RI, PMI, LI, derived SINR) from CSI-RS measurements via 4-bit CQI quantization (3GPP TS 38.214 Table 5.2.2.1-2), measurement-noise injection, and Shannon-bound inverse-spectral-efficiency reconstruction.

**`src/attacks/` — Adversarial Feedback Operators (§III, Table I).** Nine reproducible operators implementing four threat families: CQI/SINR bias (`over_report`, `under_report`), oscillatory tampering (`oscillatory`), targeted-tail (`targeted_tail`), and spatial/HARQ-coupled (`ri_inflate`, `ri_deflate`, `pmi_randomize`, `harq_tamper`, plus the `composite` chaining operator). The `injector.py` hook is the MAC/scheduler-input injection path used for controlled experiments; PUCCH-path injection is reserved for future work.

**`src/link_adaptation/` — Scheduler Baselines (§II, §V).** Three implemented baselines wired behind a common `LinkAdapter.select_mcs(...)` Protocol: nominal OLLA (slow-to-compensate report-consuming controller), vanilla SALAD (CQI-agnostic, ACK/NACK-driven, structurally CSI-immune at the MCS layer), and SALAD-with-CQI (consumes the report as a `γ_rep + γ̃` offset and adaptively cancels constant report bias). The hard-guard and ZT-LA defensive baselines are designed in §IV but reserved for Phase 7+. SALAD is wrapped from the upstream `NVlabs/salad` submodule for fidelity.

**`src/verifier/` — ZT-LA Intrusion Detection (§IV).** Designed in §IV for the trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)`. The verifier compares reported feedback against gNB-observable evidence (SRS, DMRS, HARQ, BLER history, OLLA/SALAD state). Implementation is Phase 5; module surface is stubbed.

**`src/ppo_zt_la/` — ZT-LA Intrusion Prevention (§IV).** Designed in §IV as a PPO actor-critic that bounds MCS/rank corrections under a reward penalizing BLER violations, outage, deadline misses, MCS oscillation, and RUE waste while rewarding goodput-weighted RUE. Implementation is Phase 7; module surface is stubbed.

**`src/metrics/` — Telemetry (§VI).** All KPIs reported in the paper, including the windowed RUE family from Eqs. 5–7 (`rue_sched`, `rue_good`, `rue_waste`, `delta_rue_good`), p50/p95/p99 URLLC tail metrics, and per-UE Jain fairness for the multi-UE scenarios added in Sprint 8. Detection (`detection.py`) and timing (`timing.py`) modules are reserved for Phase 5/7.

**`src/harness/` — Experiment Orchestration (§V, §VI).** `offline_runner.py` drives the differentiable Sionna pipeline; `run_offline_multiue` is the multi-UE branch dispatched by `ScenarioSpec.num_ues > 1`. `paired_experiment.py` enforces the honest-vs-attacked paired-trace methodology that holds `x_t` fixed across conditions. `sweep.py` is the Hydra sweep materializer; `schema.py` is the canonical Wheatley-CSI per-slot record schema (v1.3). `srk_runner.py` is the Phase 9 online entry point.

**`src/srk_integration/` — SRK/OAI Bindings.** Will house the MAC-injector patch, CUDA-channel CIR hooks, and an optional FlexRIC xApp for online telemetry. SRK's current SISO/RFSim/single-CIR limitations are documented in `docs/srk_notes.md`. Subdirectories carry README placeholders; the implementation lands in Phase 9 once the SRK hardware is online.

**`dataset/wheatley_csi/` — Wheatley-CSI Dataset.** *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* The frozen v1 manifest carries 3,381 scenarios across the two tiers; the schema records every field needed to retrain the verifier and PPO controller from scratch. See `dataset/README.md` for the full v1 cardinality and gating story.

**`scripts/` — Reproducibility Entry Points.** Numbered to match the research questions and phases. `scripts/00_*` and `scripts/01_*` are wired (Phase 1–3); `scripts/02_*`–`scripts/10_*` are stubs that will be populated in Phases 4–10. `scripts/infra/validate_v1.sh` is the single canonical entry point for Phase 3 reproduction: it auto-detects whether the v1 manifest is already on disk and dispatches accordingly (build mode = lint → tests → smoke → dryruns → preflight → full v1 build → 7 gates → freeze; accept mode = lint → tests → smoke → stale + corrupt scan → `--resume` backfill → 7 gates → freeze).

---

## Quickstart

```bash
# 1. Environment (creates wheatley-csi venv and pulls submodules by default)
bash scripts/00_build_environment.sh
source wheatley-csi/bin/activate
python scripts/infra/verify_environment.py

# 2. Smoke gate (12 scenarios; ~30 s on RTX 4090)
python scripts/01_generate_wheatley_csi.py --smoke

# 3. Full Wheatley-CSI v1 build (~7–11 h on RTX 4090, ~9–13 h on RTX 6000 Ada)
bash scripts/infra/validate_v1.sh

# 4. Phase 4+ entry points (stubs as of v1 freeze)
python scripts/02_run_attack_impact.py        # RQ1 — attack impact, no defense
python scripts/03_train_verifier.py           # RQ2 — Phase 5
python scripts/05_train_ppo_zt_la.py          # RQ3 — Phase 7
python scripts/07_eval_rue.py                 # RQ4 — RUE family
python scripts/08_eval_timing_compute.py      # RQ5 — timing envelope

# 5. Online SRK (requires SRK hardware/container; Phase 9)
bash scripts/09_run_srk_online.sh

# 6. Regenerate all paper figures
python scripts/10_make_paper_figures.py
```

`validate_v1.sh` is the canonical entry point for Phase 3. It is idempotent and auto-detects which workflow to run based on whether `dataset/wheatley_csi/manifests/v1/manifest.json` is already on disk: a fresh clone runs the full build (lint → tests → smoke → dryruns → preflight → v1 sweep → gates → freeze), and any subsequent run revalidates the existing build (lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → gates → freeze). Both modes converge on the same seven acceptance gates (Boccuzzi RUE regression, paired-bootstrap directional CSI signature, multi-rank coverage, strength-monotonic divergence, multi-UE Jain fairness, manifest-checksum integrity, byte-equality against the smoke anchor) and the same freeze step.

---

## Contributors and Module Ownership

This repository is a multi-author effort. Module ownership follows the scope delineation proposed in April 2026: each subsystem has a primary lead and a secondary collaborator. The lead authors all changes and reviews PRs; the secondary collaborator co-designs and is the second reviewer. Evaluation, metrics, and the experimental harness are jointly owned and reviewed by all core contributors.

| Module | Primary | Secondary | Notes |
|---|---|---|---|
| `dataset/`, `dataset/wheatley_csi/` | Ryan Barker (`@rcbarke`) | Caroline Scott (`@caroline-scott`) | Wheatley-CSI schema, generation, splits, manifests |
| `src/verifier/` | Ryan Barker (`@rcbarke`) | Julia Boone (`@jcboone`) | Anomaly-detector training, calibration, ablations |
| `src/ppo_zt_la/` | Ryan Barker (`@rcbarke`) | Alireza Ebrahimi Dorcheh (`@alirezalab134`) | PPO actor-critic, environment, reward shaping |
| `src/channel/`, `src/link_adaptation/` | Ryan Barker (`@rcbarke`) | Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) | Sionna PHY/SYS/RT wrappers, OLLA, SALAD wrap, BLER curves |
| `src/srk_integration/` | Ryan Barker (`@rcbarke`) | Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) | MAC injector patch, CUDA-channel hooks, FlexRIC xApp |
| `src/metrics/rue.py` | Ryan Barker (`@rcbarke`) | Joseph Boccuzzi (`@jboccuzzi`, NVIDIA) | Windowed RUE_sched / RUE_good / RUE_waste extension |
| `src/harness/`, `src/metrics/` (other) | All core contributors | — | Joint ownership; any core contributor may merge |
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
