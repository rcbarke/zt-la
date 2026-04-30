# Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI

Zero-Trust framework for trustworthy 5G NR link adaptation under adversarial CSI feedback. Pairs an AI-based CSI verifier with a PPO actor-critic controller (PPO-ZT-LA) that bounds MCS/rank decisions when CQI/RI/PMI reports are tampered. Evaluated on NVIDIA Sionna, Sionna RT, and the Sionna Research Kit (SRK) against OLLA and SALAD baselines using URLLC tail-risk and Radio-resource Utilization Efficiency (RUE) metrics.

This repository implements the full evaluation pipeline described in the INFOCOM 2026 submission *Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI for URLLC Zero-Trust RAN*.

---

## Repository Layout

```
closing-the-loop/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml                    # Python build/deps (Sionna, PyTorch, stable-baselines3, etc.)
├── requirements.txt                  # Pinned versions for reproducibility
├── environment.yml                   # Conda env for CUDA/Sionna stack
├── .gitignore
├── .pre-commit-config.yaml
│
├── docs/
│   ├── paper/                        # Source for the INFOCOM submission
│   ├── architecture.md               # Closing the Loop control-loop diagram + narrative
│   ├── threat_model.md               # Four attack classes formalized (Table I)
│   ├── metrics.md                    # BLER, outage, deadline-miss, RUE_sched/good/waste defs
│   ├── srk_notes.md                  # SRK/OAI/RFSim limitations and CIR translation notes
│   └── reproducing_results.md        # End-to-end replication instructions
│
├── configs/
│   ├── channels/                     # AWGN, TDL-C, TDL-D, CDL-A YAMLs
│   ├── attacks/                      # over_report.yaml, under_report.yaml, oscillatory.yaml,
│   │                                 # targeted_tail.yaml + sweep grids
│   ├── baselines/                    # nominal_olla.yaml, salad.yaml, hard_guard.yaml, zt_la.yaml
│   ├── traffic/                      # urllc_low_rate_udp.yaml, embb_tcp.yaml, mixed.yaml
│   ├── verifier/                     # Detector hyperparameters (per-feature ablations)
│   ├── ppo/                          # PPO actor-critic hyperparameters and reward weights
│   └── srk/                          # SRK gNB/UE/RFSim/CUDA-channel configs
│
├── src/
│   ├── ctl/                          # Top-level package: "closing the loop"
│   │   └── __init__.py
│   │
│   ├── channel/                      # Stage 1: channel-grounded state x_t
│   │   ├── sionna_models.py          # Sionna PHY wrappers (SISO → MU-MIMO offline)
│   │   ├── sionna_rt_scenes.py       # Sionna RT ray-traced scene generation
│   │   ├── cir_export.py             # Export CIRs in Sionna RT format
│   │   └── cir_translator.py         # Sionna RT ↔ SRK binary CIR shim
│   │
│   ├── feedback/                     # Stage 2: reported state x̂_t
│   │   ├── csi_report.py             # Honest CQI/RI/PMI/LI construction from CSI-RS
│   │   ├── sinr_estimator.py         # Reported-SINR derivation
│   │   └── uci_format.py             # PUCCH/PUSCH UCI packing helpers
│   │
│   ├── attacks/                      # Stage 3: adversarial feedback operators
│   │   ├── base.py                   # AttackOperator ABC
│   │   ├── over_report.py            # Optimistic CQI/RI/SINR bias
│   │   ├── under_report.py           # Pessimistic CQI/RI/SINR bias
│   │   ├── oscillatory.py            # Alternating regimes; OLLA/SALAD destabilizer
│   │   ├── targeted_tail.py          # Rare deadline-aligned strategic lies
│   │   └── injector.py               # MAC/scheduler-input injection hook (primary path)
│   │
│   ├── link_adaptation/              # Stage 4: scheduler control loop
│   │   ├── inner_loop.py             # ILLA: argmax SE s.t. BLER ≤ τ
│   │   ├── olla.py                   # Nominal OLLA offset controller
│   │   ├── salad.py                  # SALAD ACK/NACK-driven SINR estimator
│   │   ├── hard_guard.py             # Anomaly-gated conservative fallback
│   │   └── bler_curves.py            # Precomputed BLER(MCS, SINR) tables
│   │
│   ├── verifier/                     # Stage 5: ZT-LA intrusion detection
│   │   ├── features.py               # Cross-layer residuals (reported vs. inferred SINR,
│   │   │                             # RI plausibility, ACK/NACK surprise, OLLA drift)
│   │   ├── gnb_evidence.py           # SRS/DMRS/HARQ/BLER-history feature extraction
│   │   ├── models.py                 # Calibrated supervised anomaly detectors
│   │   ├── train.py                  # Verifier training entry point
│   │   ├── calibrate.py              # Threshold/temperature calibration
│   │   └── ablations.py              # Reported-only / HARQ-only / SRS-only / fused
│   │
│   ├── ppo_zt_la/                    # Stage 6: ZT-LA intrusion prevention
│   │   ├── env.py                    # Gymnasium env wrapping LA loop + verifier score
│   │   ├── actor_critic.py           # PPO actor-critic networks
│   │   ├── reward.py                 # BLER/outage/deadline/MCS-osc/RUE reward
│   │   ├── train.py                  # PPO training entry point
│   │   └── policy_runtime.py         # Inference-time bounded action wrapper
│   │
│   ├── metrics/                      # Stage 7: telemetry & KPIs
│   │   ├── bler_outage.py
│   │   ├── deadline.py               # p95/p99 deadline-miss accounting
│   │   ├── stability.py              # MCS/rank variance, recovery time
│   │   ├── rue.py                    # RUE_sched, RUE_good, RUE_waste (Eqs. 5–7)
│   │   ├── detection.py              # FA/FR, ROC, PR, detection delay
│   │   └── timing.py                 # Detector + PPO inference + slot-level latency
│   │
│   ├── harness/                      # Experiment orchestration
│   │   ├── offline_runner.py         # Sionna/Sionna RT dataset experiments (RQ1–RQ3 offline)
│   │   ├── srk_runner.py             # Online SRK/OAI experiments
│   │   ├── paired_experiment.py      # Honest-vs-attacked paired-trace harness
│   │   └── sweep.py                  # Tampering-strength + channel + attack sweeps
│   │
│   └── srk_integration/              # SRK/OAI bindings
│       ├── mac_injector_patch/       # Scheduler-input injection patch (MAC layer)
│       ├── cuda_channel_hooks/       # CIR loader for SRK CUDA channel emulator
│       ├── flexric_xapp/             # Optional FlexRIC xApp for online telemetry
│       └── README.md                 # Build/apply instructions
│
├── dataset/                          # Wheatley-CSI generation
│   ├── wheatley_csi/
│   │   ├── schema.py                 # Trace record schema (channel-grounded SINR,
│   │   │                             # reported CSI, SRS/DMRS, HARQ, BLER, OLLA/SALAD
│   │   │                             # state, action, attack label, deadline outcome, RUE)
│   │   ├── generate.py               # Differentiable generation pipeline
│   │   ├── splits.py                 # Train/val/test, OOD attack splits
│   │   └── loaders.py                # PyTorch / TF data loaders
│   ├── manifests/                    # Released-trace manifests + checksums
│   └── README.md
│
├── scripts/                          # CLI entry points (reproduce paper figures)
│   ├── 00_build_environment.sh
│   ├── 01_generate_wheatley_csi.py   # Offline dataset (Sionna + Sionna RT)
│   ├── 02_run_attack_impact.py       # RQ1 — Fig. 3(a)
│   ├── 03_train_verifier.py          # RQ2 — verifier training
│   ├── 04_eval_detection.py          # RQ2 — FA/FR, ROC, detection delay
│   ├── 05_train_ppo_zt_la.py         # RQ3 — PPO training
│   ├── 06_eval_resilient_la.py       # RQ3 — Fig. 3(b), 3(c)
│   ├── 07_eval_rue.py                # RQ4 — Fig. 3(d)
│   ├── 08_eval_timing_compute.py     # RQ5 — runtime/compute envelope
│   ├── 09_run_srk_online.sh          # Online SRK end-to-end
│   └── 10_make_paper_figures.py      # Regenerate all paper plots
│
├── notebooks/                        # Exploratory / diagnostic
│   ├── 01_channel_visualization.ipynb
│   ├── 02_attack_traces.ipynb
│   ├── 03_verifier_calibration.ipynb
│   └── 04_ppo_training_curves.ipynb
│
├── tests/
│   ├── unit/                         # Per-module unit tests
│   ├── integration/                  # Offline-pipeline smoke tests
│   └── srk/                          # SRK-specific harness tests (gated on hardware)
│
├── results/                          # Generated artifacts (git-ignored except manifests)
│   ├── figures/
│   ├── tables/
│   ├── checkpoints/                  # Verifier + PPO weights
│   └── logs/
│
└── third_party/                      # Pinned external refs (read-only)
    ├── salad/                        # Submodule: NVlabs/salad
    ├── sionna/                       # Submodule: NVlabs/sionna
    ├── sionna-rk/                    # Submodule: NVIDIA Sionna Research Kit
    └── aerial-cuda-accelerated-ran/  # Submodule (optional): NVIDIA Aerial
```

---

## Stage-to-Section Mapping

The directory layout mirrors the paper's evaluation pipeline. Each stage is a self-contained module with its own configs, tests, and reproducibility scripts.

**`src/channel/` — Channel-Grounded State (§II, §V).** Generates the ground-truth state `x_t` using Sionna PHY models and Sionna RT ray tracing. `cir_translator.py` resolves the format gap between Sionna RT's CIR export and SRK's binary CIR loader, enabling online channel-grounded evaluation on SRK's SISO CUDA channel emulator.

**`src/feedback/` — Reported State (§II).** Constructs the honest reported state `x̂_t` (CQI, RI, PMI, LI, derived SINR) from CSI-RS measurements. This module is the *clean* counterpart to `src/attacks/`; the two together expose the `x_t` vs. `x̂_t` separation that defines the threat surface.

**`src/attacks/` — Adversarial Feedback Operators (§III, Table I).** Implements the four reproducible attack classes: over-reporting, under-reporting, oscillatory, and targeted-tail. The `injector.py` hook is the MAC/scheduler-input injection path used for controlled experiments; PUCCH-path injection is reserved for future work.

**`src/link_adaptation/` — Scheduler Baselines (§II, §V).** Houses the four LA baselines compared in the paper: nominal OLLA, SALAD, hard-guard OLLA, and the inner-loop ILLA selector (Eq. 1). SALAD is wrapped from the upstream `NVlabs/salad` submodule for fidelity.

**`src/verifier/` — ZT-LA Intrusion Detection (§IV).** Computes the trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)` from reported feedback and gNB-observable evidence (SRS, DMRS, HARQ, BLER history, OLLA/SALAD state). `ablations.py` supports the RQ2 feature-fusion comparison.

**`src/ppo_zt_la/` — ZT-LA Intrusion Prevention (§IV).** PPO actor-critic for bounded MCS/rank correction. The reward (`reward.py`) penalizes BLER violations, outage, deadline misses, MCS oscillation, and RUE waste while rewarding goodput-weighted RUE.

**`src/metrics/` — Telemetry (§VI).** All KPIs reported in the paper, including the RUE family from Eqs. 5–7 and the p95/p99 URLLC tail metrics. Kept separate from harness code so metrics can be reused across offline and SRK runs.

**`src/harness/` — Experiment Orchestration (§V, §VI).** `offline_runner.py` drives the differentiable Sionna pipeline; `srk_runner.py` drives the online OAI/SRK gNB. `paired_experiment.py` enforces the honest-vs-attacked paired-trace methodology that holds `x_t` fixed across conditions.

**`src/srk_integration/` — SRK/OAI Bindings.** Contains the MAC-injector patch, CUDA-channel CIR hooks, and an optional FlexRIC xApp for online telemetry. SRK's current SISO/RFSim/single-CIR limitations are documented in `docs/srk_notes.md`.

**`dataset/wheatley_csi/` — Wheatley-CSI Dataset.** *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* Differentiable adversarial-CSI dataset and generation pipeline. The schema records every field needed to retrain the verifier and PPO controller from scratch.

**`scripts/` — Reproducibility Entry Points.** Numbered to match the research questions. Running `scripts/00_*` through `scripts/10_*` in order regenerates every figure and table in the paper.

---

## Quickstart

```bash
# 1. Environment
conda env create -f environment.yml
conda activate ctl
pip install -e .

# 2. Generate the Wheatley-CSI offline dataset (Sionna + Sionna RT)
python scripts/01_generate_wheatley_csi.py --config configs/channels/tdl_c.yaml

# 3. Reproduce RQ1 (attack impact, no defense)
python scripts/02_run_attack_impact.py --sweep configs/attacks/

# 4. Train and evaluate the verifier (RQ2)
python scripts/03_train_verifier.py --config configs/verifier/fused.yaml
python scripts/04_eval_detection.py

# 5. Train and evaluate PPO-ZT-LA (RQ3)
python scripts/05_train_ppo_zt_la.py --config configs/ppo/default.yaml
python scripts/06_eval_resilient_la.py

# 6. RUE and timing (RQ4–RQ5)
python scripts/07_eval_rue.py
python scripts/08_eval_timing_compute.py

# 7. Online SRK run (requires SRK hardware/container)
bash scripts/09_run_srk_online.sh

# 8. Regenerate all paper figures
python scripts/10_make_paper_figures.py
```

---

## Contributors and Module Ownership

This repository is a multi-author effort. Module ownership follows the scope
delineation proposed in April 2026: each subsystem has a primary lead and a
secondary collaborator. The lead authors all changes and reviews PRs; the
secondary collaborator co-designs and is the second reviewer. Evaluation,
metrics, and the experimental harness are jointly owned and reviewed by all
core contributors.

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

**Advisor sign-off.** Fatemeh Afghah (`@fafghah`) has final review authority on
all submissions and releases tied to this repository.

**Prospective co-author.** Once the implementation lands, R. R. Brooks
(Clemson) is invited as a co-author and prospective reviewer of the threat
model and IDS-evasion components, given the direct intellectual lineage of
those sections to his DDoS-history and entropy-spoofing work.

**External collaboration.** Ryan to present the RUE / spectral-
efficiency telemetry to Joseph Boccuzzi. Joe is the original author of the underlying 6G RUE
formulation. Implementation of the windowed extension and its integration
into the link-adaptation loop is located in this repo.

---

## Citation

If you use this code or the Wheatley-CSI dataset, please cite the INFOCOM 2026 paper (see `CITATION.cff`).

## License

See `LICENSE`. Third-party submodules under `third_party/` retain their upstream licenses.

## Acknowledgments

This work was supported, in part, at Clemson University by the State of South Carolina through funding for the Battelle Savannah River Alliance Workforce Development Program. It is also funded by the National Science Foundation under Grant Numbers CNS-2202972, CNS-2318726, and CNS-2232048.
