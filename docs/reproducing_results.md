# Reproducing Results

Development-stage replication instructions for *Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI* (accepted to IEEE INFOCOM 2027). The phase-oriented instructions below predate the accepted revision and are retained as implementation history; they are not a complete camera-ready reproduction recipe.

**Current public release.** Use the complete [Wheatley-CSI v1 dataset on Kaggle](https://www.kaggle.com/datasets/rcbarke/wheatley-csi-v1-cd0bf4a889c0/data) (5.02 GB, 28,695 scenarios, schema v1.5, release `cd0bf4a889c0`), not Git LFS pointer files. Restore the dataset using the [top-level instructions](../README.md#wheatley-csi-dataset) and cite the [accepted paper](../README.md#citation) when using it in research. The phase statuses and commands below describe earlier development stages; see the root README and accepted paper for the final evaluation scope.

---

## 1. Hardware and Software Requirements

### 1.1 Offline pipeline (Sionna + Sionna RT + attack-impact analysis; verifier + PPO training in later phases)

| Resource | Minimum | Recommended | Reference (this paper) |
|---|---|---|---|
| GPU | 1× NVIDIA GPU, ≥16 GB VRAM, CUDA 12+ | 1× RTX 4090 or later | RTX 4090 (24 GB GDDR6X) |
| CPU | 8 cores | 16 cores | Intel i9-14900K (24 cores: 8P+16E) |
| RAM | 32 GB | 64 GB | 64 GB DDR5-6400 |
| Disk | 200 GB | 500 GB SSD | 1 TB NVMe SSD |
| OS | Ubuntu 22.04 | Ubuntu 22.04 | Ubuntu 22.04 LTS |

The "Reference" column is the workstation profile the dataset-generation runtimes in §3.1 are calibrated against. RTX 4090 + i9-14900K is the bench we use for the published timing numbers; substitute equivalents (RTX A6000 Ada, RTX 5090, Threadripper PRO 7965WX, etc.) and runtimes scale roughly linearly with single-GPU FP32 throughput.

### 1.2 Online SRK pipeline (Phase 9, optional)

| Resource | Requirement |
|---|---|
| Host | NVIDIA-supported SRK reference platform (e.g., Jetson AGX Orin, DGX Spark) |
| Container runtime | Docker + NVIDIA Container Toolkit |
| SRK release | Pinned version recorded in `third_party/sionna-rk` submodule |
| Fronthaul | RFSim (default) or supported SDR |

### 1.3 Software stack

- Python 3.11
- CUDA 12.x
- Sionna 2.0.1 (pinned via `third_party/sionna`)
- Sionna RT (pinned via `third_party/sionna`)
- SALAD reference implementation (vendored at `third_party/salad`)
- PyTorch 2.x, stable-baselines3 (PPO, Phase 7), Gymnasium
- pytest, ruff (lint + format gate)

Exact versions live in `requirements.txt` and `environment.yml`. The reference development environment is the `wheatley-csi` conda environment.

---

## 2. One-Time Setup

```bash
git clone --recurse-submodules https://github.com/rcbarke/zt-la.git
cd zt-la

# Create environment
conda env create -f environment.yml
conda activate wheatley-csi

# Editable install of the ctl package
pip install -e .

# Optional: pre-commit hooks for development
pre-commit install

# Build helper script wraps environment validation
bash scripts/00_build_environment.sh
```

The build script verifies CUDA, Sionna, Sionna RT, PyTorch, and SALAD imports and prints a green check per dependency.

---

## 3. Stage-by-Stage Replication

The numbered scripts in `scripts/` correspond to the research questions in §VI of the paper. Run them in order. Stages 1–2 and 10–11 (dataset + RQ1 attack-impact + paper artifacts) are **implemented and closed**. Stages 3–9 are Phase 5+ deliverables: the scripts exist as stubs with a stable CLI surface but do not yet run a real pipeline.

### 3.1 Stage 1 — Generate the Wheatley-CSI dataset

For published-release replay, download the complete Kaggle dataset and restore it under `dataset/wheatley_csi/manifests/v1/` before running any loaders or evaluation drivers. Run `python validate_wheatley_csi.py --checksums` from the repository root. The generation steps below are optional if the frozen dataset is already available.

The recommended path is the single v1 entry point, which is idempotent and auto-detects whether you are running a fresh build or revalidating an existing manifest. From a clean clone it orchestrates lint + tests + smoke + dryruns + preflight + full v1 build + 13 acceptance gates + freeze. Run it again afterwards and it skips the long build, runs the stale + corrupt scan, dispatches a `--resume` backfill (a no-op if the manifest is already consistent), reruns the gates, and re-freezes:

```bash
bash scripts/infra/validate_v1.sh
```

Or, for the manual per-step path:

```bash
# Smoke gate (12 scenarios; ~30 s)
python scripts/01_generate_wheatley_csi.py --smoke

# Full v1 sweep (~7-11 h on RTX 4090)
python scripts/01_generate_wheatley_csi.py +sweep=v1

# 13 acceptance gates (~5 min)
python scripts/infra/check_dataset.py dataset/wheatley_csi/manifests/v1/manifest.json

# Freeze the manifest as a v1 release archive
python scripts/infra/freeze_v1_release.py dataset/wheatley_csi/manifests/v1/manifest.json
```

| Output | Contents |
|---|---|
| `dataset/wheatley_csi/manifests/v1/manifest.json` | Trace index with checksums, per-scenario tuples, and `online_eligible` flags |
| `dataset/wheatley_csi/manifests/v1/<scenario_id>.h5` | Per-slot HDF5 shard (schema v1.4) |
| `dataset/wheatley_csi/manifests/v1/<scenario_id>.provenance.json` | Resolved Hydra config + git commit + Sionna/Sionna RT/SALAD versions + seeds |
| `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json` | Frozen release archive (the canonical Phase 5+ binding point) |

`freeze_v1_release.py` writes one release archive per accepted manifest into `release/`; `validate_v1.sh` re-freezes on every acceptance pass, so the `release/` directory accumulates a lineage of archives. The two anchors that the Phase-4 artifacts pin to are documented in `dataset/wheatley_csi/manifests/v1/release/README.md`.

**Schema per record** (defined in `src/harness/schema.py`, schema version `1.4`):

- Channel-grounded SINR `x_t` (`sinr_eff_db_true`)
- Reported CSI / CSR / CQI / RI / PMI `x̂_t` (honest and attacked columns side-by-side)
- HARQ ACK/NACK trace (`harq_feedback`, plus `harq_tampered` boolean for the dual-attack-class label)
- BLER outcome (`bler_predicted`; per-slot `decoded` and `num_allocated_re`, from which `bler_observed` is derived at metric time)
- OLLA offset and SALAD state (`olla_offset_db`, `salad_sinr_estimate_db`, `salad_bias_score`)
- Scheduler action (MCS, allocated REs, `baseline_id`, `allocator_id`)
- Four-stage scheduler columns (schema 1.4, Sprint 9.2): `scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`, `rank_selection_policy_id`
- UE identity (`ue_id` for multi-UE Tier-A scenarios)
- Attack label (class + strength) and binary anomaly label
- Deadline outcome
- Per-window RUE telemetry — derived at metric time from the scheduler-action columns via `src/metrics/rue.py`

Schema 1.4 adds the five four-stage-scheduler columns at the HDF5 layer. Pre-1.4 shards omit them and read back with the dataclass defaults (`scheduled_rank=1`, `rank_selection_policy_id=0`, etc.), so the schema bump is a strict, backward-compatible superset. The rank-selection policy is one of `{0: ignore_report, 1: trust, 2: clip_to_true}` per `RANK_SELECTION_POLICY_REGISTRY`.

**Expected runtime on the reference workstation (RTX 4090, i9-14900K).** The Hydra sweep grid in `configs/sweep/v1.yaml` (channels × attacks × strengths × baselines × mobility × traffic × seeds) materializes **13,443 scenarios** across two tiers and six materializer blocks in the frozen v1 release:

| Materializer block | Scenarios | Tier | Notes |
|---|---|---|---|
| `tier_a` | 3,696 | A | Single-UE offline; 4 channels × 9 attacks across their strength grids × 3 baselines × 2 traffic × 2 mobility × 1 seed (AWGN-degenerate axes collapsed) |
| `tier_b` | 3,015 | B | SRK-eligible single-UE SISO; 3 channels × CSI+HARQ-only attacks × 3 baselines × 5 seeds |
| `tier_a_multiue` | 312 | A | 4-vehicle urban-canyon RT; lockstep tampering × {OLLA, SALAD, SALAD-CQI} × {PF, RR} × 2 seeds |
| `tier_b_mimo` | 300 | B | TDL-C/TDL-D rank-2 (2×2 MIMO) spatial-attack axis; 5 seeds (Sprint 9.3 Phase A) |
| `tier_a_multiue_selective_csi` | 5,400 | A | Per-UE selective CSI tampering on `urban_canyon_multiue` (Sprint 9.5 Phase B) |
| `tier_a_multiue_selective_spatial` | 720 | A | Per-UE selective RI/PMI tampering on `urban_canyon_multiue_mimo`, rank-2 2×4 RT (Sprint 9.5 Phase C / 9.8) |
| **Total** | **13,443** | — | Tier A 10,128 · Tier B 3,315 |

The total cardinality (13,443) is the source-of-truth value reported by gate (f) and gate (h) on the frozen v1 manifest; the unit-test budget envelope `tests/unit/test_sweep_materializer.py::TestV1Sweep::test_v1_cardinality_in_budget` allows 5,000–16,000. Each scenario runs 200 slots by default. Wall-clock costs split four ways:

| Stage | Per-scenario cost | Where it dominates |
|---|---|---|
| Sionna PHY-driven CFR generation (TDL-A/C/D, AWGN) | ≈ 5–10 ms / slot on the RTX 4090; ≈ 1.5 s / scenario at 200 slots | Tier-B (SRK-eligible SISO subset) |
| Sionna RT path solver + CFR conversion (free-space LoS, indoor anechoic) | ≈ 1.5 s / scenario amortized (path solver runs once per source, not per slot) | Tier-A static-UE presets |
| Sionna RT path solver + CFR conversion (urban canyon, 4 mobile UEs) | ≈ 8–12 s / scenario | Tier-A multi-UE / mobility-driven |
| Harness step() loop (per-slot OLLA/SALAD select_mcs + four-stage scheduler + HARQ + record) | ≈ 0.3 ms / slot on a single i9-14900K P-core; ≈ 60 ms / scenario at 200 slots | Every scenario |

`scripts/01_generate_wheatley_csi.py` parallelizes scenarios across the 8 P-cores and 16 E-cores via `joblib`, each subprocess pinning a single GPU stream. With 24 logical cores feeding the RTX 4090, the urban-canyon ray-tracing stage is the throughput floor. The full v1 sweep is the recommended `validate_v1.sh` build path; headline budget is **~7–11 hours wall-clock on RTX 4090**, dominated by the urban-canyon and rank-2 RT path solvers across the multi-UE and selective blocks. An RTX 6000 Ada finishes at ~9–13 hours.

A `--smoke` run (12 scenarios — 3 channels × {null, over_report} × 2 baselines × 1 seed, 200 slots each) finishes in ≈ 30 seconds on the reference workstation and is the right gate for CI.

**Expected on-disk storage.** Each per-scenario HDF5 shard for a 200-slot single-UE run is ≈ 120 KB with `hdf5_compression: gzip` (the v1 default) and ≈ 50 KB uncompressed. The compressed file is **larger** than the uncompressed one at this scale because the v1.4 schema is per-slot scalar (`src/harness/schema.py` `DTYPE_MAP`), so each 1-D dataset in a shard carries only ≈ 1.6 KB of raw payload — well below the threshold where gzip's per-dataset chunk and filter metadata pay for themselves. Multi-UE shards cross that threshold and compress slightly. v1 keeps gzip on for downstream-loader uniformity rather than space.

Storage budget for the frozen v1 release:

| Component | Size |
|---|---|
| HDF5 shards, full v1 sweep (13,443 scenarios), gzip on | ≈ 1.9 GB |
| Per-scenario `provenance.json` files (13,443) | ≈ 110 MB |
| `manifest.json` (scenario index + SHA-256 list) | ≈ 36 MB |
| `release/wheatley_csi_v1__<short-sha>.json` archives (lineage) | ≈ 30 KB each |
| **Subtotal — `dataset/` working set (gzip on)** | **≈ 2.1 GB** |
| Sionna RT CIR cache (urban canyon, retained for Phase 9 CIR translation) | ≈ 4 GB |
| Verifier checkpoints + training logs (Phase 5) | ≈ 1 GB |
| PPO checkpoints + replay buffers (Phase 7) | ≈ 6 GB |
| **Total disk budget for a clean reproduction** | **≈ 13 GB** |

The 200 GB minimum-disk recommendation in §1.1 reflects working-set headroom for intermediate generation artifacts, multi-version manifest archives, and the optional SRK CIR translation outputs, not the steady-state size of a single Wheatley-CSI v1 manifest.

### 3.2 Stage 2 — Attack-impact analysis (RQ1) — **IMPLEMENTED, Phase 4 closed**

`scripts/02_run_attack_impact.py` is the Phase-4 attack-impact driver. It is **replay-only**: it loads the frozen Wheatley-CSI v1 release archive, verifies its integrity end-to-end, and dispatches to the six Phase-4 attack-impact emitters. There is no model training and no defense in this stage — RQ1 quantifies how far adversarial CSI feedback degrades the OLLA / vanilla-SALAD / SALAD-with-CQI baselines.

```bash
# Smoke path: reproduce Phase-3 gate (a) and gate (b) from the frozen release
python scripts/02_run_attack_impact.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json \
    --smoke

# Emit the full Phase-4 result-table set into results/rq1/
python scripts/02_run_attack_impact.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json \
    --emit all \
    --output results/rq1/
```

The `--emit` targets are the six emitters under `src/attacks/impact/`:

| Emitter | Output | Purpose |
|---|---|---|
| `per_attack_metrics` | `results/rq1/per_attack_metrics/` (one JSON per (channel, attack family, baseline) triple + `index.json`) | Per-cell BLER / outage / MCS-stability metrics |
| `rue_table` | `results/rq1/rue_table.json` | Per-cell RUE family + directional double-difference contrasts |
| `three_way_separation` | `results/rq1/three_way_separation.json` | Paired-bootstrap CI on OLLA vs vanilla-SALAD vs SALAD-with-CQI per (channel, attack) |
| `jain_fairness` | `results/rq1/jain_fairness.json` | Per-UE Jain index over delivered bits and over allocated PRBs (lockstep multi-UE shards) |
| `flat_cell_diagnostic` | `results/rq1/flat_cell_attestation.json` | Classifies every empirically-flat cell into one of eight verdict classes; doubles as an acceptance gate |
| `jain_fairness_selective` | `results/rq1/jain_fairness_selective.json` | Per-UE Jain index on the Sprint 9.5 Phase C selective-attacker multi-UE shards |

Confidence intervals are paired-bootstrap percentile CIs (`src/metrics/paired_bootstrap.py`). The driver carries a `--gates g1,g2,g3` surface used by Sprint 7; the full Phase-4 gate set runs through `validate_asr.sh` (see §3.12).

### 3.3 Stage 3 — Train the verifier (RQ2) — **Phase 5, not yet runnable**

The verifier is a Mixture-of-Experts anomaly-detection ensemble that fuses reported CSI with gNB-observable evidence (SRS, DMRS, HARQ, BLER history, OLLA/SALAD state). Phase 5 trains it; the script and ablation configs below describe the intended interface.

```bash
# Train each ablation
python scripts/03_train_verifier.py --config configs/verifier/reported_only.yaml
python scripts/03_train_verifier.py --config configs/verifier/harq_only.yaml
python scripts/03_train_verifier.py --config configs/verifier/srs_dmrs_only.yaml
python scripts/03_train_verifier.py --config configs/verifier/fused.yaml

# Calibrate trust score and threshold
python -m ctl.verifier.calibrate --checkpoint results/checkpoints/verifier/fused.pt
```

Checkpoints land in `results/checkpoints/verifier/`.

### 3.4 Stage 4 — Detection evaluation (RQ2) — **Phase 6, not yet runnable**

```bash
python scripts/04_eval_detection.py \
    --checkpoints results/checkpoints/verifier/ \
    --dataset     dataset/wheatley_csi/manifests/v1/ \
    --output      results/rq2/
```

Reports FAR / FRR, ROC, PR, calibration error, detection delay, and stratified results per channel / mobility / traffic / unseen-attack-intensity. **No single-number average accuracy is reported**, by design (see `metrics.md` §3.3).

### 3.5 Stage 5 — Train PPO-ZT-LA (RQ3) — **Phase 7, not yet runnable**

```bash
python scripts/05_train_ppo_zt_la.py \
    --config       configs/ppo/default.yaml \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --output       results/checkpoints/ppo/
```

The Gymnasium environment (`src/ppo_zt_la/env.py`) wraps the LA loop and verifier. The reward (`src/ppo_zt_la/reward.py`) penalizes BLER violations, outage, deadline misses, MCS oscillation, and RUE waste, while rewarding goodput-weighted RUE.

### 3.6 Stage 6 — Resilient LA evaluation (RQ3) — **Phase 8, not yet runnable**

```bash
python scripts/06_eval_resilient_la.py \
    --baselines    nominal_olla salad hard_guard ppo_zt_la \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --ppo-ckpt     results/checkpoints/ppo/best.pt \
    --dataset      dataset/wheatley_csi/manifests/v1/ \
    --output       results/rq3/
```

Reports throughput–BLER tradeoffs, MCS / rank stability under oscillatory tampering, and URLLC tail metrics across all four defenses. The defended figures (the Phase-8 successors of the original Fig. 3b/3c) are produced here.

### 3.7 Stage 7 — RUE evaluation (RQ4) — **Phase 8, not yet runnable**

```bash
python scripts/07_eval_rue.py \
    --baselines  nominal_olla salad hard_guard ppo_zt_la \
    --dataset    dataset/wheatley_csi/manifests/v1/ \
    --output     results/rq4/
```

Reports RUE_sched, RUE_good, RUE_waste, and ΔRUE_good per attack class and per defense.

### 3.8 Stage 8 — Timing and compute (RQ5) — **Phase 8, not yet runnable**

```bash
python scripts/08_eval_timing_compute.py \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --ppo-ckpt      results/checkpoints/ppo/best.pt \
    --output        results/rq5/
```

Reports verifier inference time, PPO actor inference time, scheduler decision latency, GPU/CPU utilization, and end-to-end slot-level control delay. A defense is considered viable only if its reliability gain fits within the SRK / Aerial-style timing envelope.

### 3.9 Stage 9 — Online SRK run (Phase 9, optional)

Online evaluation requires SRK hardware and is restricted to SISO single-UE-per-O-DU runs over AWGN, TDL-C, and TDL-D channels — the `tier_b` block. See `srk_notes.md` for why.

```bash
bash scripts/09_run_srk_online.sh \
    --srk-config   configs/srk/default.yaml \
    --channel      tdl_c_nlos \
    --traffic      urllc_low_rate_udp \
    --attack       over_report \
    --strength     10 \
    --defense      ppo_zt_la \
    --output       results/srk/
```

Pre-flight checks:

1. SRK container is running and reachable.
2. CIR translator (`src/channel/cir_translator.py`) has produced an SRK-compatible CIR matching the offline channel seed.
3. The MAC injector patch (`src/srk_integration/mac_injector_patch/`) is applied to the SRK build.
4. FlexRIC xApp (optional) is connected for online telemetry.

See `srk_notes.md` for the full constraint set.

### 3.10 Stage 10 — Paper figures — **IMPLEMENTED, Phase 4**

`scripts/10_make_paper_figures.py` renders the Phase-4 paper figures from the Stage-2 result tables in `results/rq1/`:

```bash
python scripts/10_make_paper_figures.py \
    --input-dir results/rq1 \
    --output-dir results/figures
```

| Figure | Content |
|---|---|
| `fig_1.svg` | Attack-success signature catalog — a 2×2 multi-metric panel of BLER / outage / MCS-stability vs tampering strength (the successor to the early-draft Fig. 3a) |
| `fig_2.svg` | Per-Tier-B-channel three-way separation with the saturation-knee window (the successor to the early-draft Fig. 3d) |
| `fig_2_supplementary.svg` | RUE 2×2 grid relocated to the top level; the same per-cell RUE evidence is also carried in Table 3 |
| `fig_3d.svg` | Back-compatibility top-level emit of the legacy Fig. 3(d) layout |
| `v95/fig_3a.svg`, `v95/fig_3d.svg` | Archived v95 layouts retained only for the v95 bit-equality regression test |

SVG is the bit-equality anchor; PDF and PNG are emitted alongside for paper inclusion. The `--check-bit-equality` flag re-renders into a temporary directory and asserts byte-equal SVGs. The defended throughput/stability figures (early-draft Fig. 3b/3c) are deferred to Phase 8.

### 3.11 Stage 11 — Paper tables and artifacts — **IMPLEMENTED, Phase 4**

`scripts/11_make_paper_artifacts.py` renders the Phase-4 paper tables and supporting artifacts:

```bash
python scripts/11_make_paper_artifacts.py \
    --input-dir results/rq1 \
    --output-dir results/rq1 \
    --configs-root configs
```

| Artifact | Content |
|---|---|
| Table 1 | Attack-success contrasts (per-channel, per-attack BLER / outage deltas) |
| Table 2 | Multi-UE Jain fairness |
| Table 3 | RUE waste across threats |
| Dataset description + axes table | Section V dataset description input |
| `discussion_metrics.json` | Claim-anchored metrics consumed by the G11 claim-coverage gate |

CSV / LaTeX / Markdown forms are emitted for each table. `--check-bit-equality` re-emits and compares SHA-256s.

### 3.12 Closing Phase 4 — the composite gate

The Phase-4 close gate chains the dataset-acceptance pipeline and the paper-artifact pipeline:

```bash
bash scripts/infra/validate_v1.sh --mode close-phase-4
```

This runs `validate_v1.sh --mode accept` (leg 1: ruff + pytest + the 13 dataset gates a–m + freeze) followed by `validate_asr.sh --mode accept` (leg 2: the Phase-4 paper-artifact gates G8–G11). Phase 4 closes only when **G1–G3 + G4–G7 + G8–G11 are all simultaneously green**. `validate_asr.sh` can also be invoked directly:

```bash
bash scripts/infra/validate_asr.sh --mode accept
```

The Phase-4 gates (all anchored against the frozen v1 release archive `wheatley_csi_v1__024cef5d5033`; the gate-group split below reflects what each group verifies, not distinct archive identities):

| Gate | Checks |
|---|---|
| G1–G3 | Sprint 1–6 figure / metric reproduction |
| G4–G7 | Sprint 9 four-stage-scheduler and selective-attacker reproduction |
| G8 | Per-artifact integrity of the 13 paper artifacts |
| G9 | Cross-artifact byte-equality re-run (figures + tables) |
| G10 | Phase-4-close strict-superset check (post-Sprint-10 set + v95 regression set, both pinning to the same frozen archive) |
| G11 | Claim-coverage attestation (24/24 paper claims attested against `discussion_metrics.json`) |

---

## 4. Smoke Test (≈30 minutes)

For reviewers who want to verify the implemented pipeline runs end-to-end without committing the full sweep:

```bash
bash scripts/00_build_environment.sh
python scripts/01_generate_wheatley_csi.py --smoke
python scripts/02_run_attack_impact.py --manifest dataset/wheatley_csi/manifests/smoke/manifest.json --smoke
```

The `--smoke` flag uses three channels, one attack class at a single strength, and 12 scenarios total. Numerical results will not match the paper, but the dataset-generation and attack-impact code paths execute. Stages 3–9 do not yet have a runnable smoke path; their `--smoke` flags are reserved for Phase 5+.

---

## 5. Determinism and Statistical Reporting

All experiments seed channel, attack, and traffic generators independently. RNG seeds are allocated sequentially across sprints and advance on every call (including no-op paths) to preserve paired-run alignment; seeds are recorded per-run in the result-table JSON. Aggregate metrics use paired-bootstrap percentile confidence intervals (`src/metrics/paired_bootstrap.py`). Tail metrics (p95 / p99 deadline-miss, worst-window BLER) are reported as distributions, not means. The distinguishability criterion for the three-way separation test is standard marginal-CI non-overlap; the stricter paired-bootstrap-on-difference statistic is retained as a diagnostic field only.

---

## 6. Where Things Live After a Run

```
results/
├── rq1/                  # Phase 4 attack-impact tables + paper tables (populated)
│   ├── per_attack_metrics/
│   ├── rue_table.json
│   ├── three_way_separation.json
│   ├── jain_fairness.json
│   ├── jain_fairness_selective.json
│   ├── flat_cell_attestation.json
│   ├── discussion_metrics.json
│   └── tables_metadata.json
├── rq2/                  # Detection metrics + ablation outputs (Phase 6)
├── rq3/                  # Throughput-BLER, MCS stability (Phase 8)
├── rq4/                  # RUE family (Phase 8)
├── rq5/                  # Timing / compute (Phase 8)
├── srk/                  # Optional online runs (Phase 9)
├── checkpoints/
│   ├── verifier/         # Trained anomaly detectors (Phase 5)
│   └── ppo/              # PPO actor-critic weights (Phase 7)
├── figures/              # Regenerated paper figures (Fig. 1, Fig. 2, ...)
├── tables/               # Regenerated paper tables
└── logs/                 # Validation and evaluation logs
```

`results/` is `.gitignore`d except for manifests and the Phase-4 result tables; checkpoints and figures are not committed.

---

## 7. Released Artifacts

The complete Wheatley-CSI dataset is now released. The remaining artifact paths below are the earlier development-stage release plan, not a guarantee of camera-ready artifact availability.

- **Wheatley-CSI dataset (5.02 GB)** → [Kaggle](https://www.kaggle.com/datasets/rcbarke/wheatley-csi-v1-cd0bf4a889c0/data); restore the actual shards and metadata under `dataset/wheatley_csi/manifests/v1/` (release `cd0bf4a889c0`)
- **Verifier and PPO checkpoints** → released alongside the manifest as a separate archive
- **Evaluation logs sufficient to regenerate every paper figure** → `results/logs/v1/`

If the artifacts repo lags the code repo, the manifest carries the commit hash that produced it; `git checkout <hash>` plus the dataset replay reproduces every reported number.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError: sionna_rt` | Submodule not initialized | `git submodule update --init --recursive` |
| `validate_asr.sh` Step 0 warns `CONDA_DEFAULT_ENV='<unset>'` | Not in the `wheatley-csi` env | `conda activate wheatley-csi` (the gate continues anyway, but the env is the calibrated reference) |
| G10 leg 2 skipped: "no v95 archive" | `results/figures/v95/` not regenerated | Run `scripts/10_make_paper_figures.py` without `--skip-v95` |
| RFSim process death during online run | UDP traffic rate exceeds RFSim transport budget | Confirm `urllc_low_rate_udp` profile is selected; see `srk_notes.md` §4.3 |
| Online CIR loader rejects file | Sionna RT vs SRK format mismatch | Re-run `cir_translator.py` against the same channel seed |
| GPU OOM during dataset generation | Batch size too high for available VRAM | Lower `batch_size` in channel config |
| Figures look different from paper | Different seeds / smoke run | Use the frozen release archive and `--check-bit-equality` |
| Flat-cell diagnostic raises `unexplained` | A regenerated archive exposed a cell the taxonomy does not cover | Inspect the cell; extend the taxonomy or pass `--allow-unexplained` only for triage |

For other issues, open a GitHub issue and tag with the relevant RQ.
