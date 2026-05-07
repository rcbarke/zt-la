# Reproducing Results

End-to-end replication instructions for *Closing the Loop: Trustworthy Link Adaptation under Adversarial CSI for URLLC Zero-Trust RAN*. Following these steps regenerates every figure and table in the paper from scratch on a single workstation, with optional online runs on an SRK-equipped host.

---

## 1. Hardware and Software Requirements

### 1.1 Offline pipeline (Sionna + Sionna RT + verifier + PPO training)

| Resource | Minimum | Recommended | Reference (this paper) |
|---|---|---|---|
| GPU | 1× NVIDIA GPU, ≥16 GB VRAM, CUDA 12+ | 1× RTX 4090 or later | RTX 4090 (24 GB GDDR6X) |
| CPU | 8 cores | 16 cores | Intel i9-14900K (24 cores: 8P+16E) |
| RAM | 32 GB | 64 GB | 64 GB DDR5-6400 |
| Disk | 200 GB | 500 GB SSD | 1 TB NVMe SSD |
| OS | Ubuntu 22.04 | Ubuntu 22.04 | Ubuntu 22.04 LTS |

The "Reference" column is the workstation profile the dataset-generation runtimes in §3.1 are calibrated against. RTX 4090 + i9-14900K is the bench we use for the published timing numbers; substitute equivalents (RTX A6000 Ada, RTX 5090, Threadripper PRO 7965WX, etc.) and runtimes scale roughly linearly with single-GPU FP32 throughput.

### 1.2 Online SRK pipeline (optional)

| Resource | Requirement |
|---|---|
| Host | NVIDIA-supported SRK reference platform (e.g., Jetson AGX Orin, DGX Spark) |
| Container runtime | Docker + NVIDIA Container Toolkit |
| SRK release | Pinned version recorded in `third_party/sionna-rk` submodule |
| Fronthaul | RFSim (default) or supported SDR |

### 1.3 Software stack

- Python 3.11
- CUDA 12.x
- Sionna (pinned via `third_party/sionna`)
- Sionna RT (pinned via `third_party/sionna`)
- SALAD reference implementation (`third_party/salad`)
- PyTorch 2.x, stable-baselines3 (PPO), Gymnasium

Exact versions live in `requirements.txt` and `environment.yml`.

---

## 2. One-Time Setup

```bash
git clone --recurse-submodules https://github.com/rcbarke/closing-the-loop.git
cd closing-the-loop

# Create environment
conda env create -f environment.yml
conda activate ctl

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

The numbered scripts in `scripts/` correspond to the research questions in §VI of the paper. Run them in order.

### 3.1 Stage 1 — Generate the Wheatley-CSI dataset

The recommended path is the single Phase 3 entry point, which is idempotent and auto-detects whether you are running a fresh build or revalidating an existing manifest. From a clean clone it orchestrates lint + tests + smoke + dryruns + preflight + full v1 build + 7 acceptance gates + freeze. Run it again afterwards and it skips the long build, runs the stale + corrupt scan, dispatches a `--resume` backfill (a no-op if the manifest is already consistent), reruns the gates, and re-freezes:

```bash
bash scripts/infra/validate_v1.sh
```

Or, for the manual per-step path:

```bash
# Smoke gate (12 scenarios; ~30 s)
python scripts/01_generate_wheatley_csi.py --smoke

# Full v1 sweep (~7-11 h on RTX 4090)
python scripts/01_generate_wheatley_csi.py +sweep=v1

# 7 acceptance gates (~5 min)
python scripts/infra/check_dataset.py dataset/wheatley_csi/manifests/v1/manifest.json

# Freeze the manifest as v1
python scripts/infra/freeze_v1_release.py dataset/wheatley_csi/manifests/v1/manifest.json
```

| Output | Contents |
|---|---|
| `dataset/wheatley_csi/manifests/v1/manifest.json` | Trace index with checksums, per-scenario tuples, and `online_eligible` flags |
| `dataset/wheatley_csi/manifests/v1/<scenario_id>.h5` | Per-slot HDF5 shard (schema v1.3) |
| `dataset/wheatley_csi/manifests/v1/<scenario_id>.provenance.json` | Resolved Hydra config + git commit + Sionna/Sionna RT/SALAD versions + seeds |
| `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json` | Frozen release archive (the canonical Phase 5+ binding point) |

**Schema per record** (defined in `src/harness/schema.py`, schema version `1.3`):

- Channel-grounded SINR `x_t` (`sinr_eff_db_true`)
- Reported CSI / CSR / CQI / RI / PMI `x̂_t` (honest and attacked columns side-by-side)
- HARQ ACK/NACK trace (`harq_feedback`, plus `harq_tampered` boolean for the dual-attack-class label)
- BLER outcome (`bler_predicted`, `bler_observed`)
- OLLA offset and SALAD state (`olla_offset_db`, `salad_sinr_estimate_db`, `salad_bias_score`)
- Scheduler action (MCS, allocated REs, baseline_id, allocator_id)
- UE identity (`ue_id` for multi-UE Tier-A scenarios)
- Attack label (class + strength) and binary anomaly label
- Deadline outcome
- Per-window RUE telemetry — derived at metric time from the scheduler-action columns via `src/metrics/rue.py`

**Expected runtime on the reference workstation (RTX 4090, i9-14900K).** The Hydra sweep grid in `configs/sweep/v1.yaml` (channels × attacks × strengths × baselines × mobility × traffic × seeds) materializes **3,381 scenarios** across the two tiers in the frozen v1 release: Tier-A single-UE offline (1,872 scenarios; 4 channels × 9 attacks × 3 baselines × 2 traffic × 2 mobility × 1 seed, with AWGN-degenerate axes collapsed by the materializer), Tier-B SRK-eligible (1,305 scenarios; 3 channels × CSI+HARQ-only attacks × 3 baselines × 1 mobility × 1 traffic × 5 seeds), Tier-A multi-UE urban-canyon (136 scenarios; 4 vehicle UEs × `{null, over_report, ri_inflate, harq_tamper}` × {OLLA, SALAD} × {PF, RR} × 2 seeds), and 68 derived strength × allocator expansions across the multi-UE block. The total cardinality (3,381) is the source-of-truth value reported by gate (f) on the frozen v1 manifest; the unit-test budget envelope `tests/unit/test_sweep_materializer.py::TestV1Sweep::test_v1_cardinality_in_budget` allows 2,400–4,000. Each scenario runs 200 slots by default. Wall-clock costs split four ways:

| Stage | Per-scenario cost | Where it dominates |
|---|---|---|
| Sionna PHY-driven CFR generation (TDL-A/C/D, AWGN) | ≈ 5–10 ms / slot on the RTX 4090; ≈ 1.5 s / scenario at 200 slots | Tier-B (SRK-eligible SISO subset) |
| Sionna RT path solver + CFR conversion (free-space LoS, indoor anechoic) | ≈ 1.5 s / scenario amortized (path solver runs once per source, not per slot) | Tier-A static-UE presets |
| Sionna RT path solver + CFR conversion (urban canyon, 4 mobile UEs) | ≈ 8–12 s / scenario | Tier-A multi-UE / mobility-driven |
| Harness step() loop (per-slot OLLA/SALAD select_mcs + HARQ + record) | ≈ 0.3 ms / slot on a single i9-14900K P-core; ≈ 60 ms / scenario at 200 slots | Every scenario |

`scripts/01_generate_wheatley_csi.py` parallelizes scenarios across the 8 P-cores and 16 E-cores via `joblib`, each subprocess pinning a single GPU stream. With 24 logical cores feeding the RTX 4090, the urban-canyon ray-tracing stage is the throughput floor. Total wall clock for the full sweep:

```
Tier-A single-UE: ~1,872 scenarios × ~10 s/scenario × 1/24 parallel ≈ 13 minutes for PHY-driven
                  + RT-static and RT-mobile via the shared path-solver cache (Sprint 5)
                  ≈ ~7-11 hours net on RTX 4090 dominated by the urban-canyon path solver
Tier-B:           1,305 scenarios × ~1.5 s/scenario × 1/24 parallel ≈ 80 seconds (single-UE SISO)
Tier-A multi-UE:  136 scenarios × ~12 s urban-canyon RT × 1/8 GPU-bound parallel
                  + cache amortizing across attacks/baselines/allocators ≈ 30-60 minutes

Headline budget: ~7-11 hours wall-clock on RTX 4090 for the full v1 sweep, dominated by the
urban-canyon path solver. RTX 6000 Ada finishes at ~9-13 hours.
```

The recommended Phase 3 entry point is `bash scripts/infra/validate_v1.sh`, which auto-detects build vs accept mode and orchestrates lint → tests → smoke → (dryruns + preflight, build mode only) → (full v1 build OR stale + corrupt scan + `--resume`) → 7 acceptance gates → freeze in a single command. See §3.1 of this document for the per-stage breakdown if you want to run the steps manually.

A `--smoke` run (12 scenarios — 3 channels × {null, over_report} × 2 baselines × 1 seed, 200 slots each) finishes in ≈ 30 seconds on the reference workstation and is the right gate for CI.

**Expected on-disk storage.** Each per-scenario HDF5 shard for a 200-slot single-UE run is ≈ 120 KB with `hdf5_compression: gzip` (the v1 default) and ≈ 50 KB uncompressed. The compressed file is **larger** than the uncompressed one at this scale because the v1.3 schema is per-slot scalar (`src/harness/schema.py` `DTYPE_MAP`, ≈ 157 bytes per record across 36 small int/float/bool fields), so each of the 36 1-D datasets in a shard carries ≈ 1.6 KB of raw payload — well below the threshold where gzip's per-dataset chunk and filter metadata pay for themselves. Multi-UE shards (200 slots × 4 UEs ≈ 125 KB raw payload) cross that threshold and compress slightly (≈ 170 KB compressed vs ≈ 145 KB uncompressed, still gzip-disfavored at this size). v1 keeps gzip on for downstream-loader uniformity rather than space, and v2 should reconsider — the `configs/sweep/v1.yaml` comment was written against an older schema draft that carried per-slot CSI vectors and is no longer accurate.

Storage budget for the frozen v1 release:

| Component | Size |
|---|---|
| HDF5 shards, full v1 sweep (3,381 scenarios), gzip level 4 | ≈ 405 MB |
| HDF5 shards, full v1 sweep, uncompressed | ≈ 190 MB |
| Per-scenario `provenance.json` files (3,381) | ≈ 27 MB |
| `manifest.json` (scenario index + SHA-256 list) | ≈ 9 MB |
| `release/wheatley_csi_v1__<short-sha>.json` | ≈ 5 KB |
| **Subtotal — `dataset/` working set (gzip on)** | **≈ 440 MB** |
| Sionna RT CIR cache (urban canyon, retained for Phase 9 CIR translation) | ≈ 4 GB |
| Verifier checkpoints + training logs (Phase 5) | ≈ 1 GB |
| PPO checkpoints + replay buffers (Phase 7) | ≈ 6 GB |
| **Total disk budget for a clean reproduction** | **≈ 11.5 GB** |

The 200 GB minimum-disk recommendation in §1.1 reflects working-set headroom for intermediate generation artifacts, multi-version manifest archives, and the optional SRK CIR translation outputs from Sprint 6, not the steady-state size of a single Wheatley-CSI v1 manifest.

### 3.2 Stage 2 — Attack-impact baselines (RQ1, Fig. 3a)

Reproduces the BLER / outage / MCS-stability curves under no defense:

```bash
python scripts/02_run_attack_impact.py \
    --baselines nominal_olla salad \
    --dataset   dataset/wheatley_csi/manifests/v1/ \
    --output    results/rq1/
```

Outputs go to `results/rq1/`. Figures regenerate later via `scripts/10_make_paper_figures.py`.

### 3.3 Stage 3 — Train the verifier (RQ2)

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

### 3.4 Stage 4 — Detection evaluation (RQ2)

```bash
python scripts/04_eval_detection.py \
    --checkpoints results/checkpoints/verifier/ \
    --dataset     dataset/wheatley_csi/manifests/v1/ \
    --output      results/rq2/
```

Reports FAR / FRR, ROC, PR, calibration error, detection delay, and stratified results per channel / mobility / traffic / unseen-attack-intensity. **No single-number average accuracy is reported**, by design (see `metrics.md` §3.3).

### 3.5 Stage 5 — Train PPO-ZT-LA (RQ3)

```bash
python scripts/05_train_ppo_zt_la.py \
    --config       configs/ppo/default.yaml \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --output       results/checkpoints/ppo/
```

The Gymnasium environment (`src/ppo_zt_la/env.py`) wraps the LA loop and verifier. The reward (`src/ppo_zt_la/reward.py`) penalizes BLER violations, outage, deadline misses, MCS oscillation, and RUE waste, while rewarding goodput-weighted RUE.

**Expected runtime:** ≈4–8 hours on a single GPU for the default config.

### 3.6 Stage 6 — Resilient LA evaluation (RQ3, Fig. 3b–3c)

```bash
python scripts/06_eval_resilient_la.py \
    --baselines    nominal_olla salad hard_guard ppo_zt_la \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --ppo-ckpt     results/checkpoints/ppo/best.pt \
    --dataset      dataset/wheatley_csi/manifests/v1/ \
    --output       results/rq3/
```

Reports throughput–BLER tradeoffs, MCS / rank stability under oscillatory tampering, and URLLC tail metrics across all four defenses.

### 3.7 Stage 7 — RUE evaluation (RQ4, Fig. 3d)

```bash
python scripts/07_eval_rue.py \
    --baselines  nominal_olla salad hard_guard ppo_zt_la \
    --dataset    dataset/wheatley_csi/manifests/v1/ \
    --output     results/rq4/
```

Reports RUE_sched, RUE_good, RUE_waste, and ΔRUE_good per attack class and per defense.

### 3.8 Stage 8 — Timing and compute (RQ5)

```bash
python scripts/08_eval_timing_compute.py \
    --verifier-ckpt results/checkpoints/verifier/fused.pt \
    --ppo-ckpt      results/checkpoints/ppo/best.pt \
    --output        results/rq5/
```

Reports verifier inference time, PPO actor inference time, scheduler decision latency, GPU/CPU utilization, and end-to-end slot-level control delay. A defense is considered viable only if its reliability gain fits within the SRK / Aerial-style timing envelope.

### 3.9 Stage 9 — Online SRK run (optional)

Online evaluation requires SRK hardware and is restricted to SISO single-UE-per-O-DU runs over AWGN, TDL-C, and TDL-D channels. See `srk_notes.md` for why.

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

### 3.10 Stage 10 — Paper figures and tables

```bash
python scripts/10_make_paper_figures.py --output results/figures/ --tables results/tables/
```

Regenerates Figure 3 (a–d) and the supporting tables.

---

## 4. Smoke Test (≈30 minutes)

For reviewers who want to verify the pipeline runs end-to-end without committing the full sweep:

```bash
bash scripts/00_build_environment.sh
python scripts/01_generate_wheatley_csi.py --smoke
python scripts/02_run_attack_impact.py --smoke
python scripts/03_train_verifier.py --config configs/verifier/fused.yaml --smoke
python scripts/04_eval_detection.py --smoke
python scripts/05_train_ppo_zt_la.py --config configs/ppo/default.yaml --smoke
python scripts/06_eval_resilient_la.py --smoke
python scripts/10_make_paper_figures.py --smoke --output results/smoke/
```

The `--smoke` flag uses one channel, one attack class at a single strength, and a small training budget. Numerical results will not match the paper, but every code path executes.

---

## 5. Determinism and Statistical Reporting

All experiments seed channel, attack, and traffic generators independently. Seeds are recorded per-run in `results/<rq>/seeds.json`. To reproduce a specific trial:

```bash
python scripts/02_run_attack_impact.py \
    --channel-seed 42 --attack-seed 1337 --traffic-seed 99
```

For aggregate metrics, confidence intervals are computed over repeated seeds. Tail metrics (p95 / p99 deadline-miss, worst-window BLER) are reported as distributions, not means.

---

## 6. Where Things Live After a Run

```
results/
├── rq1/                  # Attack-impact curves
├── rq2/                  # Detection metrics + ablation outputs
├── rq3/                  # Throughput-BLER, MCS stability
├── rq4/                  # RUE family
├── rq5/                  # Timing / compute
├── srk/                  # Optional online runs
├── checkpoints/
│   ├── verifier/         # Trained anomaly detectors
│   └── ppo/              # PPO actor-critic weights
├── figures/              # Regenerated paper figures
├── tables/               # Regenerated paper tables
└── logs/                 # Training and evaluation logs
```

`results/` is `.gitignore`d except for manifests; checkpoints and figures are not committed.

---

## 7. Released Artifacts

When the camera-ready version is published:

- **Wheatley-CSI dataset manifests** (with checksums) → `dataset/wheatley_csi/manifests/`
- **Verifier and PPO checkpoints** → released alongside the manifest as a separate archive
- **Evaluation logs sufficient to regenerate every paper figure** → `results/logs/v1/`

If the artifacts repo lags the code repo, the manifest carries the commit hash that produced it; `git checkout <hash>` plus the dataset replay reproduces every reported number.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ImportError: sionna_rt` | Submodule not initialized | `git submodule update --init --recursive` |
| RFSim process death during online run | UDP traffic rate exceeds RFSim transport budget | Confirm `urllc_low_rate_udp` profile is selected; see `srk_notes.md` §4.3 |
| Online CIR loader rejects file | Sionna RT vs SRK format mismatch | Re-run `cir_translator.py` against the same channel seed |
| PPO training loss diverges | Reward weights misconfigured | Compare against `configs/ppo/default.yaml` defaults |
| Verifier shows zero FAR but high FRR | Threshold over-conservative | Re-run `ctl.verifier.calibrate` |
| GPU OOM during dataset generation | Batch size too high for available VRAM | Lower `batch_size` in channel config |
| Figures look different from paper | Different seeds / smoke run | Use the seed file from the released manifest |

For other issues, open a GitHub issue and tag with the relevant RQ.
