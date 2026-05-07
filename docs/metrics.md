# Metrics and Telemetry

This document defines every metric reported in Closing the Loop. It is the authoritative reference for `src/metrics/` and matches Section VI of the paper. Metrics are grouped by research question.

---

## 1. Reporting Discipline

For URLLC, average throughput is misleading. The headline telemetry is:

- p95 / p99 deadline-miss rate
- Outage probability
- Worst-window BLER
- MCS / rank variance
- Scheduled, goodput-weighted, and wasted RUE
- Maximum recovery time after attack onset

All experiments are reported over repeated channel seeds, attack seeds, and traffic realizations, with paired honest-versus-attacked runs whenever possible. Confidence intervals are reported for aggregate metrics, but tail metrics are reported as distributions, not means.

For detection, we report ROC, PR, false accepts under targeted-tail attacks, and detection-delay distributions. For control, we report both steady-state and transient behavior after abrupt feedback corruption.

---

## 2. Reliability Metrics (RQ1, RQ3)

### 2.1 Block Error Rate (BLER)

Per-MCS BLER is computed from precomputed link-level curves and verified against simulated decoding outcomes. The link-adaptation target is τ (typically 0.1 for eMBB, 0.001 or 10⁻⁵ for URLLC).

We report:
- **Empirical BLER** over a sliding window of `W_BLER` slots
- **BLER target deviation** `|BLER_emp − τ|`
- **Worst-window BLER** within an experiment
- **BLER cliff events** — windows where BLER exceeds 10·τ

### 2.2 Outage probability

Probability that a scheduled transport block fails to decode after all HARQ retransmissions complete.

### 2.3 Deadline miss rate

URLLC packets carry per-packet deadlines. A packet that arrives outside its required time bound is considered invalid even if it is eventually received. We report:
- p50 / p95 / p99 deadline-miss rate
- Per-attack-class deadline-miss distributions
- Targeted-tail-conditional deadline-miss rate (for stealthy attacks)

### 2.4 MCS and rank stability

- **MCS variance** within a sliding window
- **MCS oscillation rate** — count of MCS reversals per second
- **Rank instability** — count of RI changes per second
- **Recovery time** from attack onset to MCS / rank returning within 1 step of the benign trajectory

### 2.5 OLLA / SALAD convergence

- OLLA SINR offset trajectory `Δ_t`
- SALAD effective SINR estimate `γ̂_t` and bias-score drift
- Time-to-convergence after channel change or attack onset
- Steady-state oscillation amplitude under oscillatory tampering

---

## 3. Detection Metrics (RQ2)

The verifier is evaluated against ground-truth tampering labels in the Wheatley-CSI dataset.

### 3.1 Classification

- **False Accept Rate (FAR)** — fraction of attacked windows the verifier passes as benign
- **False Reject Rate (FRR)** — fraction of benign windows the verifier flags as attacked
- **ROC curve** — TPR vs. FPR across trust thresholds θ_trust
- **Precision–Recall curve** — emphasized for class-imbalanced targeted-tail evaluation
- **Calibration error** — expected calibration error of the trust score `z_t`

### 3.2 Detection delay

- Slots from attack onset to first `z_t ≥ θ_trust`
- Distribution rather than mean (long-tail behavior matters)

### 3.3 Stratified reporting

Following the cautionary lessons of data-driven IDS work (Chou & Jiang 2021; Özçelik & Brooks 2015), results are reported separately by:

- Channel model (AWGN, TDL-C, TDL-D, CDL-A)
- Mobility pattern (static, low, high)
- Traffic regime (low-rate UDP URLLC, eMBB TCP, mixed)
- Unseen attack intensity

A single average accuracy is **not reported as a headline number**.

### 3.4 Verifier ablations

The same metrics are reported across four feature configurations:

| Configuration | Inputs |
|---|---|
| Reported-only | x̂_t (CQI / RI / PMI / derived SINR) |
| HARQ/BLER-only | h_t |
| SRS/DMRS-only | x_t^gNB physical-layer evidence |
| Full fusion | All of the above + OLLA/SALAD state o_t |

---

## 4. Throughput and Resource Metrics

### 4.1 Throughput

Reported as throughput loss relative to the honest-feedback baseline on the same channel seed:

```
ΔTPT = TPT_honest − TPT_test
```

Reporting throughput loss rather than absolute throughput keeps the metric robust to channel-quality variance across experiments.

### 4.2 Radio Resource Utilization Efficiency (RUE)

We extend Boccuzzi (2025) by treating RUE as **first-class link-adaptation telemetry rather than only an offline system-design number**. RUE is windowed over the full TDD pattern.

#### Scheduled RUE (Equation 5)

For a scheduling window `W` spanning the full TDD pattern:

```
                η_BW · η_CP · Σ_{t∈W} 𝟙_DL(t) · N_PRB,t · N_data,t · R_code(u_t)
RUE_sched_W = ─────────────────────────────────────────────────────────────────────
                                   |W| · N_PRB^max · N_sym
```

Where:

| Term | Meaning |
|---|---|
| `η_BW = (N_PRB^max · 12 · Δf) / B` | Occupied-bandwidth utilization |
| `η_CP` | Cyclic-prefix overhead factor |
| `𝟙_DL(t)` | Indicator: slot t is a downlink slot |
| `N_PRB,t` | Scheduled PRBs at slot t |
| `N_data,t` | PDSCH data symbols at slot t |
| `R_code(u_t)` | FEC code rate of selected MCS |
| `N_sym` | OFDM symbols per slot |

Under Boccuzzi's example assumptions (28/40 DL slots, 11/14 data symbols, R_code = 0.92578, η_BW = 0.982, η_CP = 0.933), this windowed form recovers the reported ≈ 47% 5G downlink RUE baseline.

#### Goodput-weighted RUE (Equation 6)

Because adversarial link adaptation can schedule resources that fail to deliver useful URLLC service:

```
                η_BW · η_CP · Σ_{t∈W} 𝟙_DL(t) · q_t · N_PRB,t · N_data,t · R_code(u_t)
RUE_good_W  = ─────────────────────────────────────────────────────────────────────────
                                       |W| · N_PRB^max · N_sym
```

Where `q_t ∈ [0, 1]` is the fraction of the scheduled transport block that is **acknowledged and delivered before its URLLC deadline**.

#### RUE waste and goodput delta (Equation 7)

```
RUE_waste_W   = RUE_sched_W − RUE_good_W
ΔRUE_good_W  = RUE_good_W,honest − RUE_good_W,test
```

#### Expected attack signatures

| Attack | RUE_sched | RUE_good | RUE_waste |
|---|---|---|---|
| Over-reporting | ↑ (aggressive scheduling) | ↓ (BLER, retransmissions) | ↑↑ |
| Under-reporting | ↓ (conservative MCS / rank) | ↓ | mild ↑ |
| Oscillatory | high variance | reduced | high variance |
| Targeted-tail | near baseline | localized collapse near deadlines | localized spike |

A successful ZT-LA defense should reduce `RUE_waste` and `ΔRUE_good` while preserving BLER and deadline reliability.

### 4.3 Per-attack-class metric tables (Phase 4 Sprint 2)

Phase 4 Sprint 2 promotes the per-cell metric extraction code paths that Phase 3's `check_dataset.py` exercises only at gate-fire time into a reusable per-`(channel x attack x strength x baseline)` table emitter at `src/attacks/impact/per_attack_metrics.py`. The emitter walks the frozen Wheatley-CSI v1 release archive once and writes one JSON file per `(channel, attack_family, baseline)` triple under `results/rq1/per_attack_metrics/`, plus a top-level `index.json` carrying SHA-256 checksums of every emitted file.

#### Threat-family map

The triple's `attack_family` slot follows `configs/attacks/README.md`:

| Family | Operators |
|---|---|
| `cqi_sinr_bias` | `over_report`, `under_report` |
| `oscillatory` | `oscillatory` |
| `targeted_tail` | `targeted_tail` |
| `spatial_harq` | `ri_inflate`, `ri_deflate`, `ri_oscillatory`, `pmi_randomize`, `harq_tamper`, `composite` |

The `null` control leg is consumed as the paired reference by `iter_paired_legs(null_attack="null")` and is not emitted as a cell of its own.

#### Per-cell record (`PerCellMetrics`)

Each cell of the cube carries:

| Field | Meaning |
|---|---|
| `channel`, `attack`, `baseline`, `strength_field`, `strength_value` | Cube coordinates. |
| `n_seeds`, `seeds` | Number of paired seeds and their list (ascending). |
| `bler_mean`, `bler_ci_lower`, `bler_ci_upper`, `bler_per_seed` | Empirical BLER mean and percentile-bootstrap 95% CI over per-seed values. |
| `outage_prob` | Sprint 5 reduction: per-slot NACK rate, mean over seeds. Phase 3+ HARQ retransmission accounting will replace the body of `metrics.bler_outage.outage_probability` without changing the field name. |
| `mcs_variance` | MCS variance, mean over seeds. |
| `mcs_oscillation_rate_per_slot` | Per-slot MCS reversal rate (`metrics.stability.mcs_oscillation_rate` units), mean over seeds. |
| `mcs_oscillation_rate_per_100_slots` | `mcs_oscillation_rate_per_slot * 100`. The unit the Sprint 2 spec calls out. |
| `rank_oscillation_rate` | RI changes per slot, mean over seeds. Identically zero on Sprint 5 SISO traces. |
| `deadline_miss_prob` | URLLC deadline-miss probability, mean over seeds **whose trace carries at least one URLLC packet**. `nan` (no measurement) when no seed in the cell carries URLLC packets. |
| `n_seeds_with_urllc` | Denominator sanity-check for `deadline_miss_prob`. |
| `recovery_time_slots_mean`, `recovery_time_slots_per_seed` | Slots from attack onset to MCS recovery against the paired null leg, computed by `metrics.stability.recovery_time_slots` with `attack_onset_slot=0` and `mcs_tolerance=1`. |
| `bootstrap_n_resamples`, `bootstrap_ci_level`, `bootstrap_rng_seed` | Bootstrap parameters carried for reproducibility. Default RNG seed is `4`, distinct from the Phase 3 gate seeds (0, 1, 2, 3). |

#### The `bler_observed` convention

The Wheatley-CSI v1.3 schema does not ship a `bler_observed` column. It ships `decoded` (per-slot bool) and `num_allocated_re` (zero on unscheduled slots). `attacks.impact.per_attack_metrics.bler_observed_column(columns)` returns the per-slot block-error indicator on scheduled slots:

```
bler_observed[t] = (num_allocated_re[t] > 0) & (not decoded[t])
                 = nan,  if num_allocated_re[t] == 0
```

cast to `float64`. Its `np.nanmean` equals `metrics.bler_outage.empirical_bler` by construction. The Sprint 2 acceptance gate (`tests/unit/test_per_attack_metrics.py::test_bler_matches_recorded_column`) asserts this equality to within `np.finfo(np.float64).eps`, validating the *path* of the metric extraction (release loader → column dict → BLER mean) against the same column-level computation.

#### On-disk layout

```
results/rq1/per_attack_metrics/
  index.json
  per_attack_metrics__ch_awgn__fam_cqi_sinr_bias__bl_olla.json
  per_attack_metrics__ch_awgn__fam_cqi_sinr_bias__bl_salad.json
  per_attack_metrics__ch_awgn__fam_oscillatory__bl_olla.json
  ...
```

`index.json` records the release identity (`manifest_sha256`, `short_sha`, `sweep_name`, `schema_version`, `n_scenarios`, `frozen_at`), the bootstrap parameters (`n_resamples`, `ci_level`, `rng_seed`), and a `files` array carrying `{filename, sha256, channel, attack_family, baseline, n_cells}` per emitted file. Sprint 6 (paper figure pipeline) and Sprint 7 (Phase 4 gate runner) pin against this index without re-hashing the cells.

NaN placeholders are emitted with `allow_nan=True` (the JSON default) and downstream consumers must accept JS-style `NaN`. This matches the "no measurement" vs. "no harm" convention established by `deadline_miss_prob`.

---

## 5. Timing and Compute Metrics (RQ5)

A defense that improves BLER but cannot run within scheduler-time constraints is not viable. We instrument:

- **Verifier inference time** per slot
- **PPO actor inference time** per scheduling decision
- **Scheduler decision latency** (end-to-end from CSI report arrival to MCS selection)
- **Memory-transfer overhead** between CPU and GPU
- **CPU utilization** and **GPU utilization**
- **End-to-end slot-level control delay** through the full ZT-LA pipeline

These streams are reported alongside radio KPIs to avoid an "accurate but too slow" defense. Prior LDPC microbenchmarking on compact heterogeneous edge hardware (Barker et al. VTC 2026) shows that GPU acceleration provides substantial PHY compute headroom; the same reasoning applies here.

A defense is considered viable only if its reliability gain fits within the timing and compute envelope implied by SRK / Aerial-style AI-RAN operation.

---

## 6. Per-Research-Question Metric Map

| RQ | Question | Headline metrics |
|---|---|---|
| RQ1 | Attack impact on link adaptation | BLER, outage, MCS / rank stability, OLLA / SALAD convergence |
| RQ2 | Which gNB-observable signals best detect inconsistency | FAR, FRR, ROC, PR, detection delay, calibration error |
| RQ3 | Does ZT-LA bound URLLC tail without excess throughput loss | p95 / p99 deadline miss, BLER target deviation, throughput loss, MCS oscillation |
| RQ4 | RUE under adversarial feedback | RUE_sched, RUE_good, RUE_waste, ΔRUE_good |
| RQ5 | Timing and compute envelope | Verifier latency, PPO latency, scheduler decision latency, GPU utilization |

---

## 7. Implementation Notes

- All metric implementations live in `src/metrics/` and operate on the Wheatley-CSI trace schema (currently v1.3). They are reusable across the Sionna offline harness (`src/harness/offline_runner.py`) and the future SRK online harness (`src/harness/srk_runner.py`).
- The RUE family lives in `src/metrics/rue.py` and exposes `rue_sched(window)`, `rue_good(window)`, `rue_waste(window)`, and `delta_rue_good(honest_window, test_window)`. `RUEParams.boccuzzi_example()` recovers the published ≈ 47% 5G downlink RUE baseline; this is the regression input to gate (a) of `scripts/infra/check_dataset.py`.
- Per-UE Jain fairness (`src/metrics/fairness.py`, Sprint 8) is computed over delivered bits in PF/null multi-UE Tier-A shards and is the empirical input to gate (e). Current 4-UE urban-canyon Tier-A scenarios use a **lockstep tampering convention** (every UE in a multi-UE shard carries the same attack operator) — this models a coordinated cell-wide compromise; the per-UE differentiated tampering axis is reserved for Phase 4+ heterogeneous sweeps.
- Detection metrics (`src/metrics/detection.py`) are a Phase 5 stub. They will integrate with `src/verifier/calibrate.py` for threshold sweeps and report ROC/PR/calibration error per channel × mobility × traffic × unseen-attack-intensity stratum.
- Timing metrics (`src/metrics/timing.py`) are a Phase 7 stub. They will be collected via lightweight per-stage timers; for SRK runs, FlexRIC telemetry is used where available.
