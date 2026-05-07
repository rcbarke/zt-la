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
