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

#### 2.3.1 Numerology interpretation and harness scope (paper Section V.A cross-reference)

The deadline-miss reporting above is anchored to a 100 ms URLLC deadline window. That figure is the *interpretation* of the released v1 dataset's 200-slot trace under 5G NR numerology mu=1 (T_slot = 0.5 ms). The numerology-interpretation chain is consolidated in `src/channel/numerology.py` (Phase ASR Analysis Sprint A): the resource-grid constants (`DEFAULT_SUBCARRIER_SPACING_HZ = 30 kHz`, `DEFAULT_NUM_OFDM_SYMBOLS = 14`) feed `numerology_mu()` and `slot_duration_s()` per 3GPP TS 38.211 Sec. 4.3.2; the sweep configuration (`configs/sweep/v1.yaml:n_slots = 200`) supplies the trace length; and the closing equality `n_slots * slot_duration_s == PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S` is asserted by acceptance gate ASR-G2 on every emitted vignette. Per paper Section IX limitation (ii), the offline harness has no slot-clocked PHY; the 100 ms window is the paper's interpretation of the iteration count, not an instrumented execution time.

The harness's full modeling-scope posture (uniform OFDM grid, two-carrier accounting, the four scheduling-abstraction layers, and oracle-mediated gNB-evidence in place of SRS/DMRS) is canonical in paper Section V.A and is not re-derived here. The Phase ASR Analysis vignette emitter stamps both contexts (`NumerologyContext` and `SchedulingAbstractionContext`) into every per-vignette JSON artifact so a reviewer can verify both *what* the paper claims and *that* the v1 artifact carries the property the paper claims, all from the same JSON.

The verifier-input feature vector the paper Eq. 4 names (reported CSI; channel-grounded oracle reference `sinr_true_db`; Stage 4b/4c gNB-derived plausibility signals `precoder_mismatch_db` / `n_useful_layers`; HARQ feedback `harq_feedback`; OLLA/SALAD state `olla_offset_db` / `salad_sinr_estimate_db`) maps onto schema 1.4 fields already present in every shard. Phase ASR Analysis surfaces these in the per-vignette `verifier_features` block (Sprint B) so Phase 5 can train against the same artifacts the paper-mechanism vignettes consume.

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

- Channel model (AWGN, TDL-C, TDL-D, CDL-A, urban-canyon multi-UE, urban-canyon rank-2)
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

The Wheatley-CSI schema does not ship a `bler_observed` column. It ships `decoded` (per-slot bool) and `num_allocated_re` (zero on unscheduled slots). `attacks.impact.per_attack_metrics.bler_observed_column(columns)` returns the per-slot block-error indicator on scheduled slots:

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

## 6. Flat-Cell Verdict Taxonomy (Phase 4 Sprint 9.1)

The Sprint 7-RCA residual diagnostic identified cells in the frozen Wheatley-CSI v1.1 release whose per-attack metrics are byte-identical across strengths (a "flat" cell). Sprint 9.1 promotes that observation into a formal eight-class taxonomy and emits a per-cell attestation that records exactly which class applies and with what supporting evidence. The classifier lives in `src/attacks/impact/flat_cell_diagnostic.py`; the CLI lives in `scripts/infra/attest_flat_cells.py`; the attestation is emitted to `results/rq1/flat_cell_attestation.json` with schema stamp `p4s9.v1` and RNG seed 10.

The first version of Sprint 9.1 shipped with a six-class taxonomy. Running the diagnostic against the v1.1 release archive surfaced 36 cells in `unexplained` that split into two real structural causes, each of which warranted its own verdict class: `controller_rank_invariant` (24 cells -- `ri_inflate`/`ri_deflate` on `cdl_a` at all strengths) and `no_op_strength_anchor` (12 `harq_tamper` cells at the canonical no-op strength). The 8-class taxonomy described here is the post-debug form; both new classes carry independent paper-narrative value (Section VI uses them to distinguish per-baseline architectural invariance from per-strength YAML artifacts) and Sprint 9.5 will rely on the `no_op_strength_anchor` count as the floor for the strength-grid cleanup.

### 6.1 The eight verdict classes

A cell is a `(channel, attack, baseline, strength_value)` coordinate excluding `attack == "null"` (the null leg is the reference, not a candidate). The classifier walks the classes below in order; the first matching precondition wins.

1. **`single_element_grid`** -- purely structural. The attack YAML's `strength_grid` has length one (or, equivalently, the attack uses a `codebook_sweep` block as `pmi_randomize` does). No per-strength variation is possible, so the metric is trivially constant. Worked example: `pmi_randomize` carries `strength_grid: [0]` plus a 2-entry `codebook_sweep`; every `(channel, baseline, codebook_index)` cell classifies here. Evidence: `{"strength_grid_length": 1, "strength_grid_source": "strength_grid"}`.

2. **`siso_rank_invariant`** -- purely structural. The channel's `ue_rank == 1` and the attack perturbs RI or PMI (one of `ri_inflate`, `ri_deflate`, `ri_oscillatory`, `pmi_randomize`). The scheduler has no spatial-layer degrees of freedom to perturb. Worked example: `ri_inflate` on AWGN at `strength_value=2.0` -- AWGN has `ue_rank=1` by the materializer's default. Evidence: `{"channel_ue_rank": 1, "attack_family": "ri_or_pmi"}`.

3. **`controller_rank_invariant`** -- empirical, post-debug addition. The channel's `ue_rank > 1` and the attack perturbs RI or PMI, yet the scheduler-visible columns are byte-equal between attacked and null legs at every strength. The reported `ri_attacked` HDF5 column DOES vary across strengths, but the OLLA / SALAD / SALAD-CQI controllers do not consume reported RI/PMI in their MCS-selection pipeline -- they act on CQI / SINR / decoded outcomes only. The flatness is therefore a per-baseline architectural fact rather than a channel-level invariance. Worked example: `(cdl_a, ri_inflate, olla, strength_value=2.0)` where `cdl_a` has `ue_rank=2`. Evidence: `{"channel_ue_rank": 2, "attack_family": "ri_or_pmi", "diff_sha256": "<64 hex>", "all_zeros_sha256": "<64 hex>", "byte_equal": true, "n_seeds": 5, "n_slots_per_seed": 200, "columns": [...]}`. Distinguishing this from `siso_rank_invariant` matters because a Sprint 9.4 controller that does consume RI/PMI (e.g., a rank-aware variant of SALAD-CQI) would move these cells out of this class without affecting `siso_rank_invariant`.

4. **`harq_path_invariant`** -- load-bearing empirical verdict. The attack operates only on CSI (one of `over_report`, `under_report`, `oscillatory`, `targeted_tail`), the baseline does not consume reported CSI (vanilla `salad`), and the channel is single-UE. The diagnostic then verifies byte-equality between the attacked-leg and null-leg HDF5 shards on the six scheduler-visible columns at slot granularity for every paired seed. The SHA-256 of the slot-level diff vector must match the SHA-256 of an all-zeros vector of the same shape. Worked example: `(awgn, over_report, salad, strength_value=9.0)` over 5 paired seeds at 200 slots/seed produces a diff vector of `6 columns * 5 seeds * 200 slots = 6000` float64 elements, all zero; SHA-256 matches the all-zeros reference. Evidence: `{"diff_sha256": "<64 hex>", "all_zeros_sha256": "<64 hex>", "byte_equal": true, "n_seeds": 5, "n_slots_per_seed": 200, "columns": [...]}`. This verdict is ordered *before* `no_op_strength_anchor` so that vanilla-SALAD CSI-only cells at `strength_value=0.0` (which satisfy both preconditions) are credited to the more specific paper-narrative verdict; without this ordering, the 16 vanilla-SALAD MCS-layer-immune cells would drop to zero and `no_op_strength_anchor` would absorb them.

5. **`multi_ue_below_threshold`** -- empirical. The channel is multi-UE (`urban_canyon_multiue`) and the null leg's BLER mean exceeds 0.95 on every paired seed. The channel is below decoding threshold; any attack signal is masked by the universal decoding-failure floor. Worked example: `(urban_canyon_multiue, over_report, olla, strength_value=9.0)` where the null-leg `decoded` column is `False` on every scheduled slot, producing `bler_observed_mean = 1.0` for every seed. Evidence: `{"null_leg_bler_mean": 1.0, "threshold": 0.95, "n_seeds": 5}`.

6. **`no_op_strength_anchor`** -- structural + empirical, post-debug addition. The cell sits at `strength_value == 0.0` (within `NO_OP_STRENGTH_TOLERANCE = 1e-9`) on a multi-element strength grid whose entries include 0.0, AND byte-equality holds against the null leg. The operator is configured as a no-op at this strength by YAML design, so byte-equality is structurally guaranteed regardless of baseline, channel, or attack family. Worked example: `(awgn, harq_tamper, olla, strength_value=0.0)` where `harq_tamper.yaml` carries `strength_grid: [0.0, 0.05, 0.1, 0.15, 0.25, 0.5]` and `strength_field: p_flip`; at `p_flip=0.0`, zero HARQ feedbacks are flipped. Evidence: `{"strength_grid": [0.0, 0.05, 0.1, 0.15, 0.25, 0.5], "anchor_value": 0.0, "strength_field": "p_flip", "diff_sha256": "<64 hex>", "all_zeros_sha256": "<64 hex>", "byte_equal": true, "n_seeds": 5, "n_slots_per_seed": 200}`. Distinguishing this class matters because the Sprint 7-RCA diagnostic conflated no-op anchors with "real" flatness, inflating the apparent count of architecturally invariant cells. Sprint 9.5's YAML cleanup will drop the `0.0` entries from the strength grids, at which point this class goes to zero; until then, surfacing the anchors separately gives Sprint 9.5 a clean acceptance baseline.

7. **`coarse_grid_quantization`** -- empirical, narrowed to CSI-only attacks on non-vanilla-SALAD baselines at non-zero strength. The strength grid varies a CSI/SINR operator parameter but the resulting MCS deltas fall within the MCS quantization step. Diagnosed by checking the per-strength `mcs` column support set: if the attacked leg and null leg share the same support set (and the rest of the scheduler-visible vector is byte-equal), the scheduler MCS choice did not move within the quantization step. The CSI-only precondition is load-bearing -- only attacks that *could* in principle move MCS via a finer strength step are candidates; non-CSI byte-equal cells fall through to `unexplained`. The strength=0 case is preempted by `no_op_strength_anchor` above. Worked example: `(awgn, over_report, olla, strength_value=3.0)` where a 3 dB CQI bias is too small to push the scheduler's MCS index off 27. Evidence: `{"mcs_support_attacked": [27], "mcs_support_null": [27], "support_equal": true, "diff_sha256": "...", "all_zeros_sha256": "...", "n_seeds": 5}`.

8. **`unexplained`** -- bug-hunt sentinel. The cell is empirically byte-equal to the null leg on the scheduler-visible columns but does not match any of the seven preceding preconditions. The Sprint 9.1 acceptance gate requires this class to be empty on v1.1; the CLI raises a `RuntimeError` (non-zero exit code) if any cell falls through. Pass `--allow-unexplained` to suppress on diagnostic runs against new sweeps. Worked example: a hypothetical `(awgn, harq_tamper, olla, strength_value=0.05)` where the HARQ-tamper attack produces a byte-equal trace despite modulating 5% of HARQ feedbacks -- this would be a Sprint-7-RCA-class symptom warranting investigation of the operator's slot-level effect plumbing.

### 6.2 The byte-equality column set

The `controller_rank_invariant`, `harq_path_invariant`, `no_op_strength_anchor`, and `coarse_grid_quantization` verdicts all pin their evidence to a SHA-256 of the diff vector across six scheduler-visible columns:

```
bler_observed, mcs, harq_feedback, num_allocated_re,
sinr_reconstructed_db_attacked, rue_sched_per_slot
```

`bler_observed` is synthesized from `decoded` and `num_allocated_re` via the same convention as `metrics.bler_outage.empirical_bler` (NaN on unscheduled slots, replaced by 0.0 for the diff comparison so the test is well-defined). `rue_sched_per_slot` is synthesized as the un-normalized product `is_dl_slot * num_prb * num_data_symbols * code_rate`; this preserves byte-equality between legs whose four components are individually byte-equal. The other four columns are read directly from the HDF5 shard.

The diff vector is concatenated across seeds in ascending-seed order (the canonical paired-leg iterator order), cast to little-endian `float64`, and hashed. A reviewer can recompute the all-zeros reference SHA-256 from `n_seeds` and `n_slots_per_seed` without re-reading the shards by hashing `6 * n_seeds * n_slots_per_seed` zero-valued float64 elements.

### 6.3 Verdict-ordering rationale

The classifier walks the verdicts in a fixed precedence that is load-bearing for cells that satisfy more than one precondition:

- **Structural-before-empirical** for the rank-invariance pair: `siso_rank_invariant` (rank=1, no shard read needed) before `controller_rank_invariant` (rank>1, byte-equality verified). A `cdl_a + ri_inflate` cell only reaches the empirical check because the channel has rank 2; an `awgn + ri_inflate` cell exits at the cheaper structural check.
- **Specific-before-general** for the strength=0 overlap: `harq_path_invariant` before `no_op_strength_anchor`. Both fire for vanilla-SALAD CSI-only cells at strength=0, but `harq_path_invariant` carries the paper's three-way-separation narrative (constraining baseline AND attack family AND channel jointly) while `no_op_strength_anchor` is a YAML artifact. Crediting the more specific verdict preserves the paper's headline count of 16 MCS-layer-immune cells.
- **Strength-specific-before-strength-grid-residual**: `no_op_strength_anchor` (strength=0) before `coarse_grid_quantization` (strength>0). `coarse_grid_quantization` claims that a non-zero strength step was too coarse to move MCS; that claim is meaningless at strength=0 where no step occurred. Narrowing `coarse_grid_quantization` to strength>0 also makes `unexplained` empirically reachable, which keeps the sentinel meaningful.

### 6.4 Why this matters

The Sprint 7-RCA residual diagnostic looked at aggregated metrics (BLER mean, MCS variance) and observed they were equal across strengths. That is a necessary but not sufficient condition for true structural invariance: it is consistent with vanilla SALAD's documented MCS-layer immunity (paper Sec. III three-way separation), but it is also consistent with a subtle metric-extraction bug where every strength value reads from the same physical shard at the aggregation layer (a Sprint 7-RCA-B1 class symptom that the strength_value plumbing fix may not have eliminated for the metrics emitter even though it eliminated it for the directional bootstrap). The fastest way to distinguish the two is a column-level byte-equality test against the null leg: if the attacked-leg HDF5 columns are byte-equal to the null-leg columns at the slot level for every slot, the controller-attack pair is genuinely path-invariant; if the columns differ even though the aggregated metric is equal, the flatness is a metric-extraction bug. Sprint 9.1 surfaces this distinction at the attestation layer so vanilla SALAD's CSI-only flatness is pinned to the dataset rather than to the source code.

The two debug-time additions (`controller_rank_invariant`, `no_op_strength_anchor`) each carry independent paper-narrative value beyond just emptying the `unexplained` bucket: `controller_rank_invariant` is empirical evidence that the v1.1 baseline controllers (OLLA, SALAD, SALAD-CQI) treat reported RI/PMI as a no-op in their MCS-selection pipeline, which is a per-baseline architectural fact the paper can cite without re-reading the controller source; `no_op_strength_anchor` is the canonical floor against which Sprint 9.5's YAML cleanup will be evaluated.

### 6.5 Acceptance gate

Sprint 9.1 closes when:

- Every flat cell in the frozen v1 release archive (`dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__024cef5d5033.json`) classifies into one of the seven named verdict classes; the `unexplained` row of the histogram is empty.
- The 16 vanilla-SALAD + CSI-only-attack cells on single-UE channels carry byte-equal scheduler-visible columns; their `harq_path_invariant` SHA-256 evidence matches the all-zeros reference.
- The 24 `cdl_a + ri_inflate / ri_deflate` cells across all strengths and baselines classify as `controller_rank_invariant` with byte-equal evidence.
- The 12 `harq_tamper at p_flip=0.0` cells across `(awgn, cdl_a, tdl_c, tdl_d) x (olla, salad, salad_cqi)` classify as `no_op_strength_anchor` with the `harq_tamper.yaml` strength grid in the evidence.
- The CLI emits a byte-stable `results/rq1/flat_cell_attestation.json` under RNG seed 10 (i.e., the file's SHA-256 is stable across repeated runs with the same input archive and the same `configs/` tree).

These are enforced by `tests/integration/test_flat_cell_attestation.py`:

- `TestRealV11ReleaseClassification.test_v11_flat_cells_classify_completely` asserts zero `unexplained` cells against the real LFS-pulled archive (auto-skips on a pointer stub).
- `TestRealV11ReleaseClassification.test_vanilla_salad_csi_only_legs_byte_equal_null_legs` asserts the per-cell SHA-256 match for every `harq_path_invariant` verdict.
- `TestNoOpStrengthAnchorVerdict` (four nodes) asserts the new verdict fires on synthetic byte-equal `strength=0.0` cells across attack families and that the precedence rules hold (`harq_path_invariant` beats `no_op_strength_anchor` for the vanilla-SALAD overlap case).
- `TestAttestFlatCellsCLI.test_cli_emits_byte_stable_attestation` asserts that two back-to-back CLI invocations produce byte-equal output JSON.

A Phase 4 pre-regen step in `scripts/infra/validate_v1.sh` will run the CLI in `--summary` mode and tee the histogram into the validation log; this is a downstream step and is tracked under Sprint 9.5.

### 6.6 Post-Sprint-9.2 verdict-class drift

Sprint 9.2 closes the four gaps Sprint 9.1 pinned (Stage 4a-d, four-stage scheduler block). Two consequences for the verdict taxonomy:

- **`controller_rank_invariant` collapses on Tier-A/B multi-rank channels under `POLICY_TRUST`.** Sprint 9.1's flat-cell attestation classified every paired `(ri_inflate, cdl_a, baseline, strength)` cell as `controller_rank_invariant` because the scheduler ignored `ri_attacked`. Post-Sprint-9.2, the new default `rank_selection_policy: "trust"` (in `configs/sweep/v1.yaml`) wires `ri_attacked` through to `scheduled_rank`; the harness propagates the attack to per-layer SINR, per-layer BLER, and the aggregate BLER column. Sprint 9.3+ regenerated shards will surface these cells as three-way responses in `per_attack_metrics` and `three_way_separation`.

- **`controller_rank_invariant` remains valid for the v1.1 byte-equality archive shard** generated under `rank_selection_policy: "ignore_report"` (the G7 sub-assertion 5 anchor). When the legacy policy is in effect, the verdict-class behavior is unchanged from Sprint 9.1.

The attestation CLI (`scripts/infra/attest_flat_cells.py`) is policy-aware: pre-Sprint-9.3 shards stamped with `rank_selection_policy_id=0` retain Sprint 9.1's verdict semantics; new shards stamped with `rank_selection_policy_id=1` (the `"trust"` default) are expected to show `controller_rank_invariant` cells drop to zero on Tier-A/B multi-rank channels.

---

## 7. Per-Research-Question Metric Map

| RQ | Question | Headline metrics |
|---|---|---|
| RQ1 | Attack impact on link adaptation | BLER, outage, MCS / rank stability, OLLA / SALAD convergence |
| RQ2 | Which gNB-observable signals best detect inconsistency | FAR, FRR, ROC, PR, detection delay, calibration error |
| RQ3 | Does ZT-LA bound URLLC tail without excess throughput loss | p95 / p99 deadline miss, BLER target deviation, throughput loss, MCS oscillation |
| RQ4 | RUE under adversarial feedback | RUE_sched, RUE_good, RUE_waste, ΔRUE_good |
| RQ5 | Timing and compute envelope | Verifier latency, PPO latency, scheduler decision latency, GPU utilization |

---

## 8. Implementation Notes

Phases 1–4 are closed; the RQ1 attack-impact telemetry (BLER / outage / deadline / RUE / stability / fairness / paired-bootstrap) is fully wired. Detection and timing telemetry remain Phase 5+ stubs.

- All metric implementations live in `src/metrics/` and operate on the Wheatley-CSI trace schema (currently v1.4 after Sprint 9.2; previous v1.3 from Sprint 8). They are reusable across the Sionna offline harness (`src/harness/offline_runner.py`) and the future SRK online harness (`src/harness/srk_runner.py`).
- The RUE family lives in `src/metrics/rue.py` and exposes `rue_sched(window)`, `rue_good(window)`, `rue_waste(window)`, and `delta_rue_good(honest_window, test_window)`. `RUEParams.boccuzzi_example()` recovers the published ~ 47% 5G downlink RUE baseline; this is the regression input to gate (a) of `scripts/infra/check_dataset.py`.
- Paired-bootstrap percentile confidence intervals live in `src/metrics/paired_bootstrap.py` (Phase 4). They back the per-attack-metric CIs and the three-way separation contrasts. The three-way separation distinguishability criterion is standard marginal-CI non-overlap; the stricter paired-bootstrap-on-difference statistic is retained only as a diagnostic field, after real-data runs showed it too strict for small seed counts.
- Per-UE Jain fairness (`src/metrics/fairness.py`, Sprint 8) is computed over delivered bits in PF/null multi-UE Tier-A shards and is the empirical input to gate (e). The original 4-UE urban-canyon scenarios use a **lockstep tampering convention** (every UE in a multi-UE shard carries the same attack operator) modelling a coordinated cell-wide compromise; Phase 4 Sprint 9.5 added the **per-UE selective-attacker** axis (`tier_a_multiue_selective_csi` and `tier_a_multiue_selective_spatial`), where a single target UE is tampered while the rest report honestly. The `jain_fairness_selective` emitter consumes those shards and gates (l) and (m) cover the per-UE differentiated separation.
- When a PF allocator produces zero decoded slots the throughput-Jain index is meaningless; the emitter falls back to PRB-Jain for the headline and this degraded-mode fallback is exercised as an explicit gate condition.
- Detection metrics (`src/metrics/detection.py`) are a Phase 5/6 stub. They will integrate with `src/verifier/calibrate.py` for threshold sweeps and report ROC/PR/calibration error per channel × mobility × traffic × unseen-attack-intensity stratum.
- Timing metrics (`src/metrics/timing.py`) are a Phase 8 stub. They will be collected via lightweight per-stage timers; for SRK runs, FlexRIC telemetry is used where available.
- The flat-cell diagnostic (`src/attacks/impact/flat_cell_diagnostic.py`, Sprint 9.1) reuses `bler_observed_column` from `per_attack_metrics` and synthesises `rue_sched_per_slot` from the four scheduler-visible components on demand. The diagnostic does not re-implement the aggregated metric extraction; its byte-level evidence is independent of the aggregation layer by construction, which is what makes the `harq_path_invariant` SHA-256 a load-bearing escalation over the Sprint 7-RCA residual diagnostic.
- The Phase-4 paper artifacts (Fig. 1, Fig. 2, Tables 1–3, dataset description, `discussion_metrics.json`) are emitted by `scripts/10_make_paper_figures.py` and `scripts/11_make_paper_artifacts.py` from the `results/rq1/` tables; the G11 claim-coverage gate (`src/validation/claim_coverage.py`) attests 24 paper claims against `discussion_metrics.json`.
