# RL_OPTIMIZATION.md -- Phase 8: PPO-ZT-LA Run 4 and the fading-observability boundary

Status: CLOSED. Run 4 dispatched, evaluated, and adjudicated. The
pre-registered outcome tree resolves to **(C): structural**. The
Closing-the-Loop stance is Path A (hybrid ladder; see Sec. 8). No
further RL training is planned for the v1 submission; the residual
limitation is a documented dataset-scope boundary, not an open tuning
problem.

Companion documents: `RL_TRAINING.md` (Runs 1-4 training record),
`OFFLINE_DEFENSE.md` (sprint gates, Sec. 12 stance), `PEER_REVIEW.md`
(anticipated-objection entries), `FORESIGHT_ACAR_ONLINE.md` (the v2
feature vector that lifts this boundary). Evidence:
`results/rq3_run4/resilient_la_metrics.json` (78 cells x paired
seeds), `results/rq2/detection_metrics.json`, Phase-6 RQ2 gates.

---

## 1. The Phase-8 finding (Sprint 8.1) and what Run 4 tested

Sprint 8.1 replayed the frozen test partition through three
controllers under adversarial CSI at 9 dB. Aggregated per (channel,
family), BLER / RUEgood:

| Stratum | nominal | hard_guard | full_ppo_zt_la |
| --- | --- | --- | --- |
| awgn x cqi_sinr_bias | 0.11 / 0.36 | 0.00 / 0.22 | 0.00 / **0.43** |
| awgn x oscillatory | 0.24 / 0.26 | 0.09 / 0.26 | 0.00 / **0.37** |
| awgn x targeted_tail | 0.19 / 0.30 | 0.02 / 0.31 | 0.00 / **0.35** |
| urban_canyon x cqi_sinr_bias | 0.21 / 0.07 | 0.00 / 0.06 | 0.02 / **0.09** |
| cdl_a x oscillatory | 0.27 / 0.17 | 0.11 / 0.20 | **0.64** / 0.08 |
| cdl_a x targeted_tail | 0.24 / 0.19 | 0.06 / 0.22 | **0.79** / 0.05 |
| tdl_c x oscillatory | 0.24 / 0.20 | 0.10 / 0.22 | **0.37** / 0.18 |
| tdl_d x oscillatory | 0.24 / 0.21 | 0.10 / 0.22 | **0.37** / 0.18 |

PPO strictly dominates both baselines on AWGN and urban-canyon (lower
BLER than nominal AND higher goodput than quarantine), is inert or
net-harmful on frequency-selective fading, and reaches BLER 0.79 on
cdl_a x targeted_tail against a 0.24 nominal.

Three cross-checks established this as a real policy result, not an
eval artifact: (1) the verifier's per-stratum false-accept rate on the
harmful cells is ~0.000 and `hard_guard` -- the same theta_trust=0.47
gate -- drives those cells to ~0 BLER, so detection is sound; (2)
DEF-G2 passthrough is bit-exact on fading x cqi_sinr_bias
(delta_ZT=0); (3) in the harmful cells MCS variance roughly triples
(~25 -> ~80), i.e. the residual is engaging and thrashing.

Run 4 was designed to discriminate between two explanations of the
Sprint-8.1 collapse: **measurement starvation** (operator-only pool
stratification left ~1 eval scenario per channel x operator cell, so
feasibility-first selection was blind to per-stratum failure -- the
Bug-4 defect class) versus **structural** (the policy class cannot
adapt to frequency-selective fading with the observation it is given).

## 2. Run 4 (Sprint 8.2): the clean experiment

Changes relative to the Run-3 canonical config, pool construction only:

* `subsample_scenarios(channels=...)`: `(attack, channel)` stratum key
  with a floor of one scenario per cell. `channels=None` is
  byte-identical to the pre-Run-4 algorithm (regression-tested against
  an inline legacy oracle), so Run-3 provenance stays reproducible.
* `train_pool.stratify_channels: true`; pools 2048/256 (~4x per-cell
  gradient signal; every stratum now measured at selection time).
* `early_stop.n_eval_episodes: 256` (== eval pool; the driver now
  fail-fasts on any mismatch -- Bug-4 recurrence guard).
* Optimizer, duals, constraint budgets, model, split plan, and ladder
  are byte-identical. Attribution requirement: if Run 4 still fails on
  fading x dynamic strata, the finding belongs to the policy class.

A hotfix to `scripts/06_eval_resilient_la.py` was required before the
eval could run: the driver hard-coded the `ppo_zt_la_default`
experiment name for checkpoint resolution and raw-`yaml.safe_load`-ed
the config without `extends:` resolution (which would have silently
evaluated `full_ppo_zt_la` under the default reward/env surfaces
instead of its pinned ones). Both fixed; the checkpoint stem now
mirrors the trainer contract `{cfg.name}__{variant}__seed0` and the
config loads through `load_ppo_config`.

## 3. Run 4 outcome: (C) structural

`full_ppo_zt_la` ran to the 2500-iteration cap without early-stopping;
its best selected point remained infeasible under full per-stratum
measurement. The per-stratum Pareto verdict on
`results/rq3_run4/resilient_la_metrics.json` (dominance over {nominal,
hard_guard} on the (BLER, p99 deadline-miss, RUEgood) objective):

* **PPO wins (goodput above the quarantine ceiling): 4 strata** --
  awgn x {cqi_sinr_bias, oscillatory, targeted_tail}, urban_canyon x
  cqi_sinr_bias. RUEgood 0.35-0.43 vs 0.22-0.31 hard_guard, at equal
  or better BLER.
* **PPO strictly dominated by hard_guard (must defer): 7 strata** --
  every cdl_a / tdl_c / tdl_d x {oscillatory, targeted_tail} cell,
  plus cdl_a x cqi_sinr_bias.
* **Tie / passthrough: 3 strata** -- fading x cqi_sinr_bias
  (DEF-G2 passthrough), urban_canyon x oscillatory.

The result barely moved from Sprint 8.1 despite quadrupled per-cell
coverage and unblinded selection. This **falsifies the measurement-
starvation hypothesis** and confirms **(C): the failure is structural
to the policy class as observed.** More data, more epochs, and HP
tuning are contraindicated -- the optimizer converged; it was not
starved of iterations, and after Run 4, not starved of per-stratum
signal either.

## 4. Root cause: the observation lacks channel-geometry features, and the frozen release cannot supply them

The mechanism is the LOLLA `f_ch` ablation, reproduced under
adversarial CSI. LOLLA's fading resilience (their Sec. V-E, Table
V(b)) is carried by four channel-statistic features -- mean gain,
per-subcarrier gain **std** (frequency selectivity), low-**percentile**
gain (deep-fade depth), and cross-slot **correlation** (Doppler). Their
own ablation shows the 9D policy without `f_ch` collapses to a
compromise strategy that mis-adapts across channels, while the 13D
policy tracks target on both TDL-A and TDL-D. The H-matrix features
*are* the fading resilience.

`ZTLAEnv._observation` feeds PPO-ZT-LA reported SINR/CQI/RI, a scalar
gNB SINR, scheduled rank, useful layers, precoder mismatch, per-layer
SINR **mean and min**, the trust score, HARQ/BLER, OLLA/SALAD state,
the URLLC flag, and the RUE window. There is **no frequency-
selectivity statistic, no deep-fade percentile, and no Doppler/
coherence feature** anywhere in the vector. On AWGN there is nothing to
see and PPO dominates; on frequency-selective fading the agent cannot
distinguish a deep-fade slot from a flat one, and its bounded residual
pushes MCS the wrong way. This is LOLLA's 9D-collapse row, for the same
reason.

### 4.1 Feasibility of adding the features (Path B): infeasible against frozen v1

The blocker is not Sionna. `src/channel/sionna_models.py` generates the
full 7-D channel frequency response `h_freq` (`[batch, rx, rx_ant, tx,
tx_ant, num_ofdm_symbols, fft_size]`); per-subcarrier SINR exists
explicitly as `_per_re_sinr_lin`. The frequency axis LOLLA's `f_ch`
needs is physically present at generation time.

`compute_effective_sinr_per_slot` (sionna_models.py) then reduces that
tensor with `per_re_sinr.mean(dim=(2, 3))` -- a linear mean over the
OFDM-symbol and subcarrier axes -- to one scalar per slot, which
becomes `sinr_true_db`. The schema-1.4 column registry
(`src/harness/schema.py`, ~30 columns) stores every SINR field as a
scalar `float64`; the only vector column is `per_layer_sinr_db_str`,
which is per **layer** (the rank axis, <=2 elements), not per
**subcarrier**. No per-subcarrier column, no frequency-dispersion
statistic, and no cross-slot-correlation field survives to disk. The
sigma / percentile / correlation LOLLA needs were computed implicitly
and averaged out one line before reaching a record; sigma is not
recoverable from a mean.

Adding the features would therefore require regenerating all 28,695
scenarios (a v2 release), re-freezing the SHA, and re-validating the
suite -- ruled out for this submission. This is not a harness bug: the
scalar-effective-SINR reduction is the **correct** modeling choice for
a scheduler-input-integrity study, because effective SINR is precisely
the scalar that OLLA and SALAD consume. The same correct choice simply
does not carry the inputs a fading-resilient residual controller would
need. That boundary falls exactly on the resource-grid abstraction line
the paper already declares in Sec. IV / Sec. VII.

## 5. Retired items

* RL_TRAINING Sec. 7 "run-3 full-pool constraint decomposition" --
  retired; Run-3 checkpoints were deleted in the 2026-07-07 recovery
  event and the Run-4 provenance decomposition supersedes it.
* Sprint 8.1 pre-fix eval artifacts -- unrecoverable; the surviving
  copies live in `results/archive/rq3_sprint81_run3/` and are the
  citable evidence for the Sec. 1 finding.
* The Run-4 verifier is a seeded sibling of the deleted Phase-5
  checkpoint (CUDA training is not bit-reproducible); the bounded RQ2
  re-score (`04` full_fusion seed 0) is the attestation-transfer
  receipt. theta_trust read back 0.47.

## 6. Acceptance gates (all met)

* Run-4 dry-run: n_train_pool=2048, n_eval_pool=256, per-cell floor
  >= 1 in both pools, n_eval_episodes==256, verifier present, new
  experiment hash `508b041093c6`.
* Sprint 8.2 test suites green (41 new tests: pool stratification,
  driver pool resolution, 06 config/checkpoint resolution), zero
  regressions vs pristine tree, ruff-clean, ASCII-only.
* Per-stratum Pareto verdict computed and recorded (Sec. 3).

## 7. RQ3 gate redefinition (adopted)

`validate_defense.sh` RQ3 adopts the **per-stratum Pareto criterion**:
the reported defended controller in each cell is the non-dominated one
on (BLER, p99, RUEgood). No pooled claim is made across cells whose
per-cell verdicts differ. This replaces any single-number "defended
BLER" gate, which would have averaged a 0.43-RUEgood AWGN win against a
0.79-BLER fading collapse into a meaningless mean.

## 8. The Closing-the-Loop stance (Path A): the hybrid ZT-LA ladder

The defended controller is a **verifier-gated prevention ladder**, not
a single learned policy:

1. Verifier V emits trust score z_t (RQ2: gates green, FAR~0 on hard
   strata). Detection is solved.
2. When z_t < theta_trust: nominal OLLA/SALAD (DEF-G2 passthrough).
3. When z_t >= theta_trust: **bounded prevention**, resolved per the
   per-stratum competence of the two prevention rungs --
   * the learned residual `full_ppo_zt_la` where its observation
     suffices (flat-fading / scalar-SINR-describable channels: AWGN,
     urban-canyon), recovering goodput above the quarantine ceiling
     (RUEgood +0.07 to +0.21 over hard_guard at equal/better BLER);
   * the verifier-gated `hard_guard` under frequency-selective fading,
     where it holds BLER to 0.00-0.11 on every channel and family
     while preserving deliverable goodput.

The scientific claim is therefore **conditional and honest**: a bounded
residual RL policy recovers goodput above quarantine precisely where
its observation space fully describes the channel, and reduces to a
verifier-gated hard guard under frequency-selective fading, where the
observation lacks the channel-geometry features (LOLLA `f_ch`) that
fading adaptation provably requires -- features the frozen v1 release
cannot supply because it stores effective SINR as a scalar (Sec. 4.1).
Quarantine is a first-class rung, not a failure mode: "graceful
degradation includes knowing when to quarantine" is the paper's own
Sec. VI thesis. The verifier's accuracy is what makes the fallback
safe.

This is stronger than an unqualified "RL wins" sweep would have been: a
characterized competence boundary with an identified mechanism, falling
on a declared scope line, is more defensible than a suspiciously clean
result, and it sets up the Foresight follow-on precisely.

## 9. Future work (Foresight) -- see Sec. of FORESIGHT_ACAR_ONLINE.md

The boundary is lifted by giving PPO-ZT-LA the channel-geometry
observability it lacks. Foresight's sensing-assisted feature vector
(delay-Doppler map -> velocity/coherence estimate) is exactly LOLLA's
`f_ch` recovered from uplink DMRS at online time. A v2 Wheatley-CSI
release carrying per-subcarrier SINR **std**, a low **percentile**, and
a cross-slot **correlation** column -- the three axes averaged out at
Sec. 4.1 -- restores Path B as a clean retrain, and the feed-forward
pre-compensation term gamma_ff anticipates the fade the current
reactive residual can only chase. The hybrid ladder's fading rung would
then shift from hard_guard back to a (now-observable) learned residual.
