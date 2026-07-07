# RL_TRAINING.md -- Phase 7 PPO-ZT-LA Training Summary

Status: Phase 7 CLOSED. Canonical training run: run 3 (experiment
`f372151e5867...`, git `a3fa1bdb`). All quantitative statements below
are TRAINING-TIME metrics on the 64-scenario validation eval pool and
are selection/diagnostic numbers only. Paper-facing (Section V)
numbers come from the Phase 8 stratified evaluation on the untouched
5,568-scenario test partition and are PENDING. Every
evidence-dependent metric is `oracle_mediated: true` (Foresight diff
target).

---

## 1. Setup

| Item | Value |
| --- | --- |
| Dataset | Wheatley-CSI v1, frozen release `57942482e4f4`, schema 1.4 |
| Scenarios | 28,695 total; blocked 5-fold (`pair_group`, 510 blocks) |
| Train pool | 512 scenarios, attack-stratified subsample of the 17,356-scenario train partition (floor 1/family, `sample_seed 0`) |
| Eval pool | 64 scenarios from the val partition (fold 1), block-disjoint from training; every eval covers the FULL pool (see Bug 4) |
| Verifier | Phase-5 `full_fusion` seed 0, `theta_trust = 0.47`, calibration pinned |
| Trainer | PPO-Lagrangian (projected dual ascent, 4 constraints), CPU-only by contract (RQ5-small two-layer MLP; env replay is CPU-bound; byte-equality gated on the CPU stream) |
| Selection | Lexicographic feasibility-first: feasible max-objective, else min total violation; eval every 20 iters, min 200, patience 25, hinge tol 0.01 |
| Wall clock | Canonical two-rung dispatch 5,388 s (~90 min) at ~1.7 s/iter |
| Final configs | `configs/ppo/ppo_zt_la.yaml`, `configs/ppo/reward_weights_full.yaml` |

## 2. Baseline ladder (RQ3)

Six rungs registered; two trained. `direct_mcs_ppo` is permanently
citation-only: LOLLA Table III shows Direct MCS-RL collapsing to 52.7%
BLER under Rayleigh-to-Rician shift while the residual-LUT agent stays
bounded at 27%; adversarial CSI is deliberately induced distribution
shift, so bypassing the LUT is structurally unsafe (see
`PEER_REVIEW.md` anticipated-objection entry).

| Rung | Kind | Trainable | Role |
| --- | --- | --- | --- |
| `nominal_no_defense` | replay | no | Undefended frozen leg |
| `hard_guard` | guard | no | Threshold quarantine floor |
| `sinr_ae_dqn_seed` | dqn_seed | no | Seeding mechanism (non-rung) |
| `direct_mcs_ppo` | ppo | no | Citation-only (LOLLA Table III) |
| `residual_lut_fixed` | ppo | yes | Unbounded residual + frozen duals |
| `full_ppo_zt_la` | ppo | yes | ZT-bounded authority + adaptive duals |

## 3. Run history (train-once discipline: three dispatches, each justified)

**Run 1** (`d9296fa0...`): fixed rung feasible; full rung stopped
infeasible at iter 460 -- `lambda_b` ratcheted 1.09 -> 1.89 at
`lr = 0.01` with violations still decaying when `patience_evals = 10`
fired. Justified retune: dual ascent lost the race to the patience
window.

**Run 2** (`6519b2dc...`): YAML-only retune (`patience_evals` 10 -> 25;
new full-rung leaf `reward_weights_full.yaml` with
`lambda_b_init = 2.0`, dual `lr = 0.05` on all four multipliers;
budgets and term weights unchanged). Full rung again stopped
infeasible with the best point lambda-insensitive -- which exposed
Bug 4 rather than a deeper optimization failure.

**Bug 4** (`docs/dev/HARNESS_BUGS.md`): `n_eval_episodes = 16` rotated
disjoint 16-scenario quarters of the 64-scenario pool through the
persistent cycling eval env, so consecutive eval keys compared
different scenario sets. Selection was biased to the easiest quarter,
genuine improvement on the other quarters never registered, and
patience counted cross-quarter variance as non-improvement. Runs 1-2
best-checkpoint selections are superseded; their within-quarter
diagnostics (lambda-insensitivity, zero false-reject hinge on all 30
evals across all four quarters, constraint decomposition) remain
valid evidence.

**Run 3** (canonical, `f372151e...`): fix applied
(`n_eval_episodes = 64`, every eval covers the full pool). Regression
contract confirmed: both trajectories are smooth single curves with
no period-4 structure, and improvement stars track the previously
trapped monotone decay. Training streams are bit-identical across all
three runs (the fix changed measurement and selection only); run-2
determinism was verified bit-for-bit against run 1 over the shared
prefix.

## 4. Canonical results (training-time, full 64-scenario eval pool)

| Rung | Best iter | Objective | Total violation | Feasible | Stop |
| --- | --- | --- | --- | --- | --- |
| `residual_lut_fixed` | 919 | 0.18826 | 0.0 | yes | early, iter 1420 |
| `full_ppo_zt_la` | 1219 | 0.15957 | 0.21145 | no | early, iter 1720 |

Checkpoints + provenance (full `eval_history` and terminal duals):
`results/checkpoints/ppo_zt_la/<variant>/ppo_zt_la_default__<variant>__seed0.{pt,provenance.json}`.
Superseded run-2 artifacts archived at
`results/archive/ppo_zt_la_run2_6519b2dc/`. DEF-G2
(`delta_ZT = 0` => byte-identical nominal; MCS always
`LUT(gamma_auth + delta_ZT)`) is machine-attested by the Sprint 7.5
runtime tests and re-attested in Phase 8.

NOTE: run-1/2 headline numbers (e.g. objective 0.292) are
easiest-quarter measurements and are NOT comparable to the full-pool
numbers above; the underlying policies are identical streams.

## 5. Key findings (pending Phase 8 confirmation)

**5.1 Detection-gated feasibility.** The full rung's violation
asymptotes at ~0.211 from iteration ~700 onward while `lambda_b`
climbs 8.5 -> 12.65; combined across runs the floor is flat under
`lambda_b` in [1, 12.7]. The same eval pool is feasible (violation
0.0) under the unbounded-residual rung, so the gap is attributable to
the z_t-gated authority itself. Mechanism: on verifier false
negatives (z ~ 0 on an attacked slot), a 9 dB over-report passes
inside the 12 dB report-authority budget while the policy holds only
4 dB of downward residual; the resulting first-attempt decode
failures are uncorrectable by any policy at any penalty. The
defense's correction capacity is bounded by the verifier's recall --
the closed-loop dependency the paper is about, observed directly in
training dynamics. Phase 8 falsification target: defended BLER/tail
excess should concentrate on verifier false-negative strata.

**5.2 The security tax, honestly measured.** Under full-pool
evaluation the ZT-bounded rung's best objective (0.1596) sits ~15%
below the unbounded rung's (0.1883) AND carries the 0.211 residual
violation floor. Tight authority bounding pays on both axes; what it
buys (bounded worst-case deviation, zero self-inflicted DoS) is
quantified in Phase 8 against the undefended and hard-guard rungs.

**5.3 Zero false rejects.** The false-reject hinge was 0.00000 on all
30 run-2 evals, which jointly cover all four pool quarters and
therefore the full pool. The policy bounds authority with identically
zero denial of service to honest UEs (DEF-G3 pre-signal; the ZT
availability claim). To be re-confirmed from the run-3 provenance
decomposition and Phase-8 honest-leg gates.

**5.4 Floor composition (run-2 quarter-level diagnostic; run-3
full-pool decomposition PENDING).** The stationary-quarter floor was
URLLC-tail dominated (tail hinge 0.0437, fail rate ~5.3% vs
`epsilon_tail = 0.01`) over BLER (0.0263); adversarially hard quarters
added a flat, lambda-insensitive oscillation hinge (~0.15-0.20) --
probing plus trust-score churn forces MCS/rank churn by construction
(`epsilon_osc = 0.1` is a Section III calibration note for probing
defenses). Where oscillation did not bind, BLER was effectively
solved (hinge -> 0.002). Re-run the decomposition script against the
run-3 provenance before any composition ratio enters the paper.

**5.5 Dual runaway past the optimum (expected CMDP behavior).** After
the iteration-1219 best, `lambda_b` continued ratcheting on the
irreducible constraint and the objective degraded slightly
(0.1596 -> 0.153) with violation drifting up -- over-penalization
without feasibility gain. `lambda_max = 100` anti-windup bounds the
drift and feasibility-first selection captured the pre-drift optimum;
noted so the eval-history tail is not misread as instability.

## 6. Selection rationale for Phase 8 inputs

Both run-3 best checkpoints proceed to Phase 8 as-is. Sprint 8.5
gates (DEF-G1..G5) do not predicate on the training-time feasibility
flag; RQ3 is the ladder contrast plus prevention effect, and the full
rung's checkpoint is the sound min-violation incumbent under
full-pool feasibility-first selection.

## 7. Pending (Phase 8)

- Defended RUE + stratified BLER/tail on the test partition (RQ4),
  channel x family x strength x baseline x traffic, paired-bootstrap
  CIs, never pooled; per-vector (CQI/SINR over-report vs RI-inflation)
  defense effectiveness resolves HERE, not from training aggregates.
- Rank-vector watch item: if RI-family strata carry both the
  oscillation excess and residual tail failures, `epsilon_osc` is
  taxing the rank defense specifically (Section III sentence).
- DEF-G1..G5 gating via `validate_defense.sh --mode close-defense`;
  byte-equality re-run at fixed seed.
- False-negative-stratum cross-check of the detection-gated floor
  (Sec. 5.1).
- Run-3 full-pool constraint decomposition (Sec. 5.4).
- Timing/compute envelope (RQ5), reported as compute envelope only;
  live timing deferred to Foresight/ACAR with LOLLA cited for online
  feasibility.
