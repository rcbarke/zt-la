# RL_TRAINING.md -- Phase 7 PPO-ZT-LA Training Summary

Status: Phase 7 CLOSED (training + invariant attestation complete).
All quantitative statements below are TRAINING-TIME metrics on the
64-scenario validation eval pool and are selection/diagnostic numbers
only. Paper-facing (Section V) numbers come from the Phase 8 stratified
evaluation on the untouched 5,568-scenario test partition and are
PENDING. Every evidence-dependent metric here is `oracle_mediated:
true` (Foresight diff target).

---

## 1. Setup

| Item | Value |
| --- | --- |
| Dataset | Wheatley-CSI v1, frozen release `57942482e4f4`, schema 1.4 |
| Scenarios | 28,695 total; blocked 5-fold (`pair_group`, 510 blocks) |
| Train pool | 512 scenarios, attack-stratified subsample of the 17,356-scenario train partition (floor 1/family, `sample_seed 0`) |
| Eval pool | 64 scenarios from the val partition (fold 1), block-disjoint from training |
| Verifier | Phase-5 `full_fusion` seed 0, `theta_trust = 0.47`, calibration pinned |
| Trainer | PPO-Lagrangian (projected dual ascent, 4 constraints), CPU-only, deterministic |
| Selection | Lexicographic feasibility-first: feasible max-objective, else min total violation; eval every 20 iters, min 200, hinge tol 0.01 |
| Hardware | Single workstation; ~1.6 s/iteration; full two-rung dispatch ~35-75 min |
| Final configs | `configs/ppo/ppo_zt_la.yaml` (experiment `6519b2dc84ef...`), git `0dede869` |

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

## 3. Run history (train-once discipline)

Two dispatches total. Run 2 was the single justified retune after run 1
produced `best_feasible: false` on the full rung.

**Run 1** (`d9296fa0e10a...`): `residual_lut_fixed` closed feasible
(early stop iter 540, best 0.23307 @ 339). `full_ppo_zt_la` stopped
infeasible at iter 460: `lambda_b` ratcheted 1.09 -> 1.89 at
`lr = 0.01` with violations still decaying (0.87 -> 0.35 on hard eval
slices) when `patience_evals = 10` fired -- the dual ascent lost the
race to the patience window.

**Run 2 retune** (YAML-only; base `reward_weights.yaml` and the fixed
rung untouched byte-for-byte): `patience_evals` 10 -> 25; new leaf
`reward_weights_full.yaml` for the full rung with `lambda_b_init = 2.0`
(warm start above the run-1 terminal) and dual `lr = 0.05` on all four
multipliers. Constraint budgets and term weights unchanged, so the
constrained objective is identical across runs.

**Determinism check:** run 2 reproduced run 1's fixed-rung eval
trajectory bit-for-bit over the shared prefix (identical objectives,
violations, and improvement stars), diverging only where the longer
patience window let training continue.

## 4. Results (training-time, eval pool)

| Rung | Best iter | Best objective | Feasible | Stop | Iters run |
| --- | --- | --- | --- | --- | --- |
| `residual_lut_fixed` | 1779 | 0.23926 | yes (viol 0.0) | early | 2280 |
| `full_ppo_zt_la` | 99 | 0.29214 | no (viol 0.0686) | early | 600 |

Checkpoints + provenance:
`results/checkpoints/ppo_zt_la/<variant>/ppo_zt_la_default__<variant>__seed0.{pt,provenance.json}`.
Both carry full `eval_history` (per-eval constraint decomposition) and
terminal duals. DEF-G2 (`delta_ZT = 0` => byte-identical nominal;
MCS always `LUT(gamma_auth + delta_ZT)`) is machine-attested by the
Sprint 7.5 runtime tests and re-attested in Phase 8.

## 5. Key finding: detection-gated feasibility (pending Phase 8)

The full rung's residual infeasibility is structural, not an
optimization failure. Evidence:

1. **Lambda-insensitivity.** Quadrupling the BLER dual price
   (`lambda_b` 1.9 -> 7.9 across runs) left matched eval-slice
   violations bit-comparable (e.g. 0.07009 recurring identically);
   the best point never moved past iteration 99 in 500 further
   iterations.
2. **Same pool, feasible under unbounded authority.** The
   `residual_lut_fixed` rung reaches zero violation on the identical
   eval pool. The only structural difference is the z_t-gated
   authority budget, so the feasibility gap is attributable to the
   Zero-Trust bounding itself.
3. **Mechanism.** On verifier false negatives (z ~ 0 on an attacked
   slot), a 9 dB over-report passes inside the 12 dB report-authority
   budget while the policy holds only 4 dB of downward residual: the
   lie wins by ~5 dB and the resulting first-attempt decode failures
   are uncorrectable by any policy at any penalty. The defense's
   correction capacity is bounded by the verifier's recall -- the
   closed-loop dependency the paper is about, observed directly in the
   training dynamics.
4. **Constraint decomposition** (provenance `eval_history`, 30 evals):
   - `false_reject` hinge = 0.00000 on ALL evals. The policy bounds
     authority with identically zero self-inflicted denial of service
     on honest UEs (DEF-G3 pre-signal; the ZT availability claim).
   - The stationary-slice floor (~0.069) is URLLC-tail dominated:
     tail hinge 0.0437 (fail rate ~5.3% vs epsilon_tail = 0.01) +
     BLER hinge 0.0263. The 10x-tighter tail budget binds the
     detection-miss floor before the BLER budget does.
   - Adversarially hard slices add a flat oscillation hinge
     (~0.15-0.20, lambda-insensitive): probing plus trust-score churn
     forces MCS/rank churn by construction; epsilon_osc = 0.1 is a
     Section III calibration note for probing defenses.
   - Where oscillation does not bind, BLER was effectively solved
     (hinge -> 0.002 by iteration 559).

Interpretation for Section V (to be confirmed by Phase 8 stratified
eval): tight ZT authority caps the worst-case damage OF the defense
(zero false rejects, bounded deviation) at the cost of capping its
correction capacity ON missed detections. Feasibility at the stated
(tau, epsilon) budgets is therefore detection-gated. Phase 8
falsification target: defended BLER/tail excess should concentrate on
verifier false-negative strata.

## 6. Selection rationale for Phase 8 inputs

Both best checkpoints proceed to Phase 8 as-is. Sprint 8.5 gates
(DEF-G1..G5) do not predicate on the training-time feasibility flag;
RQ3 is the ladder contrast plus prevention effect. The full rung's
best point (iter 99) is the min-violation incumbent under
feasibility-first selection, with objective 0.292 -- above the fixed
rung's 0.239 -- and zero false rejects.

## 7. Pending (Phase 8)

- Defended RUE + stratified BLER/tail on the test partition (RQ4),
  channel x family x strength x baseline x traffic, paired-bootstrap
  CIs, never pooled.
- DEF-G1..G5 gating via `validate_defense.sh --mode close-defense`;
  byte-equality re-run at fixed seed.
- False-negative-stratum cross-check of the detection-gated floor
  (Sec. 5 above).
- Timing/compute envelope (RQ5), reported as compute envelope only;
  live timing deferred to Foresight/ACAR with LOLLA cited for online
  feasibility.
