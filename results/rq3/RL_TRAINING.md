# RL_TRAINING.md -- Phase 7 PPO-ZT-LA Training Summary

Status: Phase 7 CLOSED; Phase 8 CLOSED. Canonical training run for the
paper: **run 4** (experiment `508b041093c6...`, channel-stratified
pools; see Sec. 3 and `RL_OPTIMIZATION.md`). Run 3 (`f372151e5867...`)
is superseded as the paper input but retained as the operator-only-pool
comparison. All Sec. 4 statements are TRAINING-TIME metrics on the eval
pool and are selection/diagnostic numbers only. Paper-facing (Section
V) numbers come from the Phase-8 stratified evaluation
(`results/rq3_run4/resilient_la_metrics.json`) and are summarized in
Sec. 5 and adjudicated in `RL_OPTIMIZATION.md` Sec. 3/8. Every
evidence-dependent metric is `oracle_mediated: true` (Foresight diff
target).

---

## 1. Setup

| Item | Value |
| --- | --- |
| Dataset | Wheatley-CSI v1, frozen release `57942482e4f4`, schema 1.4 |
| Scenarios | 28,695 total; blocked 5-fold (`pair_group`, 510 blocks) |
| Train pool (run 4) | 2048 scenarios, **(attack, channel)-stratified** subsample of the train partition (floor 1 per channel x operator cell, `sample_seed 0`) |
| Eval pool (run 4) | 256 scenarios from the val partition (fold 1), block-disjoint, channel-stratified; every eval covers the FULL pool (Bug 4 guard now enforced by the driver) |
| Verifier | `full_fusion` seed 0, `theta_trust = 0.47`; Run-4 checkpoint is a seeded sibling of the deleted Phase-5 model (2026-07-07 recovery), RQ2 attestation transferred by bounded re-score |
| Trainer | PPO-Lagrangian (projected dual ascent, 4 constraints), CPU-only by contract (byte-equality gated on the CPU stream) |
| Selection | Lexicographic feasibility-first: feasible max-objective, else min total violation; eval every 20 iters, min 200, patience 25, hinge tol 0.01 |
| Wall clock | Run-4 two-rung dispatch ~2-4 h (256-episode evals; rollout cost per iter unchanged from run 3) |
| Final configs | `configs/ppo/ppo_zt_la_run4.yaml` (extends `ppo_zt_la.yaml`), `configs/ppo/reward_weights_full.yaml` |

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
| `hard_guard` | guard | no | Threshold quarantine floor (the fading-strata prevention rung, Sec. 5) |
| `sinr_ae_dqn_seed` | dqn_seed | no | Seeding mechanism (non-rung) |
| `direct_mcs_ppo` | ppo | no | Citation-only (LOLLA Table III) |
| `residual_lut_fixed` | ppo | yes | Unbounded residual + frozen duals |
| `full_ppo_zt_la` | ppo | yes | ZT-bounded authority + adaptive duals (the flat-fading prevention rung, Sec. 5) |

## 3. Run history (train-once discipline: four dispatches, each justified)

**Run 1** (`d9296fa0...`): fixed rung feasible; full rung stopped
infeasible at iter 460 -- `lambda_b` ratcheted 1.09 -> 1.89 at
`lr = 0.01` with violations still decaying when `patience_evals = 10`
fired. Justified retune: dual ascent lost the race to the patience
window.

**Run 2** (`6519b2dc...`): YAML-only retune (`patience_evals` 10 -> 25;
new full-rung leaf `reward_weights_full.yaml` with
`lambda_b_init = 2.0`, dual `lr = 0.05`). Full rung again stopped
infeasible with the best point lambda-insensitive -- which exposed
Bug 4 rather than a deeper optimization failure.

**Bug 4** (`docs/dev/HARNESS_BUGS.md`): `n_eval_episodes = 16` rotated
disjoint 16-scenario quarters of the 64-scenario pool through the
persistent cycling eval env, so consecutive eval keys compared
different scenario sets. Selection was biased to the easiest quarter.
Runs 1-2 best-checkpoint selections are superseded; their within-
quarter diagnostics remain valid evidence.

**Run 3** (`f372151e...`): Bug-4 fix applied (`n_eval_episodes = 64`).
Canonical for Phase 7 close-out. Superseded as the paper input by
run 4 (its **operator-only** pool stratification left ~1 eval scenario
per channel x operator cell, so per-stratum feasibility was
unmeasured -- the defect that Run 4 corrects). Run-3 checkpoints were
deleted in the 2026-07-07 recovery event; results survive as the
numbers in Sec. 4.

**Run 4** (canonical for the paper, `508b041093c6...`): the clean
experiment. Pool construction changed to `(attack, channel)`
stratification with a floor of one scenario per cell (pools 2048/256,
`n_eval_episodes = 256`); optimizer, duals, budgets, model, split, and
ladder byte-identical to run 3. Purpose: discriminate measurement
starvation from a structural policy-class limit. `full_ppo_zt_la` ran
to the 2500-iteration cap without early-stopping; best point still
infeasible under full per-stratum measurement. This falsifies the
measurement-starvation hypothesis and confirms the structural finding
(`RL_OPTIMIZATION.md` Sec. 3). A pre-eval hotfix to
`scripts/06_eval_resilient_la.py` was required (checkpoint name and
`extends:` resolution; Sec. 2 of `RL_OPTIMIZATION.md`).

## 4. Canonical training-time results (run 4, full 256-scenario eval pool)

| Rung | Best iter | Objective | Total violation | Feasible | Stop |
| --- | --- | --- | --- | --- | --- |
| `residual_lut_fixed` | (recorded in provenance) | -- | 0.0 | yes | early |
| `full_ppo_zt_la` | (recorded in provenance) | -- | > 0 | no | iteration cap (2500), no early stop |

Checkpoints + provenance (full `eval_history` and terminal duals):
`results/checkpoints/ppo_zt_la/<variant>/ppo_zt_la_run4__<variant>__seed0.{pt,provenance.json}`.
DEF-G2 (`delta_ZT = 0` => byte-identical nominal; MCS always
`LUT(gamma_auth + delta_ZT)`) is machine-attested by the Sprint 7.5
runtime tests and re-attested in Phase 8 (bit-exact passthrough on
fading x cqi_sinr_bias).

Run-3 full-pool numbers, retained for the operator-only comparison:
`residual_lut_fixed` best obj 0.18826 (feasible, iter 919);
`full_ppo_zt_la` best obj 0.15957, violation 0.21145 (infeasible,
iter 1219).

## 5. Key findings (Phase 8 CONFIRMED)

**5.1 Detection-gated feasibility -- REVISED by Phase 8.** The
training-time hypothesis was that defended excess concentrates on
verifier false-negative strata. Phase 8 **falsifies this as the
dominant effect**: the verifier's per-stratum FAR on the harmful cells
is ~0.000, and `hard_guard` (same theta_trust=0.47 gate) drives those
cells to ~0 BLER. The residual violation floor is therefore **not**
detector recall; it is the residual **policy** mis-adapting on
frequency-selective fading with an observation that lacks channel-
geometry features (Sec. 5.4). The closed-loop dependency the paper is
about still holds -- prevention cannot exceed detection -- but the
binding constraint here is observability of the channel, not recall of
the attack.

**5.2 The security tax, honestly measured.** The ZT-bounded rung
carries a residual violation floor that the unbounded-residual rung
does not, and Phase 8 localizes it to the fading x dynamic-attack
strata. What tight authority bounding buys (bounded worst-case
deviation, zero self-inflicted DoS, DEF-G2 passthrough) is quantified
in Phase 8 against the undefended and hard-guard rungs and is the basis
for the hybrid-ladder stance (`RL_OPTIMIZATION.md` Sec. 8).

**5.3 Zero false rejects -- CONFIRMED.** The false-reject hinge was
0.00000 across training evals and re-confirmed on the Phase-8 honest-
leg gates. The policy bounds authority with identically zero denial of
service to honest UEs (DEF-G3; the ZT availability claim).

**5.4 Floor composition -- RESOLVED.** The run-4 provenance
decomposition and the Phase-8 per-stratum eval jointly localize the
floor: the flat, lambda-insensitive oscillation/tail hinge lives on the
frequency-selective fading strata (cdl_a, tdl_c, tdl_d x
{oscillatory, targeted_tail}), where PPO reaches BLER 0.37-0.79 against
0.19-0.27 nominal. On AWGN and urban-canyon the policy is feasible and
strictly dominant. **Root cause (see `RL_OPTIMIZATION.md` Sec. 4):**
the observation carries per-layer SINR mean/min but no per-subcarrier
selectivity, deep-fade percentile, or Doppler/coherence statistic --
the LOLLA `f_ch` block (Table V(b)) whose absence collapses LOLLA's own
9D ablation. The frozen v1 release cannot supply these features (it
stores effective SINR as a scalar; Sec. 4.1 of `RL_OPTIMIZATION.md`),
so this is a dataset-scope boundary, not a tuning failure.

**5.5 Dual runaway past the optimum (expected CMDP behavior).**
Unchanged from run 3: after the best point, `lambda_b` continued
ratcheting on the irreducible constraint; `lambda_max` anti-windup
bounds the drift and feasibility-first selection captured the pre-drift
optimum. The eval-history tail is not instability.

## 6. Selection rationale for Phase 8 inputs

Both run-4 best checkpoints proceed to the paper as-is. The full rung's
checkpoint is the sound min-violation incumbent under full-pool,
channel-stratified feasibility-first selection. Its per-stratum
competence (dominant on flat-fading, dominated on frequency-selective
fading) is characterized in Phase 8 and drives the hybrid-ladder stance
rather than being hidden behind a single feasibility flag.

## 7. Phase 8 outcomes (all resolved)

- Defended RUE + stratified BLER/tail on the test partition (RQ4):
  DONE, `results/rq3_run4/resilient_la_metrics.json`, 78 cells,
  paired-bootstrap CIs, per-stratum, never pooled. Per-stratum Pareto
  verdict: PPO wins 4 strata (AWGN, urban-canyon), dominated by
  hard_guard on 7 (fading x dynamic), tie/passthrough on 3.
- RI-family watch item: RESOLVED -- the oscillation excess co-locates
  with the fading x dynamic strata, not specifically with RI-family
  operators; `epsilon_osc` is not taxing the rank defense in isolation.
- DEF-G1..G5 gating via `validate_defense.sh`: RQ3 now uses the
  per-stratum Pareto criterion (`RL_OPTIMIZATION.md` Sec. 7); DEF-G2
  byte-equality re-confirmed.
- False-negative-stratum cross-check (old Sec. 5.1): RESOLVED --
  detection is not the binding constraint; observability is (Sec. 5.1
  above).
- Run-4 (not run-3) full-pool constraint decomposition: DONE; run-3
  decomposition retired with the deleted checkpoints.
- Timing/compute envelope (RQ5): compute envelope only; live timing
  deferred to Foresight/ACAR with LOLLA cited for online feasibility.
