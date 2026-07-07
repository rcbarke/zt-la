# Bug 4: PPO Eval-Selection Quarter Rotation (Incomparable Eval Keys)

## Symptom

Phase 7 `full_ppo_zt_la` training (runs 1 and 2, experiment hashes
`d9296fa0...` / `6519b2dc...`) showed a strict period-4 pattern in the
eval history: objectives and violations cycled through four
near-stationary value groups (e.g. total violation 0.070 / 0.46 /
0.52 / 0.11 recurring every four evals), the best checkpoint pinned at
iteration 99 for the remainder of the run, and early stop fired
("no eval improvement for 25 evals") at iteration 600 while the
per-quarter BLER hinge was still decaying monotonically on three of
the four value groups (0.156 -> 0.131 and 0.260 -> 0.227 across the
run). Quadrupling the BLER dual price across runs left the selected
best untouched, which initially masked the selection defect as a
constrained-optimization plateau.

## Root Cause: Eval Covers a Rotating Quarter of the Pool

`_evaluate_policy` runs `early_stop.n_eval_episodes = 16` episodes on
a PERSISTENT eval env with `EpisodeConfig.cycle_scenarios = true` over
a 64-scenario eval pool. Each eval therefore consumes the next 16
scenarios of the cycle: consecutive evals score DISJOINT quarters of
the pool (64 / 16 = 4, matching the observed period). Three compounding
consequences:

1. Consecutive eval selection keys compare different scenario sets,
   not different policies.
2. Feasibility-first selection is biased to the easiest quarter: the
   min-violation incumbent can only be displaced by beating that
   quarter's numbers, so genuine improvement on the other quarters
   never registers as improvement.
3. `patience_evals` counts cross-quarter variance as "no improvement"
   and can terminate a still-improving run; the restored best is then
   early-training behavior on 3/4 of the pool.

The fixed-duals rung shares the confound (quarter-biased incumbent)
with milder consequences, since all its quarters were feasible.

## Fix

`configs/ppo/ppo_zt_la.yaml`: `early_stop.n_eval_episodes: 16 -> 64`
(== eval pool size), so every eval covers the full pool exactly once
and all eval keys are comparable. YAML-only; new experiment hash; both
trainable rungs re-dispatched (run 3) so the canonical ladder carries
a uniform hash and sound selection. Eval cost rises 4x on a 1-in-20
iteration cadence (~+20-35% wall clock).

## Regression Contract

- Config pins `n_eval_episodes == n_eval_pool` (64 == 64) with an
  explanatory comment at the knob.
- Proposed hardening (Sprint 8.x, with tests): driver-level assertion
  in `scripts/05_train_ppo_zt_la.py` that `n_eval_episodes` equals the
  resolved eval-pool size (or divides it with an explicit
  `eval_covers_full_pool: false` opt-out), so a pool/episode mismatch
  fails loudly at dispatch instead of silently rotating quarters.
- Post-fix validation: run-3 eval history must show single-group
  (non-periodic) objective/violation trajectories, and the improvement
  stars must track the monotone hinge decay previously visible only
  within quarters.

## Impact on Prior Results

Runs 1-2 remain valid as diagnostic evidence (lambda-insensitivity of
the violation floors, zero false-reject hinge on every eval, and the
detection-gated feasibility mechanism are all within-quarter or
cross-run observations unaffected by the confound). The run-1/run-2
BEST-CHECKPOINT SELECTIONS are superseded by run 3 and must not feed
Phase 8. RL_TRAINING.md is refreshed against run 3.
