# `configs/ppo/`

PPO-ZT-LA configuration (Phases 7–8, complete). Every reward / training tuning
knob is a YAML field here -- tuning is a YAML edit, never a code change
(`OFFLINE_DEFENSE.md` mandate). The "train once" discipline holds: every
re-dispatch is justified in `results/rq3/RL_TRAINING.md` and produces a new
experiment hash; the canonical training input for the adjudicated Phase-8
result is Run 4 (`ppo_zt_la_run4.yaml`).

| File | Status | Purpose |
|---|---|---|
| `reward_weights.yaml` | done (Sprint 7.1) | Sec. III Lagrangian reward: `reward:` (alpha_w, alpha_c, tau, window), `action_cost:` (C(a_ZT) pricing; C(nominal)=0 invariant), `duals:` (lambda inits, ascent lrs, constraint targets epsilon_tail / epsilon_fr / epsilon_osc, lambda_max projection). Resolves via `ppo_zt_la.reward.load_reward_weights` with the same `extends:` deep-merge + unknown-section rejection contract as the verifier configs. |
| `ppo_zt_la.yaml` | done (Sprint 7.4) | Full trainer surface: `model:` (Sprint 7.3 actor-critic; `obs_dim` / `init_seed` trainer-injected and rejected in YAML), `ppo:` (PPO-Lagrangian knobs incl. LOLLA LR floor `lr_floor_frac`, entropy bonus, `checkpoint_every` resume cadence), `early_stop:` (feasibility-first deterministic-eval selection), `split:` (verifier-identical blocked K-fold), `train_pool:` (stratified subsample budgets), and the `ladder:` Phase-8 six-rung registry (trainable rungs pin their own env / reward YAMLs; `direct_mcs_ppo` is registered citation-only per LOLLA Table III; `sinr_ae_dqn_seed` is non-trainable). Resolves via `ppo_zt_la.train.load_ppo_config`. |
| `ppo_zt_la_run4.yaml` | done (Sprint 8.2) | The **canonical Run-4 experiment leaf** the adjudicated Phase-8 result trained under. Extends `ppo_zt_la.yaml` changing pool construction only — `(attack, channel)` stratum keys replace the operator-only stratification whose ~1-scenario eval cells left best-checkpoint selection blind to the fading strata (the Bug-4 measurement-starvation hypothesis Run 4 falsified; outcome resolved structural, `results/rq3/RL_OPTIMIZATION.md`). Checkpoint names route to `ppo_zt_la_run4__*` so Run-3 artifacts are never clobbered. |
| `reward_weights_full.yaml` | done (Run 2) | `full_ppo_zt_la` rung dual-ascent retune: warm-started `lambda_b` and repriced dual lrs after the Run-1 ascent lost the race against `early_stop.patience_evals`. Dual-mechanism changes only; term weights and constraint budgets inherited unchanged so the constrained objective is identical. |
| `reward_weights_fixed.yaml` | done (Sprint 7.4) | `residual_lut_fixed` ladder rung: extends `reward_weights.yaml` with all four dual-ascent lrs zeroed (frozen Lagrange multipliers = fixed penalties). |
| `env_residual_unbounded.yaml` | done (Sprint 7.4) | `residual_lut_fixed` ladder rung: extends `env.yaml` with the LOLLA-width `z_t`-independent authority (`delta_max_db: 31`, falloff 0, report clip inert) -- residual-over-LUT without Zero-Trust bounding. |
| `env.yaml` | done (Sprint 7.2) | `ZTLAEnv` scenario replay + observation/action configuration: `observation:` (rho_window; optional LOLLA running-BLER scalar `include_running_bler` / `running_bler_window`), `action:` (authority budget `delta_max_db` / `report_authority_max_db` / `authority_falloff_p`, `rank_cap_min`), `episode:` (max_slots, cycle_scenarios). Resolves via `ppo_zt_la.env.load_env_config` with the same `extends:` deep-merge + unknown-section rejection contract as the reward config. The Sprint 7.3 bounded-residual head may override the `z_t`-dependent action shape. |
