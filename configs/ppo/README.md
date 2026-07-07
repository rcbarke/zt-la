# `configs/ppo/`

Phase 7 PPO-ZT-LA configuration. Every reward / training tuning knob is a
YAML field here -- tuning is a YAML edit, never a code change
(`OFFLINE_DEFENSE.md` mandate).

| File | Status | Purpose |
|---|---|---|
| `reward_weights.yaml` | done (Sprint 7.1) | Sec. III Lagrangian reward: `reward:` (alpha_w, alpha_c, tau, window), `action_cost:` (C(a_ZT) pricing; C(nominal)=0 invariant), `duals:` (lambda inits, ascent lrs, constraint targets epsilon_tail / epsilon_fr / epsilon_osc, lambda_max projection). Resolves via `ppo_zt_la.reward.load_reward_weights` with the same `extends:` deep-merge + unknown-section rejection contract as the verifier configs. |
| `ppo_zt_la.yaml` | Sprint 7.4 | PPO actor-critic hyperparameters + baseline ladder registration. |
| `env.yaml` | done (Sprint 7.2) | `ZTLAEnv` scenario replay + observation/action configuration: `observation:` (rho_window; optional LOLLA running-BLER scalar `include_running_bler` / `running_bler_window`), `action:` (authority budget `delta_max_db` / `report_authority_max_db` / `authority_falloff_p`, `rank_cap_min`), `episode:` (max_slots, cycle_scenarios). Resolves via `ppo_zt_la.env.load_env_config` with the same `extends:` deep-merge + unknown-section rejection contract as the reward config. The Sprint 7.3 bounded-residual head may override the `z_t`-dependent action shape. |
