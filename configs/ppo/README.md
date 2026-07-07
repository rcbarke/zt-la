# `configs/ppo/`

Phase 7 PPO-ZT-LA configuration. Every reward / training tuning knob is a
YAML field here -- tuning is a YAML edit, never a code change
(`OFFLINE_DEFENSE.md` mandate).

| File | Status | Purpose |
|---|---|---|
| `reward_weights.yaml` | done (Sprint 7.1) | Sec. III Lagrangian reward: `reward:` (alpha_w, alpha_c, tau, window), `action_cost:` (C(a_ZT) pricing; C(nominal)=0 invariant), `duals:` (lambda inits, ascent lrs, constraint targets epsilon_tail / epsilon_fr / epsilon_osc, lambda_max projection). Resolves via `ppo_zt_la.reward.load_reward_weights` with the same `extends:` deep-merge + unknown-section rejection contract as the verifier configs. |
| `ppo_zt_la.yaml` | Sprint 7.4 | PPO actor-critic hyperparameters + baseline ladder registration. |
| `env.yaml` | Sprint 7.2 / 7.4 | `ZTLAEnv` scenario replay + observation window configuration. |
