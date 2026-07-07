# `src/ppo_zt_la/`

ZT-LA Stage 2 — intrusion prevention. PPO actor-critic that bounds MCS / rank corrections when the verifier flags reported feedback as untrusted. Designed in §IV.5.2 of the paper.

**Status: Phase 7 in progress. Sprint 7.1 (reward) complete; remaining modules land in Sprints 7.2-7.5.**

| Module | Status | Purpose |
|---|---|---|
| `env.py` | ⏳ | Gymnasium environment wrapping the LA loop + verifier score |
| `actor_critic.py` | ⏳ | PPO actor and critic networks |
| `reward.py` | done (Sprint 7.1) | `ZTReward` per-slot Lagrangian (Sec. III): RUEgood minus alpha_w RUEwaste, BLER hinge, URLLC-fail / false-reject indicators, MCS-rank oscillation, action cost; projected dual ascent on the four constraints. Reuses `metrics.rue` / `metrics.bler_outage` / `metrics.stability`; pure numpy (torch-free import contract); tuning surface is `configs/ppo/reward_weights.yaml`. Tests: `tests/unit/test_zt_reward.py` incl. the mandated goodput-non-fabrication proof |
| `train.py` | ⏳ | PPO training entry point (called from `scripts/05_train_ppo_zt_la.py`) |
| `policy_runtime.py` | ⏳ | Inference-time bounded action wrapper that applies MCS/rank caps before the scheduler consumes the action |

The actor observes reported CSI `x̂_t`, gNB evidence `x_t^gNB`, verifier score `z_t`, HARQ/BLER history `h_t`, OLLA/SALAD state `o_t`, URLLC queue/deadline context, and recent RUE telemetry. It selects a bounded action: an MCS correction, rank constraint, probing decision, or fallback mode. The critic estimates the long-term reliability–throughput tradeoff under the reward function; PPO clipping bounds policy updates per Schulman et al. 2017.

Prior O-RAN work (REAL, AIIM) shows that PPO actor-critic control is feasible in near-real-time RAN settings; ZT-LA shifts the learning objective from resource allocation to **trust-aware link adaptation**.

Owners: Ryan Barker (`@rcbarke`) primary; Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
