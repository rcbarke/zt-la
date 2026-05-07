# `src/ppo_zt_la/`

ZT-LA Stage 2 — intrusion prevention. PPO actor-critic that bounds MCS / rank corrections when the verifier flags reported feedback as untrusted. Designed in §IV.5.2 of the paper.

**Status: designed in §IV; module surface is stubbed; implementation is Phase 7.**

| Module | Status | Purpose |
|---|---|---|
| `env.py` | ⏳ | Gymnasium environment wrapping the LA loop + verifier score |
| `actor_critic.py` | ⏳ | PPO actor and critic networks |
| `reward.py` | ⏳ | BLER / outage / deadline-miss / MCS-oscillation / RUE-waste reward (rewards goodput-weighted RUE) |
| `train.py` | ⏳ | PPO training entry point (called from `scripts/05_train_ppo_zt_la.py`) |
| `policy_runtime.py` | ⏳ | Inference-time bounded action wrapper that applies MCS/rank caps before the scheduler consumes the action |

The actor observes reported CSI `x̂_t`, gNB evidence `x_t^gNB`, verifier score `z_t`, HARQ/BLER history `h_t`, OLLA/SALAD state `o_t`, URLLC queue/deadline context, and recent RUE telemetry. It selects a bounded action: an MCS correction, rank constraint, probing decision, or fallback mode. The critic estimates the long-term reliability–throughput tradeoff under the reward function; PPO clipping bounds policy updates per Schulman et al. 2017.

Prior O-RAN work (REAL, AIIM) shows that PPO actor-critic control is feasible in near-real-time RAN settings; ZT-LA shifts the learning objective from resource allocation to **trust-aware link adaptation**.

Owners: Ryan Barker (`@rcbarke`) primary; Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
