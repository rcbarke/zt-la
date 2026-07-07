# `src/ppo_zt_la/`

ZT-LA Stage 2 — intrusion prevention. PPO actor-critic that bounds MCS / rank corrections when the verifier flags reported feedback as untrusted. Designed in §IV.5.2 of the paper.

**Status: Phase 7 in progress. Sprints 7.1 (reward), 7.2 (env), 7.3 (actor-critic), and 7.4 (trainer + ladder) complete; Sprint 7.5 (runtime adapter + hard guard) remains.**

| Module | Status | Purpose |
|---|---|---|
| `env.py` | done (Sprint 7.2) | `ZTLAEnv` Gymnasium env replaying frozen-release scenarios: 4-dim bounded LUT-preserving action (`decode_action`; all-zeros = nominal passthrough), `z_t`-dependent authority budget `b(z) = delta_max (1-z)^p`, `ScenarioReplay.from_columns` over the 22 schema-1.4 columns, per-episode seeded decode RNG. Tuning surface `configs/ppo/env.yaml`. Tests: `tests/unit/test_zt_env.py` |
| `actor_critic.py` | done (Sprint 7.3) | `ZTActorCritic` diagonal-Gaussian actor + value head (tanh MLP, orthogonal init, near-zero actor output gain so init policy is nominal), Welford `RunningObsNormalizer` riding the `state_dict` (checkpoint parity; frozen at export), `act` / `evaluate_actions` / `to_checkpoint_payload`. Tests: `tests/unit/test_zt_actor_critic.py` |
| `reward.py` | done (Sprint 7.1) | `ZTReward` per-slot Lagrangian (Sec. III): RUEgood minus alpha_w RUEwaste, BLER hinge, URLLC-fail / false-reject indicators, MCS-rank oscillation, action cost; projected dual ascent on the four constraints. Reuses `metrics.rue` / `metrics.bler_outage` / `metrics.stability`; pure numpy (torch-free import contract); tuning surface is `configs/ppo/reward_weights.yaml`. Tests: `tests/unit/test_zt_reward.py` incl. the mandated goodput-non-fabrication proof |
| `train.py` | done (Sprint 7.4) | `train_ppo_zt_la` PPO-Lagrangian trainer: per-iteration dual ascent from rollout-batch constraint observations, LR anneal with floor, entropy bonus, done-masked GAE, clipped value loss (LOLLA-informed); feasibility-first deterministic-eval selection + early stop; `.last.pt` resume snapshots with config-hash drift rejection; byte-stable `*.provenance.json` (uninterrupted fixed-seed runs are byte-identical); `FrozenVerifierScorer` wraps the frozen Phase-5 checkpoint (never co-trained); Phase-8 baseline-ladder registry (`LadderRung`). Torch-free module import. Driver: `scripts/05_train_ppo_zt_la.py`. Tests: `tests/unit/test_zt_train.py`, `tests/integration/test_train_ppo_smoke.py` |
| `policy_runtime.py` | ⏳ | Inference-time bounded action wrapper that applies MCS/rank caps before the scheduler consumes the action |

The actor observes reported CSI `x̂_t`, gNB evidence `x_t^gNB`, verifier score `z_t`, HARQ/BLER history `h_t`, OLLA/SALAD state `o_t`, URLLC queue/deadline context, and recent RUE telemetry. It selects a bounded action: an MCS correction, rank constraint, probing decision, or fallback mode. The critic estimates the long-term reliability–throughput tradeoff under the reward function; PPO clipping bounds policy updates per Schulman et al. 2017.

Prior O-RAN work (REAL, AIIM) shows that PPO actor-critic control is feasible in near-real-time RAN settings; ZT-LA shifts the learning objective from resource allocation to **trust-aware link adaptation**.

Owners: Ryan Barker (`@rcbarke`) primary; Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
