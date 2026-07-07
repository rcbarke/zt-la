"""Stage 6 -- ZT-LA intrusion prevention (Sec. III).

Gymnasium environment wrapping the LA loop + verifier score, the
PPO actor-critic, the reliability-throughput-RUE reward, training
entry point, and the inference-time bounded-action wrapper.
Populated across Phase 7 (Sprints 7.1-7.5).

Import discipline
-----------------
``import ppo_zt_la`` must stay torch-free / Sionna-free /
gymnasium-free (OFFLINE_DEFENSE.md Sec. 0.5; the same contract as
``import verifier``). Sprint 7.1 exports the pure-numpy reward only;
the torch-backed actor-critic (:mod:`ppo_zt_la.actor_critic`), the
gymnasium env (:mod:`ppo_zt_la.env`), and the trainer are imported
lazily by their own drivers so this package init loads on a CPU-only
host.
"""

from __future__ import annotations

from ppo_zt_la.reward import (
    ActionCostWeights,
    ConstraintObservation,
    DualAscentConfig,
    DualVariables,
    RewardConfigError,
    RewardTermWeights,
    ZTAction,
    ZTReward,
    ZTRewardBreakdown,
    ZTRewardWeights,
    action_cost,
    load_reward_weights,
    urllc_fail_indicator,
)

__all__ = [
    "ActionCostWeights",
    "ConstraintObservation",
    "DualAscentConfig",
    "DualVariables",
    "RewardConfigError",
    "RewardTermWeights",
    "ZTAction",
    "ZTReward",
    "ZTRewardBreakdown",
    "ZTRewardWeights",
    "action_cost",
    "load_reward_weights",
    "urllc_fail_indicator",
]
