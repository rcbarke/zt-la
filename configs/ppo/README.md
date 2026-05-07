# `configs/ppo/`

Phase 7 stub. PPO actor-critic hyperparameters, reward-shaping weights, and Gymnasium environment wrappers will land here once `src/ppo_zt_la/` is populated.

The reward (`src/ppo_zt_la/reward.py`) will penalize BLER violations, outage, deadline misses, MCS oscillation, rank instability, and RUE waste, while rewarding goodput-weighted RUE — the formulation in §IV.5.2 of the paper.

Empty by design until Phase 7.
