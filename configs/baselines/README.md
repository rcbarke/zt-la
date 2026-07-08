# `configs/baselines/`

Hydra YAML configs for the link-adaptation baselines and the multi-UE allocators. Each YAML carries a registry-stable `name`, an integer `baseline_id` (mirroring `src/harness/schema.py::BASELINE_REGISTRY`), and a Hydra `_target_` for `hydra.utils.instantiate`.

| YAML | ID | Role | Notes |
|---|---|---|---|
| `olla.yaml` | 0 | Inner controller | Slow-to-compensate report-consuming controller; `Δ_up/Δ_down = (1−τ)/τ` for `bler_target=0.1` |
| `salad.yaml` | 1 | Inner controller | Vanilla CQI-agnostic SALAD; structurally CSI-immune at the MCS layer |
| `salad_cqi.yaml` | 4 | Inner controller | `γ_rep + γ̃` variant per Wiesmayr et al. 2025 §III-A Remark; consumes the report |
| `pf.yaml` | 5 | Multi-UE allocator | Proportional-fair PRB allocator. **Allocator, not inner controller** — the per-record `baseline_id` records the inner controller (OLLA / SALAD / SALAD-CQI); the sibling `allocator_id` carries the PF identity |
| `round_robin.yaml` | 6 | Multi-UE allocator | RR ablation reference for PF. PF + LoS-flat collapses to RR; on non-degenerate channels RR's Jain index is bounded above by PF's |

Slots 2 (`hard_guard_olla`) and 3 (`ppo_zt_la`) in `BASELINE_REGISTRY` are realized by the Phase-7 defensive controllers — `src/link_adaptation/hard_guard.py::HardGuardLinkAdapter` (the verifier-gated quarantine rung) and `src/ppo_zt_la/policy_runtime.py::BoundedZTLAAdapter` (the bounded LUT-preserving residual). They are deliberately **not** configured through standalone baseline YAMLs here: both are ladder rungs registered in `configs/ppo/ppo_zt_la.yaml` (`ladder:`), with their tuning surfaces in `configs/ppo/` and the frozen verifier thresholds in `results/checkpoints/verifier/`. This directory remains the attack-study baseline surface (the controllers RQ1 measured harm against); the defense ladder is adjudicated per stratum in Phase 8 (`OFFLINE_DEFENSE.md` §12).

Hydra defers `phy_abstraction` and `num_ut` for OLLA / SALAD because they are not Hydra-instantiable in isolation; the offline runner supplies them at scenario-resolution time.
