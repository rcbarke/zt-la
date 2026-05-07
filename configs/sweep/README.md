# `configs/sweep/`

Hydra YAML sweep grids consumed by `src/harness/sweep.py` and dispatched by `scripts/01_generate_wheatley_csi.py`.

| YAML | Cardinality | Wall clock | Purpose |
|---|---|---|---|
| `smoke.yaml` | 12 scenarios | ~30 s on RTX 4090 | CI gate. 3 channels × (1 null + 1 over_report) × 2 baselines × 1 traffic × 1 mobility × 1 seed. Every attack's `strength_grid` is overridden to a single mid-range value |
| `dryrun_tier_a.yaml` | 12 scenarios | ~5 min | Sprint 5.5/6 Tier-A wall-clock projection input. {cdl_a, cdl_a_rt, tdl_c} × {null, over_report@6dB} × {olla, salad}. `cdl_a_rt` lights up the RT path-solver cache hit-rate gate |
| `dryrun_multiue.yaml` | 2 scenarios | ~15 s | Sprint 8 multi-UE dispatch confirmation. 4-UE urban-canyon × over_report@0dB × 1 baseline × {pf, round_robin} × 1 seed |
| `v1.yaml` | 3,381 scenarios | ~7–11 h on RTX 4090 | The frozen Wheatley-CSI v1 release. Tier-A single-UE (1,872) + Tier-B SRK-eligible (1,305, 5 seeds) + Tier-A multi-UE urban-canyon (136, 2 seeds) + 68 derived strength × allocator expansions. The exact emitted cardinality is gated by `tests/unit/test_sweep_materializer.py::TestV1Sweep::test_v1_cardinality_in_budget` (pinned to 2,400–4,000) |

The sweep materializer reads each top-level `tier_*` block and expands it into a deterministic, byte-stable list of `ScenarioSpec` rows. The same YAML at the same git commit produces byte-equal `provenance.json` files (gate (g)).

Tier-A and Tier-B in `v1.yaml` are mutually exclusive; the union is the full sweep. A scenario's tier flag round-trips into its `provenance.json` so the Phase 9 online-replay script can filter to `tier == "B" and online_eligible == true` without re-reading this directory.

For the Tier-A ↔ Tier-B rationale see `docs/srk_notes.md` §4. For Sprint 8's multi-UE block specifically see `DEVELOPMENT.md` Phase 3 Sprint 8.
