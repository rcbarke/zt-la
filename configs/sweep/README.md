# `configs/sweep/`

Hydra YAML sweep grids consumed by `src/harness/sweep.py` and dispatched by `scripts/01_generate_wheatley_csi.py`.

| YAML | Cardinality | Wall clock | Purpose |
|---|---|---|---|
| `smoke.yaml` | 12 scenarios | ~30 s on RTX 4090 | CI gate. 3 channels × (1 null + 1 over_report) × 2 baselines × 1 traffic × 1 mobility × 1 seed. Every attack's `strength_grid` is overridden to a single mid-range value |
| `dryrun_tier_a.yaml` | 12 scenarios | ~5 min | Sprint 5.5/6 Tier-A wall-clock projection input. {cdl_a, cdl_a_rt, tdl_c} × {null, over_report@6dB} × {olla, salad}. `cdl_a_rt` lights up the RT path-solver cache hit-rate gate |
| `dryrun_multiue.yaml` | 2 scenarios | ~15 s | Sprint 8 multi-UE dispatch confirmation. 4-UE urban-canyon × over_report@0dB × 1 baseline × {pf, round_robin} × 1 seed |
| `v1.yaml` | 28,695 scenarios | ~7–11 h on RTX 4090 | The frozen Wheatley-CSI v1 release (post-Sprint-9.6 universal 5-seed unification). The exact emitted cardinality is gated by `tests/unit/test_sweep_materializer.py::TestV1Sweep::test_v1_cardinality_in_budget` (pinned to the 20,000–35,000 envelope) |

## `v1.yaml` materializer blocks

`v1.yaml` is organized into six top-level `tier_*` blocks; the materializer expands and concatenates them:

| Block | Scenarios | Tier | Added |
|---|---|---|---|
| `tier_a` | 18,480 | A | single-UE offline (4 channels, 9 attacks, extended Sprint 9.4 grids; 5 seeds per the Sprint 9.6 unification) |
| `tier_b` | 3,015 | B | SRK-eligible single-UE SISO (3 channels, CSI+HARQ attacks, 5 seeds) |
| `tier_a_multiue` | 780 | A | 4-vehicle urban-canyon lockstep tampering (Sprint 8; 5 seeds per Sprint 9.6) |
| `tier_b_mimo` | 300 | B | TDL-C/TDL-D rank-2 2×2 MIMO spatial-attack axis (Sprint 9.3 Phase A) |
| `tier_a_multiue_selective_csi` | 5,400 | A | per-UE selective CSI tampering (Sprint 9.5 Phase B) |
| `tier_a_multiue_selective_spatial` | 720 | A | per-UE selective RI/PMI tampering on `urban_canyon_multiue_mimo` (Sprint 9.5 Phase C) |
| **Total** | **28,695** | — | Tier A 25,380 · Tier B 3,315 |

The sweep materializer reads each top-level `tier_*` block and expands it into a deterministic, byte-stable list of `ScenarioSpec` rows. The same YAML at the same git commit produces byte-equal `provenance.json` files (gate (g)).

Tier-A and Tier-B in `v1.yaml` are mutually exclusive; the union is the full sweep. A scenario's tier flag round-trips into its `provenance.json` so the online-follow-on replay script (`FORESIGHT_ACAR_ONLINE.md`) can filter to `tier == "B" and online_eligible == true` without re-reading this directory.

For the Tier-A ↔ Tier-B rationale see `docs/srk_notes.md` §4. For the per-block geometry see `dataset/README.md` §3. For the Sprint 9 carve-out runbooks see `dataset/wheatley_csi/manifests/v1/release/README.md`.
