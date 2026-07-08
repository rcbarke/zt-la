# `src/channel/`

Stage 1 of the harness — the channel-grounded state `x_t` (paper §II, §V). Sionna PHY model wrappers, Sionna RT scene presets, and the SRK CIR translator that bridges Sionna RT exports to the SRK CUDA channel emulator's binary loader. The `generate_cfr` and `generate_rt_cfr` entry points return tensors with identical shape and semantics so the harness can swap channel sources without any downstream code change.

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `sionna_models.py` | 928 | ✅ | Sionna PHY wrappers: `AWGNConfig`, `TDLConfig`, `CDLConfig`, `PhyDrivenSinrConfig`, `generate_cfr`, `compute_effective_sinr_per_slot`, `subcarrier_frequencies_for_grid`, plus the `SionnaPHYDrivenSinrSource` adapter (Sprint 4) over Sionna PHY's `generate_cfr` — drop-in replacement for the analytic `ConstantSinrSource` / `StochasticSinrSource` test fixtures |
| `sionna_rt_scenes.py` | 1,031 | ✅ | Sionna RT scene presets and adapter: `RTSceneConfig`, `generate_rt_cfr`, `urban_street_canyon_preset` (4-UE rooftop-BS scene mirroring the Globecom 2026 MARL paper layout — the explicit multi-UE channel for `urban_canyon_multiue.yaml`), `indoor_anechoic_preset` (closest analogue to SRK's controllable-RF setup), `free_space_los_preset` (AWGN-equivalent for the Boccuzzi RUE-regression continuity gate), plus `SionnaRTSinrSource` (Sprint 4) and the shared path-solver cache `rt_path_solver_call_count` / `rt_path_solver_clear_cache` (Sprint 5 amortization) |
| `cir_translator.py` | 1,199 | ✅ | Sionna RT ↔ SRK binary CIR shim (Sprint 6, ≈ 1,200 lines). `translate_cir_to_srk` is the numpy-pure `(a, tau)` → `SRKCIRPack` function; `batch_translate_manifest` is the joblib-parallel batch driver that filters a manifest to Tier-B and groups by `(channel, seed, mobility, n_slots)`; `passthrough_cir_pack` constructs the SRK pass-through reference; `read_srk_cir_pack` / `write_srk_cir_pack` are the on-disk round-trip helpers; `paths_to_cir_arrays` is the Sionna RT extraction shim. Surfaces `SRK_TAP_CEILING = 256` and the `CIRTruncationError` raised when a CIR's tap count exceeds it |
| `preferred_precoder.py` | 569 | ✅ | Stage 4b-preferred (Phase 4 Sprint 9.2). Computes the codebook-restricted maximum-likelihood PMI per RI for every multi-rank channel, and regenerates the `configs/channels/<name>.preferred_pmi.json` sidecar when its `channel_yaml_sha256` / `codebook_sha256` provenance fields go stale. The `fingerprint_sha256` seal makes the sidecar tamper-evident |
| `cir_export.py` | 0 | ⏳ | Reserved stub for SRK staging hooks (online follow-on, `FORESIGHT_ACAR_ONLINE.md`; out of scope for the closed offline MVP) |
| `__init__.py` | 130 | ✅ | Public API surface; lists every export above plus the canonical CFR shape invariants (`CFR_SHAPE_DOC`, `CANONICAL_CFR_NDIM`) used by every downstream consumer |

## Channel registry

The integer-ID registry that the harness writes into `WheatleyCSIRecord.channel_id` is canonical at `src/harness/schema.py::CHANNEL_REGISTRY`:

```
{0: "awgn", 1: "tdl_c", 2: "tdl_d", 3: "cdl_a", 4: "cdl_a_rt",
 5: "urban_canyon_multiue", 6: "urban_canyon_multiue_mimo"}
```

`cdl_a_rt` and `urban_canyon_multiue` share the Sionna RT urban-canyon scene preset under the hood but get distinct IDs because the runner forces `num_vehicle_ues = 1` for `cdl_a_rt` to keep the v1.yaml SISO contract, while `urban_canyon_multiue` is the explicit multi-UE entry that dispatches to `run_offline_multiue`. Slot 6 `urban_canyon_multiue_mimo` (Phase 4 Sprint 9.5 Phase C) is the rank-2 (2×4) sibling of `urban_canyon_multiue` used for the per-UE selective RI/PMI tampering block. Slot 4 `cdl_a_rt` is registered but carries no v1 scenarios — six of the seven slots are exercised in the frozen v1 sweep. See `configs/channels/README.md` for the per-YAML breakdown.

## RT path-solver cache

Sionna RT path solving is the dominant wall-clock cost on the urban-canyon Tier-A scenarios. Sprint 5 introduced a shared, in-process cache keyed on the partition tuple `(scene_id, num_slots, seed, sinr_id, device)`. Two scenarios that share a partition key but differ only in attack operator or baseline controller share the path-solver result; this is what makes the Tier-A multi-UE blocks (312 lockstep `tier_a_multiue` scenarios, plus the larger selective-attacker blocks) tractable instead of paying a fresh path solve per scenario. The cache is process-local, so `joblib` workers do not share it across processes — sweep ordering (within each worker) is therefore deterministic and the cache is reset between workers.

`rt_path_solver_call_count()` returns the running call count for use by `tests/integration/test_rt_shared_cache.py` to assert hit-rate properties.

## CIR translator caveat

The translator is the **most fragile** SRK-integration component because either upstream — Sionna RT or SRK — can change its CIR layout at any release. The integration test at `tests/srk/test_cir_translator.py` runs only when the SRK reference passthrough CIR is available; on divergence, `scripts/infra/probe_srk_passthrough.py` dumps the reference vs. translator-golden bytes for diff. See `docs/srk_notes.md` §6 for the full background on the format mismatch.

Owners: Ryan Barker (`@rcbarke`) primary; Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
