# `src/harness/`

Experiment orchestration. Drives the offline Sionna pipeline (and, in the online follow-on, the SRK pipeline) through a single `step()` contract that separates `x_t` (channel-grounded state) from `x̂_t` (scheduler-reported state).

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `schema.py` | 813 | ✅ | `WheatleyCSIRecord`, HDF5 r/w, integer-ID registries (schema v1.4) |
| `mcs_tables.py` | 192 | ✅ | 3GPP TS 38.214 MCS Table 5.1.3.1-2 embedded for FEC code-rate lookup |
| `offline_runner.py` | 1,483 | ✅ | `run_offline`, `run_offline_multiue`, `step()` (four-stage scheduler), `SinrSource` Protocol |
| `paired_experiment.py` | 182 | ✅ | `run_paired` for the RQ1 honest-vs-attacked methodology |
| `sweep.py` | 956 | ✅ | Hydra sweep materializer → deterministic `ScenarioSpec` list |
| `srk_runner.py` | 0 | ⏳ | Online-follow-on runner stub (`FORESIGHT_ACAR_ONLINE.md`; out of scope for the closed offline MVP) |

The harness step is the central control loop. Per `step()`:

1. Channel gain → achievable rate → scheduler → power → precoded SINR
2. PHY abstraction(`true_sinr`) → `harq_feedback`, `sinr_eff_true` (`x_t`)
3. `honest_report = honest_csi(true_sinr, ...)`
4. `attacked_report = attack_op(honest_report, true_sinr, t)` (`x̂_t`)
5. *(Phase 4 Sprint 9.2 four-stage scheduler)* `scheduled_rank ← select_transmission_rank(attacked.ri, ...)`; `precoder_mismatch_db ← compute_precoder_mismatch_db(attacked.pmi, ...)`; `per_layer_sinr ← compute_per_layer_sinr_db(...)`
6. `controller(num_allocated_re, attacked_report, harq_feedback, rank=scheduled_rank) → mcs`
7. *(Phase 7/8 defense, via the `LinkAdapter` seam)* the defended legs swap `HardGuardLinkAdapter` or `BoundedZTLAAdapter` in as the controller — the runner is unchanged; the DEF-G2 attestation proves `δ_ZT=0` legs byte-identical to the nominal host controller
8. `trace_writer.append(slot=t, x_t=..., x_hat_t=..., x_gnb=..., mcs=mcs, scheduled_rank=..., ...)`

The four-stage scheduler layer (step 5) runs between attack injection and controller MCS selection; its three rank-selection policies (`ignore_report`, `trust`, `clip_to_true`) control how aggressively the scheduler consumes the attacker-perturbed RI. SISO scenarios collapse it to the v1.1 byte-equality path. See `docs/architecture.md` §9.

The `SinrSource` Protocol abstracts the channel: `ConstantSinrSource` and `StochasticSinrSource` for unit-test fixtures, `SionnaPHYDrivenSinrSource` for AWGN/TDL-A/C/D and CDL-A/B/C/D, and `SionnaRTSinrSource` for ray-traced scenes. Sprint 8 added `run_offline_multiue` which iterates slots-then-UEs and emits one `WheatleyCSIRecord` per `(slot, UE)` pair under a `PRBAllocator` Protocol (`ProportionalFairPRBAllocator`, `RoundRobinPRBAllocator`, or the single-UE `_FullCellPRBAllocator`).

Owners: all core contributors (joint).
