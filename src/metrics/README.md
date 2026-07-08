# `src/metrics/`

Telemetry and KPIs (paper §VI). Operates on the Wheatley-CSI trace schema and is reusable across the Sionna offline harness (`src/harness/offline_runner.py`) and the future SRK online harness (`src/harness/srk_runner.py`). Every module is implemented — the Phase-5/6 detection and Phase-8 timing stubs were filled during the defense phases.

| Module | Status | Purpose |
|---|---|---|
| `bler_outage.py` | ✅ | Empirical BLER, sliding-window BLER, worst-window BLER, BLER cliff events, outage probability |
| `deadline.py` | ✅ | URLLC p50 / p95 / p99 deadline-miss accounting; per-attack-class distributions |
| `stability.py` | ✅ | MCS variance, MCS oscillation rate, rank oscillation rate, recovery time after attack onset |
| `rue.py` | ✅ | `RUEParams`, `rue_sched`, `rue_good`, `rue_waste`, `delta_rue_good` (Eqs. 5–7) |
| `fairness.py` | ✅ (Sprint 8) | Jain index over per-UE delivered bits for the multi-UE Tier-A scenarios |
| `paired_bootstrap.py` | ✅ (Phase 4) | Percentile-bootstrap CI on the mean of paired samples; backs the per-attack-metric CIs, the three-way separation contrasts, and the Phase-6/8 directional gates |
| `detection.py` | ✅ (Sprint 6.1) | Phase-6 detection KPIs: `roc_auc`, `pr_auc`, `false_accept_rate`, `false_reject_rate`, `detection_delay_slots`, `expected_calibration_error`, `targeted_tail_miss_rate` — each returning a scalar plus bootstrap-able structure. The manuscript-§VI definitions (false accept = tampered report with `z_t < θ_trust`; false reject = honest report with `z_t ≥ θ_trust`) are encoded verbatim in the docstrings so the RQ2 gates bind to them; targeted-tail misses are counted on event-window slots only |
| `timing.py` | ✅ (Sprint 8.3) | Phase-8 compute envelope: `feature_extraction_latency`, `verifier_latency`, `policy_latency` per slot. Compute envelope only — the offline harness has no instrumented slot execution, so no wall-clock slot-fidelity claim is made; live closed-loop timing is deferred to Foresight/ACAR and cited to LOLLA's sub-500 µs result |

The RUE family is the headline contribution at the metric layer. `RUEParams.boccuzzi_example()` recovers the published ≈ 47% 5G downlink RUE baseline under the documented assumptions (28/40 DL slots, 11/14 data symbols, `R_code = 0.92578`, `η_BW = 0.982`, `η_CP = 0.933`); this is the regression gate (a) for the v1 manifest. `paired_bootstrap.py` is the promotion of the `_paired_bootstrap_ci` helper that previously lived inside `check_dataset.py`. For proportion-valued detection metrics at pooled-cell scale, the Wilson score interval (O(1), deterministic) replaced the vectorized percentile bootstrap that was memory-prohibitive; the paired bootstrap remains the standard for per-seed directional claims.

Owners: Ryan Barker (`@rcbarke`) primary on `rue.py` (windowed extension; Joseph Boccuzzi secondary on the underlying formulation); all core contributors joint on the rest.
