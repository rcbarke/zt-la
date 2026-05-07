# `src/metrics/`

Telemetry and KPIs (paper §VI). Operates on the Wheatley-CSI trace schema and is reusable across the Sionna offline harness (`src/harness/offline_runner.py`) and the future SRK online harness (`src/harness/srk_runner.py`).

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `bler_outage.py` | 230 | ✅ | Empirical BLER, sliding-window BLER, worst-window BLER, BLER cliff events, outage probability |
| `deadline.py` | 184 | ✅ | URLLC p50 / p95 / p99 deadline-miss accounting; per-attack-class distributions |
| `stability.py` | 185 | ✅ | MCS variance, MCS oscillation rate, rank oscillation rate, recovery time after attack onset |
| `rue.py` | 312 | ✅ | `RUEParams`, `rue_sched`, `rue_good`, `rue_waste`, `delta_rue_good` (Eqs. 5–7) |
| `fairness.py` | 190 | ✅ (Sprint 8) | Jain index over per-UE delivered bits for the multi-UE Tier-A scenarios |
| `detection.py` | 0 | ⏳ | Phase 5 stub — FA/FR, ROC, PR, calibration error, detection-delay distributions |
| `timing.py` | 0 | ⏳ | Phase 7 stub — verifier + PPO inference latency, scheduler decision latency |

The RUE family is the headline contribution at the metric layer. `RUEParams.boccuzzi_example()` recovers the published ≈ 47% 5G downlink RUE baseline under the documented assumptions (28/40 DL slots, 11/14 data symbols, `R_code = 0.92578`, `η_BW = 0.982`, `η_CP = 0.933`); this is the regression gate (a) for the v1 manifest.

Owners: Ryan Barker (`@rcbarke`) primary on `rue.py` (windowed extension; Joseph Boccuzzi secondary on the underlying formulation); all core contributors joint on the rest.
