# `src/feedback/`

Stage 2 of the harness — the reported state `x̂_t` (paper §II, §III.A). Honest CQI / RI / PMI / LI construction from CSI-RS measurements, plus the gNB-side CQI ↔ SINR inverse used by both the offline reporter and the SALAD-CQI link adapter. This is the boundary where channel-grounded `x_t` becomes the scheduler-control input that the attack injector then perturbs to produce `x̂_t`.

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `csi_report.py` | 523 | ✅ | The honest UE-side reporter pipeline: `HonestCSIReportConfig`, `HonestCSIReport`, the `CSIReport` dataclass, plus `quantize_sinr_db_to_cqi` and `effective_sinr_average_db`. Implements the four-step transformation `x_t → measure → quantize → report` with measurement-noise σ_meas, 4-bit CQI quantization (3GPP TS 38.214 Table 5.2.2.1-2), and a Shannon-bound inverse-of-spectral-efficiency reconstruction. The output is the `CSIReport` that Sprint 4 attack injectors perturb and the Sprint 2 link-adaptation adapters consume |
| `sinr_estimator.py` | 349 | ✅ | The 3GPP TS 38.214 CQI tables (Table 5.2.2.1-1 through -3) embedded as `CQI_TABLES` / `DEFAULT_CQI_TABLE` / `CQIEntry`. Inverse helpers: `cqi_to_sinr_db`, `cqi_to_spectral_efficiency`, `shannon_sinr_db_for_efficiency`, `sinr_db_thresholds_for_table`, `get_cqi_table`. These are the canonical conversions used by the offline reporter, the SALAD-CQI adapter (for `γ_rep`), and the verifier-side reported-vs-inferred-SINR residual (`src/verifier/features.py`, Sprint 5.1) |
| `uci_format.py` | 26 | ⏳ | Online-follow-on stub for PUCCH/PUSCH bit-level UCI packing. Empty by design — only needed when the online SRK runner (out of scope for the closed offline MVP; `FORESIGHT_ACAR_ONLINE.md`) starts emitting real UCI bits. Offline runs use the structured `CSIReport` dataclass directly and skip this layer |
| `__init__.py` | 61 | ✅ | Public API surface |

## Honest reporter pipeline

`HonestCSIReport.report(...)` is the single public entry point. Conceptually:

1. **Measure** — start from the per-RE channel state in `x_t`. `effective_sinr_average_db` reduces it to a per-slot effective SINR using the Sionna SYS averaging convention.
2. **Add measurement noise** — additive Gaussian with σ_meas (configurable in `HonestCSIReportConfig`); models imperfect channel estimation at the UE.
3. **Quantize to CQI** — `quantize_sinr_db_to_cqi` projects the noisy SINR onto the 4-bit CQI grid using `sinr_db_thresholds_for_table`. Out-of-range SINRs map to the sentinel `CQI_OUT_OF_RANGE`.
4. **Reconstruct** — invert through the Shannon bound to obtain a "scheduler-readable" effective SINR that is consistent with the chosen CQI.

The output is a frozen `CSIReport` dataclass carrying CQI, derived SINR (dB), RI, PMI, LI, and the underlying configuration. RI / PMI / LI are passed through honestly in the Phase 2 / Phase 3 reporter; only the attack injector mutates them.

## Why a separate gNB-side estimator

`sinr_estimator.py` is gNB-side. The harness uses it in two places:

1. **In the honest reporter**, to compute the SINR thresholds against which the noisy UE measurement is quantized.
2. **In the SALAD-CQI adapter** (`src/link_adaptation/salad.py::SALADCQILinkAdapter`), to recover `γ_rep` from the reported CQI before adding the student-gradient offset `γ̃`. This is the mechanism by which SALAD-CQI's adaptive cancellation works under constant report bias — the gradient operates on `γ̃`, and `γ_rep` is whatever the (possibly attacked) report says.

Both call sites use `DEFAULT_CQI_TABLE` (TS 38.214 Table 5.2.2.1-2, 256-QAM PDSCH), matching the offline harness's MCS table choice. The other CQI tables are exported for ablation runs but are not exercised in the v1 sweep.

## Schema fields produced

The reporter populates these `WheatleyCSIRecord` columns (schema v1.4) on the honest leg:

```
sinr_eff_db_reported   ← reconstruction step 4
cqi_honest             ← quantization step 3
ri_honest              ← passed through from the channel
pmi_honest             ← passed through from the channel
is_dl_layer_count      ← derived from rank
```

The attack injector at `src/attacks/injector.py` then writes the corresponding `*_attacked` columns for the attacked leg. The `attack_label_id` and `is_attacked` flags distinguish the two legs.

Owners: Ryan Barker (`@rcbarke`) primary; Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
