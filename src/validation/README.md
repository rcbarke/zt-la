# `src/verifier/`

ZT-LA Stage 1 — intrusion detection. Computes the calibrated trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)` from reported CSI and gNB-observable evidence (SRS, DMRS, HARQ ACK/NACK, BLER history, OLLA/SALAD state). Convention: **larger `z_t` indicates lower trust.**

**Status: designed in §IV; module surface is stubbed; implementation is Phase 5.**

| Module | Status | Purpose |
|---|---|---|
| `features.py` | ⏳ | Cross-layer residuals: reported-vs-inferred SINR disagreement, RI plausibility, ACK/NACK surprise, OLLA offset drift, SALAD bias-score drift |
| `gnb_evidence.py` | ⏳ | SRS / DMRS / HARQ / BLER-history feature extraction from the trace |
| `models.py` | ⏳ | Calibrated supervised anomaly detectors (one per ablation) |
| `train.py` | ⏳ | Verifier training entry point (called from `scripts/03_train_verifier.py`) |
| `calibrate.py` | ⏳ | Threshold / temperature calibration |
| `ablations.py` | ⏳ | Reported-only / HARQ-only / SRS-DMRS-only / fused configurations |

Per `docs/architecture.md` §4 and `docs/metrics.md` §3, the verifier is a **narrowly scoped CSI plausibility test**, not a complete intrusion-detection system. We will report false accepts, false rejects, detection delay, calibration error, and stratified results per channel / mobility / traffic / unseen-attack-intensity — never a single-number average accuracy.

Owners: Ryan Barker (`@rcbarke`) primary; Julia Boone (`@jcboone`) secondary.
