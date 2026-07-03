# `src/verifier/`

ZT-LA Stage 1 — intrusion detection. Computes the calibrated trust score `z_t = V(x̂_t, x_t^gNB, h_t, o_t)` from reported CSI and gNB-observable evidence (SRS, DMRS, HARQ ACK/NACK, BLER history, OLLA/SALAD state). Convention: **larger `z_t` indicates lower trust.**

**Status: Phase 5 complete.** Sprints 5.1 (feature front end), 5.2 (MoE
detector + ablation grid), 5.3 (splits + training driver), and 5.4
(calibration) are complete; Phase 6 (stratified detection eval) is next.
Phases 1-4 are closed; the Wheatley-CSI v1.2 dataset and the RQ1
attack-impact analysis the verifier trains and evaluates against are
complete.

| Module | Status | Purpose |
|---|---|---|
| `features.py` | done (5.1) | Cross-layer residuals: reported-vs-inferred SINR disagreement, RI plausibility, ACK/NACK surprise, OLLA offset drift, SALAD effective-SINR drift, RUE-waste growth. Pure, torch-free; 17 features across 5 disjoint streams |
| `gnb_evidence.py` | done (5.1) | Oracle-mediated gNB evidence (`sinr_true_db` + four-stage-scheduler truth). The one module Foresight rewrites to swap the oracle for cuSense DMRS delay-Doppler |
| `models.py` | done (5.2) | `ZTCSIVerifier`: MoE ensemble, one shallow expert per evidence stream + a gating network. Ablation-native (per-expert stream mask); lazy torch import |
| `ablations.py` | done (5.2) | Six-cell feature-ablation grid: reported-only / HARQ-only / channel-ref-only / four-stage-spatial-only / controller-state-only / full-fusion |
| `train.py` | done (5.3) | `train_verifier(cfg)` + the YAML-tunable experiment-config surface (called from `scripts/03_train_verifier.py`). Deterministic; byte-stable provenance JSON |
| `calibrate.py` | done (5.4) | `calibrate_threshold(scores, labels, cfg)`: `theta_trust` sweep, operating-point curve, ECE + reliability, event-window-only targeted-tail miss rate. Four selection objectives (`youden_j` / `f1` / `balanced_accuracy` / `min_fr_at_target_fa`). Torch-free pure core; lazy-torch `calibrate_checkpoint` wrapper. Byte-stable frozen `*.calibration.json` |

The dataset-side `dataset/wheatley_csi/{loaders,splits}.py` (Sprint 5.3) feed
this stage: `loaders.py` builds `FeatureBundle` matrices from frozen HDF5
shards or vignette previews through the single `features.build_verifier_features`
front end; `splits.py` builds blocked K-fold (block on scenario, co-locate
paired legs) and OOD-by-attack-family partitions.

Per `docs/architecture.md` §4 and `docs/metrics.md` §3, the verifier is a **narrowly scoped CSI plausibility test**, not a complete intrusion-detection system. We will report false accepts, false rejects, detection delay, calibration error, and stratified results per channel / mobility / traffic / unseen-attack-intensity — never a single-number average accuracy.

Owners: Ryan Barker (`@rcbarke`) primary; Julia Boone (`@jcboone`) secondary.
