# `configs/verifier/`

Phase 5 stub — **Phase 5 is the next phase**. Detector hyperparameters for the feature-fusion ablations land here once `src/verifier/` is populated. The verifier's central novelty is a Mixture-of-Experts (MoE) anomaly-detection ensemble; the ablation configs below select which evidence streams the experts consume.

| Planned YAML | Inputs |
|---|---|
| `reported_only.yaml` | `cqi_attacked`, `ri_attacked`, `pmi_attacked`, `sinr_eff_db_reported` |
| `harq_only.yaml` | `harq_feedback`, `bler_predicted`, `bler_observed`, OLLA/SALAD state |
| `srs_dmrs_only.yaml` | gNB-side evidence derived from `sinr_eff_db_true` |
| `fused.yaml` | All of the above + `olla_offset_db` + `salad_bias_score` + temporal residuals |

Empty by design until Phase 5.
