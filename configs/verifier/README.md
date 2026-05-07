# `configs/verifier/`

Phase 5 stub. Detector hyperparameters for the four feature-fusion ablations land here once `src/verifier/` is populated.

| Planned YAML | Inputs |
|---|---|
| `reported_only.yaml` | `cqi_attacked`, `ri_attacked`, `pmi_attacked`, `sinr_eff_db_reported` |
| `harq_only.yaml` | `harq_feedback`, `bler_predicted`, `bler_observed`, OLLA/SALAD state |
| `srs_dmrs_only.yaml` | gNB-side evidence derived from `sinr_eff_db_true` |
| `fused.yaml` | All of the above + `olla_offset_db` + `salad_bias_score` + temporal residuals |

Empty by design until Phase 5.
