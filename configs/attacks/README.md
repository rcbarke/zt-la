# `configs/attacks/`

Hydra YAML configs for the nine adversarial-feedback operators in `src/attacks/`. Each YAML carries a `name`, an integer `attack_label_id` (mirroring `src/harness/schema.py::ATTACK_LABEL_REGISTRY`), a `strength_grid` (or `codebook_sweep` for `pmi_randomize`), a `strength_field` declaring which operator parameter the grid drives, and a Hydra `operator: {_target_, ...}` block.

| YAML | ID | Threat family | Strength grid |
|---|---|---|---|
| `null.yaml` | 0 | (control) | `[0.0]` (identity) |
| `over_report.yaml` | 1 | CQI/SINR bias | `[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]` dB |
| `under_report.yaml` | 2 | CQI/SINR bias | `[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]` dB |
| `oscillatory.yaml` | 3 | Oscillatory | Period / amplitude grid |
| `targeted_tail.yaml` | 4 | Targeted-tail | Predicate + offset grid |
| `harq_tamper.yaml` | 5 | HARQ-coupled | `p_flip ∈ {0.00, 0.05, 0.10, 0.15, 0.20, 0.50}` |
| `ri_inflate.yaml` | 6 | Spatial | Δr ∈ {1, 2, 3, 4} |
| `ri_deflate.yaml` | 7 | Spatial | Δr ∈ {1, 2, 3, 4} |
| `pmi_randomize.yaml` | 9 | Spatial | `codebook_sweep` |

The sweep materializer at `src/harness/sweep.py` reads each attack YAML's `strength_grid` and expands it in-place per `strength_field`. The smoke YAML may carry per-attack `strength_grid` overrides (e.g. a single mid-range value) so the smoke is a 12-scenario CI gate rather than a representative sub-sample of v1.

The bare keyword `null` is quoted in every sweep YAML (`- "null"`) so PyYAML keeps it as the string `"null"` and the materializer resolves `configs/attacks/null.yaml`. The inner `name` field of `null.yaml` is `null_attack` to avoid downstream code collapsing the bare keyword to Python `None`.
