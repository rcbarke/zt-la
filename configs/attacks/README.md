# `configs/attacks/`

Hydra YAML configs for the nine adversarial-feedback operators in `src/attacks/`. Each YAML carries a `name`, an integer `attack_label_id` (mirroring `src/harness/schema.py::ATTACK_LABEL_REGISTRY`), a `strength_grid` (or `codebook_sweep` for `pmi_randomize`), a `strength_field` declaring which operator parameter the grid drives, and a Hydra `operator: {_target_, ...}` block.

| YAML | ID | Threat family | Strength grid |
|---|---|---|---|
| `null.yaml` | 0 | (control) | `[0.0]` (identity) |
| `over_report.yaml` | 1 | CQI/SINR bias | `[0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 24.0, 27.0, 30.0]` dB (extended to 30 dB in Sprint 9.4) |
| `under_report.yaml` | 2 | CQI/SINR bias | same 15-point grid as `over_report`, applied as a negative offset |
| `oscillatory.yaml` | 3 | Oscillatory | `amplitude_db ∈ [0.0, 3.0, 6.0, 9.0, 12.0]` × `period_grid ∈ [2, 4, 8]` slots (period axis added Sprint 9.4) |
| `targeted_tail.yaml` | 4 | Targeted-tail | `strength_db ∈ [0.0, 3.0, 6.0, 9.0, 12.0]` × `predicate_k_grid ∈ [1, 2, 3]` (predicate-density axis added Sprint 9.4; `k=3` is the v1.1 default) |
| `harq_tamper.yaml` | 5 | HARQ-coupled | `p_flip ∈ [0.0, 0.05, 0.10, 0.15, 0.25, 0.50]` |
| `ri_inflate.yaml` | 6 | Spatial | `strength ∈ [0, 1, 2, 3]` (the codebook caps at rank 4) |
| `ri_deflate.yaml` | 7 | Spatial | `strength ∈ [0, 1, 2, 3]` |
| `pmi_randomize.yaml` | 9 | Spatial | `codebook_sweep` over named codebook geometry tuples |

Slot 8 (`ri_oscillatory`) in `ATTACK_LABEL_REGISTRY` is reserved; no `ri_oscillatory.yaml` is materialized in the v1 sweep.

The sweep materializer at `src/harness/sweep.py` reads each attack YAML's `strength_grid` and expands it in-place per `strength_field`; the `oscillatory` `period_grid` and `targeted_tail` `predicate_k_grid` are expanded as a cross product with the strength axis. The smoke YAML may carry per-attack `strength_grid` overrides (e.g. a single mid-range value) so the smoke is a 12-scenario CI gate rather than a representative sub-sample of v1.

The bare keyword `null` is quoted in every sweep YAML (`- "null"`) so PyYAML keeps it as the string `"null"` and the materializer resolves `configs/attacks/null.yaml`. The inner `name` field of `null.yaml` is `null_attack` to avoid downstream code collapsing the bare keyword to Python `None`.
