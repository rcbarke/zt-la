# `tests/unit/`

Per-module unit tests — 43 modules, ~19.5 kLOC. Each file targets one module (or one tight cluster) in `src/` and is the gate that module's primary owner runs before merging. Every test asserts deterministic behavior under fixed seeds — non-negotiable for the paired-experiment methodology that holds `x_t` constant across honest-vs-attacked legs.

## Channel, feedback, attacks

| Test module | Covers |
|---|---|
| `test_channels.py` | `channel/sionna_models.py` — shape, power conservation, seed reproducibility |
| `test_normalize_cfr_to_unit_power.py` | CFR unit-power normalization helper |
| `test_channel_rank_kwarg_seam.py` | The rank kwarg seam between the channel layer and the four-stage scheduler |
| `test_preferred_precoder.py` | `channel/preferred_precoder.py` — channel-preferred PMI per RI, sidecar regeneration |
| `test_urban_canyon_multiue_mimo.py` | The rank-2 `urban_canyon_multiue_mimo` channel preset |
| `test_csi_report.py` | `feedback/csi_report.py` — 4-bit CQI quantization, σ_meas, monotonicity |
| `test_attacks.py` | `attacks/{base,null,over_report,under_report,oscillatory,targeted_tail}.py` |
| `test_attacks_ri.py` | `attacks/{ri_inflate,ri_deflate}.py` — bounds, determinism |
| `test_attacks_pmi.py` | `attacks/pmi_randomize.py` — codebook validity |
| `test_attacks_harq.py` | `attacks/harq_tamper.py` — Bernoulli flip semantics |
| `test_attacks_composite.py` | `attacks/composite.py` — chaining, NullAttack identity |

## Link adaptation and four-stage scheduler

| Test module | Covers |
|---|---|
| `test_bler_curves.py` | `link_adaptation/bler_curves.py` — SALAD sigmoid table + Sionna BLER table round-trips |
| `test_link_adaptation.py` | `link_adaptation/{inner_loop,olla,salad}.py` — controller convergence under constant SINR |
| `test_salad_cqi_adapter.py` | `link_adaptation/salad.py::SALADCQILinkAdapter` — γ_rep + γ̃ semantics |
| `test_rank_selector.py` | `link_adaptation/rank_selector.py` — Stage 4a rank-selection policies |
| `test_codebook.py` | `link_adaptation/codebook.py` — TS 38.214 Type-I codebook |
| `test_precoder.py` | `link_adaptation/precoder.py` — precoder-mismatch dB penalty |
| `test_per_layer_sinr.py` | `compute_per_layer_sinr_db` — Stage 4c per-layer SINR split |

## Harness, schema, sweep

| Test module | Covers |
|---|---|
| `test_harness_schema.py` | `harness/schema.py` — record dataclass round-trip, registry consistency, HDF5 stability (schema v1.4) |
| `test_manifest_schema.py` | `scripts/01_generate_wheatley_csi.py` — manifest format invariants |
| `test_offline_runner_unit.py` | `harness/offline_runner.py` — `step()` semantics in isolation |
| `test_build_sinr_source.py` | `harness/offline_runner.py::build_sinr_source` |
| `test_resolve_n_jobs.py` | joblib worker-count resolution |
| `test_sweep_materializer.py` | `harness/sweep.py` — single-UE sweep expansion, v1 cardinality budget |
| `test_sweep_materializer_multiue.py` | `harness/sweep.py` — `num_ues` propagation, allocator stamping |
| `test_scenario_id_format.py`, `test_scenario_id_uniqueness.py` | Scenario-id grammar and uniqueness |
| `test_strength_axis_filter.py` | Strength-axis filtering in the Phase-4 emitters |
| `test_provenance_roundtrip.py` | Byte-equality anchor (gate (g) input) |

## Metrics and Phase-4 attack-impact

| Test module | Covers |
|---|---|
| `test_metrics.py` | `metrics/{bler_outage,deadline,stability,rue}.py` |
| `test_fairness.py` | `metrics/fairness.py` — Jain index, per-UE delivered-bits aggregation |
| `test_per_attack_metrics.py` | `attacks/impact/per_attack_metrics.py` — per-cell metric extraction |
| `test_per_attack_metrics_selective.py` | Per-attack metrics on the selective-attacker shards |
| `test_rue_emitter_selective.py` | `attacks/impact/rue_emitter.py` on the selective-attacker shards |
| `test_tables.py` | `attacks/impact/tables.py` — paper-table emitters |
| `test_dataset_description_walkers.py` | `attacks/impact/dataset_description.py` walkers |
| `test_discussion_headline_findings.py` | `attacks/impact/discussion.py` — headline-finding extraction |
| `test_paper_artifacts_metadata.py` | Paper-artifact metadata + SHA-256 indices |
| `test_phase_b_figures.py` | Sprint 10 Phase B figure helpers |

## Sprint-9 bug-surface and regression pins

| Test module | Covers |
|---|---|
| `test_sprint_9_1_bug_surface.py` | Records the v1.1 bug surface Sprint 9.2 closed (several nodes intentionally `xfail`) |
| `test_sprint_9_3_phase_b_regen_list.py` | Sprint 9.3 Phase B regen-list helper contracts |

## Environment and vendoring

| Test module | Covers |
|---|---|
| `test_environment.py` | Smoke-checks the venv is wired correctly |
| `test_third_party.py` | `ctl._third_party.import_salad()` lazy injection |
