# `tests/unit/`

Per-module unit tests. Each test file targets one module in `src/` and is the gate that module's primary owner runs before merging.

| Test module | Covers |
|---|---|
| `test_bler_curves.py` | `link_adaptation/bler_curves.py` — SALAD sigmoid table + Sionna BLER table round-trips |
| `test_channels.py` | `channel/sionna_models.py` — shape, power conservation, seed reproducibility |
| `test_csi_report.py` | `feedback/csi_report.py` — 4-bit CQI quantization, σ_meas, monotonicity |
| `test_attacks.py` | `attacks/{base,null,over_report,under_report,oscillatory,targeted_tail}.py` |
| `test_attacks_ri.py` | `attacks/{ri_inflate,ri_deflate}.py` — bounds, determinism |
| `test_attacks_pmi.py` | `attacks/pmi_randomize.py` — codebook validity |
| `test_attacks_harq.py` | `attacks/harq_tamper.py` — Bernoulli flip semantics |
| `test_attacks_composite.py` | `attacks/composite.py` — chaining, NullAttack identity |
| `test_link_adaptation.py` | `link_adaptation/{inner_loop,olla,salad}.py` — controller convergence under constant SINR |
| `test_salad_cqi_adapter.py` | `link_adaptation/salad.py::SALADCQILinkAdapter` — γ_rep + γ̃ semantics, vanilla equivalence under no report |
| `test_harness_schema.py` | `harness/schema.py` — record dataclass round-trip, registry consistency, HDF5 stability |
| `test_manifest_schema.py` | `scripts/01_generate_wheatley_csi.py` — manifest format invariants |
| `test_metrics.py` | `metrics/{bler_outage,deadline,stability,rue}.py` |
| `test_fairness.py` | `metrics/fairness.py` — Jain index, per-UE delivered-bits aggregation, edge cases (Sprint 8) |
| `test_offline_runner_unit.py` | `harness/offline_runner.py` — `step()` semantics in isolation |
| `test_provenance_roundtrip.py` | Sprint 5 → Sprint 8 byte-equality anchor (gate (g) input) |
| `test_sweep_materializer.py` | `harness/sweep.py` — single-UE sweep expansion |
| `test_sweep_materializer_multiue.py` | `harness/sweep.py` — `num_ues` propagation, allocator stamping (Sprint 8) |
| `test_build_sinr_source.py` | `harness/offline_runner.py::build_sinr_source` |
| `test_environment.py` | Smoke checks the venv is wired correctly |
| `test_third_party.py` | `ctl._third_party.import_salad()` lazy injection |

Each test asserts deterministic behavior under fixed seeds — non-negotiable for the paired-experiment methodology that holds `x_t` constant across honest-vs-attacked legs.
