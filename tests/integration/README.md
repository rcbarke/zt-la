# `tests/integration/`

Cross-module integration tests — 41 modules. These exercise the offline runner end-to-end, the dataset acceptance gates, the Phase-4 paper-artifact pipeline, the Phase-ASR vignette pipeline, and the Phase 5–8 verifier / PPO-ZT-LA / defended-eval drivers against the harness contracts.

## Offline runner and paired-experiment core

| Test module | Covers |
|---|---|
| `test_offline_runner.py` | The big one. End-to-end runs of `(channel × attack × baseline)`; asserts the Boccuzzi RUE example yields ≈0.47, directional RUE signatures hold per attack class, paired runs differ only in attack-conditioned columns, traces round-trip through HDF5 losslessly, and the Sprint 8 attack-induced double-difference CI form matches gate (b) |
| `test_paired_run.py` | The honest-vs-attacked paired primitive; the null-attack leg is byte-equivalent to a no-attack run on the same seed |
| `test_multiue_runner.py` | Multi-UE runner — PRB-sum ≤ N_PRB^max, PF Jain dominates RR on non-degenerate channels |
| `test_multiue_scenario_dispatch.py` | Single-UE byte-equivalence under `num_ues=1`, multi-UE record count, allocator selection |
| `test_sionna_phy_source.py` | The PHY-driven SINR source replaces the analytic one without harness changes |
| `test_sionna_rt_scenes.py` | Each RT scene preset reproduces its analytical Doppler / norm signature |
| `test_rt_shared_cache.py` | The shared RT path-solver cache amortizes across scenarios sharing a partition key |

## Four-stage scheduler (Phase 4 Sprint 9.2–9.5)

| Test module | Covers |
|---|---|
| `test_harness_rank_propagation.py` | `run_offline` end-to-end with non-default four-stage-scheduler kwargs |
| `test_four_stage_plumbing.py` | The production `_execute_scenario` path forwards the four-stage kwargs (the test seam the Phase B v1 regen lacked) |
| `test_sprint_9_2_g7.py` | The Sprint 9.2 G7 acceptance gate — rank / precoder / per-layer-SINR propagation |
| `test_v11_byte_equality_under_ignore_report.py` | v1.1 byte-equality under `rank_selection_policy="ignore_report"` |
| `test_urban_canyon_multiue_mimo_plumbing.py` | Rank-2 `urban_canyon_multiue_mimo` end-to-end plumbing |
| `test_sprint_9_5.py` | Sprint 9.5 — gate (k) / gate (l), the Phase A diagnostic, and selective-attacker Jain |
| `test_phase4_strength_axis.py` | Phase-4 extended strength-grid materialization |

## Dataset acceptance gates and dataset generation

| Test module | Covers |
|---|---|
| `test_check_dataset.py` | The 13 acceptance gates (a–m) in `scripts/infra/check_dataset.py` |
| `test_smoke_sweep.py` | The 12-scenario smoke sweep finishes fast and produces a manifest passing the scoped gate subset |
| `test_tier_a_dryrun.py` | The Tier-A dryrun, including the OLLA-profile and RT-cache hit-rate checks |
| `test_generate_csi_regen_list.py` | The `--regen-list` CLI flag of `01_generate_wheatley_csi.py` |

## Phase-4 attack-impact and paper artifacts

| Test module | Covers |
|---|---|
| `test_attack_impact_replay.py` | `attacks/impact/replay.py` — frozen-release loader + paired-leg iterator against the real archive |
| `test_rue_emitter.py` | `attacks/impact/rue_emitter.py` — RUE table emission |
| `test_three_way_separation.py` | `attacks/impact/three_way_separation.py` — paired-bootstrap CI contrasts |
| `test_jain_fairness.py` | `attacks/impact/jain_fairness.py` — lockstep and selective Jain fairness |
| `test_flat_cell_attestation.py` | `attacks/impact/flat_cell_diagnostic.py` — eight-class verdict classification, byte-stable attestation |
| `test_paper_figures.py` | `scripts/10_make_paper_figures.py` — Fig. 1, Fig. 2, Fig. 2 supplementary |
| `test_paper_artifacts.py` | `scripts/11_make_paper_artifacts.py` — Tables 1–3, dataset description |
| `test_claim_coverage.py` | `src/validation/claim_coverage.py` — the G11 claim-coverage gate |
| `test_validate_asr.py` | `scripts/infra/validate_asr.sh` — the Phase-4 paper-artifact orchestrator |
| `test_milcom_calibration.py` | Calibration of the attack-impact contrasts against the MILCOM CSI-tampering reference |
| `test_csi_bias_reaches_controller_multirank.py` | End-to-end proof that CSI-bias attacks reach the controller on multi-rank channels (`HARNESS_BUGS.md` Bug 2 regression) |

## Phase-ASR vignettes

| Test module | Covers |
|---|---|
| `test_vignette_loader.py` | `attacks/impact/vignette_loader.py` — paired-leg replay for one vignette spec |
| `test_vignette_emit.py` | `attacks/impact/vignette_emit.py` — artifact emit + mechanism-predicate dispatch |
| `test_vignette_figures.py` | `scripts/12_make_vignette_figures.py` — panels + paper-figure overlays |
| `test_vignette_coverage.py` | `validation/vignette_coverage.py` — the Sprint-D forward/inverse gate |

## Phases 5–8: verifier, PPO-ZT-LA, defended evaluation

| Test module | Covers |
|---|---|
| `test_verifier_training_smoke.py` | `scripts/03_train_verifier.py` end-to-end on vignette previews (LFS-free) |
| `test_detection_eval_smoke.py` | `scripts/04_eval_detection.py` — stratified emission, gate-report wiring |
| `test_zt_env_replay.py` | `ZTLAEnv` over real frozen-release replay columns; paired-leg preservation inside rollouts |
| `test_train_ppo_smoke.py` | `scripts/05_train_ppo_zt_la.py` — dry-run gate, ladder dispatch, resume |
| `test_policy_runtime_replay.py` | `BoundedZTLAAdapter` in the real offline runner: DEF-G2 bit-exact `δ_ZT=0` passthrough; asserts `ScenarioReplay.from_columns` raises `EnvConfigError` naming the missing columns on mechanism vignettes (detection-side artifacts, not replay shards) |
| `test_resilient_la_replay.py` | `scripts/06_eval_resilient_la.py` — three-controller defended replay, per-stratum Pareto surface |
| `test_defended_rue_replay.py` | `scripts/07_eval_rue.py` — defended RUE emission over paired legs |
| `test_timing_compute_smoke.py` | `scripts/08_eval_timing_compute.py` — compute envelope + disclaimers |

Run only this suite when iterating on the harness:
```bash
pytest -q tests/integration/
```
