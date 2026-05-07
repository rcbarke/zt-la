# `tests/integration/`

Cross-module integration tests. These exercise the offline runner end-to-end against the harness contracts that Sprint 5 / Sprint 7 / Sprint 8 introduced.

| Test module | Covers |
|---|---|
| `test_offline_runner.py` | The big one. End-to-end runs of `(channel × attack × baseline)` for small slot counts; asserts (a) Boccuzzi RUE example yields ≈0.47 under documented assumptions (regression gate), (b) directional RUE signatures hold per attack class, (c) paired runs differ only in attack-conditioned columns, (d) trace round-trips through HDF5 losslessly, (e) the Sprint 8 attack-induced double-difference CI form matches gate (b) |
| `test_paired_run.py` | The honest-vs-attacked paired primitive. Asserts the null-attack leg is byte-equivalent to a no-attack run on the same seed |
| `test_check_dataset.py` | Each of the seven acceptance gates (a–g) in `scripts/infra/check_dataset.py` |
| `test_smoke_sweep.py` | The 12-scenario smoke sweep finishes in <5 minutes and produces a manifest that passes gates (a), (f), (g) |
| `test_tier_a_dryrun.py` | The Tier-A 12-scenario dryrun. Includes `test_olla_profile_no_per_slot_hot_spot` and `test_rt_path_solver_cache_hit_rate` |
| `test_multiue_runner.py` | Sprint 3 multi-UE runner. Asserts PRB-sum ≤ N_PRB^max, PF Jain dominates RR on non-degenerate channels, every UE round-trips through HDF5 |
| `test_multiue_scenario_dispatch.py` | Sprint 8. Single-UE byte-equivalence under `num_ues=1`, multi-UE record count, allocator selection |
| `test_sionna_phy_source.py` | The PHY-driven SINR source replaces the analytic one without harness changes |
| `test_sionna_rt_scenes.py` | Each scene preset reproduces its analytical Doppler / norm signature |
| `test_rt_shared_cache.py` | The shared RT path-solver cache amortizes across scenarios sharing `(scene_id, num_slots, seed, sinr_id, device)` |

Run only this suite when iterating on the harness:
```bash
pytest -q tests/integration/
```
