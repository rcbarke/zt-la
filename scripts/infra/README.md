# `scripts/infra/`

Build, validation, gating, profiling, and freeze tooling. Not phase-numbered because these scripts are crosscutting: they support every numbered `scripts/0N_*.py` entry point.

| Script | Purpose | Phase introduced |
|---|---|---|
| `verify_environment.py` | Sanity-check the `wheatley-csi` venv: Sionna PHY/SYS/RT, Mitsuba, Dr.Jit, PyTorch CUDA, SALAD imports, `ctl` package | 1 |
| `sync_third_party.sh` | Wrapper around `git submodule update --init --recursive` for the four `third_party/` submodules | 1 |
| `check_dataset.py` | Run the seven Sprint 7/8 acceptance gates (a–g) over a manifest. Each gate self-skips when its prerequisite shards are absent or undersampled (see *Notes* below). Exit 0 iff every non-skipped gate passes | 3 (Sprint 7) |
| `preflight_v1.py` | Smoke regen → Tier-A dryrun → multi-UE dryrun → scoped smoke gate sweep. Greenlights the v1 overnight build | 3 (Sprint 7) |
| `extrapolate_tier_a.py` | Project full Tier-A wall-clock from a dryrun manifest. Emits green/yellow/red signals | 3 (Sprint 5.5) |
| `profile_olla.py` | cProfile harness for `OLLALinkAdapter.select_mcs`. Used to localize the OLLA-vs-SALAD per-scenario gap surfaced in the Sprint 5 smoke | 3 (Sprint 5.5) |
| `translate_cir_batch.py` | Batch SRK CIR translator. Reads a manifest, filters to Tier-B, writes one SRK CIR pack per `(channel, seed, mobility, n_slots)` partition | 3 (Sprint 6) |
| `probe_srk_passthrough.py` | SRK pass-through CIR layout diagnostic. Dumps the reference vs. translator-golden bytes when integration tests fail | 3 (Sprint 6) |
| `probe_generation_checkpoint.py` | Diagnose mid-sweep generation state (which scenarios live on disk, which provenance JSONs roundtrip). Used during Sprint 8.4's --resume debugging | 3 (Sprint 8.3) |
| `freeze_v1_release.py` | Stamp manifest as `frozen=true` + write release archive at `manifests/v1/release/wheatley_csi_v1__<short-sha>.json` | 3 (Sprint 7) |
| `validate_v1.sh` | **Single Phase 3 entry point.** Auto-detects build vs accept mode based on whether `manifests/v1/manifest.json` exists. Build mode: lint → tests → smoke → dryruns → preflight → full v1 build → 7 gates → freeze. Accept mode: lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 7 gates → freeze. | 3 (Sprint 8) |

## Notes on gate scoping

**Gate (a) min-N floor.** Gate (a) (Boccuzzi RUE regression) is calibrated against v1's 5-seed Tier-B AWGN+OLLA+null mass. It self-skips when fewer than 3 such shards are present (`_GATE_A_MIN_SHARDS` in `check_dataset.py`), because a paired bootstrap on N<3 produces a degenerate CI of ~zero width and cannot meaningfully test the `[0.45, 0.49]` anchor. The N=0 case is reported as "vacuous (smoke or partial sweep)"; the 0<N<3 case is reported as "requires ≥3 for a non-degenerate bootstrap CI." Do not lower this floor without revisiting the bootstrap variance assumption.

**Smoke vs. v1 gate scope.** `preflight_v1.py` invokes `check_dataset.py --gates f` on the smoke manifest (and `f,g` when `--bit-equality-anchor` is supplied via `_SMOKE_GATES_BASE`). The other gates either need multi-seed mass smoke deliberately doesn't produce — see the smoke YAML's 12-scenario / 1-seed grid — or are exercised separately by the smoke's own RUE-waste inequality test. Running the full gate set on smoke would either skip vacuously or fail on undersampled data, so the preflight intentionally restricts the surface. The v1 manifest gets the full `(a…g)` sweep.

For the seven acceptance gates see `dataset/README.md` §4. For the v1 release contract see `dataset/wheatley_csi/README.md` §2.
