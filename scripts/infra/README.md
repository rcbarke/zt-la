# `scripts/infra/`

Build, validation, gating, profiling, and freeze tooling. Not phase-numbered because these scripts are crosscutting: they support every numbered `scripts/0N_*.py` entry point.

| Script | Purpose | Phase introduced |
|---|---|---|
| `verify_environment.py` | Sanity-check the `wheatley-csi` venv: Sionna PHY/SYS/RT, Mitsuba, Dr.Jit, PyTorch CUDA, SALAD imports, `ctl` package | 1 |
| `sync_third_party.sh` | Wrapper around `git submodule update --init --recursive` for the four `third_party/` submodules | 1 |
| `check_dataset.py` | Run the seven Sprint 7/8 acceptance gates (a–g) over a manifest. Exit 0 iff every non-skipped gate passes | 3 (Sprint 7) |
| `preflight_v1.py` | Smoke regen → Tier-A dryrun → smoke gate sweep. Greenlights the v1 overnight build | 3 (Sprint 7) |
| `extrapolate_tier_a.py` | Project full Tier-A wall-clock from a dryrun manifest. Emits green/yellow/red signals | 3 (Sprint 5.5) |
| `profile_olla.py` | cProfile harness for `OLLALinkAdapter.select_mcs`. Used to localize the OLLA-vs-SALAD per-scenario gap surfaced in the Sprint 5 smoke | 3 (Sprint 5.5) |
| `translate_cir_batch.py` | Batch SRK CIR translator. Reads a manifest, filters to Tier-B, writes one SRK CIR pack per `(channel, seed, mobility, n_slots)` partition | 3 (Sprint 6) |
| `probe_srk_passthrough.py` | SRK pass-through CIR layout diagnostic. Dumps the reference vs. translator-golden bytes when integration tests fail | 3 (Sprint 6) |
| `freeze_v1_release.py` | Stamp manifest as `frozen=true` + write release archive at `manifests/v1/release/wheatley_csi_v1__<short-sha>.json` | 3 (Sprint 7) |
| `validate_v1.sh` | **Phase 3 closing artifact.** Lint → tests → smoke → dryruns → preflight → full v1 build → 7 gates → freeze | 3 (Sprint 8) |

For the seven acceptance gates see `dataset/README.md` §4. For the v1 release contract see `dataset/wheatley_csi/README.md` §2.
