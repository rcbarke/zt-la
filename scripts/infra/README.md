# `scripts/infra/`

Build, validation, gating, profiling, freeze, and root-cause-analysis tooling. Not phase-numbered because these scripts are crosscutting: they support every numbered `scripts/0N_*.py` entry point.

## Core build / validation / freeze tooling

| Script | Purpose | Phase introduced |
|---|---|---|
| `verify_environment.py` | Sanity-check the `wheatley-csi` env: Sionna PHY/SYS/RT, Mitsuba, Dr.Jit, PyTorch CUDA, SALAD imports, `ctl` package | 1 |
| `sync_third_party.sh` | Wrapper around `git submodule update --init --recursive` for the `third_party/` submodules | 1 |
| `check_dataset.py` | Run the 13 acceptance gates (a–m) over a manifest. Each gate self-skips when its prerequisite shards are absent or undersampled. Exit 0 iff every non-skipped gate passes | 3 (Sprint 7); extended through Phase 4 |
| `preflight_v1.py` | Smoke regen → Tier-A dryrun → multi-UE dryrun → scoped smoke gate sweep. Greenlights the v1 overnight build | 3 (Sprint 7) |
| `extrapolate_tier_a.py` | Project full Tier-A wall-clock from a dryrun manifest. Emits green/yellow/red signals | 3 (Sprint 5.5) |
| `profile_olla.py` | cProfile harness for `OLLALinkAdapter.select_mcs` | 3 (Sprint 5.5) |
| `translate_cir_batch.py` | Batch SRK CIR translator. Reads a manifest, filters to the SRK-eligible Tier-B subset, writes one SRK CIR pack per `(channel, seed, mobility, n_slots)` partition | 3 (Sprint 6) |
| `probe_srk_passthrough.py` | SRK pass-through CIR layout diagnostic. Dumps reference vs. translator-golden bytes when integration tests fail | 3 (Sprint 6) |
| `probe_generation_checkpoint.py` | Diagnose mid-sweep generation state (which scenarios live on disk, which provenance JSONs round-trip) | 3 (Sprint 8.3) |
| `freeze_v1_release.py` | Stamp manifest as `frozen=true` + write release archive at `manifests/v1/release/wheatley_csi_v1__<short-sha>.json` | 3 (Sprint 7) |
| `attest_flat_cells.py` | Phase-4 flat-cell attestation CLI. Walks a frozen release archive and classifies every empirically-flat `(channel, attack, baseline, strength)` cell into one of eight verdict classes; raises on any `unexplained` cell | 4 (Sprint 9.1) |
| `validate_v1.sh` | **Dataset entry point.** Auto-detects build vs accept mode. Build: lint → tests → smoke → dryruns → preflight → full v1 build → 13 gates → freeze. Accept: lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 13 gates → freeze. Composite modes: `--mode close-phase-4`, `--mode close-phase-asr`, `--mode close-defense` (see below) | 3 (Sprint 8); composite modes added Phases 4–8 |
| `validate_asr.sh` | **Phase-4 paper-artifact orchestrator.** Sister script to `validate_v1.sh`. Runs `10_make_paper_figures.py` + `11_make_paper_artifacts.py` and gates G8–G11 over the emitted artifact set. Modes: `build`, `accept`, `dryrun` | 4 (Sprint 10) |
| `validate_asr_vignettes.sh` | **Phase-ASR vignette orchestrator.** Emits `data_samples/` and gates ASR-G1 through ASR-G5 | 4-supp (Phase ASR) |
| `validate_defense.sh` | **Phase-6/8 defense orchestrator.** Gates the RQ2 detection surface (RQ2-G1 finiteness, RQ2-G2 directional ablation monotonicity, RQ2-G3 event-window targeted-tail integrity, RQ2-G4 oracle provenance) and the RQ3/4/5 defense surface (DEF-G1 finiteness+provenance, DEF-G2 LUT-preservation + bit-exact `δ_ZT=0` passthrough attestation, DEF-G3 no self-inflicted DoS, DEF-G4 goodput non-fabrication, DEF-G5 banded claim coverage against `results/defense/defense_metrics.json`). Exits 0 iff Step-0 sanity and every gate pass; the retained Step-2 whole-emit byte-equality re-run modes are report-only (PASS/DIVERGED, never fatal — Sprint 8.5 revision) | 6 (Sprint 6.3); extended Phase 8 (Sprint 8.5) |

## Sprint-9 root-cause-analysis and regen-list tooling

Phase 4's Sprint 9 closed a series of real-data bugs that synthetic fixtures did not expose. Each investigation left behind a standalone diagnostic; they are retained because they are the fastest way to re-confirm a finding if a future regen perturbs the dataset.

| Script | Purpose |
|---|---|
| `confirm_salad_cqi_init_fix.py` | Preemptive confirmation of the SALAD-CQI `sinr_init_db` fix before paying for a regen |
| `diagnose_live_manifest.py` | Schema-correct diagnostic operating directly on the on-disk manifest (no freeze dependency) |
| `diagnose_multiue_threshold.py` | `urban_canyon_multiue` null-leg BLER-threshold diagnostic |
| `diagnose_rt_sinr_rca.py` | RT SINR root-cause diagnostic against the live manifest and real LFS-pulled shards |
| `validate_rt_sinr.py` | Pre-regen RT SINR validation harness running the exact runner SINR pipeline |
| `diagnose_salad_family_bler.py` | SALAD-family null-leg BLER diagnostic across all channels |
| `diagnose_salad_harq_pairing.py` | SALAD HARQ-feedback-pairing diagnostic |
| `diagnose_salad_student_convergence.py` | SALAD student-convergence / knowledge-distillation-period characterizer |
| `trace_salad_controller_state.py` | Per-slot SALAD controller-state tracer |
| `diagnose_gate_c_phase_c_coverage.py` | Gate (c) selective-attacker coverage diagnostic |
| `build_sprint_9_3_phase_b_regen_list.py` | Builds `sprint_9_3_phase_b_regen_list.json` — the explicit multi-rank spatial-attack scenario_ids Phase B regenerates |
| `build_sprint_9_5_phase_a_regen_list.py` | Builds `sprint_9_5_phase_a_regen_list.json` |
| `build_sprint_9_7_phase_c_regen_list.py` | Builds `sprint_9_7_phase_c_regen_list.json` |

The `sprint_9_*_regen_list.json` files are the frozen scenario-id lists those builders produced; the regenerators consume them so a regen touches only the shards a sprint actually changed.

## The 13 acceptance gates (a–m)

`check_dataset.py` runs gates a–m. Gates a–g are the original Phase-3 suite; gates h–m were added through Phase 4 to cover MIMO rank coverage, the OLLA NACK-transition cliff, the multi-UE null threshold, per-UE differentiated separation, and three-way separation on multi-rank channels. See `dataset/README.md` §4 for the full gate table.

**Gate (a) min-N floor.** Gate (a) (Boccuzzi RUE regression) is calibrated against v1's 5-seed Tier-B AWGN+OLLA+null mass. It self-skips when fewer than `_GATE_A_MIN_SHARDS` (3) such shards are present, because a paired bootstrap on N<3 produces a degenerate CI. Do not lower this floor without revisiting the bootstrap variance assumption.

**Smoke vs. v1 gate scope.** `preflight_v1.py` invokes `check_dataset.py` with a restricted gate subset on the smoke manifest. The other gates either need multi-seed mass smoke deliberately does not produce or are exercised separately. The v1 manifest gets the full a–m sweep.

## The composite closing gates

Each phase closes via a composite mode on `validate_v1.sh`:

```bash
bash scripts/infra/validate_v1.sh --mode close-phase-4     # a–m + G8–G11
bash scripts/infra/validate_v1.sh --mode close-phase-asr   # + ASR-G1–G5
bash scripts/infra/validate_v1.sh --mode close-defense     # validate_asr.sh + validate_defense.sh
```

`--mode close-phase-4` chains `validate_v1.sh --mode accept` (leg 1: ruff + pytest + the 13 dataset gates a–m + freeze) and `validate_asr.sh --mode accept` (leg 2: G8–G11); Phase 4 closed when **G1–G11 were simultaneously green**. `--mode close-phase-asr` adds the vignette leg (ASR-G1–G5). `--mode close-defense` (Sprint 8.5) chains `validate_asr.sh --mode accept` (unchanged) with `validate_defense.sh --mode accept` and **returns exit 0 iff Step-0 sanity and every RQ2/DEF gate pass — byte-equality re-runs never gate the exit code** (they are logged as advisories, because the materializer blocks regenerated during RL/AD tuning void byte-comparisons against pre-regeneration emits; within-emit determinism and the DEF-G2 per-trace attestation remain enforced). All composites are green at the Phase-8 defense close (`results/rq2/rq2_gate_report.json`, `results/defense/def_gate_report.json`).

`freeze_v1_release.py` re-freezes the manifest on every acceptance pass, so the `release/` directory accumulates an archive lineage; the load-bearing anchor every closed phase pins to is `wheatley_csi_v1__57942482e4f4.json`, documented in `dataset/wheatley_csi/manifests/v1/release/README.md`.

For the v1 release contract see `dataset/wheatley_csi/README.md` §2.
