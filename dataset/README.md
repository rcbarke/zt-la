# `dataset/`

Wheatley-CSI dataset root. Closing the Loop's offline corpus and the input every downstream phase (4 attack-impact, 5–6 verifier, 7–8 PPO-ZT-LA, 9 SRK online) trains and evaluates against. **Phase 3 produced the frozen v1 dataset, and every downstream phase — Phase 4 / Phase ASR (RQ1), Phases 5–6 (RQ2 verifier), and Phases 7–8 (RQ3–RQ5 PPO-ZT-LA defense) — has now closed against the v1.2 release archive**, so this README documents the v1.2 release and the thirteen acceptance gates that produced it.

> **Wheatley-CSI** — *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.*
> The acronym is the headline contribution of the dataset: every shard records both the channel-grounded state `x_t` and the scheduler-reported state `x̂_t`, side-by-side, on the same channel realization, so the `x_t ≠ x̂_t` gap exposed by adversarial feedback can be studied as a counterfactual rather than as natural channel noise.

**Dataset availability.** The frozen Wheatley-CSI v1.2 dataset, using schema v1.4 and cryptographically signed release archive SHA-`57942482e4f4`, is available at [https://drive.google.com/drive/folders/1Qbo7tfwOG_mfZm-C-sKiYVGZCRnBTIee?usp=drive_link](https://drive.google.com/drive/folders/1Qbo7tfwOG_mfZm-C-sKiYVGZCRnBTIee?usp=drive_link). v1.2 is the first release that supports the three-way controller-separation claim across every Tier-A / Tier-B (channel, attack, baseline) cell — the v1.1 anchor and the post-Sprint-9.8 anchor predate the three bug fixes documented in `HARNESS_BUGS.md` (OLLA `delta_up` 9× compression, Stage 4d controller-input bypass on multi-rank channels, urban-canyon SINR pipeline) and are not byte-equal to v1.2.

---

## 1. What is in `dataset/`

```
dataset/
├── README.md                           # This file
├── wheatley_csi/
│   ├── README.md                       # Schema/manifest contract; consumer-facing
│   ├── manifests/
│   │   ├── smoke/                      # 12-scenario CI gate (gate-(g) byte-equality anchor)
│   │   ├── dryrun_tier_a/              # 12-scenario Tier-A wall-clock dryrun
│   │   ├── dryrun_multiue/             # 2-scenario multi-UE dispatch dryrun
│   │   └── v1/                         # Frozen 28,695-scenario release
│   │       ├── manifest.json
│   │       ├── <scenario shards>.h5
│   │       ├── <scenario shards>.provenance.json
│   │       └── release/
│   │           ├── wheatley_csi_v1__<short-sha>.json   # frozen release archives
│   │           └── README.md                          # release lineage + carve-out audit trail
│   ├── loaders.py                      # Verifier/PPO data surface: HDF5 + vignette-preview loaders → FeatureBundle (Sprint 5.3)
│   └── splits.py                       # Blocked K-fold (pair_group) + OOD-by-attack-family splits (Sprint 5.3)
└── manifests/                          # Top-level pointer (release archives mirror here)
```

Per-scenario shards land at `<output_root>/<scenario_id>.h5` with a sibling `<scenario_id>.provenance.json`. The aggregator emits `<output_root>/manifest.json` and `freeze_v1_release.py` writes a release archive at `<output_root>/release/wheatley_csi_v1__<short-sha>.json`.

---

## 2. Canonical artifacts

* **Schema** — canonical at `src/harness/schema.py`. Defines `WheatleyCSIRecord`, `SCHEMA_VERSION` (currently `"1.4"`), `ATTACK_LABEL_REGISTRY`, `CHANNEL_REGISTRY`, `BASELINE_REGISTRY`, `ALLOCATOR_REGISTRY`, `RANK_SELECTION_POLICY_REGISTRY`, plus the `save_trace_hdf5` / `load_trace_hdf5` round-trip. Per-slot record (one record per scheduling slot per UE) so Phase 5+ training can choose its own sliding-window size.
* **Generator** — canonical at `scripts/01_generate_wheatley_csi.py`. Reads `configs/sweep/{smoke,dryrun_tier_a,dryrun_multiue,v1}.yaml`, dispatches via `joblib.Parallel`, emits per-scenario HDF5 shards plus per-scenario `provenance.json` files, then aggregates per-shard summaries into `manifests/<sweep>/manifest.json`.
* **Sweep materializer** — `src/harness/sweep.py`. Turns a sweep YAML into a deterministic, byte-stable list of `ScenarioSpec` rows so two consecutive runs of the same YAML at the same git commit produce byte-equal provenance JSONs (gate (g)).
* **Acceptance gates** — `scripts/infra/check_dataset.py`. Thirteen gates (a–m) over a manifest; exit code 0 iff every non-skipped gate passes.
* **Freezer** — `scripts/infra/freeze_v1_release.py`. Stamps `frozen=true` / `frozen_at` / `manifest_sha256` and writes the release archive.
* **Closing artifact** — `scripts/infra/validate_v1.sh`. The single Phase 3 entry point. Auto-detects build vs accept mode based on whether the v1 manifest is on disk: build mode runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 13 gates → freeze; accept mode runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 13 gates → freeze. `--mode close-phase-4` chains the Phase 4 paper-artifact pass (`validate_asr.sh`); `--mode close-phase-asr` additionally chains the Phase-ASR vignette pass (`validate_asr_vignettes.sh`), gating ASR-G1 through ASR-G5.

---

## 3. Wheatley-CSI v1.2 — what shipped

The frozen v1.2 manifest carries **28,695 scenarios** across two tiers and six materializer blocks. The cube grew through Phase 3, Phase 4, and Phase ASR Analysis: Phase 3 froze the original 3,381-scenario single-UE / Tier-B / lockstep-multi-UE corpus; Phase 4 Sprints 9.3–9.8 added MIMO axes, extended strength grids, and the per-UE selective-attacker blocks (taking the cube to 13,443); the Sprint 9.6 seed-unification then bumped every Tier-A and multi-UE block to the universal 5-seed paired-bootstrap methodology stated in paper Sec. VI / Sec. VII, taking the cube to its current 28,695. The Sprint 9.5 v1.2 regen (Sprint-9.5 bug-hunt, `HARNESS_BUGS.md` Bugs 1–3) then rewrote every shard's contents while leaving the cardinality unchanged.

| Materializer block | Scenarios | Geometry | Notes |
|---|---|---|---|
| `tier_a` | 18,480 | 4 channels (AWGN, TDL-C, TDL-D, CDL-A); SISO, 1 UE | Offline-only; nine attack operators across their strength grids; 2 traffic × 2 mobility × **5 seeds** (Sprint 9.6 unification, up from 1 in v1.1) |
| `tier_b` | 3,015 | 3 channels (AWGN, TDL-C, TDL-D); SISO, 1 UE | SRK-online-eligible; CSI-only + `harq_tamper` attacks; 5 seeds |
| `tier_a_multiue` | 780 | `urban_canyon_multiue` (Sionna RT, 4 vehicle UEs, rooftop BS) | Lockstep tampering; OLLA/SALAD/SALAD-CQI × {PF, RR}; 5 seeds (Sprint 9.6 unification, up from 2) |
| `tier_b_mimo` | 300 | TDL-C, TDL-D at rank-2 (2×2 MIMO) | Spatial-attack axis; 5 seeds (Sprint 9.3 Phase A) |
| `tier_a_multiue_selective_csi` | 5,400 | `urban_canyon_multiue`; per-UE selective CSI tampering | 4 target UEs × selective CSI attacks across their strength grids × 3 baselines × 2 allocators × 5 seeds (Sprint 9.5 Phase B) |
| `tier_a_multiue_selective_spatial` | 720 | `urban_canyon_multiue_mimo` (rank-2, 2×4 RT) | Per-UE selective RI/PMI tampering (Sprint 9.5 Phase C / Sprint 9.8) |
| **Total** | **28,695** | 7 channel registry slots (6 exercised; `cdl_a_rt` reserved) | 9 attack operators, 3 inner baselines, 2 allocators |

Tier A totals 25,380 scenarios (`tier_a` + `tier_a_multiue` + `tier_a_multiue_selective_csi` + `tier_a_multiue_selective_spatial`); Tier B totals 3,315 (`tier_b` + `tier_b_mimo`). Both splits are reproducible byte-for-byte from `configs/sweep/v1.yaml` via `src/harness/sweep.py::materialize_sweep`, pinned by `tests/unit/test_sweep_materializer.py::TestV1Sweep::test_v1_cardinality_in_budget`, and gate (f) checks the 28,695-shard count against the frozen manifest.

200 slots per scenario by default. The total compressed working set on disk is approximately **3.8 GB** with gzip HDF5 chunking. The Tier-B block is SRK-online-eligible (the SRK CUDA emulator can faithfully reproduce SISO/single-UE/AWGN-TDL/stationary/low-rate-UDP scenarios); every other block is offline-only (CDL-A path solving, multi-UE RT scenes, saturating eMBB traffic, non-zero mobility, and rank-2 spatial geometry are not online-eligible). The manifest carries a per-scenario `tier` flag and `online_eligible` boolean; the online follow-on's replay script filters on these without re-reading the sweep YAML. Build wall-clock is **~7–11 h** on an RTX 4090, dominated by the urban-canyon and rank-2 ray-tracing path solvers.

**Tier rationale.** Tier A is everything Sionna can do that SRK cannot — CDL-A, MU-MIMO multi-UE urban-canyon scenes, eMBB saturation, non-zero mobility, the spatial attack surface (RI/PMI). Tier B is the strict subset SRK's SISO CUDA channel emulator + RFSim transport harness can reproduce online (`docs/srk_notes.md` §4).

**Schema version.** v1.4, shipped in Phase 4 Sprint 9.2. v1.0 was the Phase 2 Sprint 5 baseline; v1.1 added RI/PMI honest+attacked columns, `harq_tampered`, `is_dl_layer_count`, the spatial/HARQ attack labels, and the `salad_cqi` baseline; v1.2 added `ue_id` for the multi-UE runner; v1.3 added `allocator_id` to distinguish PF / round-robin / "none"; v1.4 added the five four-stage-scheduler columns (`scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`, `rank_selection_policy_id`). Legacy v1.3 shards round-trip cleanly under the v1.4 reader via sentinel synthesis. The v1.2 *dataset* regen (`HARNESS_BUGS.md` Bugs 1–3) did not bump the *schema* version because no per-record columns were added or removed — every shard's contents changed, but the column set is unchanged.

**Registries.** `ATTACK_LABEL_REGISTRY` enumerates `{0: null, 1: over_report, 2: under_report, 3: oscillatory, 4: targeted_tail, 5: harq_tamper, 6: ri_inflate, 7: ri_deflate, 8: ri_oscillatory, 9: pmi_randomize, 10: composite}`. `CHANNEL_REGISTRY` enumerates `{0: awgn, 1: tdl_c, 2: tdl_d, 3: cdl_a, 4: cdl_a_rt, 5: urban_canyon_multiue, 6: urban_canyon_multiue_mimo}` (slot 4 `cdl_a_rt` is a reserved registry slot with no v1 scenarios). `BASELINE_REGISTRY` enumerates `{0: olla, 1: salad, 2: hard_guard_olla, 3: ppo_zt_la, 4: salad_cqi, 5: pf, 6: round_robin}` (slots 2/3 are realized by the Phase-7 defensive controllers — `link_adaptation/hard_guard.py` and `ppo_zt_la/policy_runtime.py`; slots 5/6 are nominal because the per-record `baseline_id` records the inner controller while a sibling `allocator_id` records PF/RR through `ALLOCATOR_REGISTRY = {0: none, 1: pf, 2: round_robin}`). `RANK_SELECTION_POLICY_REGISTRY` enumerates `{0: ignore_report, 1: trust, 2: clip_to_true}`.

---

## 4. The thirteen acceptance gates

`scripts/infra/check_dataset.py manifest.json` exits 0 iff every non-skipped gate passes. The gate set grew from the original seven (a–g) to thirteen (a–m) over Phase 4 Sprints 7-RCA, 9.3, 9.4, and 9.5.

| Gate | Property |
|---|---|
| (a) | **Boccuzzi RUE regression** — 95% paired-bootstrap CI on `rue_sched` over Tier-B AWGN/OLLA/null shards lies in the v1 band `[0.38, 0.50]` (anchored on the published ≈ 0.47 5G downlink RUE baseline) |
| (b) | **Directional CSI signature** — `delta_OLLA − delta_SALAD` has a strictly positive 95% paired-CI lower bound on every Tier-B channel, where `delta = rue_waste(over_report) − rue_waste(null)` |
| (c) | **Multi-rank coverage** — ≥ 90% rank-perturbation coverage under `ri_inflate.strength=3`; the `is_attacked`-masked coverage formula (Sprint 9.8) handles the per-UE selective-attacker convention |
| (d) | **Strength-monotonic HARQ-tamper divergence** — `MCS-divergence(p=0.25) − MCS-divergence(p=0.05)` has a strictly positive 95%-CI lower bound on vanilla SALAD |
| (e) | **Multi-UE Jain fairness** — Jain throughput-index over PF Tier-A multi-UE shards lies in `[0.85, 1.0]`, with the Phase 3 degraded-mode PRB-Jain fallback when the PF allocator produces zero decoded slots |
| (f) | **Manifest checksum integrity** — every shard's recorded `shard_sha256` equals the on-disk content hash |
| (g) | **Byte-equality regression** — provenance JSONs are byte-equal against the smoke anchor |
| (h) | **Scenario-id uniqueness** — every manifest entry has a unique `scenario_id` (added Sprint 7-RCA after the `harq_tamper` precision collision) |
| (i) | **MIMO rank coverage** — the rank-2 `tier_b_mimo` shards reach `scheduled_rank ≥ 2` on every spatial-attack cell, with rank-1 evidence present (Sprint 9.3) |
| (j) | **OLLA NACK transition** — the OLLA BLER cliff peaks and the NACK-adaptation pair drops below half-peak on TDL-C+OLLA+over_report (Sprint 9.4) |
| (k) | **Urban-canyon multi-UE null threshold** — every `urban_canyon_multiue`+null cell has mean BLER < 0.15 after the Sprint 9.5 BS-power calibration fix |
| (l) | **Per-UE differentiated separation** — the selective-attacker blocks produce ≥ 1 separating cell each in the CSI (Phase B) and spatial (Phase C) subsets (Sprint 9.5) |
| (m) | **Three-way separation on multi-rank channels** — no SILENT baseline, spatial-attack harm demonstrated, and all three baselines HARMED on some cell (Sprint 9.7 HARMED/INERT/ADAPTED/SILENT taxonomy) |

Gate (b) uses the Sprint 8 attack-induced double-difference form (paired by seed within baseline, then differenced across baselines) rather than an absolute-waste comparison: vanilla SALAD's null-leg RUE-waste can sit above OLLA's under the sigmoid-BLER simulator, which is a property of SALAD's MCS-selection algorithm and unrelated to attack response.

---

## 5. Release archives

`freeze_v1_release.py` stamps the manifest and writes an immutable JSON release archive keyed by the manifest content SHA. The archive — not the live manifest — is what every downstream phase binds to. The lineage (full audit trail in `wheatley_csi/manifests/v1/release/README.md`):

* `wheatley_csi_v1__eca76accaeff.json` — pre-RCA Phase-3 freeze. Retained for byte-equality anchoring; superseded.
* `wheatley_csi_v1__1b3778971f57.json` — **v1.1 anchor.** Post-Sprint-7-RCA. The Sprint 1–6 paper-figure pipeline and the original Phase 4 gates **G1–G3** pinned to this archive. Pre-Sprint-9.6, so Tier-A still ran at 1 seed (3,696 scenarios); total cube 13,443.
* `wheatley_csi_v1__2f8279448834.json`, `wheatley_csi_v1__0bb7926472c5.json` — post-Sprint-9.3 / 9.4 extended-grid archives; superseded.
* `wheatley_csi_v1__5be11ad4dd29.json` — post-Sprint-9.8 anchor. Includes the 720 `urban_canyon_multiue_mimo` Phase C scenarios and the gate-(c) selective-attacker contract. The pre-v1.2 Phase 4 result tables and gates **G4–G11** pinned here. Still pre-Sprint-9.6 (13,443 total cube). Superseded by v1.2.
* `wheatley_csi_v1__57942482e4f4.json` — **v1.2 anchor (current).** Sprint 9.5 bug-hunt regen with `HARNESS_BUGS.md` Bugs 1–3 fixed: OLLA `delta_up = 1.0` (correct Sionna positive-backoff NACK step), Stage 4d Option B per-layer split of the attacker-perturbed report, and the urban-canyon SINR pipeline (per-UE unit-power normalization, 5-variant LoS-preserving trajectory bank, seed-indexed RT channel). Also incorporates the Sprint 9.6 seed unification (Tier-A 1 → 5 seeds; `tier_a_multiue` 2 → 5 seeds) that brought the cube to **28,695 scenarios**. The current Phase 4 / Phase ASR Analysis result tables, figures, vignettes, and gates G1–G11 + ASR-G1–G5 all pin to this archive. Every shard's SHA-256 changed; v1.1 byte-equality is intentionally NOT preserved.

`validate_v1.sh` re-freezes the manifest on every accept-mode run, so the *latest* on-disk release archive's short SHA advances with the git commit even when no shards change; the load-bearing anchor for reproduction is the v1.2 archive named above.

---

## 6. Provenance and reproducibility

Every per-scenario `provenance.json` records the resolved Hydra config, the git commit hash, the Sionna / Sionna RT / SALAD versions, the channel/attack/traffic/operator seeds, the wall-clock seconds, and the full scenario tuple. Two consecutive runs of the same sweep YAML at the same commit produce byte-equal provenance JSONs (sorted keys, trailing newline, `wall_clock_seconds=0.0` sentinel intact) — gate (g) above.

The smoke manifest at `wheatley_csi/manifests/smoke/` is the byte-equality anchor that gate (g) regresses against. Its 12 scenarios cover 3 channels × (1 null + 1 over_report) × 2 baselines × 1 traffic × 1 mobility × 1 seed; the whole smoke runs in ≈ 30 s on the reference workstation.

---

## 7. How to read a shard

```python
from src.harness.schema import load_trace_hdf5

records, registries, run_metadata = load_trace_hdf5(
    "dataset/wheatley_csi/manifests/v1/<scenario_id>.h5"
)

# records is a list[WheatleyCSIRecord], one per (slot, UE) pair.
# registries carries the {int -> str} mappings for attack/channel/baseline/allocator/rank-policy.
# run_metadata carries the seeds, OLLA/SALAD parameters, and the resolved scenario tuple.

honest_sinr_db   = [r.sinr_eff_db_true     for r in records]   # x_t
reported_sinr_db = [r.sinr_eff_db_reported for r in records]   # x̂_t (post-attack)
mcs_attacked     = [r.mcs                  for r in records]
ri_attacked      = [r.ri_attacked          for r in records]   # v1.1+
ue_id            = [r.ue_id                for r in records]   # v1.2+
allocator_id     = [r.allocator_id         for r in records]   # v1.3+
scheduled_rank   = [r.scheduled_rank       for r in records]   # v1.4+
```

The `loaders.py` and `splits.py` modules under `wheatley_csi/` are intentionally empty stubs reserved for Phase 5 (verifier) and Phase 7 (PPO). They live under `dataset/` rather than `src/` so the dataset directory is the single point of truth for "what does a downstream consumer see when they `pip install` the dataset wheel".

---

## 8. Phase 4 onwards

The frozen v1.2 release archive is the input every downstream phase binds to. Specifically:

* **Phase 4 (RQ1 attack impact) — complete.** Replayed v1.2 traces through `scripts/02_run_attack_impact.py` and `scripts/10_make_paper_figures.py` / `11_make_paper_artifacts.py` to produce the per-attack metric cube, RUE telemetry, three-way controller separation, multi-UE Jain fairness, the paper figures (Fig. 1 multi-metric signature catalog, Fig. 2 Sprint-6.1 3×4 BLER grid, Fig. 3 RUE 2×2, Fig. 4 multi-UE fairness), Tables 1–3, the dataset description, and the discussion-metrics log. Closed when `validate_v1.sh --mode close-phase-4` returned exit 0 with G1–G11 green.
* **Phase ASR Analysis — complete.** Extracted nine per-shard, per-slot mechanism vignettes from the frozen v1.2 archive (`scripts/12_make_vignette_figures.py --emit-data-samples`), one per Section VII headline claim flagged `mechanism_required: true`. Each vignette JSON carries the paired (null_leg, attacked_leg) per-slot trace plus a self-attesting predicate verdict and a Section V.A numerology / scheduling-abstraction metadata block. Closed when `validate_v1.sh --mode close-phase-asr` returned exit 0 with G1–G11 + ASR-G1–G5 green.
* **Phases 5/6 (verifier, RQ2) — complete.** Consumed the trace shards through `dataset/wheatley_csi/loaders.py` (`load_trace_hdf5` + the vignette `verifier_features` previews, so unit tests run without the LFS archive) and the blocked K-fold / OOD-by-attack-family splits in `splits.py`. Trained the six feature-fusion ablations (reported-only, HARQ/BLER-only, channel-ref/SRS-DMRS-only, four-stage-spatial-only, controller-state-only, full fusion) of the Mixture-of-Experts anomaly-detection ensemble against the `is_attacked` authority-gating label, froze the per-ablation θ_trust calibrations, and closed the stratified Phase-6 eval with RQ2-G1–G4 green (`results/rq2/`).
* **Phases 7/8 (PPO-ZT-LA, RQ3–RQ5) — complete.** Used the same shards as offline replay buffers (`ZTLAEnv` preserves the paired-leg methodology inside rollouts) with the frozen Phase-5 verifier scoring each report. **Phase 7's deliverable is the *Zero-Trust Link Adaptation* controller itself** — the bounded LUT-preserving residual (`BoundedZTLAAdapter`) plus the verifier-gated quarantine (`HardGuardLinkAdapter`), realizing the `hard_guard_olla` and `ppo_zt_la` slots reserved in `BASELINE_REGISTRY` since v1.1. Phase 8 adjudicated the defended controllers per stratum (`results/rq3/`–`rq5/`, `results/defense/`; DEF-G1–G5 green): the committed result is the verifier-gated hybrid ladder of `OFFLINE_DEFENSE.md` §12. One characterized dataset-scope boundary emerged: the v1 release stores effective SINR as a per-slot scalar (the correct abstraction for a scheduler-input-integrity study), so it carries no per-subcarrier selectivity / deep-fade / Doppler-correlation statistics — the learned residual therefore cannot adapt to frequency-selective fading, and the quarantine rung is the prevention answer on those strata. Lifting that boundary is a **v2 dataset** task and the entry point of the online follow-on.
* **Online follow-on (`FORESIGHT_ACAR_ONLINE.md`)** filters the manifest to `tier == "B" and online_eligible == true`, runs the CIR translator on each scenario's exported CIR, and replays SRK-eligible scenarios against the live SRK gNB — out of scope for the closed offline MVP.

No further harness or dataset work is required for the submission: v1.2 is frozen and Phases 1–8 (RQ1–RQ5) are closed against it. Note the Wheatley-CSI materializer blocks were regenerated during RL/AD tuning (new experiment hashes), which is why whole-emit byte-equality re-runs for the Phase 6/8 surfaces are advisory rather than gating (`OFFLINE_DEFENSE.md` Sprint 8.5); the v1.2 release archive itself remains the immutable replay anchor.
