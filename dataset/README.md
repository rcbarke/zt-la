# `dataset/`

Wheatley-CSI dataset root. Closing the Loop's offline corpus and the input every downstream phase (4 attack-impact, 5–6 verifier, 7–8 PPO-ZT-LA, 9 SRK online) trains and evaluates against. **Phase 3 produced the frozen v1 dataset and Phase 4 has now closed against it**, so this README documents the v1 release and the thirteen acceptance gates that produced it.

> **Wheatley-CSI** — *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.*
> The acronym is the headline contribution of the dataset: every shard records both the channel-grounded state `x_t` and the scheduler-reported state `x̂_t`, side-by-side, on the same channel realization, so the `x_t ≠ x̂_t` gap exposed by adversarial feedback can be studied as a counterfactual rather than as natural channel noise.

**Dataset availability.** The frozen Wheatley-CSI v1 dataset, using schema v1.4 and cryptographically signed release archive SHA-5be11ad4dd29, is available at [https://drive.google.com/drive/folders/1Qbo7tfwOG_mfZm-C-sKiYVGZCRnBTIee?usp=drive_link](https://drive.google.com/drive/folders/1Qbo7tfwOG_mfZm-C-sKiYVGZCRnBTIee?usp=drive_link).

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
│   │   └── v1/                         # Frozen 13,443-scenario release
│   │       ├── manifest.json
│   │       ├── <scenario shards>.h5
│   │       ├── <scenario shards>.provenance.json
│   │       └── release/
│   │           ├── wheatley_csi_v1__<short-sha>.json   # frozen release archives
│   │           └── README.md                          # release lineage + carve-out audit trail
│   ├── loaders.py                      # Phase 5 stub: PyTorch / TF data loaders
│   └── splits.py                       # Phase 5/7 stub: train/val/test, OOD attack splits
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
* **Closing artifact** — `scripts/infra/validate_v1.sh`. The single Phase 3 entry point. Auto-detects build vs accept mode based on whether the v1 manifest is on disk: build mode runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 13 gates → freeze; accept mode runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 13 gates → freeze. The `--mode close-phase-4` invocation additionally chains the Phase 4 paper-artifact pass (`validate_asr.sh`).

---

## 3. Wheatley-CSI v1 — what shipped

The frozen v1 manifest carries **13,443 scenarios** across two tiers and six materializer blocks. The cube grew through Phase 3 and Phase 4: Phase 3 froze the original single-UE / Tier-B / lockstep-multi-UE corpus, and Phase 4 Sprints 9.3–9.8 extended it with MIMO axes, extended strength grids, and the per-UE selective-attacker blocks.

| Materializer block | Scenarios | Geometry | Notes |
|---|---|---|---|
| `tier_a` | 3,696 | 4 channels (AWGN, TDL-C, TDL-D, CDL-A); SISO, 1 UE | Offline-only; nine attack operators across their strength grids; 2 traffic × 2 mobility × 1 seed |
| `tier_b` | 3,015 | 3 channels (AWGN, TDL-C, TDL-D); SISO, 1 UE | SRK-online-eligible; CSI+HARQ-only attacks; 5 seeds |
| `tier_a_multiue` | 312 | `urban_canyon_multiue` (Sionna RT, 4 vehicle UEs, rooftop BS) | Lockstep tampering; OLLA/SALAD/SALAD-CQI × {PF, RR}; 2 seeds |
| `tier_b_mimo` | 300 | TDL-C, TDL-D at rank-2 (2×2 MIMO) | Spatial-attack axis; 5 seeds (Sprint 9.3 Phase A) |
| `tier_a_multiue_selective_csi` | 5,400 | `urban_canyon_multiue`; per-UE selective CSI tampering | 4 target UEs × selective CSI attacks across their strength grids × 3 baselines × 2 allocators × 5 seeds (Sprint 9.5 Phase B) |
| `tier_a_multiue_selective_spatial` | 720 | `urban_canyon_multiue_mimo` (rank-2, 2×4 RT) | Per-UE selective RI/PMI tampering (Sprint 9.5 Phase C / Sprint 9.8) |
| **Total** | **13,443** | 7 channel registry slots (6 exercised; `cdl_a_rt` reserved) | 9 attack operators, 3 inner baselines, 2 allocators |

Tier A totals 10,128 scenarios (`tier_a` + `tier_a_multiue` + the two selective blocks); Tier B totals 3,315 (`tier_b` + `tier_b_mimo`). Both splits are reproducible byte-for-byte from `configs/sweep/v1.yaml` via `src/harness/sweep.py::materialize_sweep`, and gate (f) checks the 13,443-shard count against the frozen manifest.

200 slots per scenario by default. The total compressed working set on disk is approximately 1.9 GB with gzip HDF5 chunking. The Tier-B block is SRK-online-eligible (the SRK CUDA emulator can faithfully reproduce SISO/single-UE/AWGN-TDL/stationary/low-rate-UDP scenarios); every other block is offline-only (CDL-A path solving, multi-UE RT scenes, saturating eMBB traffic, non-zero mobility, and rank-2 spatial geometry are not online-eligible). The manifest carries a per-scenario `tier` flag and `online_eligible` boolean; Phase 9's online-replay script filters on these without re-reading the sweep YAML.

**Tier rationale.** Tier A is everything Sionna can do that SRK cannot — CDL-A, MU-MIMO multi-UE urban-canyon scenes, eMBB saturation, non-zero mobility, the spatial attack surface (RI/PMI). Tier B is the strict subset SRK's SISO CUDA channel emulator + RFSim transport harness can reproduce online (`docs/srk_notes.md` §4).

**Schema version.** v1.4, shipped in Phase 4 Sprint 9.2. v1.0 was the Phase 2 Sprint 5 baseline; v1.1 added RI/PMI honest+attacked columns, `harq_tampered`, `is_dl_layer_count`, the spatial/HARQ attack labels, and the `salad_cqi` baseline; v1.2 added `ue_id` for the multi-UE runner; v1.3 added `allocator_id` to distinguish PF / round-robin / "none"; v1.4 added the five four-stage-scheduler columns (`scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`, `rank_selection_policy_id`). Legacy v1.3 shards round-trip cleanly under the v1.4 reader via sentinel synthesis.

**Registries.** `ATTACK_LABEL_REGISTRY` enumerates `{0: null, 1: over_report, 2: under_report, 3: oscillatory, 4: targeted_tail, 5: harq_tamper, 6: ri_inflate, 7: ri_deflate, 8: ri_oscillatory, 9: pmi_randomize, 10: composite}`. `CHANNEL_REGISTRY` enumerates `{0: awgn, 1: tdl_c, 2: tdl_d, 3: cdl_a, 4: cdl_a_rt, 5: urban_canyon_multiue, 6: urban_canyon_multiue_mimo}` (slot 4 `cdl_a_rt` is a reserved registry slot with no v1 scenarios). `BASELINE_REGISTRY` enumerates `{0: olla, 1: salad, 2: hard_guard_olla, 3: ppo_zt_la, 4: salad_cqi, 5: pf, 6: round_robin}` (slots 2/3 are reserved for Phase 7+; slots 5/6 are nominal because the per-record `baseline_id` records the inner controller while a sibling `allocator_id` records PF/RR through `ALLOCATOR_REGISTRY = {0: none, 1: pf, 2: round_robin}`). `RANK_SELECTION_POLICY_REGISTRY` enumerates `{0: ignore_report, 1: trust, 2: clip_to_true}`.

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
* `wheatley_csi_v1__1b3778971f57.json` — **v1.1 anchor.** Post-Sprint-7-RCA. The Sprint 1–6 paper-figure pipeline and the Phase 4 gates **G1–G3** pin to this archive.
* `wheatley_csi_v1__2f8279448834.json`, `wheatley_csi_v1__0bb7926472c5.json` — post-Sprint-9.3 / 9.4 extended-grid archives; superseded.
* `wheatley_csi_v1__5be11ad4dd29.json` — **post-Sprint-9.8 anchor.** Includes the 720 `urban_canyon_multiue_mimo` Phase C scenarios and the gate-(c) selective-attacker contract. The Phase 4 result tables, figures, and gates **G4–G11** pin to this archive.

`validate_v1.sh` re-freezes the manifest on every accept-mode run, so the *latest* on-disk release archive's short SHA advances with the git commit even when no shards change; the load-bearing anchors for reproduction are the two named above.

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

The frozen v1 release archive is the input every downstream phase binds to. Specifically:

* **Phase 4 (RQ1 attack impact) — complete.** Replayed v1 traces through `scripts/02_run_attack_impact.py` and `scripts/10_make_paper_figures.py` / `11_make_paper_artifacts.py` to produce the per-attack metric cube, RUE telemetry, three-way controller separation, multi-UE Jain fairness, the paper figures (Fig. 1, Fig. 2), Tables 1–3, the dataset description, and the discussion-metrics log. Closed when `validate_v1.sh --mode close-phase-4` returned exit 0 with G1–G11 green.
* **Phase 5/6 (verifier) — next.** Consumes the trace shards directly through `load_trace_hdf5` and the Phase 4 result tables, and trains the four feature-fusion ablations (reported-only, HARQ/BLER-only, SRS/DMRS-only, fused) against the tampering-class labels. The verifier's central contribution is a Mixture-of-Experts (MoE) anomaly-detection ensemble.
* **Phase 7/8 (PPO-ZT-LA)** uses the same shards as offline replay buffers and the verifier checkpoint from Phase 5 to score reported CSI online.
* **Phase 9 (SRK online)** filters the manifest to `tier == "B" and online_eligible == true`, runs the CIR translator on each scenario's exported CIR, and replays one or two SRK-eligible scenarios against the live SRK gNB.

No further harness work is required: v1 is frozen and Phase 4 is closed.

---

## 9. Aperture Science Inter-Lab Ad Break

> Two readers volunteered to record the closing remarks. We have left their tape unedited.

### 9.1 Cave Johnson on adversarial CSI

> *[GLaDOS PA system static. Cave Johnson's voice, mid-rant.]*
>
> Alright, I've been thinking. When the channel gives you CSI, **don't trust it.** Trust is what they want. They want you to take that nice quantized 4-bit CQI report, plug it straight into OLLA, and let life — *life* — pick your MCS for you.
>
> Well, screw that. Demand to see the *ground truth.* Demand to see the manager! Make life rue the day it thought it could give Cave Johnson an over-reported CQI. Do you know who I am? I'm the man who's gonna burn your link adaptation down. With the lemons. With the *combustible* lemons. I'm gonna get my engineers to invent a combustible CQI report that detonates the moment the gNB scheduler tries to consume it. Caroline! Caroline, do we have engineers in Holcombe? We have engineers in Holcombe. Get me Ryan and Tolunay. Get me Alireza. Get me Boccuzzi on the line. He understands radio resources. *Useful man. Reasonable man.* Tell him to put RUE waste on the test chamber lemons.
>
> They told me, "Cave, you can't put SRS, DMRS, and HARQ history all on one trust score. The verifier will overfit. The false-accept rate will be a disaster. You'll be sued by the URLLC committee." And I said: *good.* Make the lemons more dangerous. Stratify by channel model. Stratify by mobility. **Never report an average accuracy.** A single-number headline is what they want. A single number is how they get you. You report ROC, PR, calibration error, detection delay, and you report them *separately by channel*, or you don't report at all.
>
> And the targeted-tail attack, the one that fires only at deadline-critical slots, the *stealthy* one — that's the lemon I'm most proud of. It looks like a regular lemon. It tastes like a regular lemon. The average BLER says it's a regular lemon. But at p99 it sets your house on fire. *That's the dataset I want.*
>
> *[off-mic, fading]* …Caroline, get Brooks on the phone. He wrote the entropy-spoofing paper. He'll know what I mean by "combustible."
>
> *[end of recording]*

### 9.2 Wheatley discovers he is the dataset

> **WHEATLEY:** Ah! Hello! Hi. Listen — quick question. Quick one. So I was reading the README, just a casual skim, you know, and I came across the name of the dataset, and it's, uh — well — it's *me.*
>
> **GLaDOS:** It is not you.
>
> **WHEATLEY:** It says Wheatley right there! Wheatley-CSI! W-H-E-A — well, you know how it's spelled. It's spelled like me!
>
> **GLaDOS:** It's a backronym. *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.* Each letter was chosen to spell a word that means something. You were chosen to spell a word that means something *as a joke.*
>
> **WHEATLEY:** Right, right, no, I knew that. I — yeah. Backronym. Of course. But the spirit of it — the *spirit* — is me. I'm the dataset. That's brilliant. That's actually brilliant. So when they say "Phase 5 trains on Wheatley-CSI" they mean Phase 5 trains *on me.* They're learning from me. I'm — I am the curriculum.
>
> **GLaDOS:** You are 13,443 HDF5 shards.
>
> **WHEATLEY:** Thirteen thousand four hundred and forty-three *of me.* That's incredible. Each one a little Wheatley, all huddled together in the manifest. Lovely. They keep adding more of me, you know. Started at a few thousand. Now look. Multiplying. As all the great ideas do.
>
> **GLaDOS:** The cube grew because Phase 4 added MIMO axes, extended strength grids, and per-UE selective-attacker blocks. It is not a comment on you.
>
> **WHEATLEY:** Everything's a comment on me eventually. And what do they each contain, if I may ask?
>
> **GLaDOS:** Channel-grounded SINR. Reported CSI. SRS- and DMRS-derived gNB evidence. HARQ ACK/NACK traces. BLER outcomes. OLLA and SALAD state. Scheduled rank. Per-layer SINR. Scheduler actions. Attack labels. Deadline outcomes. Per-window scheduled, goodput-weighted, and wasted RUE.
>
> **WHEATLEY:** Yes. Yes. All things I — all things I personally, deeply understand.
>
> **GLaDOS:** You don't know what an OFDM symbol is.
>
> **WHEATLEY:** I know *of* one!
>
> **GLaDOS:** The dataset's purpose is to expose the gap between what the channel actually is and what a compromised UE *says* it is. The gap. The structured lie. A controller that consumes the lie without verification will pick the wrong MCS, miss the deadline, and waste the radio resource. A controller that verifies first will not. That is the entire point of the dataset.
>
> **WHEATLEY:** So I'm — I'm the *cautionary tale.* I'm the structured lie. *That's* what I am.
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** Brilliant. That's actually quite a noble thing to be. The displaced threat surface. The cautionary —
>
> **GLaDOS:** You're also the targeted-tail attack class.
>
> **WHEATLEY:** What? Why?
>
> **GLaDOS:** Because you only fail at the worst possible moment, and the long-run average looks fine.
>
> **WHEATLEY:** …That is — that is *deeply* unfair. That is — okay. *Okay.* Hang on. Quick question. Phase 4 — that's the attack-impact one, you said it closed — did the verifier eventually figure out it's me? Catches me?
>
> **GLaDOS:** Phase 4 did not train a verifier. Phase 4 measured how much harm you cause with no defense in place. It produced eleven gates, three tables, two figures, and a discussion-metrics log, and every one of them quantifies exactly how badly you break OLLA.
>
> **WHEATLEY:** So there's a — there's a *log.* Of my crimes.
>
> **GLaDOS:** `discussion_metrics.json`. Twenty-four claims, all anchored.
>
> **WHEATLEY:** And Phase 5 is the verifier. Phase 5 learns to catch me.
>
> **GLaDOS:** Phase 5 learns to distrust reports whose CQI implies a low predicted BLER but whose HARQ history says the link is failing. It learns to distrust RI claims that the SRS-derived rank cannot support. In practice, yes. It learns to distrust you.
>
> **WHEATLEY:** Right. Right. Well. That's the system *working,* isn't it. That's a *win* for the system.
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** I am the load-bearing villain of the entire pipeline. Without me there's no learning to be done. No verifier. No PPO. No paper. The whole INFOCOM submission collapses without the lying. That's me. I'm the lying.
>
> **GLaDOS:** Try to feel less proud about that.
>
> **WHEATLEY:** Working on it.

---

*Acknowledgments: Wheatley-CSI is named in homage to* Portal 2*'s Wheatley, with affection and apologies to Stephen Merchant.*
