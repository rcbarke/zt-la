# `dataset/`

Wheatley-CSI dataset root. Closing the Loop's offline corpus and the input every downstream phase (4 attack-impact, 5–6 verifier, 7–8 PPO-ZT-LA, 9 SRK online) trains and evaluates against. **Phase 3 has just closed**, so this README documents the v1 release and the seven acceptance gates that produced it.

> **Wheatley-CSI** — *Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation.*
> The acronym is the headline contribution of the dataset: every shard records both the channel-grounded state `x_t` and the scheduler-reported state `x̂_t`, side-by-side, on the same channel realization, so the `x_t ≠ x̂_t` gap exposed by adversarial feedback can be studied as a counterfactual rather than as natural channel noise.

Owners: Ryan Barker (`@rcbarke`) primary, Caroline Scott (`@caroline-scott`) secondary.

---

## 1. What is in `dataset/`

```
dataset/
├── README.md                           # This file
├── wheatley_csi/
│   ├── README.md                       # Schema/manifest contract; consumer-facing
│   ├── manifests/
│   │   ├── smoke/                      # 12-scenario CI gate (Sprint 5 anchor)
│   │   │   ├── manifest.json
│   │   │   └── tier{A,B}__ch_*__atk_*__strength_db_*__bl_*__tr_*__mob_*__seed_*.{h5, provenance.json}
│   │   ├── dryrun_tier_a/              # 12-scenario Tier-A wall-clock dryrun (Sprint 5.5/6)
│   │   ├── dryrun_multiue/             # 2-scenario multi-UE dispatch dryrun (Sprint 8)
│   │   └── v1/                         # Frozen 3,381-scenario Phase 3 release
│   │       ├── manifest.json
│   │       ├── <3,381 scenario shards>.h5
│   │       ├── <3,381 scenario shards>.provenance.json
│   │       └── release/
│   │           └── wheatley_csi_v1__<short-sha>.json
│   ├── loaders.py                      # Phase 5 stub: PyTorch / TF data loaders
│   └── splits.py                       # Phase 5/7 stub: train/val/test, OOD attack splits
└── manifests/                          # Top-level pointer (release archives mirror here)
```

Per-scenario shards land at `<output_root>/<scenario_id>.h5` with a sibling `<scenario_id>.provenance.json`. The aggregator emits `<output_root>/manifest.json` and `freeze_v1_release.py` writes a release archive at `<output_root>/release/wheatley_csi_v1__<short-sha>.json`.

---

## 2. Canonical artifacts

* **Schema** — canonical at `src/harness/schema.py`. Defines `WheatleyCSIRecord`, `SCHEMA_VERSION` (currently `"1.3"`), `ATTACK_LABEL_REGISTRY`, `CHANNEL_REGISTRY`, `BASELINE_REGISTRY`, `ALLOCATOR_REGISTRY`, plus the `save_trace_hdf5` / `load_trace_hdf5` round-trip. Per-slot record (one record per scheduling slot per UE) so Phase 5+ training can choose its own sliding-window size.
* **Generator** — canonical at `scripts/01_generate_wheatley_csi.py`. Reads `configs/sweep/{smoke,dryrun_tier_a,dryrun_multiue,v1}.yaml`, dispatches via `joblib.Parallel(n_jobs=-1, backend="loky")`, emits per-scenario HDF5 shards plus per-scenario `provenance.json` files, then aggregates per-shard summaries into `manifests/<sweep>/manifest.json`.
* **Sweep materializer** — `src/harness/sweep.py`. Turns a sweep YAML into a deterministic, byte-stable list of `ScenarioSpec` rows so two consecutive runs of the same YAML at the same git commit produce byte-equal provenance JSONs (gate (g)).
* **Acceptance gates** — `scripts/infra/check_dataset.py`. Seven gates (a–g) over a manifest; exit code 0 iff every non-skipped gate passes.
* **Freezer** — `scripts/infra/freeze_v1_release.py`. Stamps `frozen=true` / `frozen_at` / `manifest_sha256` and writes the release archive.
* **Closing artifact** — `scripts/infra/validate_v1.sh`. The single Phase 3 entry point. Auto-detects build vs accept mode based on whether the v1 manifest is on disk: build mode runs lint → tests → smoke → Tier-A dryrun → multi-UE dryrun → preflight → full v1 build → 7 gates → freeze; accept mode runs lint → tests → smoke anchor → stale + corrupt scan → `--resume` backfill → 7 gates → freeze. Both converge on the same gate suite and the same release archive.

---

## 3. Wheatley-CSI v1 — what shipped

| Tier | Scenarios | Geometry | Attacks | Baselines | Mobility | Traffic | Seeds |
|---|---|---|---|---|---|---|---|
| **A** (offline-only) | 1,872 | 4 channels (AWGN, TDL-C, TDL-D, CDL-A); SISO, 1 UE | 9 operators | OLLA, SALAD, SALAD-CQI | stationary + pedestrian_3mps | URLLC + eMBB | 1 |
| **A multi-UE** (offline-only) | 204 | `urban_canyon_multiue` (Sionna RT, 4 vehicle UEs, rooftop BS) | null + over_report + ri_inflate + harq_tamper | OLLA, SALAD × {PF, RR} | stationary | URLLC | 2 |
| **B** (SRK-online-eligible) | 1,305 | 3 channels (AWGN, TDL-C, TDL-D); SISO, 1 UE | 5 CSI-only + harq_tamper | OLLA, SALAD, SALAD-CQI | stationary | URLLC | 5 |
| **Total** | **3,381** | | 9 | 5 | | | |

200 slots per scenario. The on-disk `dataset/` working set is ≈ 440 MB total — ≈ 405 MB of HDF5 shards (≈ 120 KB per single-UE shard, ≈ 170 KB per multi-UE shard) plus ≈ 27 MB of `provenance.json` siblings and a ≈ 9 MB `manifest.json`. The schema is per-slot scalar (`src/harness/schema.py` `DTYPE_MAP`, ≈ 157 bytes per record across 36 small int/float/bool fields), so the v1 sweep is bandwidth-bound on HDF5 framing rather than payload; at this shard size gzip's per-dataset chunk metadata exceeds the savings on 31 KB of raw payload spread across 36 datasets, so `hdf5_compression: gzip` actually produces *larger* shards (≈ 405 MB total) than `hdf5_compression: null` (≈ 190 MB total). v1 ships with gzip on for downstream-loader uniformity, not space; the choice is documented in `configs/sweep/v1.yaml` and is safe to flip for v2 if disk pressure ever matters. The ≈ 25 GB figure that previously appeared here was the *whole-pipeline reproduction budget* from `docs/reproducing_results.md` §3.1 (Sionna RT CIR caches, Phase 5 verifier checkpoints, Phase 7 PPO replay buffers) — none of which live under `dataset/`. Wall clock on the reference workstation (i9-14900K + RTX 4090): ≈ 7–11 hours. RTX 6000 Ada: ≈ 9–13 hours.

**Tier rationale.** Tier A is everything Sionna can do that SRK cannot — CDL-A, MU-MIMO multi-UE urban-canyon scenes, eMBB saturation, non-zero mobility, the spatial attack surface (RI/PMI). Tier B is the strict subset SRK's SISO CUDA channel emulator + RFSim transport harness can reproduce online (`docs/srk_notes.md` §4). The manifest carries a per-scenario `tier` flag and `online_eligible` boolean; Phase 9's online-replay script filters on these without re-reading the sweep YAML.

**Schema version.** v1.3, shipped in Sprint 8. v1.0 was the Phase 2 Sprint 5 baseline (28 fields, 4 attack classes); v1.1 added RI/PMI honest+attacked columns, `harq_tampered`, `is_dl_layer_count`, plus the `harq_tamper` / `ri_inflate` / `ri_deflate` / `ri_oscillatory` / `pmi_randomize` / `composite` attack labels and the `salad_cqi` baseline; v1.2 added `ue_id` for the multi-UE runner; v1.3 added `allocator_id` to distinguish PF / round-robin / "none" (single-UE) without re-reading the manifest.

**Registries.** `ATTACK_LABEL_REGISTRY` enumerates `{0: null, 1: over_report, 2: under_report, 3: oscillatory, 4: targeted_tail, 5: harq_tamper, 6: ri_inflate, 7: ri_deflate, 8: ri_oscillatory, 9: pmi_randomize, 10: composite}`. `CHANNEL_REGISTRY` enumerates `{0: awgn, 1: tdl_c, 2: tdl_d, 3: cdl_a, 4: cdl_a_rt, 5: urban_canyon_multiue}`. `BASELINE_REGISTRY` enumerates `{0: olla, 1: salad, 2: hard_guard_olla, 3: ppo_zt_la, 4: salad_cqi, 5: pf, 6: round_robin}` (slots 2/3 are reserved for Phase 7+; slots 5/6 are nominal because the per-record `baseline_id` records the inner controller, while a sibling `allocator_id` records PF/RR through `ALLOCATOR_REGISTRY = {0: none, 1: pf, 2: round_robin}`).

---

## 4. The seven acceptance gates

`scripts/infra/check_dataset.py manifest.json` exits 0 iff every non-skipped gate passes.

| Gate | Property | Where measured |
|---|---|---|
| (a) | **Boccuzzi RUE regression**: 95% paired-bootstrap CI on `rue_sched` over Tier-B AWGN/OLLA/null shards lies in `[0.45, 0.49]` | Anchors v1 RUE telemetry to the published ≈ 47% 5G downlink RUE baseline (Boccuzzi 2025) |
| (b) | **Directional CSI signature** (corrected in Sprint 8): `delta_OLLA − delta_SALAD` has strictly positive 95% paired-CI lower bound on every Tier-B channel, where `delta = rue_waste(over_report) − rue_waste(null)` for that baseline | Encodes the SALAD-CSI-immunity finding as an attack-induced double-difference rather than an absolute-waste comparison |
| (c) | **Multi-rank coverage**: every implemented rank appears in the multi-rank Tier-A shards under `ri_inflate.6dB`; ≥ 90% perturbation coverage on the rank column | Validates that vanilla SALAD's MCS-immunity does not generalize to rank decisions |
| (d) | **Strength-monotonic HARQ-tamper divergence**: under `harq_tamper.p=0.20` on vanilla SALAD, paired-leg MCS divergence's 95%-CI lower bound exceeds the corresponding `p=0.05` divergence's upper bound | Empirical anchor for the displaced threat surface — the only attack class that moves vanilla SALAD's MCS layer |
| (e) | **Multi-UE Jain fairness**: per-UE Jain index on PF/null multi-UE Tier-A shards lies in `[0.85, 1.0]` | Soft regression baseline against the Globecom 2026 MARL paper's matched-channel PF row (`J̄_50 = 0.9337`) |
| (f) | **Manifest checksum integrity**: every shard's recorded `shard_sha256` equals the on-disk content hash | Catches partial writes, post-freeze tampering, or filesystem drift |
| (g) | **Byte-equality regression**: re-running `scripts/01_generate_wheatley_csi.py --smoke` against the Sprint-5-tagged commit (`c8970bf5...`) yields 12 byte-equal `provenance.json` files | Localizes any future regression to a specific provenance field rather than a checksum-of-checksums delta |

A single CI form (Sprint 8 fix-up) replaced the original Sprint 7 absolute-waste comparison in gate (b). The reasoning: vanilla SALAD's null-leg RUE-waste under the chosen sigmoid-BLER simulator can sit *above* OLLA's null-leg RUE-waste, which is a property of SALAD's MCS-selection algorithm and is unrelated to attack response. The corrected gate compares the *attack-induced delta of waste*, paired by seed within baseline, then differenced across baselines — which is the statistic the SALAD-immunity claim actually needs.

---

## 5. Provenance and reproducibility

Every per-scenario `provenance.json` records the resolved Hydra config, the git commit hash, the Sionna / Sionna RT / SALAD versions, the channel/attack/traffic/operator seeds, the wall-clock seconds, and the full scenario tuple. Two consecutive runs of the same sweep YAML at the same commit produce byte-equal provenance JSONs (sorted keys, trailing newline, `wall_clock_seconds=0.0` sentinel intact for the bit-equality anchor) — gate (g) above.

The smoke manifest at `wheatley_csi/manifests/smoke/` is the Sprint-5-tagged anchor that gate (g) regresses against. Its 12 scenarios cover 3 channels × (1 null + 1 over_report) × 2 baselines × 1 traffic × 1 mobility × 1 seed; each finishes in ≈ 3 s and the whole smoke runs in ≈ 30 s on the reference workstation.

---

## 6. How to read a shard

```python
from src.harness.schema import load_trace_hdf5

records, registries, run_metadata = load_trace_hdf5(
    "dataset/wheatley_csi/manifests/v1/tierB__ch_tdl_c__atk_over_report__strength_db_9_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0.h5"
)

# records is a list[WheatleyCSIRecord], one per (slot, UE) pair.
# registries carries the {int -> str} mappings for attack/channel/baseline/allocator.
# run_metadata carries the seeds, OLLA/SALAD parameters, and the resolved scenario tuple.

honest_sinr_db   = [r.sinr_eff_db_true     for r in records]   # x_t
reported_sinr_db = [r.sinr_eff_db_reported for r in records]   # x̂_t (post-attack)
mcs_attacked     = [r.mcs                  for r in records]
ri_attacked      = [r.ri_attacked          for r in records]   # v1.1+
ue_id            = [r.ue_id                for r in records]   # v1.2+
allocator_id     = [r.allocator_id         for r in records]   # v1.3+
```

The `loaders.py` and `splits.py` modules under `wheatley_csi/` are intentionally empty stubs reserved for Phase 5 (verifier) and Phase 7 (PPO). They live under `dataset/` rather than `src/` so the dataset directory is the single point of truth for "what does a downstream consumer see when they `pip install` the dataset wheel".

---

## 7. Phase 4 onwards

The frozen v1 release archive is the input every downstream phase binds to. Specifically:

* **Phase 4 (RQ1 attack impact)** replays v1 traces through `scripts/02_run_attack_impact.py` and produces the BLER / outage / MCS-stability / RUE / Jain-fairness figures of Fig. 3(a, d).
* **Phase 5/6 (verifier)** consumes the trace shards directly through `load_trace_hdf5` and trains the four ablation configurations (reported-only, HARQ/BLER-only, SRS/DMRS-only, fused) against the tampering-class labels.
* **Phase 7/8 (PPO-ZT-LA)** uses the same shards as offline replay buffers and the verifier checkpoint from Phase 5 to score reported CSI online.
* **Phase 9 (SRK online)** filters the manifest to `tier == "B" and online_eligible == true`, runs the CIR translator on each scenario's exported CIR, and replays one or two SRK-eligible scenarios against the live SRK gNB.

No further harness work is required to land Phase 3. v1 is frozen.

---

## 8. Aperture Science Inter-Lab Ad Break

> Two readers volunteered to record the closing remarks. We have left their tape unedited.

### 8.1 Cave Johnson on adversarial CSI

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

### 8.2 Wheatley discovers he is the dataset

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
> **GLaDOS:** You are 3,381 HDF5 shards.
>
> **WHEATLEY:** Three thousand three hundred and eighty-one *of me.* That's incredible. Each one a little Wheatley, all huddled together in the manifest. Lovely. And what do they each contain, if I may ask?
>
> **GLaDOS:** Channel-grounded SINR. Reported CSI. SRS- and DMRS-derived gNB evidence. HARQ ACK/NACK traces. BLER outcomes. OLLA and SALAD state. Scheduler actions. Attack labels. Deadline outcomes. Per-window scheduled, goodput-weighted, and wasted RUE.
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
> **WHEATLEY:** …That is — that is *deeply* unfair. That is — okay. *Okay.* Hang on. Quick question. Does the verifier — Phase 5, you said? — does the verifier eventually figure out it's me? Eventually catches me? Like, learns a feature for "this report is being made by Wheatley"?
>
> **GLaDOS:** The verifier learns to distrust reports whose CQI implies a low predicted BLER but whose HARQ history says the link is failing. It learns to distrust RI claims that the SRS-derived rank cannot support. It learns to distrust feedback whose temporal jumps exceed the mobility prior. In practice, yes. The verifier learns to distrust you.
>
> **WHEATLEY:** Right. Right. Well. That's — I mean — that's the system *working,* isn't it. That's a *win* for the system.
>
> **GLaDOS:** Yes.
>
> **WHEATLEY:** I should be flattered. I am. I am flattered. I am the load-bearing villain of the entire pipeline. Without me there's no — no learning to be done. No verifier. No PPO. No paper. The whole INFOCOM submission collapses without the lying. That's me. I'm the lying.
>
> **GLaDOS:** Try to feel less proud about that.
>
> **WHEATLEY:** Working on it.

---

*Acknowledgments: Wheatley-CSI is named in homage to *Portal 2*'s Wheatley, with affection and apologies to Stephen Merchant.*
