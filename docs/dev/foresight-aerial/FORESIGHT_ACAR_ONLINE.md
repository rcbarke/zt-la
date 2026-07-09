# FORESIGHT_ACAR_ONLINE.md — Online Blue-Team Evaluation on Aerial CUDA-Accelerated RAN

> **⚠ SUPERSEDED / ARCHIVED — read `FORESIGHT_ACAR_FRAMEWORK.md` instead.**
> This is the original **HIL-first** Foresight plan: it treats live hardware-in-
> the-loop on Aerial CUDA-Accelerated RAN (ACAR) as the immediate vehicle, gated
> on the full lab bring-up (PTP grandmaster + O-RAN 7.2x fronthaul + RU). That
> ordering has been **rescoped**. `FORESIGHT_ACAR_FRAMEWORK.md` is the current
> plan: it makes **Aerial Framework** (offline CUDA L1 + Sionna-RT shim on a
> single accelerator, no Omniverse Nucleus, no fronthaul) the near-term T1
> anchor, promotes the digital twin (AODT) to T2, and demotes live ACAR HIL to
> the T3 capstone. The two theses, the cuSense evidence tap, and the
> fading-observability lift are unchanged in substance — only *where they land
> first* and *what each tier may claim* changed.
>
> **What this document is still good for.** Its **Phase 11.0** (lifting the
> fading-observability boundary: the three missing `f_ch` features, the v2/f_ch
> derivation from the delay–Doppler DMRS readout, the feed-forward reactive-timing
> half, and the expected-effect/falsifier) is the detailed online-tier reference
> that `FORESIGHT_ACAR_FRAMEWORK.md` Phase F3/F4 and its T3 rung fold in by
> pointer. Treat everything below as **HIL-rung (T3) reference text**, not as an
> active near-term plan; do not start new Foresight work from this file.
>
> **Platform-name correction (matches the Joe RUE thread).** Where this document
> says "Deploy ACAR in the lab" as the entry point, the current plan instead
> starts at **Aerial Framework** (offline, no Omniverse Nucleus). Aerial
> Framework (T1, offline module runner) ≠ AODT (T2, RF twin) ≠ ACAR (T3, live
> OTA). Only T3 emits live-timing claims.

**Follow-up paper.** Separate, extensive online contribution that evolves the *Closing the Loop* dApp from an offline MVP into a live, GPU-accelerated O-RAN defense, and fuses it with sensing. Not part of the INFOCOM submission.

> **Motivating result carried over from Closing the Loop (Phase 8).** The
> offline study established the fading-observability boundary that this
> follow-up is designed to lift. PPO-ZT-LA strictly dominates the
> quarantine baseline on flat-fading strata but is dominated by the
> verifier-gated `hard_guard` on frequency-selective fading (cdl_a /
> tdl_c / tdl_d × dynamic attacks), because its observation lacks the
> channel-geometry features — per-subcarrier selectivity, deep-fade
> percentile, Doppler/coherence — that fading adaptation provably
> requires (LOLLA `f_ch`, Table V(b)), and the frozen v1 release cannot
> supply them (it stores effective SINR as a scalar). See
> `RL_OPTIMIZATION.md` §4/§4.1. **Foresight closes exactly this gap:**
> the same delay–Doppler DMRS readout that supplies non-oracle verifier
> evidence also supplies the coherence/velocity estimate that *is* the
> missing `f_ch` observability. The new **§11.0** below makes this the
> concrete entry point.

**Two theses converge here:**
1. **Foresight (ISAC → AMC).** A monostatic delay–Doppler readout of uplink DMRS forecasts coherence time and feeds a pre-compensation term forward into the link adapter, making OLLA/SALAD *proactive* instead of reactive (the `Foresight` proposal PDF).
2. **Zero-Trust ↔ ISAC convergence.** The very DMRS-derived channel estimate that Foresight uses for sensing is *also* the real, non-oracle gNB-side evidence `x_t^gNB` the *Closing the Loop* verifier needs. The offline MVP's central limitation — oracle-mediated evidence (`sinr_true_db` standing in for SRS/DMRS reciprocity) — is dissolved by cuSense. One DMRS readout serves both the feed-forward predictor and the trust score.

**Platform decision (firm):** Deploy **Aerial CUDA-Accelerated RAN (ACAR)** in the lab. **No Sionna-RK, in either scope.** The offline MVP established the harness; ACAR provides the slot-clocked CUDA L1 (DMRS extraction, PUSCH/PUCCH processing, control actuation) that Sionna-RK's SISO/RFSim/single-CIR path cannot. cuSense is realized in the ACAR CUDA execution path; we build on it directly.

**What we inherit for free.** Because the offline PPO-ZT-LA inference wrapper (`ppo_zt_la/policy_runtime.py::BoundedZTLAAdapter`) already speaks the `LinkAdapter.select_mcs(...)` Protocol, and because LOLLA demonstrated that the *same E3 dApp binary* runs against either a GPU-accelerated PHY simulator or a production gNB by reconfiguring E3 endpoints, the online job is integration + real evidence + live evaluation — **not a rewrite of the policy or verifier.**

---

## 0. Governing constraints

1. **cuSense is the evidence source, not a reimplementation.** cuSense (`arXiv:2512.06493`) is NVIDIA's open UL-DMRS ISAC dApp on the Aerial Testbed: it consumes DMRS channel estimates, removes static multipath, and infers a moving target — sensing-**as-output**, terminating at a localization estimate. Foresight extends the arrow **through** to control (feed-forward AMC) and **sideways** to trust (verifier evidence). We build on cuSense's DMRS-extraction and static-multipath-suppression path; we do not re-derive it.

2. **Bounded online claims.** Live claims are limited to what the hardware supports: scheduler-input replay + decision timing under real slot cadence and G.8275.1-disciplined fronthaul. We do **not** claim OTA PUCCH tampering, CSI-report bitstream substitution, or full MIMO CSI-control-channel emulation unless/until the hardware supports them. The red-team injection seam online is the **MAC/scheduler-input** path (CQI/RI/PMI/derived-SINR replaced before MCS selection), mirroring the offline seam so the offline-trained verifier and PPO transfer.

3. **Sim-to-online parity is a first-class deliverable.** The online run must diff against the offline `defense_metrics.json`. Every metric the offline study flagged `oracle_mediated: true` gets a matched online value computed from real DMRS evidence; the delta between oracle and real evidence *is* a headline result (does the verifier hold its operating point when the SRS/DMRS estimate is real and noisy?).

4. **Timing budget is the online currency.** cuSense reports ~150 µs framework overhead and ~2.3 ms E2E for its NN pipeline; LOLLA reports <500 µs closed-loop control. The Foresight loop (sense → predict → verify → bound → actuate) must budget every stage and stay within the per-slot deadline at the deployed numerology. Report per-op latency the way LOLLA's Table IV and cuSense's Table 1 do.

---

## Hardware / testbed prerequisites (gating; must precede software phases)

| Component | Requirement | Source / note |
|---|---|---|
| Compute | ACAR-capable node (GH200 Grace-Hopper, or DGX Spark for the compact tier) | cuSense evaluated on both; DGX Spark has no MIG. |
| GPU isolation | MIG partition for the dApp vs L1 cuPHY (GH200), or CUDA-MPS with characterized contention | cuSense shows per-slot GPU contention without MIG; the ZT-LA dApp must not degrade L1. |
| Timing | G.8275.1 PTP grandmaster feeding O-RAN 7.2x fronthaul | The testbed's GNSS-disciplined grandmaster (TimeProvider 4100 / FibroLAN µFalcon-RX). Foresight explicitly requires timing-disciplined fronthaul before the inline claim. |
| Fronthaul | GPUDirect / GPUNetIO path, O-RAN 7.2x split | Per Foresight promotion path (tier 3). |
| Radio | FR1 RU (e.g. CBRS 4T4R, 100 MHz, 30 kHz SCS) + UE | Matches cuSense/ACAR OTA setup. |
| Stack | ACAR = NVIDIA Aerial L1 + OAI L2/CN + E3 dApp framework | Villa et al. E3 framework is the dApp substrate. |

**Do not start Phase 11+ software integration before the PTP grandmaster and fronthaul timing are validated** — an emulation-only learned loop can fit emulator artifacts rather than channel/scheduler dynamics (the AtlasRAN + Foresight timing-fidelity caveat). The lab bring-up (grandmaster, rack power, SoW procurement, X410/RU) is the critical path.

---

## Phase 9 — ACAR bring-up + cuSense baseline (`src/srk_integration/` → rename to `src/acar_integration/`)

The offline repo reserved `src/srk_integration/`. Since we are **not** using SRK, create a sibling `src/acar_integration/` (leave the SRK stub inert) so nothing implies a Sionna-RK dependency.

### Sprint 9.1 — ACAR + E3 dApp bring-up
- Stand up ACAR on the lab node; validate L1 cuPHY + OAI L2/CN + a null E3 dApp round-trip. Confirm the E3 Agent exposes DMRS channel estimates (`Ĥ`) and per-slot scalars (γ, RSRP, per-TB CRC, timing IDs) over the shared-memory + ZMQ path (Villa et al. E3AP).
- **DoD:** E3 Indication carrying DMRS `Ĥ` reaches a dApp handler within the framework's ~150 µs overhead; MIG isolation characterized against L1.

### Sprint 9.2 — cuSense evidence tap
- Integrate cuSense's Stage-1/2 pipeline (background template + static-multipath suppression + normalization) as the **evidence front-end**, reusing its open reference implementation. Output: clutter-suppressed DMRS residual `R_t[τ, ν]` and the derived per-UE kinematic state.
- **DoD:** live delay–Doppler map + radial-velocity / Doppler-spread estimate per UE, sub-millisecond, on real UL DMRS.

---

## Phase 10 — Real (non-oracle) gNB evidence for the verifier

This is the module the offline design deliberately isolated (`src/verifier/gnb_evidence.py`) so exactly one file changes.

### Sprint 10.1 — Swap oracle → DMRS-derived evidence
- Reimplement `gnb_evidence_features(record)` with an ACAR variant `gnb_evidence_features_acar(indication)` that derives `x_t^gNB` from the cuSense DMRS estimate + PUSCH-decode CRC/BLER (real, noisy) instead of `sinr_true_db`. Tag `evidence_source="cusense_dmrs"`.
- The `ZTCSIVerifier` weights transfer from the offline checkpoint unchanged; only the evidence-feature provenance changes. This is the whole point of isolating the module.

### Sprint 10.2 — Evidence-quality characterization
- Before trusting the verifier online, characterize whether real DMRS-derived evidence is accurate enough to drive it at the offline operating point (the manuscript's open "hardware-in-the-loop" question). Report range/Doppler RMSE and detection-quality vs SNR (a cuSense-style sensing-quality panel), establishing the kinematic/SINR estimate is good enough to bound control.
- **DoD:** ROC/PR/FA/FR/ECE recomputed online per channel; **oracle-vs-real evidence delta** table vs offline `defense_metrics.json`. If the operating point shifts, re-calibrate `θ_trust` online and record the shift as a finding, not a silent adjustment.

---

## Phase 11.0 — Lifting the fading-observability boundary (the PPO-ZT-LA intelligence upgrade)

This section specifies precisely how Foresight upgrades PPO-ZT-LA from
the flat-fading-only residual of the offline paper into a fading-aware
controller. It is the direct remediation of the Phase-8 finding
(`RL_OPTIMIZATION.md` §4). There are two coupled deficits to close — the
policy's **observation** (what it sees) and the reactive **timing** of
its correction (when it sees it) — and Foresight closes both with one
DMRS readout.

### 11.0.1 The three missing observation features (recover LOLLA `f_ch`)

The offline observation carried per-layer SINR **mean** and **min** but
no frequency-axis statistic, because the harness reduced the
per-subcarrier resource grid to a scalar effective SINR before writing
to disk (`compute_effective_sinr_per_slot`, the `mean(dim=(2,3))`
collapse). Online, the cuSense DMRS channel estimate `Ĥ[τ, ν]` is
available **before** that reduction, so the three axes LOLLA's `f_ch`
block needs can be computed per slot and appended to the observation:

1. **Per-subcarrier selectivity `σ_f`** — standard deviation of the
   per-subcarrier SINR across the resource grid (frequency selectivity;
   distinguishes a flat channel from a deeply notched one).
2. **Deep-fade depth** — a low percentile (e.g. p10) of the
   per-subcarrier SINR (how bad the worst usable subcarriers are; the
   feature that separates a survivable fade from a decode cliff).
3. **Cross-slot correlation / Doppler** — the coherence estimate `T̂_c`
   from the delay–Doppler readout (how fast the channel is moving; tells
   the policy whether last slot's SINR is still valid).

These map one-to-one onto LOLLA Table V(b)'s `f_ch` block. `FEATURE_NAMES`
is append-only, so adding them extends the observation without breaking
the offline checkpoint's feature ordering; the offline weights provide a
warm start for the frozen-feature subset.

### 11.0.2 The v2 Wheatley-CSI dataset requirement (offline retrain path)

> **⚠ SUPERSEDED by the INFOCOM v1.5 regeneration.** This subsection predates
> the decision to move the offline `f_ch` retrain path *into* the INFOCOM
> revision. Under the current plan (`DEFENSE_PEER_REVIEW.md` §1), the
> fading-aware `f_ch` block is a **six-scalar** feature added at **schema 1.5**
> in the **v1.5** regeneration (not a separate "v2" release, and not three
> columns), computed at the `compute_effective_sinr_per_slot` seam and consumed
> by PPO-ZT-LA Run 5. The three columns below are the earlier, narrower draft of
> that block; the authoritative definition is `DEFENSE_PEER_REVIEW.md` §1.2
> (selectivity std, deep-fade p10, freq spread, lag-1 coherence, time-delta,
> deep-fade count). Foresight does **not** create its own offline dataset
> release: Phase F3 re-derives that same six-scalar vector from *real DMRS/SRS*
> estimation (`fch_source="cusense_dmrs"`) against the v1.5 schema, tagged
> alongside the genie `fch_source="sionna_truth"`. Read the three-column plan
> below only as the original motivation; the offline genie retrain is INFOCOM's,
> the real-estimation retrain is Foresight's, and both share the schema-1.5
> six-scalar contract.

Retraining PPO-ZT-LA to *use* these features offline (the clean,
gated, reproducible path before any live claim) requires a **v2 dataset
release** carrying the three columns the v1 `mean()` discarded, added to
`src/harness/schema.py` alongside the existing `per_layer_sinr_db_str`:

- `per_subcarrier_sinr_std_db` (float64) — `σ_f` per slot.
- `per_subcarrier_sinr_p10_db` (float64) — deep-fade depth per slot.
- `cross_slot_sinr_corr` (float64) — lag-1 coherence proxy per slot.

Generation already holds the raw material: `sionna_models.py` produces
the full 7-D CFR and `_per_re_sinr_lin` the per-RE SINR; the v2 emit adds
a dispersion-statistics reduction next to the existing linear-mean one
rather than replacing it (the scalar `sinr_true_db` stays, so the
scheduler-input-integrity study remains reproducible on v2). This is the
"Path B" that was correctly ruled out against frozen v1 and is correctly
in scope here. Re-freeze a new short-SHA; the v1 SHA and all v1 results
remain valid and citable.

### 11.0.3 Feed-forward closes the reactive-timing half

Even with the features, a purely reactive residual only *chases* a fade
after BLER has already risen. The Foresight pre-compensation term
`γ^ff_t = g(T̂_c, T_slot)` (Phase 11.1/11.2) anticipates it: the policy
adapts to the fade the coherence estimate predicts for the *next* slot,
not the one it measured in the *last*. Feed-forward and the fading-aware
residual stack at the same `LinkAdapter` boundary
(`ForesightAdapter` ∘ `BoundedZTLAAdapter`), so the online controller is
sense → forecast → verify → bound → actuate, with the residual now
*observing* the channel geometry the forecast is built from.

### 11.0.4 Expected effect and falsifier

The hybrid ladder's fading rung shifts from `hard_guard` back to a
(now-observable) learned residual: on cdl_a / tdl_c / tdl_d × dynamic
attacks the residual should move from dominated (offline BLER 0.37–0.79)
to non-dominated, recovering goodput above quarantine the way it already
does on AWGN. **Falsifier:** if, with the `f_ch` features and
feed-forward both present, the residual still cannot beat `hard_guard` on
frequency-selective fading at matched spectral efficiency, then the
limitation is the residual *policy class* itself (not observability), and
the hybrid ladder's quarantine fallback is the permanent answer — a clean
negative result either way. This is the online analog of the Run-4
attribution test.

---

## Phase 11 — Foresight feed-forward (sensing → AMC)

Implements the `Foresight` proposal: coherence-time-aware pre-compensation `γ^ff_t = g(T̂_c, T_slot)` injected into the host controller, `MCS_t, rank_t = Π(γ^rep_t + Δ_t + γ^ff_t)`. Setting `γ^ff_t = 0` recovers the exact reactive baseline (clean paired ablation).

### Sprint 11.1 — Doppler → coherence-time map
- `g(·)` as a closed-form Clarke/Jakes `T̂_c ∝ 1/f̂_{D,max}` map (keep the headline on the closed form; a learned regressor is a stretch-goal ablation, never a dependency — the twin-fit mitigation).
- Feed-forward term wraps OLLA / SALAD / and optionally the PPO-ZT-LA residual controller (Foresight-OLLA / Foresight-SALAD / Foresight-LOLLA-style).

### Sprint 11.2 — Foresight `LinkAdapter`
- `ForesightAdapter(LinkAdapter)` adds `γ^ff_t` to the reported SINR before the host adapter's `select_mcs`. Because it composes at the same Protocol boundary as `BoundedZTLAAdapter`, Foresight-feed-forward and ZT-bounding **stack**: sense → forecast → verify → bound → actuate.
- **DoD:** `γ^ff=0` produces byte-identical MCS to the host baseline (paired-ablation invariant, tested the same way as the offline `δ_ZT=0` invariant).

---

## Phase 12 — Online closed-loop ZT-LA + Foresight dApp

### Sprint 12.1 — Loop assembly
Wire the full per-slot loop as a single E3 dApp: DMRS `Ĥ` → cuSense evidence → (a) Foresight coherence forecast + (b) ZT verifier score `z_t` → PPO-ZT-LA bounded residual → MCS/rank override to L2 scheduler via the E3 Control path. The dApp is the offline binary with ACAR E3 endpoints configured (LOLLA parity).

### Sprint 12.2 — Latency budget + per-op timing
- Instrument every stage: DMRS extraction, cuSense evidence, coherence forecast, verifier inference, PPO inference, LUT postprocess, E3 control return. Report a per-op latency table (LOLLA Table IV / cuSense Table 1 format). Must stay within the per-slot budget at the deployed numerology; if not, degrade gracefully (subscription periodicity, batching) and report the trade.
- **DoD:** closed-loop E2E latency within the per-slot deadline on GH200-with-MIG; per-op breakdown published; graceful-degradation path characterized on DGX Spark.

---

## Phase 13 — Online blue-team evaluation

The extensive online contribution. Red-team injects at the MAC/scheduler-input seam (the online mirror of the offline injector); blue-team is the live ZT-LA + Foresight defense.

### Sprint 13.1 — Online red-team injection
- Port the offline attack operators (`src/attacks/`) to a live MAC/scheduler-input injector under a seeded attack RNG: over/under-report, oscillatory, targeted-tail, RI inflate/deflate, PMI randomize, HARQ tamper, composites. **Field-safe, isolated, authorized only** — no OTA falsification on public networks (the manuscript's ethics boundary).
- **DoD:** each operator reproduces its offline scheduler-visible effect on the live stack; paired honest-vs-attacked runs share attack-RNG seeds.

### Sprint 13.2 — Live metrics
- Same units as offline (BLER, p95/p99 URLLC decode failures, RUEwaste/ΔRUEgood, MCS/rank variance, recovery time) plus the online-only KPIs Foresight promises: deadline-miss-vs-UE-velocity curve (the falsifiable headline — reliability gain grows monotonically with mobility and tracks a genie-CSI bound at matched spectral efficiency), and the RUEgood–RUEwaste Pareto showing the reliability gain isn't bought with efficiency.
- Baselines online: ILLA, OLLA, SALAD, SALAD-CQI, LOLLA-style residual, genie-CSI upper bound, and the Foresight/ZT-LA variants.

### Sprint 13.3 — OTA dataset + labeling
- Following cuSense's OTA methodology: collect UL DMRS records with time-synchronized ground truth (camera/UE-motion ground truth for velocity; TAI/UTC offset + clock-skew compensation). Build a labeled online dataset for reproducibility and release.
- **DoD:** temporally-synchronized DMRS-vs-ground-truth dataset; sensing-quality panel (range/Doppler RMSE vs SNR).

---

## 14. Online reproducibility contract

The offline spine adapts to hardware; the discipline does not relax.

1. **Sim-to-online parity attestation.** Every online headline binds to an online `defense_metrics_online.json` and carries its offline counterpart + the delta. The oracle→real-evidence delta is reported, not hidden. Reuse the `claim_anchor_map.yaml` + G11 machinery with an online-metrics target.
2. **Paired legs, seeded attack RNG.** Honest vs attacked live runs share the attack RNG so live BLER/RUE deltas are attributable to the injected corruption, not drift — the online analog of the offline shared-upstream-RNG paired legs.
3. **Per-op timing, always.** No aggregate "it's fast" claims; publish the per-stage latency table and the slot-budget headroom, per platform (GH200-MIG vs DGX Spark), the way cuSense/LOLLA do.
4. **Stratified, never pooled.** Channel/mobility/SNR/attack-family cells with CIs; deadline-miss-vs-velocity is a curve, not a point (the Foresight falsifiability requirement).
5. **Matched-effort fairness.** Reliability gains reported at matched spectral efficiency / RUE — never as an unconstrained reliability-rate trade (the Foresight effort-fairness mitigation).
6. **Genie bound + monotonicity as falsifiers.** The headline is falsifiable: if the reliability gain does not grow monotonically with mobility and recover a quantifiable fraction of the genie-CSI bound, the mechanism claim fails. Bake this as a validation gate, not a hope.
7. **Timing-fidelity precondition.** No live-timing or capacity claim is emitted from any tier lacking G.8275.1-disciplined fronthaul; the gate refuses to stamp a timing claim if the PTP source is not locked (AtlasRAN discipline).
8. **Bug ledger + provenance.** Continue the `HARNESS_BUGS.md` numbered-bug discipline; every online run stamps ACAR/cuSense versions, PTP lock state, MIG config, git commit.
9. **Field-safety + ethics gate.** Red-team runs only under authorization + RF isolation; the release excludes OTA attack code and operational falsification instructions (the manuscript's stated ethics boundary).

---

## 15. Deliverables

1. `src/acar_integration/` — ACAR E3 bindings, cuSense evidence tap, MAC/scheduler-input live injector.
2. `gnb_evidence_features_acar(...)` — the single-file swap from oracle to DMRS-derived evidence.
3. `ForesightAdapter(LinkAdapter)` + closed-form Doppler→coherence map.
4. The assembled online dApp (offline binary + ACAR endpoints), with per-op timing.
5. Online metric tables/figures: deadline-vs-velocity, RUE Pareto, oracle-vs-real evidence delta, per-op latency, sensing-quality panel.
6. OTA UL-DMRS dataset + labeling pipeline.
7. `defense_metrics_online.json` + online claim-anchor gate; sim-to-online parity report.
8. **v2 Wheatley-CSI release** carrying the three `f_ch` columns (§11.0.2) + PPO-ZT-LA retrained on the extended observation; the fading-rung ladder-shift result (dominated → non-dominated, or the negative-result falsifier of §11.0.4).
9. The follow-up paper.

## 16. Explicit non-goals

- No Sionna-RK anywhere.
- No OTA PUCCH-path tampering / CSI-bitstream substitution / full MIMO CSI-control-channel emulation unless the hardware demonstrably supports it (reserved, explicitly scoped out otherwise).
- No verifier retraining from scratch — verifier weights transfer from the offline checkpoints; only evidence provenance and endpoints change. (PPO-ZT-LA *is* retrained here on the extended `f_ch` observation, §11.0 — this is the point of the follow-up, and it warm-starts from the offline frozen-feature subset rather than starting cold.)
- No live claim from any tier lacking disciplined fronthaul timing.
- No unauthorized or non-isolated red-team activity.
