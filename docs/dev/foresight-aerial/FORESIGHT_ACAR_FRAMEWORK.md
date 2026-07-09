# FORESIGHT_ACAR_FRAMEWORK.md — Framework-First Blue-Team + Sensing Follow-On on Aerial CUDA-Accelerated RAN

**Follow-up paper.** Separate, extensive contribution that evolves the
*Closing the Loop* dApp from an offline scheduler-input MVP into a
CUDA-accurate, sensing-fused defense, and carries it up a graded platform
ladder toward live O-RAN. Not part of the INFOCOM submission.

> **Rename and rescope (this document SUPERSEDES `FORESIGHT_ACAR_ONLINE.md`).**
> `FORESIGHT_ACAR_ONLINE.md` is now an **archived predecessor**: it is the
> HIL-first plan that treated live hardware-in-the-loop (HIL) on Aerial
> CUDA-Accelerated RAN as the *immediate* vehicle, gated on the full lab
> bring-up (PTP grandmaster, O-RAN 7.2x fronthaul, RU). Do not maintain the two
> plans in parallel; land all Foresight work against this document. The only
> reason `_ONLINE` is kept is that its §11.0 online-tier detail (the
> fading-observability lift and the v2/f_ch feature derivation) is folded into
> this plan's Phase F3 and T3 rung — treat `_ONLINE` §11.0 as reference text for
> the HIL rung, not as an active plan.
>
> **Why the rescope.** NVIDIA's **Aerial Framework** — a self-contained CUDA
> baseband shimmed with Sionna-RT, running on a single accelerator (validated
> first on Basir's DGX Spark) — changes the critical path. It supplies a
> CUDA-accurate L1 (real DMRS/SRS channel estimation, PUSCH/PUCCH processing)
> **offline, without Omniverse Nucleus and without OTA hardware or disciplined
> fronthaul.** That makes the framework tier the near-term anchor and demotes HIL
> to the final rung. The two theses, the cuSense evidence tap, and the
> fading-observability lift are unchanged in substance; what changes is *where
> they land first* and what each tier is allowed to claim.
>
> **Three distinct NVIDIA platforms — do not conflate (matches the Joe RUE
> thread).** (1) **Aerial Framework** = offline CUDA L1 + Sionna-RT shim on a
> single GPU; runs the cuSense DMRS-estimation modules offline, no Omniverse
> Nucleus, no fronthaul — this is T1. (2) **Aerial Omniverse Digital Twin
> (AODT)** = the RF-twin scenario-scaling platform — this is T2. (3) **Aerial
> CUDA-Accelerated RAN (ACAR)** = live OTA RAN on GH200/GB200 + RU — this is T3,
> the only tier that emits live-timing claims. The earlier draft's "Aerial
> Framework is a lowering toolchain for Python AI to CUDA via MLIR for online
> ACAR" reading is corrected here: for this follow-on the framework is used as an
> **offline module runner** (the DSP modules run without Omniverse Nucleus),
> which is precisely what makes T1 the de-risked near-term anchor.

**The scope shift in one paragraph.** The INFOCOM revision
(`DEFENSE_PEER_REVIEW.md`) makes PPO-ZT-LA fading-aware by *injecting* the
channel-geometry feature block `f_ch` from Sionna ground truth — a defensible
genie because that paper's contribution is trust-bounded link adaptation, not
channel estimation. This follow-on's entire job is to **remove that genie**:
the same six-scalar `f_ch` observation contract, and the verifier's
`x_t^gNB` evidence, are re-derived from *real, noisy* DMRS/SRS estimates in
the Aerial Framework CUDA path (Chris's ISAC kernels), then promoted to a
digital twin and finally to live HIL. The offline INFOCOM policy transfers
without an action-head rewrite because its observation vector was defined to
be exactly what the framework estimator can supply.

## The three platforms (and why the ladder now starts at the framework)

| Tier | Platform | Role in this follow-on | What it lifts | Timing / fronthaul precondition |
|---|---|---|---|---|
| **T1 — Framework** | **Aerial Framework (ACAR offline)** — CUDA baseband + Sionna-RT shim, DGX Spark or larger | **Primary near-term anchor.** Real DMRS/SRS estimation replaces the INFOCOM `f_ch` genie splice; cuSense evidence tap runs offline; PPO-ZT-LA retrained on real (non-oracle) features; sim-to-framework parity vs the INFOCOM `defense_metrics.json`. | The oracle-mediated *evidence* limitation and the `f_ch` genie splice — **without** OTA hardware. | **None.** Deterministic, replayable; no PTP, no fronthaul. |
| **T2 — Twin** | **AODT (Aerial Omniverse Digital Twin)** | Scale scenario coverage (geometry, mobility, multi-UE) between framework fidelity and HIL cost; repeatable red-team injection at RF-twin fidelity. | Scenario breadth and reproducibility that live OTA cannot cheaply give. | None for the twin itself; twin timing is simulated, so no live-timing claim is emitted here. |
| **T3 — HIL** | **Aerial CUDA-Accelerated RAN (live OTA)** — GH200/GB200 + RU | **Final rung, not the entry point.** Live closed-loop timing, real slot cadence, genuine channel/scheduler dynamics; the only tier that may emit a live-timing or capacity claim. | Instrumented closed-loop latency and true dynamics. | **Required:** G.8275.1 PTP grandmaster + O-RAN 7.2x fronthaul. Gate refuses timing claims without PTP lock. |

**Firm platform decisions.**
- **No Sionna-RK, in any tier.** The framework's CUDA L1 provides the
  slot-clocked DMRS extraction and PUSCH/PUCCH processing that Sionna-RK's
  SISO/RFSim/single-CIR path cannot.
- **The framework tier is the paper's spine.** A complete, publishable
  contribution can be made at T1 alone (real-evidence verifier + fading-aware
  residual + sensing-fused feed-forward, all CUDA-accurate and reproducible).
  T2/T3 are promotion rungs that strengthen it; the paper does not *depend* on
  standing up the OTA lab, which de-risks it against the bring-up critical path.
- **Same dApp binary across tiers.** Because the offline PPO-ZT-LA inference
  wrapper (`ppo_zt_la/policy_runtime.py::BoundedZTLAAdapter`) already speaks the
  `LinkAdapter.select_mcs(...)` Protocol, and LOLLA demonstrated the same E3
  dApp binary runs against a GPU-accelerated PHY or a production gNB by
  reconfiguring E3 endpoints, promotion T1→T2→T3 is *reconfiguration + real
  evidence + timing*, never a policy or verifier rewrite.

---

## 0. Governing constraints

1. **cuSense is the evidence source, not a reimplementation.** cuSense
   (`arXiv:2512.06493`) is NVIDIA's open UL-DMRS ISAC dApp: it consumes DMRS
   channel estimates, suppresses static multipath, and infers a moving target.
   Foresight extends the arrow **through** to control (feed-forward AMC) and
   **sideways** to trust (verifier evidence). In the framework tier we run
   cuSense's DMRS-extraction + static-multipath-suppression path **offline on
   the Aerial Framework CUDA baseband**; we build on it, we do not re-derive it.

2. **The framework tier removes the genie; it does not add a threat surface.**
   The red-team injection seam stays the **MAC/scheduler-input** path
   (CQI/RI/PMI/derived-SINR replaced before MCS selection), identical to the
   offline harness and to the eventual HIL mirror, so the INFOCOM-trained
   verifier and policy transfer unchanged. We do **not** claim OTA PUCCH
   tampering, CSI-bitstream substitution, or full MIMO CSI-control-channel
   emulation in any tier unless/until that tier's hardware demonstrably
   supports it.

3. **Parity is reported at every rung, against the rung below.** T1 diffs
   against the INFOCOM offline `defense_metrics.json` (genie `f_ch` vs real
   DMRS-derived `f_ch`; oracle `x_t^gNB` vs real evidence). T2 diffs against
   T1. T3 diffs against T2. Each delta is a first-class result — the honest
   question "does the operating point survive real, noisy evidence?" is
   answered rung by rung, not hidden.

4. **Timing is a T3-only currency; fidelity is the T1/T2 currency.** No tier
   emits a live-timing or capacity claim without G.8275.1-disciplined
   fronthaul (T3 only). T1/T2 report *compute* envelope and *estimation
   fidelity* (range/Doppler RMSE, evidence-delta), never wall-clock closed-loop
   latency. This mirrors the INFOCOM RQ5 "compute envelope only" discipline and
   the AtlasRAN timing-fidelity caveat.

5. **The `f_ch` contract is frozen upstream (§0.5).** The six-scalar
   observation block (`DEFENSE_PEER_REVIEW.md` §1.2: selectivity std, deep-fade
   p10, freq spread, lag-1 coherence, time-delta, deep-fade count) is the
   interface this follow-on must satisfy from real estimation. We do not
   redefine it here; the framework estimator's job is to produce that exact
   vector from DMRS/SRS so the INFOCOM policy loads without retraining the action
   head. `DEFENSE_PEER_REVIEW.md` §1.2 is the single source of truth for the
   vector; Phase F3 consumes it, it is never re-specified in this document.

6. **Figure discipline inherited from INFOCOM.** Every per-tier headline is a
   **stratified, per-(channel x mobility x SNR x attack-family) result with
   CIs**, and the deadline-miss-vs-velocity headline is a *curve*, not a pooled
   point (§8.4). Where a condensing per-packet URLLC CDF is used (the framework
   analog of the INFOCOM URLLC deadline-slack CDF proposed in
   `DEFENSE_PEER_REVIEW.md` §2.1), it is pooled **within** an observability
   regime (flat vs frequency-selective), never across the whole scenario set,
   and it supplements the per-stratum tier-parity tables rather than replacing
   them. The genie->real and oracle->real deltas (§0.3) are the framework tier's
   distinctive figure and have no INFOCOM analog; they are always shown per
   stratum.

---

## Hardware / platform prerequisites

Prerequisites are now **tier-scoped**, not blanket. Only T3 inherits the full
OTA critical path; T1 can start immediately on hardware already in hand.

| Component | T1 Framework | T2 Twin | T3 HIL |
|---|---|---|---|
| Compute | DGX Spark (Basir's trial) or any single Aerial-capable GPU | Workstation/GPU running AODT | GH200/GB200 node |
| GPU isolation | Not required (offline, no concurrent L1 contention) | N/A (twin) | MIG partition vs L1 cuPHY, or CUDA-MPS with characterized contention |
| Timing | **None** | **None** (simulated) | **G.8275.1 PTP grandmaster + 7.2x fronthaul (required)** |
| Radio | None (CUDA baseband + Sionna-RT shim) | None (RF twin) | FR1 RU (e.g. CBRS 4T4R, 100 MHz, 30 kHz SCS) + UE |
| Stack | Aerial Framework (CUDA L1) + Sionna-RT + E3 dApp + Chris's ISAC kernels | AODT + E3 dApp | Aerial L1 + OAI L2/CN + E3 dApp |

**Critical-path note.** The framework tier's minimum GPU spec is still being
confirmed (Basir is validating on a DGX Spark, which has no MIG — acceptable
at T1 because there is no concurrent production L1 to protect). **T3 must not
begin before its PTP grandmaster and fronthaul timing are validated;** an
emulation-only learned loop can fit emulator artifacts rather than
channel/scheduler dynamics (the AtlasRAN + Foresight timing-fidelity caveat).
The lab bring-up remains the T3 critical path, but it is no longer the
follow-on's critical path.

---

## Phase F1 — Aerial Framework bring-up + real-estimation evidence (`src/acar_integration/`)

The offline repo reserved `src/srk_integration/` (inert) and
`src/acar_integration/` (empty by design). This follow-on lands its code in
`src/acar_integration/`; the SRK stub stays inert (no Sionna-RK dependency).

### Sprint F1.1 — Framework + E3 dApp bring-up
- Stand up the Aerial Framework CUDA baseband + Sionna-RT shim on the T1 node;
  validate a null E3 dApp round-trip. Confirm the E3 Agent exposes DMRS/SRS
  channel estimates (`Ĥ`) and per-slot scalars (γ, RSRP, per-TB CRC) over the
  shared-memory + ZMQ path (Villa et al. E3AP), running **offline/replayable**.
- **DoD:** E3 Indication carrying DMRS `Ĥ` reaches a dApp handler in the
  framework; deterministic replay of a fixed scenario is bit-reproducible
  across runs (the T1 analog of the offline shared-RNG paired-leg contract).

### Sprint F1.2 — cuSense evidence tap (offline)
- Integrate cuSense Stage-1/2 (background template + static-multipath
  suppression + normalization) as the **evidence front-end** on the framework
  CUDA path. Output: clutter-suppressed DMRS residual `R_t[τ, ν]` and per-UE
  kinematic state.
- **DoD:** delay–Doppler map + radial-velocity / Doppler-spread estimate per
  UE, computed on real (framework-generated, estimator-processed) DMRS, with a
  sensing-quality panel (range/Doppler RMSE vs SNR) — no live-timing claim.

---

## Phase F2 — Real (non-oracle) gNB evidence for the verifier

This is the module the offline design deliberately isolated
(`src/verifier/gnb_evidence.py`) so exactly one file changes — unchanged from
the prior plan, now realized at T1.

### Sprint F2.1 — Swap oracle → DMRS-derived evidence
- Add `gnb_evidence_features_acar(indication)` deriving `x_t^gNB` from the
  cuSense DMRS estimate + PUSCH-decode CRC/BLER (real, noisy) instead of
  `sinr_true_db`. Tag `evidence_source="cusense_dmrs"`.
- The `ZTCSIVerifier` weights transfer from the INFOCOM checkpoint unchanged;
  only evidence provenance changes. The verifier's oracle surface
  (`channel_ref` + `four_stage_spatial`) is what this dissolves — that is the
  whole point of isolating the module.

### Sprint F2.2 — Evidence-quality characterization
- Characterize whether real DMRS-derived evidence is accurate enough to drive
  the verifier at the INFOCOM operating point. Report detection quality
  (ROC/PR/FA/FR/ECE) per channel and the **oracle-vs-real evidence delta**
  table vs the INFOCOM `defense_metrics.json`.
- **DoD:** if the operating point shifts, re-calibrate `θ_trust` at T1 and
  record the shift as a finding, not a silent adjustment.

---

## Phase F3 — Real (non-genie) `f_ch` for the fading-aware residual

**This is the core of the framework-first rescope** and the direct successor
to the INFOCOM genie splice. Where INFOCOM injected `f_ch` from Sionna ground
truth (`DEFENSE_PEER_REVIEW.md` §1), F3 produces the *identical* six-scalar
vector from real DMRS/SRS estimation on the framework CUDA path.

### Sprint F3.1 — Estimator-derived `f_ch`
- Compute the six-scalar `f_ch` block from the cuSense DMRS estimate `Ĥ[τ, ν]`
  **before** any scalar reduction: selectivity std and freq-spread and deep-fade
  p10/count from the per-subcarrier estimated SINR; lag-1 coherence and
  time-delta from the delay–Doppler readout. Emit into the same schema columns
  the INFOCOM revision added (schema ≥ 1.5), tagged
  `fch_source="cusense_dmrs"` alongside the genie `fch_source="sionna_truth"`.
- Deploy Chris's ISAC CUDA kernels here for the estimation itself — this is the
  "proper DMRS estimation instead of splicing ground truth" step Joe endorsed.
- **DoD:** genie-vs-estimated `f_ch` per-scalar error table across channels
  and SNR; AWGN estimated sentinels stay near the exact-value genie sentinels
  within estimator noise (the fail-loud contract survives the swap).

### Sprint F3.2 — Retrain / fine-tune PPO-ZT-LA on real `f_ch`
- Warm-start from the INFOCOM `f_ch`-trained checkpoint (Run 5); fine-tune on
  the estimated-evidence stream so the residual is robust to real estimation
  noise, not just clean geometry. Action head unchanged (bounded LUT-preserving
  residual). Preserve the INFOCOM checkpoints (train-once cross-run discipline).
- **DoD:** per-stratum (BLER, p99 URLLC miss, RUEgood) on estimated evidence
  vs the INFOCOM genie result. The headline question: **does the ladder-shift
  survive real estimation, or does estimator noise push the fading strata back
  to `hard_guard`?**

---

## Phase F4 — Foresight feed-forward (sensing → AMC)

Implements the `Foresight` proposal: coherence-time-aware pre-compensation
`γ^ff_t = g(T̂_c, T_slot)` injected into the host controller,
`MCS_t, rank_t = Π(γ^rep_t + Δ_t + γ^ff_t)`. Setting `γ^ff_t = 0` recovers the
exact reactive baseline (clean paired ablation). This runs at T1 first.

### Sprint F4.1 — Doppler → coherence-time map
- `g(·)` as a closed-form Clarke/Jakes `T̂_c ∝ 1/f̂_{D,max}` map (headline stays
  closed-form; a learned regressor is a stretch-goal ablation, never a
  dependency — the twin-fit mitigation). Feed-forward wraps OLLA / SALAD / and
  optionally the PPO-ZT-LA residual.

### Sprint F4.2 — Foresight `LinkAdapter`
- `ForesightAdapter(LinkAdapter)` adds `γ^ff_t` before the host adapter's
  `select_mcs`. It composes at the same Protocol boundary as
  `BoundedZTLAAdapter`, so feed-forward and ZT-bounding **stack**: sense →
  forecast → verify → bound → actuate, with the residual now *observing* the
  real channel geometry the forecast is built from.
- **DoD:** `γ^ff=0` produces byte-identical MCS to the host baseline (paired
  invariant, tested like the offline `δ_ZT=0` invariant).

---

## Phase F5 — Assembled framework dApp + twin promotion

### Sprint F5.1 — T1 loop assembly (framework)
Wire the full per-slot loop as one E3 dApp on the framework: DMRS `Ĥ` →
cuSense evidence → (a) Foresight coherence forecast + (b) ZT verifier score
`z_t` → PPO-ZT-LA bounded residual → MCS/rank override via E3 Control. The
dApp is the INFOCOM binary with framework E3 endpoints configured.
- **DoD:** end-to-end deterministic replay produces a stable defended trace;
  **compute** envelope per stage reported (no wall-clock/closed-loop claim at
  T1).

### Sprint F5.2 — T2 twin promotion (AODT)
Run the same dApp against AODT to scale scenario coverage (geometry, mobility,
multi-UE) and to stress the estimator and forecast on cases the framework
scenario set does not cover.
- **DoD:** twin-vs-framework parity table on shared scenarios; scenario-breadth
  coverage report; no live-timing claim (twin timing is simulated).

---

## Phase F6 — HIL promotion + live blue-team evaluation (final rung)

Only begun once the T3 PTP + fronthaul preconditions are validated. This is
the online contribution the prior `_ONLINE` plan led with; it is now the
capstone, and everything below it has already been de-risked at T1/T2.

### Sprint F6.1 — Live loop + per-op timing
- Instrument every stage (DMRS extraction, cuSense evidence, coherence
  forecast, verifier inference, PPO inference, LUT postprocess, E3 return);
  publish a per-op latency table (LOLLA Table IV / cuSense Table 1 format);
  stay within the per-slot budget at the deployed numerology; degrade
  gracefully (subscription periodicity, batching) and report the trade.
- **DoD:** closed-loop E2E latency within the per-slot deadline on GH200-MIG;
  per-op breakdown published; graceful-degradation path characterized.

### Sprint F6.2 — Live red/blue + OTA dataset
- Port the offline attack operators (`src/attacks/`) to a live
  MAC/scheduler-input injector under a seeded attack RNG (over/under-report,
  oscillatory, targeted-tail, RI inflate/deflate, PMI randomize, HARQ tamper,
  composites). **Field-safe, isolated, authorized only** — no OTA falsification
  on public networks.
- Collect UL-DMRS OTA records with time-synchronized ground truth
  (camera/UE-motion for velocity; TAI/UTC + clock-skew compensation); release a
  labeled dataset.
- **DoD:** each operator reproduces its framework-tier scheduler-visible effect
  live; the deadline-miss-vs-velocity headline holds against a genie-CSI bound
  at matched spectral efficiency; sensing-quality panel published.

---

## 7. Expected effect and falsifier (unchanged in logic, now graded by tier)

The hybrid ladder's fading rung shifts from `hard_guard` back to a
now-observable learned residual: on cdl_a / tdl_c / tdl_d × dynamic attacks the
residual should move from dominated (INFOCOM offline BLER 0.37–0.79) to
non-dominated, recovering goodput above quarantine the way it already does on
AWGN — **and it should survive the genie→real-estimation swap at T1.**

**Two falsifiers, at two tiers:**
- **T1 falsifier (estimation):** if the ladder-shift that appears under genie
  `f_ch` (INFOCOM Run 5) *collapses* under real DMRS-derived `f_ch`, the
  limitation is estimation quality, not policy class — a clean result that
  says the offline genie was optimistic and quantifies by how much.
- **T3 falsifier (mechanism):** if, with real `f_ch` and feed-forward both
  present under live timing, the residual still cannot beat `hard_guard` on
  frequency-selective fading at matched spectral efficiency, the limitation is
  the residual *policy class* itself and the quarantine fallback is the
  permanent answer. This is the live analog of the Run-4 attribution test.

Either falsifier firing is publishable; the point of the framework tier is to
find out at T1 cost before spending T3 effort.

---

## 8. Reproducibility contract (tier-graded)

The offline spine adapts to hardware; the discipline does not relax. It now
carries a per-tier fidelity attestation.

1. **Per-tier parity attestation.** Every headline binds to a
   `defense_metrics_{framework,twin,hil}.json` and carries its lower-tier
   counterpart + the delta. Genie→real and oracle→real deltas are reported, not
   hidden. Reuse the `claim_anchor_map.yaml` + G11 machinery with per-tier
   targets.
2. **Paired legs, seeded attack RNG.** Honest vs attacked runs share the attack
   RNG at every tier so metric deltas are attributable to injected corruption,
   not drift.
3. **Timing is T3-only; T1/T2 publish compute envelope + estimation fidelity.**
   No aggregate "it's fast" claims anywhere; T3 publishes the per-stage latency
   table and slot-budget headroom.
4. **Stratified, never pooled.** Channel/mobility/SNR/attack-family cells with
   CIs; deadline-miss-vs-velocity is a curve, not a point.
5. **Matched-effort fairness.** Reliability gains reported at matched spectral
   efficiency / RUE, never as an unconstrained reliability-rate trade.
6. **Genie bound + monotonicity as falsifiers.** Bake the mobility-monotonic,
   genie-fraction-recovery test as a validation gate, not a hope.
7. **Timing-fidelity precondition (T3).** No live-timing/capacity claim from any
   tier lacking G.8275.1-disciplined fronthaul; the gate refuses to stamp a
   timing claim if PTP is not locked.
8. **Estimation-fidelity precondition (T1/T2).** No fading-lift claim from
   estimated `f_ch` without the genie-vs-estimated error table (F3.1); the gate
   refuses a fading-rung ladder-shift claim if the estimator error is
   uncharacterized on that stratum.
9. **Bug ledger + provenance.** Continue `HARNESS_BUGS.md`; every run stamps
   Aerial Framework / ACAR / cuSense / ISAC-kernel versions, tier, PTP lock
   state (T3), MIG config, git commit.
10. **Field-safety + ethics gate.** Red-team runs only under authorization + RF
    isolation (T3); the release excludes OTA attack code and operational
    falsification instructions.

---

## 9. Deliverables

1. `src/acar_integration/` — Aerial Framework E3 bindings, cuSense evidence tap,
   estimator-derived `f_ch`, MAC/scheduler-input injector (framework first,
   HIL-portable).
2. `gnb_evidence_features_acar(...)` — the single-file oracle→DMRS evidence
   swap.
3. Estimator-derived `f_ch` module + Chris's ISAC-kernel integration; the
   genie-vs-estimated `f_ch` error characterization.
4. `ForesightAdapter(LinkAdapter)` + closed-form Doppler→coherence map.
5. The assembled dApp at T1/T2/T3 (same binary, reconfigured endpoints), with
   compute envelope (T1/T2) and per-op live timing (T3).
6. Per-tier metric tables/figures: genie-vs-real `f_ch` lift, oracle-vs-real
   evidence delta, deadline-vs-velocity, RUE Pareto, sensing-quality panel,
   per-op latency (T3).
7. `defense_metrics_{framework,twin,hil}.json` + per-tier claim-anchor gate;
   tier-to-tier parity reports.
8. OTA UL-DMRS dataset + labeling pipeline (T3).
9. PPO-ZT-LA fine-tuned on real estimated `f_ch` (warm-started from INFOCOM
   Run 5); the fading-rung ladder-shift result (survives estimation, or the
   T1 estimation falsifier).
10. The follow-up paper.

## 10. Explicit non-goals

- No Sionna-RK anywhere.
- No OTA PUCCH-path tampering / CSI-bitstream substitution / full MIMO
  CSI-control-channel emulation unless a tier's hardware demonstrably supports
  it (reserved, explicitly scoped out otherwise).
- No verifier retraining from scratch — verifier weights transfer from the
  INFOCOM checkpoints; only evidence provenance and endpoints change.
  PPO-ZT-LA *is* fine-tuned on real estimated `f_ch` (Phase F3) warm-started
  from the INFOCOM checkpoint — this is the point of the follow-on.
- No live-timing/capacity claim from any tier lacking disciplined fronthaul
  timing (T3 gate).
- No fading-lift claim from estimated `f_ch` without the estimation-fidelity
  characterization (T1 gate).
- No unauthorized or non-isolated red-team activity.
- **No learned-adversary / adversarial-Markov-game content here** — that is the
  separate `ADVERSARIAL_COMPETITIVE_MDP.md` effort (a constrained adversarial
  Markov game, *not* a "competitive MDP"/"CMDP"), which consumes this follow-on's
  trained defense as a fixed best-response opponent.
