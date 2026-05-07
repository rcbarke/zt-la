# Architecture: Closing the Loop Control Model

This document describes the Closing the Loop control architecture, the role of each component, and the two-stage Zero-Trust Link Adaptation (ZT-LA) design that wraps conventional 5G NR link adaptation. It expands on Section IV of the paper.

---

## 1. Context

A 5G NR gNodeB (gNB) selects downlink transmission parameters — Modulation and Coding Scheme (MCS), transmission rank, precoder, and time-frequency resource allocation — from imperfect channel observations. The dominant source of those observations is the User Equipment (UE) Channel State Information (CSI) report, summarized through Channel Quality Indicator (CQI), Rank Indicator (RI), Precoding Matrix Indicator (PMI), and Layer Indicator (LI) fields. These reports travel uplink as Uplink Control Information (UCI) but drive *downlink* scheduler authority.

Inner-Loop Link Adaptation (ILLA) selects the most spectrally efficient MCS whose predicted Block Error Rate (BLER) does not exceed a target τ:

```
u*_t ∈ argmax  SE(u)   s.t.   BLER(u, γ_t, b_t) ≤ τ
       u∈U
```

Outer-Loop Link Adaptation (OLLA) corrects for imperfect γ_t estimates by maintaining an additive SINR offset Δ_t that is updated from HARQ ACK/NACK feedback. SALAD (Self-Adaptive Link Adaptation) goes further: in its **vanilla CQI-agnostic** mode it infers effective SINR directly from ACK/NACK consistency and predicted BLER, eliminating direct reliance on the CSI report at the MCS-selection layer. In its **CQI-augmented** mode (`SALADCQILinkAdapter`, the deployment variant Wiesmayr et al. 2025 use for delayed-feedback experiments), SALAD consumes the report as a `γ_rep + γ̃` offset and uses an online student-gradient update to drive `γ̃` toward a compensating negative offset under constant report bias.

Closing the Loop evaluates all three controllers — OLLA (slow-to-compensate, report-consuming), SALAD-CQI (adaptively robust to constant report bias), and vanilla SALAD (structurally CSI-immune at the MCS layer) — and shows that adversarial CSI produces three distinct response regimes. All three assume the feedback path is honest. Closing the Loop removes that assumption.

---

## 2. State Separation

The central architectural choice is to separate three distinct state variables that prior work conflates:

| Symbol | Name | Source | Trust |
|---|---|---|---|
| `x_t` | Channel-grounded state | Sionna PHY/RT ground truth | Trusted (offline) |
| `x̂_t` | Reported state | UE-reported CSI/CSR/CQI/RI/PMI | **Untrusted** |
| `x_t^gNB` | gNB-observable evidence | SRS, DMRS, HARQ, BLER history | Independently observable |

In benign operation, `x̂_t` is an imperfect but useful representation of `x_t`. Under adversarial feedback, `x̂_t ≠ x_t` in a structured way. The verifier's job is to detect that mismatch using `x_t^gNB`; the controller's job is to bound scheduler authority when the mismatch is detected.

---

## 3. Control Loop

```
        ┌──────────────────────────┐
        │   Physical Channel       │
        │   (Sionna RT / SRK CUDA) │
        └────────────┬─────────────┘
                     │ x_t  (channel-grounded state)
                     ▼
        ┌──────────────────────────┐
        │   UE                     │  ← adversary perturbs here
        │   CSI report construction│
        └────────────┬─────────────┘
                     │ x̂_t  (reported state, possibly tampered)
                     ▼
   ┌──────────────────────────────────────────┐
   │   gNB                                    │
   │                                          │
   │   ┌──────────────┐    ┌───────────────┐  │
   │   │  Independent │    │  ZT-LA        │  │
   │   │  evidence    │───▶│  Verifier  V  │  │
   │   │  (SRS, DMRS, │    │               │  │
   │   │   HARQ,BLER) │    │  z_t          │  │
   │   └──────────────┘    └───────┬───────┘  │
   │                               │          │
   │                               ▼          │
   │   ┌──────────────────────────────────┐   │
   │   │  ZT-LA Controller π              │   │
   │   │  (rule guard or PPO actor-critic)│   │
   │   │                                  │   │
   │   │  if z_t < θ_trust:               │   │
   │   │      use OLLA / SALAD nominally  │   │
   │   │  else:                           │   │
   │   │      bounded MCS / rank action   │   │
   │   └────────────────┬─────────────────┘   │
   │                    │                     │
   │                    ▼                     │
   │     Downlink MCS, rank, precoder,        │
   │     resource allocation                  │
   └──────────────────────────────────────────┘
                     │
                     ▼
              Downlink transmission
                     │
                     ▼
               UE decodes; HARQ ACK/NACK ────► back to OLLA/SALAD/verifier
```

The figure mirrors Figure 1 in the paper. The dashed boundary is the gNB; everything inside it is implementable with NVIDIA Aerial-style accelerator-resident PHY and scheduler hooks.

---

## 4. Stage 1 — Intrusion Detection (Verifier)

The verifier produces a calibrated trust score:

```
z_t = V(x̂_t, x_t^gNB, h_t, o_t)
```

where `h_t` is HARQ and BLER history and `o_t` is OLLA/SALAD state. We use the convention that **larger `z_t` indicates lower trust**.

**Inputs.** Reported CSI/CSR/CQI/RI/PMI fields, SRS-derived channel features, DMRS-derived demodulation features, HARQ ACK/NACK history, empirical BLER over a sliding window, and OLLA offset / SALAD effective-SINR state.

**Features used (cross-layer residuals).**
- Reported-versus-inferred SINR disagreement
- RI plausibility against SRS-derived rank support
- Temporal CQI jump magnitude vs. mobility prior
- ACK/NACK surprise relative to predicted BLER
- OLLA offset drift and SALAD bias-score drift

**Implementation.** A calibrated supervised anomaly detector trained on the Wheatley-CSI dataset. Labels are tampering class (multiclass) or trusted/untrusted (binary). The verifier is a *narrowly scoped plausibility test*, not a complete intrusion-detection system; we measure false accepts, false rejects, detection delay, and transfer behavior explicitly.

**Ablations.** Reported-feedback-only, HARQ/BLER-only, SRS/DMRS-only, full cross-layer fusion. RQ2 in §VI determines which evidence sources contribute most to detection.

---

## 5. Stage 2 — Intrusion Prevention (Controller)

When `z_t ≥ θ_trust`, ZT-LA bounds scheduler action. We provide two prevention controllers.

### 5.1 Hard-guard (rule-based)

A binary gate. When the verifier flags the report, the scheduler applies one or more conservative constraints:

- MCS cap that prevents aggressive jumps
- Rank cap that ignores suspicious RI-driven spatial multiplexing
- Hold-down window that temporarily ignores abrupt CSI improvements
- Fallback SINR estimate derived from SRS/DMRS/HARQ evidence
- Slower OLLA update step to prevent oscillatory adversarial feedback from rapidly moving the offset

Hard-guard is interpretable and serves as the simplest defense baseline above a non-tampering-aware nominal controller.

### 5.2 PPO-ZT-LA (learned)

A Proximal Policy Optimization actor-critic. The actor selects bounded MCS/rank corrections, fallback modes, or probing decisions conditioned on:

- Reported CSI `x̂_t`
- gNB evidence `x_t^gNB`
- Verifier score `z_t`
- HARQ/BLER history `h_t`
- OLLA/SALAD state `o_t`
- URLLC queue state and per-packet deadline context
- Recent RUE telemetry

The critic estimates the long-term value of each action under a reward that penalizes BLER violations, outage, deadline misses, excessive MCS oscillation, rank instability, unnecessary throughput loss, and RUE waste, while rewarding goodput-weighted RUE.

This shifts the learning objective from generic O-RAN resource optimization (the prior REAL/AIIM target) to *trust-aware* link adaptation.

---

## 6. Algorithm

```
Algorithm 1: Zero-Trust Link Adaptation Guard
─────────────────────────────────────────────────────────────
Require: Reported CSI x̂_t, gNB evidence x_t^gNB,
         HARQ/BLER history h_t, OLLA/SALAD state o_t,
         target BLER τ

 1: Compute trust score  z_t ← V(x̂_t, x_t^gNB, h_t, o_t)
 2: if z_t < θ_trust then
 3:     Select nominal MCS / rank using OLLA or SALAD
 4: else
 5:     Select bounded action using rule guard or PPO actor π
 6:     Apply MCS/rank cap, slower offset update,
        or gNB-evidence fallback
 7: end if
 8: Update HARQ/BLER history, verifier state,
    and PPO transition buffer
 9: return MCS, rank, scheduler constraints
```

---

## 7. Why This Is Zero-Trust

ZT-LA does not treat authentication, C-RNTI assignment, or a syntactically valid CSI report as sufficient evidence for scheduler-time trust. The verifier continuously re-evaluates whether feedback remains plausible for the current channel, HARQ outcomes, and service objective; the controller bounds scheduler authority when that plausibility fails.

This is a narrower, more operational notion of Zero-Trust than enterprise access control. It is **continuous verification of scheduler-local radio state before high-impact MCS, rank, and resource-allocation decisions are applied**. C-RNTIs are explicitly *not* used as trust anchors in the Wheatley-CSI dataset, because they are temporary, reused, and local to a radio context — not durable subscriber identities.

The defense operates at the front-haul / scheduler-time layer; session, subscriber, and policy state are out of scope and reserved for the broader Zero-Trust RAN program.

---

## 8. Module Map

The architecture maps directly onto the repository layout:

| Architectural element | Source module | Phase 3 close status |
|---|---|---|
| Channel-grounded state `x_t` | `src/channel/` | ✅ Sionna PHY (AWGN, TDL-A/C/D, CDL-A/B/C/D) + Sionna RT (urban canyon, indoor, free-space) |
| Reported state `x̂_t` | `src/feedback/` | ✅ Honest CQI/RI/PMI/LI; UCI bit packing reserved for Phase 9 |
| Adversarial perturbation operators | `src/attacks/` | ✅ 9 operators across 4 threat families (CQI bias, oscillatory, targeted-tail, spatial/HARQ) + composite |
| Inner-loop, OLLA, vanilla SALAD, SALAD-CQI | `src/link_adaptation/` | ✅ Three baselines wired; `hard_guard.py` reserved for Phase 7 |
| Verifier `V` | `src/verifier/` | ⏳ Phase 5 (designed in §IV; module surface stubbed) |
| PPO controller `π` | `src/ppo_zt_la/` | ⏳ Phase 7 (designed in §IV.5.2; module surface stubbed) |
| Trust threshold + guard policy | `src/ppo_zt_la/policy_runtime.py` | ⏳ Phase 7 |
| Telemetry pipeline | `src/metrics/` | ✅ BLER / outage / deadline / RUE / stability / fairness; detection + timing reserved for Phase 5/7 |
| Offline / online orchestration | `src/harness/` | ✅ Offline runner (single-UE + multi-UE); SRK runner reserved for Phase 9 |
| SRK MAC injection + CUDA channel | `src/srk_integration/` | ⏳ Phase 9 |
