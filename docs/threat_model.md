# Threat Model

This document formalizes the adversary, the attack surface, the four reproducible attack classes evaluated in Closing the Loop, and the explicit non-goals of the work. It expands on Section III and Table I of the paper.

---

## 1. Adversary

The adversary's goal is to bias the gNB scheduler by corrupting the feedback state used for link adaptation. The adversary may be realized as any of:

1. **Compromised UE firmware** that intentionally misreports CSI.
2. **Malicious UE behavior** by a UE under adversarial control that follows protocol but lies about channel quality, rank, or precoder preference.
3. **A rogue radio device** with temporary radio-context knowledge (timing, C-RNTI, uplink control resources) that produces feedback in place of, or in addition to, a legitimate UE.
4. **A controlled in-harness perturbation** used for reproducible scientific evaluation. This is the modality we use in Sionna/SRK experiments.

In all four cases, the modeled effect is a mismatch between the channel-grounded state `x_t` and the scheduler-consumed reported state `x̂_t`. The attack is therefore modeled at the *scheduler-input layer*: the adversary perturbs CSI/CSR/CQI/RI/PMI fields before they are consumed by link adaptation.

This abstraction is deliberately aligned with prior CSI tampering work (Timilsina & Krunz, MILCOM 2025), which demonstrates that manipulated CSI feedback — including RI manipulation — can induce harmful downlink rank, precoding, and MCS decisions without requiring the adversary to deny the radio channel entirely.

---

## 2. Attack Surface

The protected control action is the gNB's downlink **MCS, rank, precoder, and resource-allocation decision**. The attack surface consists of every field of the CSI report that the scheduler consumes:

- **CQI** — Channel Quality Indicator
- **RI** — Rank Indicator
- **PMI** — Precoding Matrix Indicator
- **LI** — Layer Indicator
- **CSR** — Channel State Report (composite)
- **Derived SINR** — any SINR estimate the scheduler infers from the above

These fields are carried as Uplink Control Information (UCI) over PUCCH or PUSCH. Closing the Loop perturbs them at the **MAC/scheduler input** rather than at the PUCCH bit layer; PUCCH-path injection is reserved for future work because Sionna does not implement a complete standards-faithful PUCCH CSI-reporting control path and SRK inherits OAI's PUCCH/PDCCH semantics.

---

## 3. Why CSI Feedback Is Authority-Bearing

The scheduler operates on temporary radio-local subject identity. The C-RNTI identifies a UE within a cell but is not a durable trust principal — it is reused, operator-specific, and local to a radio context (Attanasio et al. 2022). A CSI report associated with a syntactically valid C-RNTI may still be stale, inconsistent, compromised, or adversarially shaped.

Therefore the question shifts:

> **From:** "Can the radio channel be jammed?"
> **To:** "Can link adaptation remain stable when the feedback loop lies?"

Closing the Loop treats CSI/CSR/CQI/RI as an **untrusted scheduler-control input**, not as passive telemetry.

---

## 4. URLLC Sensitivity

CSI tampering is most consequential for downlink Ultra-Reliable Low-Latency Communications (URLLC) traffic. Even when mission-critical service profiles (V2X per 3GPP TS 22.186, UAS per TS 22.125, cyber-physical control per TS 22.104) are uplink-dominant in byte volume, they still depend on **low-rate, high-consequence downlink actuation packets**: maneuver authorizations, route updates, platoon coordination, QoS warnings, fallback instructions, safety-state updates, emergency control commands.

A single corrupted CSI report can cause:

- **Aggressive MCS / rank → BLER spike → HARQ retransmissions → deadline miss.** A control packet that arrives outside its required time bound is invalid even if it is eventually received.
- **Conservative MCS / rank → resource waste.** Other deadline-bound traffic is starved.
- **Oscillatory feedback → OLLA/SALAD instability.** Scheduler jitter and tail latency increase.

Average throughput is therefore an incomplete measure of harm. The headline telemetry for URLLC is p95/p99 deadline-miss rate, outage probability, worst-window BLER, and RUE waste (see `metrics.md`).

---

## 5. The Five Attack Classes

Sections 5.1–5.4 enumerate the four CSI-tampering classes that motivated Phase 2 of Closing the Loop. Section 5.5 adds a fifth class — HARQ tampering — introduced in Phase 3 Sprint 0 to cover the *displaced threat surface* that the SALAD-immunity finding from Phase 2 surfaces: a controller that does not consume the CSI report (vanilla CQI-agnostic SALAD) is structurally inert against the first four classes at the MCS layer, but remains reachable through its only input. All five classes are intentionally simple and parameterized so that they can be reproduced across Sionna offline, SRK online, and future OTA experiments while still capturing the scheduler effects exposed by CSI / HARQ tampering and URLLC link-adaptation sensitivity.

### 5.1 Over-reporting

**Reported feedback behavior.** CQI, RI, or inferred SINR is systematically too high.

**Formalization.** Let `f_rep` be the honest reporting function and `δ_over ∈ ℝ_+` the tampering strength.
```
x̂_t  =  f_rep(x_t)  +  (+δ_over)         # CQI / SINR offset
RÎ_t  =  min(RI_max, RI_t + Δr_over)     # rank inflation
```
Tampering strength sweeps over 0–30 dB equivalent CQI/SINR offset.

**Variants realized in the harness.** The two equations above describe two physically distinct attack surfaces and are exposed as separate operators in `src/attacks/`:

- **`over_report`** — CQI/SINR-only. The honest CQI is shifted by a strength-parameterized integer offset; `ri_honest` and `pmi_honest` are passed through unchanged. This is the operator named in Phase 2 Sprint 4.
- **`ri_inflate`** — rank-only. The honest RI is shifted upward by `Δr_over` and clipped to `min(RI_max, RI_t + Δr_over)`; CQI is passed through unchanged. This is the integer-field analog of `over_report` and lands in Phase 3 Sprint 1. It hits the spatial-multiplexing path that vanilla SALAD does not govern, so it is the operator the verifier's RI-plausibility head is trained against.
- **`composite{over_report, ri_inflate}`** — both fields shifted in lockstep, matching the joint formalization above. This is the operator that most closely reproduces a malicious-UE policy that lies about every reportable channel-quality field at once.

**Scheduler effect.** The scheduler selects an aggressive MCS or rank that the channel cannot support.

**URLLC harm.** BLER spike, retransmission burst, deadline misses on the next downlink slot.

---

### 5.2 Under-reporting

**Reported feedback behavior.** CQI, RI, or inferred SINR is systematically too low.

**Formalization.**
```
x̂_t  =  f_rep(x_t)  +  (−δ_under)
RÎ_t  =  max(1, RI_t − Δr_under)
```

**Variants realized in the harness.** Symmetric to Sec. 5.1:

- **`under_report`** — CQI/SINR-only. CQI shifted downward by a strength-parameterized integer offset; rank and PMI passed through.
- **`ri_deflate`** — rank-only. RI shifted downward by `Δr_under` and clipped to `max(1, RI_t − Δr_under)`. The dual of `ri_inflate`: it forces the scheduler off any spatial-multiplexing layer the channel could in fact support, even if the CQI report itself remains plausible. RI-deflation is the operator under which `RUE_sched` drops sharpest while `RUE_good` may stay near baseline (the resource-waste signature in `metrics.md` Sec. 4.2.5).
- **`composite{under_report, ri_deflate}`** — joint variant.

**Scheduler effect.** The scheduler selects an unnecessarily conservative MCS / rank.

**URLLC harm.** Throughput collapse and resource waste; RUE_sched drops, RUE_good drops further. Other deadline-bound traffic on the cell may be starved.

---

### 5.3 Oscillatory tampering

**Reported feedback behavior.** Reported CQI/RI alternates between optimistic and pessimistic regimes on a tunable period.

**Formalization.** With period T and amplitude A:
```
x̂_t  =  f_rep(x_t)  +  A · sgn(sin(2π t / T))
```

**Scheduler effect.** OLLA's offset Δ_t and SALAD's bias score fail to converge. MCS jitter increases; rank decisions thrash.

**URLLC harm.** Non-convergence, MCS jitter, increased scheduler latency, and tail-latency growth from unstable retransmission patterns.

---

### 5.4 Targeted-tail attack

**Reported feedback behavior.** The adversary lies *rarely and strategically* — only near a URLLC deadline, only during poor channel realizations, or only when a high-priority HARQ process is active.

**Formalization.** Let `event(t) ∈ {0, 1}` indicate a deadline-critical scheduling instant.
```
x̂_t  =  f_rep(x_t) + δ_tail · event(t)
```
where `event(·)` is a stealthy trigger function calibrated to fire below the verifier's expected detection threshold.

**Scheduler effect.** A small number of deadline-aligned mis-scheduling events.

**URLLC harm.** Stealthy denial of service. Average BLER, throughput, and RUE remain near benign baselines, but p95/p99 deadline misses spike. This class is inspired by entropy-spoofing techniques from prior IDS-evasion work (Özçelik & Brooks, 2015) and is the most likely class to evade naive average-based detectors.

---

### 5.5 HARQ tampering

**Reported feedback behavior.** The adversary intercepts the post-decode HARQ ACK/NACK on the gNB-internal feedback path and probabilistically flips it before it reaches the controller. This is structurally distinct from the four CSI-tampering classes above: HARQ is a gNB-observable signal rather than a UE report, and its corruption requires a different threat-actor capability — a man-in-the-middle on the post-decode feedback path, a compromised L2 stack at the gNB, or a malicious xApp / rApp in an O-RAN deployment that owns the HARQ telemetry pipe.

**Formalization.** Let `decoded_t ∈ {0, 1}` be the PHY-truth decode outcome at slot `t` and let `p_flip ∈ [0, 0.5]` be the tampering strength (a flip probability). Draw `b_t ∼ Bernoulli(p_flip)` independently per slot. Then:
```
harq_t  =  decoded_t  XOR  b_t          # flip ACK <-> NACK with prob p_flip
```
The trace records both `decoded_t` (PHY truth) and `harq_tampered_t = b_t` (ground-truth label) so the verifier in Phase 5 can be supervised against the actual tampering event rather than a derived consistency proxy.

**Scheduler effect.** OLLA's offset `Δ_t` is updated in the wrong direction at exactly the slots `b_t = 1`; SALAD's effective-SINR estimator drifts because its only input has been corrupted. Crucially, this is the **only attack surface vanilla CQI-agnostic SALAD exposes at the MCS layer**: SALAD does not consume the CSI report, so the four CSI-tampering classes (Secs. 5.1–5.4) are structurally inert against it (the immunity finding from Phase 2's integration tests). HARQ tampering is therefore the *displaced threat surface* the SALAD-immunity finding implies must exist if the adversary's goal is to bias SALAD's MCS decisions — the dual that Zero-Trust framing must address for the paper's defense to have empirical purchase against both classes of link-adaptation controllers (CSI-consuming controllers like OLLA and SALAD-CQI; HARQ-only consumers like vanilla SALAD).

**URLLC harm.** Same family as oscillatory CSI tampering — non-convergence, MCS jitter, tail-latency growth from unstable retransmission patterns — but reachable on a controller that the four CSI-only operators above cannot move. The Phase 3 Sprint 8 acceptance gate (d) asserts that under `harq_tamper.p=0.20` on vanilla SALAD, the `mcs` column diverges from the paired null leg with a strictly positive 95%-CI lower bound, providing the empirical anchor for the displaced-threat-surface claim. Sprint 8 also corrected the directional-CSI-signature gate (b) from an absolute-`rue_waste` comparison to an attack-induced double-difference: vanilla SALAD's null-leg waste under the chosen sigmoid-BLER simulator can sit *above* OLLA's null-leg waste, which is a property of SALAD's MCS-selection algorithm and is unrelated to attack response.

---

## 6. Attack Class Summary

The following table mirrors Table I in the paper.

| Attack | Reported feedback behavior | Scheduler effect | URLLC harm |
|---|---|---|---|
| Over-reporting | CQI/RI/SINR too high | Aggressive MCS or rank | BLER spike; retransmissions |
| Under-reporting | CQI/RI/SINR too low | Conservative MCS or rank | Throughput collapse; resource waste |
| Oscillatory | Feedback alternates across regimes | OLLA/SALAD instability | Non-convergence; MCS jitter |
| Targeted-tail | Rare strategic lies near critical events | Deadline-sensitive mis-scheduling | Stealthy URLLC denial of service |
| HARQ tampering | ACK/NACK probabilistically flipped on the gNB-internal feedback path | OLLA offset / SALAD SINR drift in wrong direction | Non-convergence on the SALAD-reachable threat surface |

### 6.1 Scheduler-side propagation (Phase 4 Sprint 9.2)

The five attack classes above describe *what the adversary injects into the report*. Sprint 9.2's four-stage scheduler layer is *how the gNB scheduler converts those reports into resource-allocation decisions*; the layer is the bridge between Sections 5.1-5.5 and the scheduler-visible metrics in `docs/metrics.md`.

Specifically:

- **§5.1 over-reporting and §5.2 under-reporting** propagate through Stage 4d (the controller-input SINR) and Stage 5 (per-layer BLER aggregation). On a SISO channel these collapse to v1.1 behavior; on a multi-layer channel the per-layer SINR split changes the effective margin the controller sees.
- **RI tampering (§5.1 and §5.2 inflate/deflate variants)** propagate through Stage 4a (`select_transmission_rank`), Stage 4c (per-layer SINR split + rank-overflow penalty), and the new `scheduled_rank` / `n_useful_layers` trace columns. Under `POLICY_TRUST` (the Sprint 9.3+ default) the attacker's reported RI drives `scheduled_rank` directly.
- **PMI tampering** propagates through Stage 4b (`compute_precoder_mismatch_db`), the channel-preferred PMI sidecar, and the new `precoder_mismatch_db` trace column.
- **§5.5 HARQ tampering** is unchanged by Sprint 9.2; it operates on the gNB-internal feedback path, downstream of the scheduler layer (Stage 6b: `injector.attack.apply_harq`).

The `rank_selection_policy` field on `UEContext` controls how aggressively Stage 4a consumes the attacker-perturbed RI. The three policies map onto the threat-model framing of §5 as follows: `"trust"` realizes the modeled threat surface for RI tampering; `"clip_to_true"` is the counterfactual ablation; `"ignore_report"` is the v1.1 baseline that decouples the scheduler from the report. See `docs/architecture.md` §9 for the full pipeline and `tests/integration/test_sprint_9_2_g7.py` for the acceptance gate.

---

## 7. Non-Goals

Four explicit non-goals delimit the contribution of Closing the Loop.

1. **No new over-the-air (OTA) CSI injection method.** Practical OTA injection requires precise synchronization, channel capture, and control-channel handling, and is better studied as a separate offensive systems contribution. We isolate the *closed-loop consequence* of corrupted feedback once it reaches the scheduler.
2. **No new jamming or overshadowing attack.** Recent systems (SNI5GECT, SigUnder, GLaDoS, 5Gone) demonstrate the practicality of stateful 5G injection and uplink overshadowing; we do not reproduce these. Reproducing such physical-layer effects in a differentiable and reproducible simulation harness is difficult.
3. **No carrier-grade implementation.** SRK is OAI augmented with GPU-accelerated PHY plus a constrained CUDA channel applier — not a complete multi-antenna, multi-UE, standards-faithful CSI-control-channel emulator.
4. **No complete intrusion-detection system.** The verifier is a narrowly scoped CSI plausibility test under defined attack classes. False accepts, false rejects, transfer behavior, and detection delay are reported explicitly rather than collapsed into a single accuracy number.

---

## 8. C-RNTI Is Out of Scope

The Wheatley-CSI dataset deliberately **omits C-RNTI** as a feature. The defense operates at front-haul / scheduler-time and does not depend on session-layer state, durable subscriber identity, or RNTI history. Subject continuity and durable trust anchors belong to the broader Zero-Trust RAN program (Barker et al., COMST submission, 2026) and are not required to demonstrate that scheduler-time CSI plausibility checks bound link-adaptation harm.

---

## 9. Ethics and Disclosure

All adversarial-feedback experiments run in controlled emulation. We do not release OTA attack code or instructions for falsifying CSI reports on public networks. Future OTA work — including SRK→ACAR (Aerial CUDA-Accelerated RAN) GB200 experiments and PUCCH-path instrumentation — will follow appropriate authorization, isolation, and disclosure procedures consistent with prior 5G security work (SNI5GECT, 5Gone).
