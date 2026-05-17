# SRK Notes: Platform Constraints and CIR Translation

This document records the platform constraints of the Sionna Research Kit (SRK) at the time of writing and the design decisions they force on Closing the Loop's online evaluation. It expands on the SRK paragraph in §V and the limitations discussion in §VIII of the paper. **Every constraint here directly shapes what the experimental harness can and cannot claim.**

---

## 1. What SRK Is and Is Not

SRK is built on OpenAirInterface (OAI) and provides a software-defined 5G RAN and core-network path for real-time experimentation. It is best understood as:

> **OAI augmented with a GPU-accelerated and ML-augmented uplink data-plane PHY plus a constrained CUDA channel applier.**

It is **not** a complete multi-antenna, multi-UE, standards-faithful CSI-control-channel emulator. It is also not a commercial-network proxy. We use it as a controlled bridge between differentiable PHY data generation (Sionna / Sionna RT) and scheduler-time behavior; we do not treat it as a stand-in for a carrier deployment.

---

## 2. NVIDIA Extensions vs. Inherited OAI

Based on current code inspection, the platform decomposes as follows.

### 2.1 NVIDIA-specific extensions

- GPU plugin hooks for **LDPC encode/decode**
- **PRACH detection**
- **Uplink shared-channel demodulation and log-likelihood-ratio (LLR) computation**
- Initialization structures for plugin slots
- Limited **E2AP / MAC customization**
- Build, container, and **FlexRIC integration**

### 2.2 Inherited from OAI

- **Physical Uplink Control Channel (PUCCH)** processing
- **Physical Downlink Control Channel (PDCCH)** processing
- The radio-frequency simulator (**RFSim**) when an SDR is not used
- Mobility / RRC reconfiguration semantics
- Most MAC-layer scheduling logic outside the customized hooks

This split has a direct consequence: **PUCCH-path CSI tampering is not a stable surface for reproducible study** in the current SRK release. Sionna PHY does not implement PUCCH/PDCCH at all, and SRK inherits OAI's PUCCH semantics. Closing the Loop therefore uses **MAC/scheduler-input injection** as the primary attack path (similar to Aerial's testMAC framework) and reserves PUCCH-path injection for future work.

---

## 3. CUDA Channel Emulator

The CUDA channel emulator is colocated with the O-RAN Distributed Unit (O-DU) and applies Channel Impulse Responses (CIRs) to in-phase / quadrature (I/Q) samples at the radio-unit boundary, before forwarding them through OAI's RFSim or an SDR fronthaul.

Documented and code-inspected properties at the time of writing:

| Property | Value | Implication |
|---|---|---|
| MIMO mode | **SISO only** | Multi-antenna evaluation is offline / dataset-only |
| Symbol coherence | Static within an OFDM symbol | No intra-symbol Doppler |
| Gain control | Implicit normalization | Limits absolute SINR fidelity |
| RFSim scaling | Subject to RFSim limits | Constrains throughput envelope |
| Per-UE diversity | All UEs on the cell observe the **same CIR** | Multi-UE diversity must be added by extension |
| Realtime substitution | Not natively supported with Sionna RT format | Requires the translator shim — see §6 |

These properties are *not* defects; they are scope choices appropriate to a research kit. They simply constrain what online claims Closing the Loop can make.

---

## 4. Implications for Evaluation Scope

The SRK constraints above force four scope decisions, all of which are explicit in the paper:

### 4.1 Single UE per O-DU (online)

Because the CUDA channel emulator applies the same CIR to all UEs on the cell, multi-UE evaluations on a single emulated O-DU would simply realize the same channel phenomenon repeatedly. This redundancy adds no statistical power and risks confounding scheduler-fairness effects with link-adaptation effects.

We therefore evaluate **one UE per emulated O-DU** online. Multiple O-DU cells can be used, but the number of UEs is not integral to the core claim, which focuses on the OLLA / SALAD response to adversarial feedback. AtlasRAN (Barker et al., Computer Networks 2026 submission) motivates the same single-UE-per-O-DU choice for spectral-efficiency integrity.

### 4.2 SISO online, MU-MIMO offline

The Wheatley-CSI dataset is generated offline using Sionna and Sionna RT, where MU-MIMO is fully supported. Online SRK evaluation is restricted to SISO. RI-spoofing experiments that depend on spatial multiplexing (e.g., over-reporting RI to induce harmful spatial precoding) are therefore evaluated **offline only** in Closing the Loop, with the SISO online runs used to validate that scalar CQI / SINR perturbations produce the expected scheduler-time consequences.

### 4.3 Low-frequency UDP traffic for online URLLC

OAI's RFSim transport harness is the limiting factor for online traffic. **High-rate UDP floods cause RFSim process death**, regardless of whether the application traffic is logically realistic. We therefore use a low-frequency UDP profile online; this happens to align well with the actual traffic shape of mission-critical downlink actuation (low-rate, high-consequence packets), so the constraint is not paid as a fidelity cost.

High-throughput TCP / eMBB and mixed-traffic sweeps are run offline.

### 4.4 Channel models online

Online evaluation is limited to channel models that the SRK SISO emulator can apply faithfully:

- **AWGN**
- **TDL-C** (non-line-of-sight)
- **TDL-D** (line-of-sight)

CDL-A is interesting for offline spatial-MIMO ablations (RI tampering) but is **not used for online evaluation**. Configs in `configs/channels/` flag this with `online_eligible: false` for CDL.

---

## 5. RFSim Behavior

OAI's RFSim is the default fronthaul when an SDR is unavailable. Several behaviors are worth flagging because they show up in measurements as confounders:

- Goodput degradation in RFSim originates from the **transport harness**, not from spectral efficiency per se. RUE measurements should be interpreted accordingly: RUE is computed from scheduler decisions, not from raw RFSim throughput.
- RFSim does not faithfully reproduce mobility-triggered RRC reconfiguration or autonomous handover behavior. Closing the Loop therefore does not claim handover-aware results; the harness fixes the cell association.
- A simple OAI-UE RF simulator path does not fully reproduce commercial UE-side measurement reporting behavior. We treat reported CSI as our injection point, not commercial UE measurement reports.

---

## 6. Sionna RT ↔ SRK CIR Format Mismatch

Sionna RT's CIR export format and SRK's documented binary CIR format are **structured differently**. They cannot be loaded by the other tool without translation.

The repository ships a translator shim at `src/channel/cir_translator.py` (implemented in Phase 3 Sprint 6, ≈ 1,200 lines) whose responsibilities are:

1. Read Sionna RT CIR exports (delay taps, complex gains, Doppler annotations).
2. Resample / reformat into the SRK binary CIR layout.
3. Validate amplitude normalization to remain within RFSim scaling limits.
4. Annotate metadata (channel model, mobility, scenario seed) so the online harness can pair an online run with its offline counterpart.

The batch CLI at `scripts/infra/translate_cir_batch.py` reads a Wheatley-CSI manifest, filters to the SRK-eligible Tier-B subset by the manifest's `online_eligible` flag (3,315 scenarios in v1 — the SISO `tier_b` block plus the rank-2 `tier_b_mimo` block), and writes one SRK CIR pack per `(channel, seed, mobility, n_slots)` partition. Online SRK runs themselves use only the SISO `tier_b` block (3,015 scenarios), since the CUDA channel emulator is SISO-only (§4.2); the rank-2 `tier_b_mimo` block is Tier-B-classified for dataset organization and offline spatial-attack analysis. On the reference 8-core workstation the Tier-B subset translates in a few minutes wall-clock.

**Why it matters.** The paired honest-vs-attacked methodology requires that the same channel realization is used for both runs. Without the translator, online SRK runs cannot share channel seeds with the offline Sionna RT pipeline, breaking the controlled-evaluation guarantee.

The translator is the **most fragile** SRK-integration component: either upstream — Sionna RT or SRK — can change its CIR layout at any release. The integration test at `tests/srk/test_cir_translator.py` exists to catch divergence early, and `scripts/infra/probe_srk_passthrough.py` is the diagnostic that dumps the reference vs. translator-golden bytes when the integration test fails.

---

## 7. Summary of Constraints → Design Decisions

| SRK constraint | Design decision in Closing the Loop |
|---|---|
| Inherited OAI PUCCH/PDCCH | MAC/scheduler-input injection as the attack path |
| SISO CUDA channel emulator | Single UE per O-DU online; MU-MIMO restricted to offline |
| All UEs on cell share one CIR | Multi-UE not integral to the core claim |
| RFSim transport limits | Low-frequency UDP for online URLLC |
| Sionna RT vs SRK CIR formats differ | Translator shim in `src/channel/cir_translator.py` |
| RFSim mobility / RRC limits | Fixed cell association; no handover claims |
| Implicit gain control | RUE computed from scheduler decisions, not RFSim throughput |
| Single-cell SISO realtime | CDL-A reserved for offline; AWGN / TDL-C / TDL-D online |

---

## 8. What Lifts These Constraints

Several of these constraints are platform-version-bound rather than fundamental. The roadmap toward a follow-up evaluation includes:

- **PUCCH-path injection** once a stable CSI-reporting control path is exposed
- **Multi-CIR-per-cell** extension to the CUDA channel emulator
- **MIMO-aware** CSI tampering with rank-spoofing online
- **NVIDIA Aerial CUDA-Accelerated RAN (ACAR)** on GB200 hardware for accelerator-resident PHY and scheduler integration with operationally compliant L1 high-PHY
- **Field-safe OTA closed-loop testing** under appropriate authorization and isolation, drawing on lessons from SNI5GECT and 5Gone

These are explicit future work and are tracked separately from the INFOCOM submission scope.
