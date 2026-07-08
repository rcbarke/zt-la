# `src/srk_integration/`

SRK / OAI bindings. Online-follow-on surface — the contents are placeholders by design. Online SRK integration is an explicit non-goal of the closed offline MVP (`OFFLINE_DEFENSE.md` §11): *Closing the Loop* completed RQ1–RQ5 offline on the frozen Wheatley-CSI v1.2 release, with online closed-loop feasibility cited to LOLLA on ACAR. This directory is the seam the `FORESIGHT_ACAR_ONLINE.md` follow-on fills once SRK hardware comes online (DGX Spark or Jetson Orin).

```
src/srk_integration/
├── mac_injector_patch/      # Scheduler-input injection patch (oai_srk.patch — empty stub)
├── cuda_channel_hooks/      # CIR loader for SRK CUDA channel emulator (empty stub)
└── flexric_xapp/            # Optional FlexRIC xApp for online telemetry (empty stub)
```

Per `docs/srk_notes.md`, SRK is best understood as *OAI augmented with a GPU-accelerated and ML-augmented uplink data-plane PHY plus a constrained CUDA channel applier.* Critically:

* **PUCCH and PDCCH are inherited from OAI**, not NVIDIA-extended. PUCCH-path CSI tampering is therefore not a stable surface for reproducible study in the current SRK release.
* **The CUDA channel emulator is SISO-only**, symbol-static within an OFDM symbol, gain-normalized, and applies the same CIR to every UE on the cell.
* **RFSim caps the transport throughput** — high-rate UDP causes process death.

The follow-on's online evaluation strategy follows from these constraints: MAC/scheduler-input injection (similar to Aerial's testMAC) is the primary attack path, single UE per emulated O-DU online, and only AWGN/TDL-C/TDL-D channels online. The Sionna RT ↔ SRK CIR format mismatch is bridged by `src/channel/cir_translator.py` (Phase 3 Sprint 6).

Owners: Ryan Barker (`@rcbarke`) primary; Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
