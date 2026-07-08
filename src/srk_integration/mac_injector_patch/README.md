# `src/srk_integration/mac_injector_patch/`

OAI / SRK source patch that adds the MAC/scheduler-input injection seam — the primary attack path for online runs (`docs/srk_notes.md` §2). The patch replaces the SRK-internal "use the latest reported CSI as-is" code path with a narrow hook that consults a per-UE attack operator before the MCS / rank / precoder is selected.

```
mac_injector_patch/
└── oai_srk.patch       # The patch itself (online-follow-on stub; currently empty)
```

The patch will mirror the offline harness's `injector.py` semantics so that an online attack and its offline counterpart are bit-equivalent at the scheduler-input boundary, modulo the SRK SISO/RFSim restrictions documented in `docs/srk_notes.md`.

Online follow-on (`FORESIGHT_ACAR_ONLINE.md`); out of scope for the closed offline MVP. Empty until the SRK hardware standup begins.
