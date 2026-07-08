# `src/srk_integration/cuda_channel_hooks/`

CIR loader hooks for the SRK CUDA channel emulator. Bridges the offline Wheatley-CSI traces to online SRK runs by feeding translated CIRs (produced by `src/channel/cir_translator.py` and `scripts/infra/translate_cir_batch.py`) into the SRK channel emulator's binary CIR loader.

The translator is the most fragile SRK-integration component because either upstream — Sionna RT or SRK — can change its CIR layout at any release. The integration test at `tests/srk/test_cir_translator.py` exists to catch divergence early.

Online follow-on (`FORESIGHT_ACAR_ONLINE.md`); out of scope for the closed offline MVP. Empty until the SRK hardware standup begins.
