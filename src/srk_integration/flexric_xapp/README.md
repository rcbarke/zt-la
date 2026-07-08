# `src/srk_integration/flexric_xapp/`

Optional FlexRIC xApp for online telemetry collection during SRK runs. Surfaces verifier inference latency, PPO actor inference latency, and slot-level scheduler decision delay through the FlexRIC E2 interface so the timing/compute envelope (RQ5) can be measured natively in the AI-RAN deployment path rather than only offline.

NVIDIA-specific extensions cover FlexRIC integration; the xApp itself is implementation-pending.

Online follow-on (`FORESIGHT_ACAR_ONLINE.md`); out of scope for the closed offline MVP — the RQ5 answer for the submission is the offline compute envelope in `results/rq5/`, with live timing cited to LOLLA. Empty until the SRK hardware standup begins.
