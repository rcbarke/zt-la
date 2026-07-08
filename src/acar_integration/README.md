# `src/acar_integration/`

Reserved seam for the ACAR (Aerial CUDA-Accelerated RAN) online follow-on. Empty by design for *Closing the Loop* — the offline MVP is closed (Phases 1–8, RQ1–RQ5) without any online execution, and online proof-of-feasibility is borrowed by citation from LOLLA (`arXiv:2606.23110`), which demonstrates a LUT-preserving PPO-Lagrangian LA dApp closing the loop under 500 µs on ACAR.

The online blue-team evaluation — real DMRS-derived (non-oracle) gNB evidence via cuSense delay–Doppler, live closed-loop timing, and the fading-observability lift for PPO-ZT-LA — is the entirety of the separate `FORESIGHT_ACAR_ONLINE.md` effort. The seams it will consume are already isolated in this repository: `src/verifier/gnb_evidence.py` (the one module rewritten to swap oracle → cuSense), the `oracle_mediated: true` flags on every evidence-dependent metric (the diff target), and `src/ppo_zt_la/policy_runtime.py::BoundedZTLAAdapter` (the same-binary `LinkAdapter` that is reconfigured, not rewritten, for online E3 endpoints).

No code lands here until that follow-on begins.
