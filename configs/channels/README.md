# `configs/channels/`

Hydra YAML configs for the six channel models exercised in v1. Each YAML carries a registry-stable `name`, an integer `channel_id` (mirroring `src/harness/schema.py::CHANNEL_REGISTRY`), a `source_family` ("phy" or "rt") that the sweep materializer dispatches on, a tier flag (`tier: "A"` or `tier: "B"`), and an `online_eligible` boolean.

| YAML | ID | Family | Tier | Online | Notes |
|---|---|---|---|---|---|
| `awgn.yaml` | 0 | phy | B | ✅ | Trivial AWGN; the analytic baseline that anchors directional RUE signatures and the Boccuzzi RUE regression |
| `tdl_c.yaml` | 1 | phy | B | ✅ | 3GPP TR 38.901 TDL-C (non-LoS) |
| `tdl_d.yaml` | 2 | phy | B | ✅ | 3GPP TR 38.901 TDL-D (LoS) |
| `cdl_a.yaml` | 3 | phy | A | ❌ | 3GPP TR 38.901 CDL-A (non-LoS, multi-rank) — exercises the spatial-attack surface offline |
| `cdl_a_rt.yaml` | 4 | rt | A | ❌ | RT-driven sibling of CDL-A using the urban-canyon scene preset; same multipath shape as `cdl_a.yaml` but ground-truth CFR comes from Sionna RT path solving |
| `urban_canyon_multiue.yaml` | 5 | rt | A | ❌ | 4-vehicle urban-canyon scene (Globecom MARL paper layout); the explicit multi-UE channel that Sprint 8's `tier_a_multiue` block dispatches to `run_offline_multiue` |

`cdl_a_rt` and `urban_canyon_multiue` use distinct channel IDs even though they share the urban-canyon scene preset — the runner forces `num_vehicle_ues = 1` for `cdl_a_rt` to keep the v1.yaml SISO-cardinality contract, and `urban_canyon_multiue` is the explicit multi-UE entry the runner dispatches to the multi-UE path without overloading the SISO channel YAML's semantics.

Online-eligible channels (`tier: "B"`) are the strict subset SRK's SISO CUDA channel emulator + RFSim transport harness can faithfully reproduce. See `docs/srk_notes.md` §4.
