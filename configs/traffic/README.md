# `configs/traffic/`

Hydra YAML configs for downlink traffic profiles. Each YAML carries a registry-stable `name`, a tier flag, an `online_eligible` boolean, and a Hydra `schedule: {_target_, ...}` block that the runner threads into `run_offline`'s `urllc_schedule` parameter.

| YAML | Tier | Online | Profile | Rationale |
|---|---|---|---|---|
| `urllc_low_rate_udp.yaml` | B | ✅ | `PeriodicUrllcSchedule(period=5)` — one URLLC packet per 5 DL slots | Mission-critical downlink actuation: low duty cycle, high consequence per packet. Also the only traffic shape that does not cause RFSim process death online (`docs/srk_notes.md` §4.3) |
| `embb_high_rate.yaml` | A | ❌ | Saturating eMBB | Tier-A only; OAI's RFSim transport harness cannot sustain saturating UDP without process death |

There is no integer `TRAFFIC_REGISTRY` in `src/harness/schema.py` yet; the scalar `traffic_id` here is the forward-compatible hook so a future dataset revision that adds Poisson / on-off models (out of scope for the closed v1 release) can introduce the registry with these IDs already pinned. The two profiles above are the complete v1 traffic axis every closed phase (RQ1-RQ5) stratified on.
