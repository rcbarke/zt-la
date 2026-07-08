# `tests/srk/`

SRK-specific harness tests. **Gated on hardware** — these tests skip cleanly if the SRK submodule is not populated or if the SRK reference passthrough CIR is unavailable, so the closed offline MVP's zero-hard-failure discipline (PASS/XFAIL/SKIP only) holds on hosts without SRK. The suite guards the CIR-translator seam the online follow-on (`FORESIGHT_ACAR_ONLINE.md`) will depend on.

| Test module | Covers |
|---|---|
| `test_cir_translator.py` | `channel/cir_translator.py` — Sionna RT CIR export ↔ SRK binary CIR layout. Includes `test_passthrough_matches_real_srk_reference_when_present`, the gate that anchors our binary-format assumption to the live SRK passthrough sample |

To populate the SRK reference:
```bash
bash scripts/infra/sync_third_party.sh sionna-rk
pytest -q tests/srk/
```

If the passthrough test fails after a Sionna RT or SRK release, run `scripts/infra/probe_srk_passthrough.py` first — it dumps the reference bytes alongside our golden so the divergence is immediately visible.

This suite is the most fragile in the repo (per `docs/srk_notes.md` §6) because either upstream — Sionna RT or SRK — can change its CIR layout at any release.
