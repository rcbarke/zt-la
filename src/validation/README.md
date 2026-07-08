# `src/validation/`

Cross-cutting validation gates. This package started as the Phase-4 **G11 claim-coverage gate** and grew through the Phase-ASR, Phase-6, and Phase-8 closes into the full acceptance-gate layer: every numerical claim the paper makes resolves to a real, finite value in the emitted artifact set, no emitted value is left unreferenced, and the defense results carry their security invariants machine-attested.

**Status: complete.** Phase 4 (Sprint 10 D.3), Phase ASR (Sprint D), Phase 6 (Sprint 6.3), and Phase 8 (Sprint 8.5) gate layers all shipped and are green at the defense close (`results/rq2/rq2_gate_report.json`, `results/defense/def_gate_report.json`).

| Module | Purpose |
|---|---|
| `claim_coverage.py` | The G11 gate. Parses the claim-anchor ledger, resolves each claim's dotted path into `discussion_metrics.json`, and verifies coverage in both directions. Step-0b delegates `vignette_coverage.*` anchors to the Sprint-D layer |
| `vignette_coverage.py` | The Phase-ASR Sprint-D gate: forward — every vignette's `paper_claim_id` resolves in the ledger; inverse — every `mechanism_required: true` claim is referenced by ≥ 1 non-supplementary vignette |
| `detection_gates.py` | The Sprint-6.3 RQ2 gates over `results/rq2/detection_metrics.json`: **RQ2-G1** (schema/finiteness — every stratified cell resolves to finite scalars or explicit `nan` + `insufficient_n`), **RQ2-G2** (directional ablation monotonicity — full fusion no worse than the best single stream on the pooled diagnostic view, per-seed bootstrap sign), **RQ2-G3** (targeted-tail integrity — miss rate counted on event-window slots only, slot count matched to `targeted_tail_predicate_k` density), **RQ2-G4** (oracle provenance — `oracle_mediated: true` on every channel-ref-dependent cell) |
| `defense_gates.py` | The Sprint-8.5 RQ3/4 gates: **DEF-G1** (finiteness + provenance on every defense cell), **DEF-G2** (LUT-preservation attestation — the emitted MCS equals `LUT(γ̂_auth + δ_ZT)` on every trace, and `δ_ZT=0` legs are byte-identical to the nominal host-controller legs, via the flat-cell attestation pattern; a per-trace security invariant, never relaxed), **DEF-G3** (no self-inflicted DoS — directional bootstrap on honest legs), **DEF-G4** (goodput non-fabrication — RUEgood under an inflated report never exceeds the honest leg) |
| `defense_claims.py` | **DEF-G5**: `check_defense_claim_coverage` (banded mode) against the live `results/defense/defense_metrics.json`, exact-pinned to the adjudicated §V claim — per-cell ladder verdict counts (ppo 20 / hard-guard 36 / tie 22 / na 0 over 78 cells; 18 DEF-G2 passthrough), channel×family roll-up (2 / 5 / 3 / mixed 4 over 14 strata), goodput-recovery band, the hard-guard worst-cell BLER band, the verifier FAR/FRR/targeted-tail-miss bands, θ_trust, and the finiteness-only RQ5 claims. The eval is deterministic, so count claims pin exactly; any drift on a re-emit signals §V prose must be re-adjudicated — precisely what the gate is for |

## The two-way coverage contract

The paper's Sections III, VI, and V make numerical claims. G11 and DEF-G5 enforce the same two-way contract on their respective anchor surfaces:

1. **Forward coverage** — every claim listed in `configs/paper/claim_anchor_map.yaml` must resolve to a key path whose value is finite: not `None`, not `"n/a"`, not `NaN`; banded claims must fall inside `expected_band`.
2. **Inverse coverage** — every named headline entry in the anchor JSON must be referenced by at least one claim, so dead values do not accumulate. Sprint 8.4 extended `11_make_paper_artifacts.py` to emit the `headline_defense_findings` and `notable_rue_reduction_signatures` blocks in `defense_metrics.json` so the inverse check has something to bind.

Phase 4 closed with **24/24 claims attested**; the defense close adds the `defense_claims:` section pinned to the 2026-07-08 adjudicated emit.

## Public surface

- `load_claim_anchor_map(path)` — parse `configs/paper/claim_anchor_map.yaml`.
- `resolve_anchor_path(mapping, dotted_path)` — dotted-path resolver into a nested dict.
- `check_claim_coverage(...)` — the G11 gate; returns a `G11Result`.
- `check_defense_claim_coverage(...)` — the DEF-G5 banded gate over `defense_metrics.json`.
- Per-gate CLIs invoked by `scripts/infra/validate_asr.sh` (G11) and `scripts/infra/validate_defense.sh` (RQ2-G1..G4, DEF-G1..G5).

Byte-equality note (Sprint 8.5 revision): whole-emit byte-equality *re-runs* for the Phase-6/8 surfaces are advisory only — the materializer blocks regenerated during RL/AD tuning void comparisons against pre-regeneration emits — while the double-write byte-stability unit tests and the DEF-G2 per-trace attestation remain load-bearing and enforced.

For the claim-anchor ledger schema see `configs/paper/README.md`. For the composite gate wiring see `scripts/infra/README.md` (`validate_v1.sh --mode close-defense`).

Owners: Ryan Barker (`@rcbarke`) primary; Julia Boone (`@jcboone`) secondary.
