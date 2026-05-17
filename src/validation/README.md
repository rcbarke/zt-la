# `src/validation/`

Phase-4 paper-artifact validation. This package implements the **G11 claim-coverage gate** — the acceptance check that every numerical claim the paper makes resolves to a real, finite value in the emitted artifact set, and that no emitted value is left unreferenced.

**Status: implemented; Phase 4 (Sprint 10 Phase D.3).**

| Module | Purpose |
|---|---|
| `claim_coverage.py` | The G11 gate. Parses the claim-anchor ledger, resolves each claim's dotted path into `discussion_metrics.json`, and verifies coverage in both directions |

## What G11 checks

The paper's Section III and Section VI make numerical claims (attack-success deltas, RUE-waste signatures, fairness collapses, three-way-separation magnitudes). G11 enforces a two-way contract:

1. **Forward coverage** — every claim listed in `configs/paper/claim_anchor_map.yaml` must resolve to a key path in `results/rq1/discussion_metrics.json` whose value is finite: not `None`, not `"n/a"`, not `NaN`.
2. **Inverse coverage** — every named entry under `discussion_metrics.headline_findings` and `discussion_metrics.notable_rue_waste_signatures` must be referenced by at least one claim in the YAML, so dead values do not accumulate in the artifact.

The gate closes when both directions hold. Phase 4 closed with **24/24 paper claims attested**.

## Public surface

- `load_claim_anchor_map(path)` — parse `configs/paper/claim_anchor_map.yaml`.
- `resolve_anchor_path(mapping, dotted_path)` — dotted-path resolver into a nested dict.
- `check_claim_coverage(...)` — run the gate; returns a `G11Result` carrying `passed`, the per-claim `ClaimVerdict` list, and the inverse-coverage verdict.
- `main(argv)` — the small CLI that `scripts/infra/validate_asr.sh` invokes for the G11 step.

`discussion_metrics.json` is written by `scripts/11_make_paper_artifacts.py`; the `validate_asr.sh` G11 step passes an explicit `--discussion-metrics` path resolved across `results/rq1/` then `results/figures/`. The test harness in `tests/integration/` consumes `check_claim_coverage` directly.

For the claim-anchor ledger schema and editing guidance see `configs/paper/claim_anchor_map.yaml`. For the full Phase-4 gate set (G1–G11) see `scripts/infra/README.md` and `docs/reproducing_results.md` §3.12.

Owners: Ryan Barker (`@rcbarke`) primary; Julia Boone (`@jcboone`) secondary.
