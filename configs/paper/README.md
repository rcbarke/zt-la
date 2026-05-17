# `configs/paper/`

Paper-claim provenance ledger consumed by the **G11 claim-coverage gate**. This directory binds the numerical claims made in the paper's prose to the metrics emitted by the Phase-4 artifact pipeline, so a claim cannot silently drift out of sync with the dataset it rests on.

| File | Purpose |
|---|---|
| `claim_anchor_map.yaml` | Maps every numerical claim in paper Section III (Threat Model and Research Questions) and Section VI (Experimental Setup and Metric Telemetry) to a dotted key path in `discussion_metrics.json`. Schema version `p4s10d.v1` |

## The G11 contract

`src/validation/claim_coverage.py` walks `claim_anchor_map.yaml` and enforces a two-way contract against `discussion_metrics.json`:

1. **Forward coverage** — every claim's `anchor_key_path` resolves to a finite scalar (not `None`, not `"n/a"`, not `NaN`). When the claim carries an `expected_band: [low, high]`, the resolved value must fall inside it; when it carries `expected_regime_values`, the resolved string must be one of the listed values. A claim with neither is an existence check only — the path must resolve to a finite value or a non-empty list.
2. **Inverse coverage** — every named entry under `discussion_metrics.headline_findings` and `discussion_metrics.notable_rue_waste_signatures` is referenced by at least one claim, so no emitted value accumulates unclaimed.

The gate closes when both directions hold. Phase 4 closed with **24/24 claims attested** (10 in Section III, 14 in Section VI).

## Claim entry schema

Each item under the YAML's `claims:` list carries:

| Field | Required | Meaning |
|---|---|---|
| `claim_id` | yes | Unique ID in `<section>.<paragraph>.<index>` form (e.g. `III.C.2`), so the ledger round-trips against the paper TeX without ambiguity |
| `section` | yes | Paper section, e.g. `III.B`, `VI.D` |
| `prose_excerpt` | yes | Short identifying phrase from the paper text — *not* the full quoted sentence, since those drift between revisions |
| `anchor_key_path` | yes | Dotted path into `discussion_metrics.json`; this is the actual binding |
| `expected_band` | no | `[low, high]` numeric tolerance band |
| `expected_regime_values` | no | Allowed string values, for non-numeric regime anchors (e.g. `absorbing_barrier` / `phase_transition`) |
| `finding_label` | no | Cross-reference to a `headline_findings` entry |
| `notes` | no | Free-text rationale for the band or anchor choice |

The header comment in `claim_anchor_map.yaml` is the authoritative schema.

## Updating the ledger

`discussion_metrics.json` is written by `scripts/11_make_paper_artifacts.py` into `results/rq1/`; the G11 step resolves it across `results/rq1/` then `results/figures/`. When paper Section III / VI prose changes:

1. Run `bash scripts/infra/validate_asr.sh --mode accept`; G11 surfaces any claim that now resolves to `NaN` / `None` / a missing key, or any `expected_band` miss.
2. For an unmet claim, either fix `src/attacks/impact/discussion.py` to compute the missing metric, or drop the claim if the prose revision removed it.
3. For a new claim, append an entry; the inverse-coverage check trips if it references a `finding_label` that does not exist in the dict.

`prose_excerpt` is advisory — `anchor_key_path` is the binding. Authors editing paper prose should re-check that the excerpt stays identifiable.

For the gate implementation see `src/validation/README.md`. For the full Phase-4 gate set (G1–G11) see `docs/reproducing_results.md` §3.12.
