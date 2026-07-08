# `src/attacks/`

Stage 3 of the harness — adversarial feedback operators (paper §III, Table I). Nine reproducible attack classes spanning the four threat families plus a `null` identity (control leg of paired experiments) and a `composite` chaining wrapper. Phase 2 Sprint 4 shipped four CSI-only operators; Phase 3 Sprint 1 added the rank/precoder/HARQ surface and the composite chain.

| Module | Lines | Status | Family / role | Strength axis |
|---|---|---|---|---|
| `base.py` | 415 | ✅ | `AttackOperator` ABC + `AttackContext` + `HarqTamperResult` + the shared replacement helpers `shift_report_by_db`, `replace_ri`, `replace_pmi` | — |
| `null.py` | 71 | ✅ | `NullAttack` — identity, the control leg of every paired experiment | — |
| `over_report.py` | 86 | ✅ | F1 — `OverReportAttack` (CQI/SINR ↑) | `δ_over` ∈ 0–15 dB |
| `under_report.py` | 73 | ✅ | F1 — `UnderReportAttack` (CQI/SINR ↓) | `δ_under` ∈ 0–15 dB |
| `oscillatory.py` | 136 | ✅ | F2 — `OscillatoryAttack` (periodic optimistic ↔ pessimistic) | amplitude (dB) × period (slots) |
| `targeted_tail.py` | 202 | ✅ | F3 — `TargetedTailAttack` (predicate-gated rare lies) plus the slot-indexed predicate factories `fire_every_k_slots`, `fire_in_window`, `never_fires` | offset (dB) × predicate parameters |
| `ri_inflate.py` | 132 | ✅ | F4 — `RIInflateAttack` (RI → `min(RI_max, RI_t + Δr)`) | `Δr` ∈ {1, 2, 3, 4} |
| `ri_deflate.py` | 113 | ✅ | F4 — `RIDeflateAttack` (RI → `max(1, RI_t − Δr)`) | `Δr` ∈ {1, 2, 3, 4} |
| `pmi_randomize.py` | 192 | ✅ | F4 — `PMIRandomizeAttack` (PMI ~ U(codebook)) plus the helper `default_codebook_sizes` | codebook sweep |
| `harq_tamper.py` | 167 | ✅ | F4 — `HARQTamperAttack` (ACK/NACK ⊕ Bernoulli flip), the displaced threat surface | `p_flip` ∈ {0.00, 0.05, 0.10, 0.15, 0.20, 0.50} |
| `composite.py` | 163 | ✅ | `CompositeAttack` — applies operators in declaration order so `over_report + ri_inflate` is one attack from the harness's perspective | inherited from constituents |
| `injector.py` | 146 | ✅ | `AttackInjector` + `InjectionResult` — the harness-side seam that combines the Stage 2 honest reporter with the chosen operator on each slot | — |
| `__init__.py` | 114 | ✅ | Public API surface |

## The `AttackOperator` ABC

Every operator implements two methods:

* `apply(report, context) -> CSIReport` — the CSI-side perturbation. The Sprint 1 default for HARQ is identity; only `HARQTamperAttack` and `CompositeAttack` override `apply_harq` to actually mutate ACK/NACK.
* `apply_harq(harq_feedback, context) -> HarqTamperResult` — the HARQ-side perturbation. Returns a `HarqTamperResult` carrying the tampered feedback and a boolean indicating whether the slot's ACK/NACK was flipped (used to populate the `harq_tampered` schema column distinct from `harq_feedback`).

`AttackContext` carries the slot index, RNG seed, true SINR, channel realization, and any operator-specific bookkeeping the operator needs to be a deterministic function of the slot. Determinism is non-negotiable — the paired-experiment methodology in `src/harness/paired_experiment.py` requires that the same `(scenario, seed, slot)` triple produces byte-identical attacked traces across runs.

## Threat-model mapping

The classes in `docs/threat_model.md` §5 map to operators as:

| Class | Operators |
|---|---|
| §5.1 Over-report | `OverReportAttack` (CSI), `RIInflateAttack` (rank), some `PMIRandomizeAttack` configurations |
| §5.2 Under-report | `UnderReportAttack` (CSI), `RIDeflateAttack` (rank) |
| §5.3 Oscillatory | `OscillatoryAttack` |
| §5.4 Targeted-tail | `TargetedTailAttack` |
| §5.5 HARQ tampering | `HARQTamperAttack` |

`CompositeAttack` is intentionally orthogonal to the family axis — it expresses cross-class adversaries (e.g. CSI bias + HARQ flip + PMI randomize) that emerge naturally from a compromised UE.

## Registry IDs

The integer IDs that populate `WheatleyCSIRecord.attack_label_id` are canonical at `src/harness/schema.py::ATTACK_LABEL_REGISTRY`:

```
{0: null, 1: over_report, 2: under_report, 3: oscillatory, 4: targeted_tail,
 5: harq_tamper, 6: ri_inflate, 7: ri_deflate, 8: ri_oscillatory,
 9: pmi_randomize, 10: composite}
```

Slot 8 (`ri_oscillatory`) remains reserved — a rank-axis oscillatory variant, symmetric to the CSI-axis one, was scoped but not materialized in the v1 sweep. The corresponding YAML lives at `configs/attacks/`; the bare keyword `null` is quoted in every sweep YAML (`- "null"`) so PyYAML keeps it as the string `"null"` rather than collapsing it to Python `None`.

## `impact/` subpackage — Phase 4 attack-impact analysis (RQ1)

The `impact/` subpackage is the Phase-4 RQ1 layer. It is **replay-only**: it loads the frozen Wheatley-CSI v1 release archive and computes per-cell attack-impact metrics with no model training and no defense. `scripts/02_run_attack_impact.py` dispatches to it; `scripts/10_make_paper_figures.py` and `scripts/11_make_paper_artifacts.py` consume its output tables.

| Module | Role |
|---|---|
| `replay.py` | Frozen-release loader + paired honest-vs-attacked leg iterator — the foundation every other emitter builds on |
| `per_attack_metrics.py` | Per-(channel, attack family, baseline) BLER / outage / MCS-stability table emitter |
| `rue_emitter.py` | Per-cell RUE family + directional double-difference contrast emitter |
| `three_way_separation.py` | Paired-bootstrap CI on OLLA vs vanilla-SALAD vs SALAD-with-CQI per (channel, attack) |
| `jain_fairness.py` | Per-UE Jain index over delivered bits and allocated PRBs; lockstep and (Sprint 9.5) selective-attacker shards |
| `flat_cell_diagnostic.py` | Eight-class flat-cell verdict classifier; doubles as an acceptance gate |
| `figures.py` | Helper layer behind `10_make_paper_figures.py` (Fig. 1, Fig. 2, Fig. 2 supplementary) |
| `tables.py` | Helper layer behind `11_make_paper_artifacts.py` (Tables 1–3) |
| `dataset_description.py` | Section V dataset-description and axes-table emitters |
| `discussion.py` | `discussion_metrics.json` extractor consumed by the G11 claim-coverage gate |

All emitters write byte-stable JSON to `results/rq1/` with SHA-256 index siblings. See `docs/metrics.md` §4.3 and §6 for the per-cell record and flat-cell taxonomy.

## What is reachable

The bottom band of `docs/figures/attack_taxonomy.svg` summarizes which controllers each family moves at the MCS-selection layer. In one sentence: CSI bias defeats OLLA slowly and SALAD-CQI within ~5–10 slots; vanilla SALAD is structurally inert against the four CSI-only families at MCS but moves under the spatial / HARQ-coupled family — that is the displaced threat surface that motivated the verifier and PPO-ZT-LA stages, now complete: the Phase-5/6 MoE verifier detects every family in this taxonomy (RQ2 gates green, targeted-tail miss worst-case 0.000), and the Phase-7/8 hybrid ladder bounds the harm per stratum (`OFFLINE_DEFENSE.md` §12).

Owners: Ryan Barker (`@rcbarke`) primary; Julia Boone (`@jcboone`) secondary on threat-model formalization.
