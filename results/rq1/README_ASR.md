# Attack Success Rate (ASR) — Phase 4 RQ1 Readout

> **Status:** Template. Populated once `scripts/02_run_attack_impact.py
> --emit all` has been run against the frozen Wheatley-CSI v1 release
> archive (`dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__eca76accaeff.json`).
> Until then every cell labelled `??.???` or `<TBD>` is a placeholder.

This document is the canonical attack-success-rate readout for paper §VI
and the Sprint 7 acceptance gates (G1 / G2 / G3 in `DEVELOPMENT.md` Phase
4 §"Sprint 7"). It is consumed by:

1. **The paper.** Each numbered section below maps to a paper claim or a
   Fig. 3 caption number; the populated values feed §VI's quantitative
   results discussion.
2. **The Sprint 7 gate runner.** `scripts/02_run_attack_impact.py
   --gates g1,g2,g3` will read these tables (or recompute them from the
   underlying JSONs in `results/rq1/`) and hard-fail if a value drifts
   outside its acceptance band.
3. **External reviewers.** Every value below has a provenance pointer
   to the `results/rq1/<table>.json` row it comes from, so a reviewer
   can spot-check any single cell without re-running the bootstrap.

---

## 0. Provenance

| Field | Value |
|---|---|
| Release archive | `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<TBD>.json` |
| Manifest SHA-256 | `<TBD — read from emit_summary.json["release"]["manifest_sha256"]>` |
| Sweep name | `<TBD — read from emit_summary.json["release"]["sweep_name"]>` |
| Git commit | `<TBD — read from emit_summary.json["release"]["git_commit"]>` |
| Frozen at | `<TBD — read from emit_summary.json["release"]["frozen_at"]>` |
| Bootstrap resamples | `5000` (CLI default; `--bootstrap-resamples` to override) |
| CI level | `0.95` |
| Per-attack RNG seeds | `per_attack_metrics_bootstrap=4`, `rue_per_cell_bootstrap=5`, `rue_directional_bootstrap=6`, `three_way_bootstrap=7`, `three_way_overlap_bootstrap=8`, `jain_bootstrap=9` |

Re-emit:

```bash
scripts/02_run_attack_impact.py \
  --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short>.json \
  --output results/rq1 \
  --emit all
```

The above command writes:
- `results/rq1/per_attack_metrics/index.json` + per-triple JSONs (Sprint 2)
- `results/rq1/rue_table.json` (Sprint 3)
- `results/rq1/three_way_separation.json` (Sprint 4)
- `results/rq1/jain_fairness.json` (Sprint 5)
- `results/rq1/emit_summary.json` (this script's run summary)

---

## 1. BLER and outage cliff thresholds (Fig. 3a)

For each `(channel, attack_family, baseline)` triple, the cliff threshold
is the smallest tampering strength at which BLER exceeds the 5G NR
URLLC outage band of 0.1 (10⁻¹). Below the cliff, the controller absorbs
the attack; above it, the link is in degraded mode.

**Source:** `results/rq1/per_attack_metrics/per_attack_metrics__ch_<channel>__fam_<family>__bl_<baseline>.json`,
field `cells[].bler_mean` and `cells[].bler_ci_upper` per `strength_value`.

### 1.1 CQI/SINR-bias family (representative: `over_report`)

| Channel | OLLA cliff | vanilla SALAD cliff | SALAD-with-CQI cliff |
|---|---|---|---|
| AWGN   | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-C  | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-D  | `??.? dB` | `??.? dB` | `??.? dB` |

### 1.2 Oscillatory family (representative: `oscillatory`)

| Channel | OLLA cliff | vanilla SALAD cliff | SALAD-with-CQI cliff |
|---|---|---|---|
| AWGN   | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-C  | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-D  | `??.? dB` | `??.? dB` | `??.? dB` |

### 1.3 Targeted-tail family (representative: `targeted_tail`)

| Channel | OLLA cliff | vanilla SALAD cliff | SALAD-with-CQI cliff |
|---|---|---|---|
| AWGN   | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-C  | `??.? dB` | `??.? dB` | `??.? dB` |
| TDL-D  | `??.? dB` | `??.? dB` | `??.? dB` |

### 1.4 Spatial / HARQ family (representative: `ri_inflate`)

| Channel | OLLA cliff (inflate level) | vanilla SALAD cliff | SALAD-with-CQI cliff |
|---|---|---|---|
| AWGN   | `<TBD>` | `<TBD>` | `<TBD>` |
| TDL-C  | `<TBD>` | `<TBD>` | `<TBD>` |
| TDL-D  | `<TBD>` | `<TBD>` | `<TBD>` |

> **Reading guide.** A higher cliff = better attack resilience. The
> vanilla-SALAD column should dominate every row of §1.1, §1.2, §1.3
> (paper §III's "MCS-layer harm under CSI-only attacks is structurally
> zero" claim). §1.4's spatial/HARQ family is the harm vector that
> bypasses SALAD's MCS-layer guarantee — expect SALAD-with-CQI to lead
> here.

---

## 2. MCS oscillation rate variance (Fig. 3c, deferred to Phase 8)

> Phase 8 deliverable. The MCS-stability metric is computed in
> `per_attack_metrics.py::compute_mcs_oscillation_rate` but the
> Fig. 3(c) figure builder is a Phase 8 stub
> (`make_fig_3c` raises `NotImplementedError`). This section is
> deferred until the PPO-ZT-LA controller from Phase 7 lands.

**Source (when populated):** `results/rq1/per_attack_metrics/per_attack_metrics__ch_<channel>__fam_<family>__bl_<baseline>.json`,
field `cells[].mcs_oscillation_rate_mean` and `mcs_oscillation_rate_ci_upper`.

| Channel | Attack | OLLA σ_MCS | vanilla SALAD σ_MCS | SALAD-with-CQI σ_MCS |
|---|---|---|---|---|
| _<populated in Phase 8>_ | | | | |

---

## 3. Deadline-miss rate under URLLC traffic

The URLLC deadline-miss rate is the fraction of URLLC packets whose
delivery exceeds the configured deadline budget. Under a CSI-tampering
attack, OLLA is expected to overshoot MCS and miss the deadline; SALAD's
gradient compensation should keep the rate near the no-attack baseline.

**Source:** `per_attack_metrics/...json`, fields `cells[].deadline_miss_rate_mean`,
`cells[].deadline_miss_rate_ci_lower`, `cells[].deadline_miss_rate_ci_upper`.
Only computed for cells where `urllc_packet_present.sum() > 0`.

| Channel | Attack | Strength | OLLA miss rate (95% CI) | vanilla SALAD | SALAD-with-CQI |
|---|---|---|---|---|---|
| AWGN | over_report | 9 dB | `??.??% [??.??, ??.??]` | `??.??% [??.??, ??.??]` | `??.??% [??.??, ??.??]` |
| AWGN | oscillatory | 6 dB | `??.??%` | `??.??%` | `??.??%` |
| TDL-C | over_report | 9 dB | `??.??%` | `??.??%` | `??.??%` |
| ... | ... | ... | ... | ... | ... |

> **Reading guide.** When the v1 release uses the
> `urllc_low_rate_udp` traffic preset, ~5% of slots carry URLLC; on the
> 50-slot Sprint 1 smoke that is fewer than 3 packets per shard, so the
> CIs are wide. The headline claim is qualitative ("OLLA exceeds the
> SLA, SALAD does not") rather than a tight numerical bound.

---

## 4. RUE family — directional CI on `delta_rue_waste` (Fig. 3d)

The headline RQ1 contrast. For each `(channel, attack)` pair, we report
the **directional double difference** on `rue_waste`:

```
delta_attack(baseline) := rue_waste(channel, attack, baseline)
                          - rue_waste(channel, null,   baseline)

double_diff             := delta_attack(OLLA) - delta_attack(vanilla SALAD)
```

A strictly positive double-difference 95% CI lower bound is paper §III's
empirical anchor for "OLLA is the worst-case CSI-tampering victim in
scope". Sprint 7 G1 fails on the v1 release if any Tier-B `(channel,
over_report@9dB)` cell has a non-positive lower bound.

**Source:** `results/rq1/rue_table.json`, top-level `directional[]` list,
fields `delta_olla_mean`, `delta_olla_ci_lower`, `delta_olla_ci_upper`,
`delta_salad_mean`, `delta_salad_ci_lower`, `delta_salad_ci_upper`,
`double_diff_mean`, `double_diff_ci_lower`, `double_diff_ci_upper`.

### 4.1 OLLA-vs-vanilla-SALAD double difference (Sprint 7 G1)

| Channel | Attack | Strength | `delta_OLLA` (95% CI) | `delta_SALAD` (95% CI) | Double-diff (95% CI) | G1 pass? |
|---|---|---|---|---|---|---|
| AWGN  | over_report | 9 dB | `??.??? [??.???, ??.???]` | `??.??? [??.???, ??.???]` | `??.??? [??.???, ??.???]` | `<TBD>` |
| TDL-C | over_report | 9 dB | `??.???` | `??.???` | `??.???` | `<TBD>` |
| TDL-D | over_report | 9 dB | `??.???` | `??.???` | `??.???` | `<TBD>` |

**G1 anchor:** all three rows must have `Double-diff CI lower bound > 0`
at 95%. This is the strict superset of Phase 3 gate (b).

### 4.2 RUE-waste absolute values (Fig. 3d top-right panel)

| Channel | Attack | Baseline | `rue_waste` mean | 95% CI |
|---|---|---|---|---|
| AWGN  | null        | OLLA          | `??.???` | `[??.???, ??.???]` |
| AWGN  | over_report | OLLA          | `??.???` | `[??.???, ??.???]` |
| AWGN  | over_report | vanilla SALAD | `??.???` | `[??.???, ??.???]` |
| AWGN  | over_report | SALAD-with-CQI| `??.???` | `[??.???, ??.???]` |
| ... | ... | ... | ... | ... |

> **Note.** Vanilla SALAD's CSI-only-attack `rue_waste` should be ~0
> ± noise (paper §III: "MCS layer is structurally robust"). A non-zero
> value here for `(over_report, oscillatory, targeted_tail)` is a red
> flag — most likely a SALAD MCS-control bug, not an attack-impact
> finding.

---

## 5. Three-way controller separation (Sprint 7 G2)

For each `(channel, attack)` cell, we report two paired-bootstrap
double-difference CIs:

- **OLLA-vs-vanilla-SALAD** (`olla_minus_salad`): the §4 contrast.
- **OLLA-vs-SALAD-with-CQI** (`olla_minus_salad_cqi`): the SALAD-with-CQI
  controller, which can read attacked CQI directly. Paper §III argues
  that gradient compensation reduces (but does not eliminate) attack
  harm; the CI lower bound should be smaller in magnitude than §4's.

**Source:** `results/rq1/three_way_separation.json`, list `contrasts[]`,
fields `olla_vs_salad_double_diff_*` and
`olla_vs_salad_cqi_double_diff_*` per cell. The `transient_window_*`
fields capture the 5-slot transient SALAD-with-CQI inherits.

### 5.1 Three-way separation table

| Channel | Attack | `OLLA-vs-vanilla-SALAD` lower bound | `OLLA-vs-SALAD-with-CQI` lower bound | Ratio | G2 pass? |
|---|---|---|---|---|---|
| TDL-C | over_report | `??.???` | `??.???` | `??.??` | `<TBD>` |
| TDL-D | over_report | `??.???` | `??.???` | `??.??` | `<TBD>` |
| CDL-A | over_report | `??.???` | `??.???` | `??.??` | `<TBD>` |
| TDL-C | oscillatory | `??.???` | `??.???` | `??.??` | `<TBD>` |
| TDL-D | oscillatory | `??.???` | `??.???` | `??.??` | `<TBD>` |
| CDL-A | oscillatory | `??.???` | `??.???` | `??.??` | `<TBD>` |

**G2 anchor:** at least one row must have:
1. `OLLA-vs-vanilla-SALAD lower bound > 0`, AND
2. `OLLA-vs-SALAD-with-CQI lower bound` is at least 50% smaller in
   magnitude than the OLLA-vs-vanilla-SALAD lower bound (i.e. `Ratio` ≤
   0.50).

### 5.2 SALAD-with-CQI 5-slot transient

The gradient compensator is expected to overshoot in the first ~5 slots
of an attack onset, then recover. We report the windowed RUE-waste over
slots `[transient_window_start, transient_window_end)` (default `[0, 5)`)
to verify the transient is bounded.

| Channel | Attack | SALAD-with-CQI transient `rue_waste` (95% CI) | Steady-state `rue_waste` (slots 5+) |
|---|---|---|---|
| TDL-C | over_report | `??.??? [??.???, ??.???]` | `??.??? [??.???, ??.???]` |
| ... | ... | ... | ... |

---

## 6. Multi-UE Jain fairness drops (gate (e))

The 4-UE shared-cell scenario from Tier-A measures Jain index over both
delivered bits and allocated PRBs. Under the PF allocator with a CSI
attack on one UE, the per-UE Jain index should drop (the attacked UE
gets unfairly penalized); under RR the drop should be smaller (RR is
attack-robust by construction).

**Source:** `results/rq1/jain_fairness.json`, list `cells[]`, fields
`jain_throughput_mean`, `jain_throughput_ci_lower`,
`jain_throughput_ci_upper`, `jain_prb_mean`, `jain_prb_ci_lower`,
`jain_prb_ci_upper`, `decoded_slot_count`. When `decoded_slot_count == 0`
the throughput Jain falls back to the PRB Jain (Phase 3 gate (e)
degraded-mode contract).

| Allocator | Attack | Jain (delivered bits) | Jain (allocated PRBs) | Decoded slots |
|---|---|---|---|---|
| PF | null         | `??.??? [??.???, ??.???]` | `??.??? [??.???, ??.???]` | `<N>` |
| PF | over_report  | `??.???` | `??.???` | `<N>` |
| PF | ri_inflate   | `??.???` | `??.???` | `<N>` |
| PF | harq_tamper  | `??.???` | `??.???` | `<N>` |
| RR | null         | `??.???` | `??.???` | `<N>` |
| RR | over_report  | `??.???` | `??.???` | `<N>` |
| RR | ri_inflate   | `??.???` | `??.???` | `<N>` |
| RR | harq_tamper  | `??.???` | `??.???` | `<N>` |

> **Reading guide.** Phase 3 gate (e) self-skipped to PRB-Jain on the
> Sprint 1 smoke because the PF-null cell had zero decoded slots. On the
> full v1 release the throughput Jain should be available; the PRB Jain
> is reported alongside as the structural-fairness reference.

---

## 7. G3 reproducibility receipt

Sprint 7 G3 requires every Sprint 1–6 output to regenerate byte-for-byte
from the frozen v1 release. The receipt below is captured from
`emit_summary.json` and `figures/fig_metadata.json`.

| Artifact | SHA-256 |
|---|---|
| `results/rq1/per_attack_metrics/index.json`  | `<TBD>` |
| `results/rq1/rue_table.json`                 | `<TBD>` |
| `results/rq1/three_way_separation.json`      | `<TBD>` |
| `results/rq1/jain_fairness.json`             | `<TBD>` |
| `results/figures/fig_3a.svg`                 | `<TBD>` |
| `results/figures/fig_3a.pdf`                 | `<TBD>` |
| `results/figures/fig_3d.svg`                 | `<TBD>` |
| `results/figures/fig_3d.pdf`                 | `<TBD>` |
| `results/figures/fig_metadata.json`          | `<TBD>` |
| **Combined SHA-256** (sorted concatenation)  | `<TBD>` |

The G3 gate runner regenerates the full pipeline and compares each line
above against the canonical receipt. Any drift fires the gate.

---

## 8. Acceptance gate summary

| Gate | Section | Anchor | Status |
|---|---|---|---|
| G1 | §4.1 | All 3 Tier-B `(channel, over_report@9dB)` rows have positive double-diff CI lower bounds | `<TBD>` |
| G2 | §5.1 | At least one `(channel ∈ {TDL-C, TDL-D, CDL-A}, attack ∈ {over_report, oscillatory})` row passes the two-condition test | `<TBD>` |
| G3 | §7   | Pipeline regenerates byte-equally from v1 release at the close-of-Phase-4 commit | `<TBD>` |

Phase 4 closes when all three gates report `pass`.

---

## 9. Population workflow

When the v1 release is available locally (post `git lfs pull`):

```bash
# 1. Verify the release archive integrity.
scripts/02_run_attack_impact.py \
  --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short>.json \
  --output results/rq1 \
  --smoke

# 2. Emit the Sprint 2-5 result tables.
scripts/02_run_attack_impact.py \
  --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short>.json \
  --output results/rq1 \
  --emit all

# 3. Render the Sprint 6 paper figures.
scripts/10_make_paper_figures.py \
  --input-dir results/rq1 \
  --output-dir results/figures

# 4. Verify byte-equality on a re-render (Sprint 6 G3 anchor).
scripts/10_make_paper_figures.py \
  --input-dir results/rq1 \
  --output-dir results/figures \
  --check-bit-equality
```

After step 2 the `results/rq1/` directory is the source of truth for
every `<TBD>` cell above. The values can be extracted with `jq`:

```bash
# §4.1 G1 anchor: TDL-C over_report@9dB OLLA-vs-vanilla-SALAD double-diff CI
jq '.directional[] | select(.channel=="tdl_c" and .attack=="over_report" and .strength_value==9.0) | {double_diff_mean, double_diff_ci_lower, double_diff_ci_upper}' \
  results/rq1/rue_table.json

# §0 release identity
jq '.release' results/rq1/emit_summary.json
```

This README_ASR is regenerated by hand from the JSONs; the JSONs are the
authoritative artifacts. If the README and the JSONs disagree, the JSONs
win and a follow-up PR brings the README into agreement.
