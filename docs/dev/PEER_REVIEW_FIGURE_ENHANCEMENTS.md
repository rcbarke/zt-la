# Wheatley-CSI v1.2 — Strongest Defensible Claims and Figure-Pipeline Enhancement Proposal

**Author context:** Phase 4, Sprints 1–5 closed; v1.2 dataset is the first release that supports the three-way controller-separation claim across every Tier-A/Tier-B (channel, attack, baseline) cell (HARNESS_BUGS.md Bugs 1–3 fixed). Tests at 1,638 PASS / 5 SKIP / 4 XFAIL / 3 XPASS. Deliverable: report + enhancement proposal; **no code changes this turn.**

---

## 1. Executive Summary

Three independent bugs (Sionna SYS sign-convention `delta_up`, Stage 4d controller-input bypass on multi-rank channels, urban-canyon SINR pipeline) silently inflated several of the v1.1 paper's numerical headlines. The v1.2 regen produces a quantitatively different but architecturally cleaner story:

- The OLLA cliff is now a **single sharp transition** between two regimes (graded climb 0–21 dB → catastrophic failure at 24 dB), not a smeared "absorbing barrier" vs "phase transition" split. The two regimes the v1.1 paper invented in Sec. VII.B (`absorbing_barrier`, `phase_transition`) were artifacts of the 9× `delta_up` compression. **Drop that terminology entirely.**
- Vanilla SALAD is now byte-stable to four decimal places across all 15 over-report strength points on every single-UE channel (BLER constant at 0.083 on AWGN; 0.096 TDL-C; 0.091 TDL-D; 0.113 CDL-A). **Structural immunity is now empirical, not just attestation-based.**
- SALAD-with-CQI under stationary bias rises modestly and monotonically (0.067 → 0.156 BLER on AWGN over 0–30 dB) — a clean illustration of student-gradient cancellation. Under **oscillatory** and **targeted-tail** attacks, however, SALAD-CQI now lands *higher* than OLLA on BLER and on the directional double-difference (e.g., AWGN oscillatory dd vs OLLA = −0.069 favoring OLLA; AWGN targeted-tail dd = +0.047). The "gradient defeats stationary bias, dynamic attacks defeat the gradient" story is sharper than v1.1.
- The 9 dB vs 24 dB AWGN/OLLA vignettes attached to this turn give the peer reviewer's exact answer: at 9 dB the OLLA backoff offset climbs to ≈ 7.8 dB, decode rate recovers to ≈ 0.895 (BLER ≈ 0.105, near baseline); at 24 dB the offset hits its 20 dB clip cap and BLER pins at 0.700. The failure mode is "bias outruns offset headroom," not "bias breaks OLLA." Important framing fix for the paper.

The recommended figure refactor preserves Fig. 1, Fig. 3, Fig. 4 unchanged (they remain claim-anchored and the v1.2 numbers slot in without structural change) and **replaces the current Fig. 2** (three-panel BLER-vs-strength with knee-window annotations) with a **2×4 attack-family × channel grid** that the user proposed, scoped to what v1.2 actually carries.

---

## 2. Strongest Defensible Claims from v1.2

Each claim below is sourced to a specific result file in `results/rq1/` and a measured number. Numbers are means; CIs available where listed.

### Claim A — OLLA BLER cliff under stationary CSI over-report is clean and sharp

**Source:** `per_attack_metrics/per_attack_metrics__ch_{awgn,tdl_c,tdl_d,cdl_a}__fam_cqi_sinr_bias__bl_olla.json`

| channel | BLER @ 0 dB | @ 9 dB | @ 21 dB | @ 24 dB |
|---|---|---|---|---|
| AWGN  | 0.093 | 0.150 | 0.306 | **1.000** |
| TDL-C | 0.101 | 0.159 | 0.447 | **1.000** |
| TDL-D | 0.099 | 0.156 | 0.387 | **1.000** |
| CDL-A | 0.129 | 0.186 | 1.000 | 1.000 |

**Single defensible narrative:** OLLA's NACK-driven backoff cancels constant over-reporting bias roughly 9 NACKs per dB at τ = 0.1 (the Sampath ratio derivation in Sec. II of the paper is now correct). Below ≈ 20 dB the offset chases the bias and BLER climbs gradually. Above ≈ 21–24 dB (channel-dependent) the bias exceeds the loop's ability to compensate within decode-relevant windows and BLER pins at 1. **No "absorbing barrier" vs "phase transition" sub-regime story is needed**; one curve, one knee, one threshold.

### Claim B — Vanilla SALAD is bit-stable under every CSI-only attack on every single-UE channel

**Source:** All `per_attack_metrics__ch_{single-UE}__fam_{cqi_sinr_bias,oscillatory,targeted_tail}__bl_salad.json` cells under selective_aggregation=null

For every (channel ∈ {AWGN, TDL-C, TDL-D, CDL-A}) × (attack ∈ {over_report, under_report, oscillatory, targeted_tail}) × (strength point) combination on the single-UE blocks, vanilla SALAD's BLER mean is **constant to four decimal places**:

- AWGN: 0.0829 (all strengths, all CSI attacks)
- TDL-C: 0.0957
- TDL-D: 0.0914
- CDL-A: 0.1129

**Anchoring evidence:** flat-cell attestation reports 18 `harq_path_invariant` verdicts on vanilla SALAD CSI-only coordinates (4 channels × 4 CSI families + multi-UE oscillatory at 3, 9 dB amplitude). Zero `unexplained` verdicts in the entire 174-flat-cell catalog. This is a stronger empirical hand than the v1.1 paper's 23 attested coordinates because the v1.2 numerical bit-stability is observable in the per-attack-metrics tables themselves, not only via the attestation diagnostic.

### Claim C — SALAD-with-CQI shows the gradient-cancellation pattern only against stationary bias

**Source:** Same per-attack-metrics files, baseline `salad_cqi`

**Stationary over-report (the gradient's home turf):**
| channel | @ 0 dB | @ 9 dB | @ 15 dB | @ 30 dB |
|---|---|---|---|---|
| AWGN  | 0.067 | 0.093 | 0.106 | 0.156 |
| TDL-C | 0.331 | 0.354 | 0.366 | 0.401 |
| TDL-D | 0.223 | 0.233 | 0.247 | 0.281 |
| CDL-A | 0.343 | 0.373 | 0.387 | 0.409 |

A modest, monotonic, bounded climb. The CQI-augmented controller pays a higher null-leg BLER (the CQI report adds an offset the student must cancel even at strength 0) but holds linearly across the full 30 dB sweep.

**Dynamic attacks (where the gradient fails):**
- Oscillatory, AWGN, amp = 3 dB: BLER **0.489** (vs OLLA 0.110 — SALAD-CQI is worse)
- Oscillatory, TDL-D, amp = 9 dB: BLER 0.489 (vs OLLA 0.153)
- Targeted-tail, AWGN, s = 3 dB: BLER 0.343 (vs OLLA 0.110)
- Targeted-tail, TDL-C, s = 9 dB: BLER 0.423 (vs OLLA 0.153)

**Headline number:** OLLA-vs-SALAD-CQI three-way double-difference on oscillatory AWGN = **−0.069** [−0.070, −0.069] — SALAD-CQI is significantly worse than OLLA against oscillatory bias. The double-difference flips sign across attack families exactly as the controller architecture predicts.

### Claim D — RI inflation is the only family that reaches every controller

**Source:** `per_attack_metrics__ch_urban_canyon_multiue_mimo__fam_spatial_harq__bl_*.json`

On the rank-2 MIMO geometry, `ri_inflate` at strength=1,2,3 produces near-identical BLER across all three controllers under both allocators:

| baseline | PF | RR |
|---|---|---|
| OLLA      | 0.961 | 0.328 |
| SALAD     | 0.962 | 0.360 |
| SALAD-CQI | 0.961 | 0.326 |

The two columns expose the **allocator-architecture interaction**, which is now the headline RI claim, not the controller-architecture one:
- PF concentrates PRBs onto the attacked UE via the delivered-bits EWMA loop → ~96% BLER
- RR slot-rotates the PRBs and only absorbs the Stage 4c rank-overflow penalty → ~33% BLER
- The 65-point gap is independent of which inner controller selects MCS

### Claim E — Multi-UE Jain fairness severity hierarchy (rank-1 lockstep)

**Source:** `jain_fairness.json` — 8 cells (channel × attack × allocator)

Throughput Jain, PF allocator:
- null: 0.999, harq_tamper: 0.999, over_report: 0.975, ri_inflate: **0.831**

Throughput Jain, RR allocator:
- null: 0.995, harq_tamper: 0.994, over_report: 0.959, ri_inflate: 0.847

PRB-Jain ceiling story for round-robin holds: PRB-Jain = 1.000 [1.000, 1.000] for RR on every attack (RR is report-blind for allocation). PF PRB-Jain collapses to 0.566 [0.526, 0.607] under ri_inflate. The PF-vs-RR drop differential (Fig. 4(c) story) remains the cleanest architecture-interaction illustration in the paper.

**Calibration note:** v1.2 ri_inflate Jain is 0.831 (PF), not 0.809 as cited in the paper draft. Likewise PRB-Jain on RI-inflate is 0.566, not the 0.510 cited. All Section VII multi-UE numerical claims need a v1.2 sweep.

### Claim F — Selective-attacker containment is sharp

**Source:** `jain_fairness_selective.json` — 48 cells (allocator × attack × target_ue_id)

Cell-wide vs spared-only Jain under `ri_inflate` on the rank-2 MIMO channel (PF allocator, target UE 0–3):
- cell-wide: 0.786, 0.787, 0.787, 0.797
- spared-only: 0.965, 0.966, 0.966, 0.979

The spared UEs themselves stay fair (>= 0.96 on PF, >= 0.997 on RR) while the cell-wide metric collapses. This is the diagnostic split the paper draft already names (Fig. 4(d)).

### Claim G — RUE waste is the right operational metric for over-reporting damage

**Source:** `rue_table.json`, AWGN/over_report cells

| baseline | s = 0 dB | s = 9 dB | s = 21 dB | s = 24 dB |
|---|---|---|---|---|
| OLLA RUE_waste      | 0.031 | 0.055 | 0.118 | **0.402** |
| OLLA RUE_good       | 0.356 | 0.339 | 0.249 | **0.000** |
| SALAD RUE_waste     | 0.029 | 0.029 | 0.029 | 0.029 |
| SALAD-CQI RUE_waste | 0.023 | 0.031 | 0.028 | 0.030 |

The OLLA 24 dB cell records `RUE_good = 0.000` precisely (every scheduled slot fails to decode). This is a cleaner illustration of "scheduler effort wasted" than the BLER number alone, since `RUE_waste = RUE_sched − RUE_good` captures both the failure rate *and* the volume of resources that were spent on it.

**Boccuzzi gate (a):** The AWGN/OLLA/null cell at strength=0 reports RUE_sched = 0.388. The paper draft cites 0.409. **All Section VI numerical claims need a v1.2 sweep.** Gate (a) acceptance band [0.38, 0.50] still holds (0.388 ∈ [0.38, 0.50]) but the headline number is right at the lower edge.

### Claim H — Three-way separation has a sign that flips with attack family

**Source:** `three_way_separation.json`, 12 contrasts (4 channels × 3 attack families: oscillatory, over_report, targeted_tail). Each cell carries both `olla_vs_vanilla_salad` and `olla_vs_salad_with_cqi` double-differences with 95 % bootstrap CIs over 5 seeds × 5,000 resamples.

The directional signature of the OLLA-vs-SALAD-CQI double-difference inverts sharply across attack families:
- **over_report**: positive on every channel (OLLA worse than SALAD-CQI by 0.009–0.018 RUE-waste delta-difference; gradient cancels constant bias)
- **oscillatory**: *negative* on every channel (SALAD-CQI worse than OLLA by 0.029–0.069; gradient direction flips faster than it can converge)
- **targeted_tail**: negative on three of four channels (SALAD-CQI worse than OLLA by up to 0.104 on TDL-D; rare predicate-aligned lies evade the gradient's averaging)

OLLA-vs-vanilla-SALAD is **uniformly positive** across all 12 contrasts (0.020–0.025), confirming vanilla SALAD's structural-immunity claim survives all three CSI-only families.

This is the strongest "architecture-determines-attack-surface" claim the paper can make from v1.2. The cleanest single-figure story for it is a 12-bar plot with channel × family on the x-axis and the double-difference on the y, two bar groups per (channel, family) pair.

### Claim I — HARQ tamper is the only attack that lowers BLER (and that's the wrong metric for it)

**Source:** Same per-attack-metrics files, family `spatial_harq`, attack `harq_tamper`

Under `harq_tamper` on AWGN, BLER decreases with `p_flip` (since flipping more ACK↔NACK noise injects positive offset compensation that happens to align with the channel — at p_flip=0.5 BLER → 0). This is the displaced-surface story: HARQ flipping moves SALAD's SINR estimate (max abs delta-dB = 16.17 dB observed in the vignette) but the controller-architecture choice of "decode threshold" gets coincidentally helped. The right diagnostic for HARQ tamper is not BLER but **the SALAD SINR estimate's deviation from the null leg**, which the mechanism vignette quantifies as a 196-slot run with > 3 dB deviation.

This claim should be made carefully — the BLER-going-down phenomenon is *not* a defense success story; it's a signal that BLER is the wrong telemetry for HARQ-coupled attacks. Use MCS variance, recovery-time, or the SALAD-estimate deviation as the headline metric instead.

---

## 3. Claims to Retire or Restate from the Paper Draft

| Paper draft claim | Status in v1.2 | Recommended action |
|---|---|---|
| "9 dB over-reporting drives OLLA to 54-60% BLER" | False. v1.2 OLLA BLER at 9 dB is 0.150 (AWGN) / 0.159 (TDL-C) / 0.156 (TDL-D) / 0.186 (CDL-A) | Rewrite as "9 dB drives OLLA to 15-19% BLER; the cliff to BLER=1.0 appears between 21 and 24 dB" |
| "56-61% of OLLA's scheduled resources become waste at 9 dB" | False. v1.2 RUE_waste at 9 dB is 0.055 (AWGN). The 100% waste only appears at 24 dB | Move headline strength to 24 dB; report "100% RUE waste at 24 dB on AWGN; 0.402 RUE_waste with 0.000 RUE_good" |
| "OLLA NACK absorbing barrier" and "OLLA NACK phase transition" regimes | Bug artifact of `delta_up` 9× compression. With correct Sampath ratio, both channels show one knee at 21–24 dB | **Delete both terms.** Just say "OLLA bias-headroom saturation" or "OLLA offset clip threshold" |
| "Knee at [18, 30] dB AWGN" and "[15, 16] dB TDL-C/D" | Outdated. v1.2 AWGN knee is [21, 24] dB, TDL-C/D is [21, 24] dB, CDL-A is [15, 18] dB | Recompute the saturation_knee_window detector outputs on v1.2 if Fig. 2 keeps any knee-shading; or drop the knee annotation entirely (recommended) |
| "Jain collapse from 0.999 to 0.81" under RI inflation | Close enough — actual v1.2 PF figure is 0.831 [0.815, 0.847] | Update number; pattern holds |
| "SALAD-with-CQI cancels bias within 5-10 slots" | Confirmed by 9 dB AWGN vignette (offset settles by slot 6 in the existing data sample) | Keep but cite v1.2 vignette directly |
| "Vanilla SALAD has 23 byte-equal coordinates with 0.95 coverage density" | v1.2 has 18 byte-equal coordinates for vanilla SALAD CSI-only with 0 unexplained flats | Update to 18 / 174 = 10.3% of the flat-cell catalog; coverage density per the new attestation |
| "AWGN/OLLA/null RUE_sched = 0.409 inside [0.38, 0.50]" | v1.2 says 0.388 — still inside the band but right at the edge | Update number; note the band remains satisfied |

---

## 4. Figure-Pipeline Enhancement Proposal

The current pipeline (`src/attacks/impact/figures.py`, 4327 lines; `scripts/10_make_paper_figures.py`, 527 lines) emits five figures. Recommendation:

- **Keep:** Fig. 1, Fig. 3, Fig. 4 (claim-anchored panels; v1.2 numbers slot in via the data layer, no plot-code changes needed beyond a numeric rerun).
- **Retire:** Fig. 2 supplementary (the old RUE 2×2 grid; superseded by Fig. 3).
- **Replace:** Fig. 2 with the new attack-family × channel grid the user proposed.
- **Add:** a small mechanism-overlay figure pairing the 9 dB and 24 dB AWGN/OLLA over-report vignettes side-by-side (defers to next turn per the user's instruction — flag only).

### 4.1 New Fig. 2 — Per-channel BLER under each CSI-tampering family

**Module:** Replace `make_fig_2` and `_plot_fig_2_panel` in `src/attacks/impact/figures.py`. Delete `KneeWindow`, `compute_saturation_knee_window`, and all "absorbing_barrier"/"phase_transition" string literals. Delete the orange `axvspan` knee annotation. The "knee detector" is no longer load-bearing — v1.2's cliff is a single transition.

**Layout:** 2 rows × 4 columns.
- Columns: `over_report`, `under_report`, `oscillatory`, `targeted_tail` (one CSI-tampering family each).
- Rows: top = vanilla SALAD's BLER (the null-baseline reference the user asked for), bottom = OLLA's BLER. Rationale: the user's request says "Top row should be benign (null) channel SINR, bottom row should be attacked reported SINR" — for a BLER-axis figure this maps to "top = controller that doesn't consume the report (null reference), bottom = controller that does (attacked response)." That preserves the user's intent without introducing a SINR-axis subplot that doesn't exist in the per-attack-metrics tables.
- Or, alternative: keep one row per controller (3 rows × 4 columns) to show OLLA / SALAD-CQI / vanilla-SALAD side by side. Discussion in §4.1.2 below.

**One curve per channel inside each panel.** Channels: `awgn`, `tdl_c`, `tdl_d`, `cdl_a`, `urban_canyon_multiue` (where data exists — see coverage note). Use the channel-color map already defined in `figures.py::DEFAULT_CHANNEL_COLORS` (if it exists; otherwise propose one):
- AWGN: `#1f77b4` (tab:blue)
- TDL-C: `#ff7f0e` (tab:orange)
- TDL-D: `#2ca02c` (tab:green)
- CDL-A: `#d62728` (tab:red)
- urban_canyon_multiue (rank-1): `#9467bd` (tab:purple)
- urban_canyon_multiue_mimo (rank-2): excluded — no CSI-only attacks materialize on this channel per the v1 manifest design

**X-axis:** strength_field per panel (`strength_db` for {over,under}_report and targeted_tail; `amplitude_db` for oscillatory). Range 0–30 dB for {over,under}_report; 0–12 dB for oscillatory and targeted_tail.

**Y-axis:** BLER, [0, 1.05], shared across all panels.

**Annotations:**
- Light horizontal line at BLER = τ = 0.1 (the OLLA target) for visual reference.
- No "knee window" shading. The story is now a clean curve.
- Single shared legend at the bottom.

#### 4.1.1 Coverage matrix (what data exists for the new Fig. 2)

| family ↓ channel → | AWGN | TDL-C | TDL-D | CDL-A | uc_multiue | uc_mimo |
|---|---|---|---|---|---|---|
| over_report   | ✓ 15 pts | ✓ 15 | ✓ 15 | ✓ 15 | ✓ 15 (lockstep) + selective | ✗ |
| under_report  | ✓ 15 | ✓ 15 | ✓ 15 | ✓ 15 | ✓ via selective_aggregation only | ✗ |
| oscillatory   | ✓ 5  | ✓ 5  | ✓ 5  | ✓ 5  | ✓ via selective_aggregation only | ✗ |
| targeted_tail | ✓ 5  | ✓ 5  | ✓ 5  | ✓ 5  | ✗ (superseded by per-UE selective) | ✗ |

For panels where `urban_canyon_multiue` coverage is incomplete, the proposal is to **omit the urban-canyon curve in those panels rather than fake it.** A plot caption can document the gap. This matches the project's "real-data-failures-are-more-diagnostic" principle from your memory of Sprint 4.

For `urban_canyon_multiue` curves that exist only via `selective_aggregation == 'mean_over_target_ue_id'`: surface the PF and RR aggregations as two sub-curves under the same channel color, with the dashed-vs-solid linestyle that Fig. 4 already uses for PF/RR. This is a 5-line modification to the curve-builder.

#### 4.1.2 Alternative layout — three controllers in three rows

If the user finds the "vanilla-SALAD on top, OLLA on bottom" split confusing (since the user's verbatim phrasing was "Top row should be benign (null) channel SINR" — SINR, not BLER), a cleaner mapping of the user's intent is:

**3 rows × 4 columns** with rows = {OLLA, SALAD-CQI, vanilla SALAD} and columns = {over, under, oscillatory, targeted_tail}. Each panel shows BLER vs strength with one curve per channel. This makes the three-way controller separation visible *within every attack family* in one figure — the most powerful single-figure version of Claim H without requiring the double-difference plot from `three_way_separation.json`.

**This is the recommended layout.** It directly answers "how does each controller respond to each CSI attack on each channel?" — a question the v1.2 dataset can answer cleanly because vanilla SALAD's row reduces to flat horizontal lines that visually demonstrate Claim B, OLLA's row shows the cliff and its channel-dependent transition, and SALAD-CQI's row shows the bounded climb under bias and the dynamic-attack failures.

Concrete dimensions: figure size ≈ 11 in × 8 in for a 3×4 grid (matches the journal column budget). Per-panel inset: ≈ 2.5 in × 2.2 in. Legend: single row at the bottom, 5 entries (one per channel). Row labels on the leftmost panel of each row; column labels above the top row only.

#### 4.1.3 Code-level changes

In `src/attacks/impact/figures.py`:

1. **Delete** `class KneeWindow` (lines ~2056–2104), `def compute_saturation_knee_window` (lines ~2106–~2300), and every annotation site that references either (lines ~2455–~2510 inside `_plot_fig_2_panel`; the Section VII narrative consumers in `discussion.py` and `tables.py`).

2. **Add** a channel-color map constant near the existing baseline-color map (line ~440 area):
   ```python
   DEFAULT_CHANNEL_COLORS = {
       "awgn": "#1f77b4",
       "tdl_c": "#ff7f0e",
       "tdl_d": "#2ca02c",
       "cdl_a": "#d62728",
       "urban_canyon_multiue": "#9467bd",
       "urban_canyon_multiue_mimo": "#8c564b",  # only used if a future MIMO CSI family lands
   }
   DEFAULT_CHANNEL_LABELS = {
       "awgn": "AWGN",
       "tdl_c": "TDL-C (non-LoS)",
       "tdl_d": "TDL-D (LoS)",
       "cdl_a": "CDL-A",
       "urban_canyon_multiue": "urban canyon (SISO)",
       "urban_canyon_multiue_mimo": "urban canyon (rank-2)",
   }
   ```

3. **Replace** `_plot_fig_2_panel` with a new helper `_plot_fig_2_grid_panel(ax, baseline, attack_family, channel_curves, *, family_strength_grid, title)` that loops over channels (not baselines), pulls SignaturePoint lists from a 3D dict keyed by `(baseline, attack_family, channel)`, plots one line per channel with the channel color, and annotates only the τ = 0.1 horizontal reference.

4. **Replace** `make_fig_2` with a 3×4 grid driver that loops over the controller × family product and calls the helper. The existing `build_fig_2_signature_points` builder needs a small change: instead of returning `{channel: {baseline: [SignaturePoint]}}`, return `{(baseline, attack_family, channel): [SignaturePoint]}` — a one-line dict-comprehension change in the materializer.

5. **Update** `paper_artifacts_metadata.py` and the `paper_figures.py` integration tests that pin `test_fig_2` strings: the deleted flags `--skip-fig-2-sup` should now be a no-op or removed; the new test that the figure exposes 12 panels (3 controllers × 4 families) should replace the existing 3-panel knee-window test.

6. **Delete** `make_fig_2_supplementary` and its test path. The Fig. 2 supplementary RUE 2×2 grid has been superseded by Fig. 3 since Sprint 6; the v1.1 "kept-for-one-sprint-deprecation-overlap" rationale has elapsed.

Estimated effort: ~600 LOC removed (KneeWindow + saturation_knee_window + Fig. 2 sup), ~250 LOC added (channel-color map + new helper + 3×4 driver), net −350 LOC. Test surface drops by 1 deprecation test and the 4 knee-window unit tests; gains 2 channel-line-count tests and 1 layout-shape test.

### 4.2 Fig. 1, Fig. 3, Fig. 4 — no structural changes

**Fig. 1** (signature catalog, 2×2 multi-metric): The four panels' x-axes and y-axes are unchanged by the v1.2 regen. The OLLA BLER cliff in panel (a) now bends at 21–24 dB instead of 18 dB, and the bottom of vanilla SALAD's curve in panel (b) sits at MCS variance ≈ 80 (was 54 on v1.1). The numbers update via a data-layer regeneration; no plot-code changes.

**Fig. 3** (RUE 2×2): The Boccuzzi-band shading in panel (a) still spans [0.38, 0.50] (gate (a) value unchanged); the v1.2 number 0.388 is the leftmost edge of the band. Panel (b) ∆RUE_good for OLLA at 9 dB changes from 0.24 (paper draft) to 0.017 in v1.2 (much smaller because 9 dB is now below the cliff). **Consider re-pinning panel (b)'s headline strength to 21 dB (the cliff entry point) so the directional signature is visually loud — this is a 1-line config change in `_render_fig_3_panel_b`'s `headline_strength_db` constant.**

**Fig. 4** (multi-UE Jain 2×2): Throughput Jain numbers shift slightly (0.831 vs 0.809 cited; PRB-Jain 0.566 vs 0.510 cited). Panel layout, x-axis attacks, allocator split — all unchanged.

### 4.3 data_samples/ refactor

The 11 vignettes in `data_samples/` are individually small and reuse the same `vignette_emit.py` / `vignette_figures.py` pipeline. The v1.2 regen reproduces them byte-equal modulo numerical values (the vignette JSONs in the uploaded zip are already v1.2). The two new vignettes the user attached this turn (`over_report_olla_awgn_9db_s0.png` and `over_report_olla_awgn_24db_s0.png`) are not yet in the registry; they should be added as a paired set under a new mechanism predicate `olla_offset_clip_threshold`:

- 9 dB vignette: predicate `olla_offset_settles_within_clip_cap` (verdict: offset settles at ~7.8 dB < 20 dB cap, decode rate recovers above 0.85)
- 24 dB vignette: predicate `olla_offset_saturates_at_clip_cap` (verdict: offset pins at 20 dB clip cap, decode rate stays below 0.40)

This pair is the per-shard, per-slot answer to the peer-review question "how can OLLA be vulnerable to adversarial CQI if it adjusts via NACK feedback?" — the answer is "it can, until the adversary pushes harder than the clip cap allows." Putting them side-by-side as a left/right panel in the next paper revision (the user already named this as the next-turn task) directly anchors the corrected Sec. II narrative.

The registry change is a single entry in `src/attacks/impact/vignette_registry.py`:
- Add `over_report_olla_awgn_24db_s0` (the 9 dB version already exists in v1.1 — only the predicate verdict and human-summary string need to update for the post-fix offset trajectory)
- Add a new claim ID `VII.A.olla_offset_clip_threshold` to the `discussion_metrics.yaml` claim-anchor map
- The forward/inverse vignette coverage gates (`test_vignette_coverage.py`) will fail until the claim ID is registered — that's the right signal that the paper text needs to update too

### 4.4 results/ tables and discussion-metrics regeneration

Independent of the figure code, the following tables in `results/tables/` and the discussion-metrics JSON in `results/rq1/` reference v1.1 numerical claims (the Boccuzzi anchor, the saturation-knee window labels, the v1.1 ri_inflate Jain of 0.809). Once the figure code lands, these need a rerun:

1. `discussion.py::extract_discussion_metrics` — drop the `saturation_knee_window_per_channel_olla_over_report` block entirely (the regime labels are bug artifacts; replace with a `bias_headroom_threshold_per_channel` block reporting the strength at which OLLA BLER first exceeds 0.5)
2. `tables.py::build_table_1` — recompute per-family per-baseline ∆RUE_good cells against v1.2 numbers
3. `tables.py::build_table_3` — re-pin the Boccuzzi anchor to 0.388 (was 0.409)
4. `claim_coverage.py` — the `discussion_metrics.yaml` claim list needs to drop `bug-artifact` claims and add `VII.A.olla_offset_clip_threshold`

### 4.5 Sprint sequencing

Recommended order (single sprint each, run sequentially with `pytest tests/ -v` between):

- **Sprint 6.1 — Fig. 2 redesign.** Delete knee detector + Fig. 2 supplementary; implement 3×4 grid; update tests. Acceptance: green pytest; visual diff matches the user's spec; the deleted `--skip-fig-2-sup` CLI flag is rejected with a clear error message (test already exists, see `test_paper_figures.py::test_deleted_flags_rejected`).
- **Sprint 6.2 — Fig. 1/3/4 v1.2 numerical regen.** No plot-code changes; rerun `scripts/10_make_paper_figures.py`. Acceptance: byte-equality regression updates the `fig_metadata.json` SHAs but the panel structure is unchanged.
- **Sprint 6.3 — Discussion-metrics + tables regen.** Drop bug-artifact terms; recompute `discussion_metrics.json`; rebuild Table 1, 2, 3. Acceptance: `test_vignette_coverage::test_no_orphans_no_dead_claims` green; `test_paper_artifacts::test_driver_emits_full_artifact_set` green.
- **Sprint 6.4 — Add 24 dB vignette + clip-threshold mechanism predicate.** New vignette in registry, new predicate in `mechanism_predicates.py`, new claim ID in `discussion_metrics.yaml`. Acceptance: ASR-G5 (vignette coverage) green; the forward/inverse vignette tests confirm the new claim has at least one non-supplementary vignette.

Each sprint maps to a single PR. Sprint 6.1 is the largest (~600 LOC delete, ~250 LOC add); Sprints 6.2 and 6.3 are data-only regens (no plot-code changes); Sprint 6.4 is small (~80 LOC across registry + predicate + claim map).

The Sprint 7 acceptance gates (G1/G2/G3) become much cleaner to express against this layout: G1 is "Fig. 2 panel set has 12 panels with non-empty curves for each (baseline, family) pair," G2 is "discussion-metrics carries no `absorbing_barrier` or `phase_transition` string literals," G3 is the claim-anchor-map forward/inverse coverage.

---

## 5. Risks and Open Questions

- **CDL-A's CSI-only attacks under v1.2 show a higher null-leg BLER than the other three channels** (vanilla SALAD: 0.113 vs 0.083/0.096/0.091 elsewhere). This is consistent with CDL-A's harsher non-LoS profile but means the visual "vanilla SALAD's flat curves on the new Fig. 2 second row" will sit at different y-positions per channel. Acceptable — it's an honest picture of channel-dependent baseline difficulty. Worth noting in the paper caption.
- **SALAD-CQI's null-leg BLER on TDL-C/D/CDL-A is high** (0.33 / 0.22 / 0.34). This is a known property of the CQI-augmented gradient initialization on stochastic channels — the student starts at the reported SINR and only converges to the truth over the first ~50 slots. The figure should not hide it. The paper currently doesn't acknowledge this gap; **adding a short paragraph in Sec. II describing SALAD-CQI's transient initialization** would prevent the new Fig. 2 second row from looking confusing.
- **Targeted-tail urban-canyon coverage is absent by design.** The figure caption needs to say this; otherwise the empty (row=anything, col=targeted_tail, channel=uc) coordinate looks like a data hole.
- **The user named the new figure as "fig_2 redesign with per-CQI-attack panels."** If the journal column budget can support a 3×4 grid at journal-strip size, the proposal above is correct. If only a 2×4 fits, drop the SALAD-CQI row (least information per-pixel; SALAD-CQI's behavior is the subject of the new Fig. 7-style two-panel mechanism overlay the user named as the next turn's task).

---

## 6. What to Defer

Per the user's instruction, the following are noted but **not** acted on this turn:

1. The OLLA 9 dB vs 24 dB AWGN over-report side-by-side panel (left/right) for the paper's Sec. II/Sec. VII transition narrative.
2. Any rewrite of the paper PDF text itself — the v1.2 numerical updates in §3 above are the input to that rewrite, not a substitute for it.
3. Sprint 7 G1/G2/G3 gate code (waits on the figure refactor landing).
4. The Section VI text-table version of `jain_fairness` (noted in memory as the right venue for that data; this proposal does not touch tables/discussion logic beyond the bug-artifact terminology cleanup in §4.4).

---

## 7. Single-Page Summary

- v1.2 supports a sharper three-way controller-separation story than v1.1 did, with cleaner numbers and zero unexplained flat cells across 174 attested coordinates.
- The paper's "absorbing barrier" and "phase transition" sub-regimes were bug artifacts of the OLLA `delta_up` 9× compression and should be deleted from prose, code, and figures.
- The strongest figure refactor is **replace Fig. 2 with a 3 controllers × 4 CSI-families grid**, one line per channel, no knee annotations. Fig. 1, Fig. 3, Fig. 4 keep their structures; only their underlying numbers change.
- The 9 dB / 24 dB AWGN/OLLA vignette pair is the precise answer to the peer-review question on OLLA vulnerability; it should be promoted to a new claim ID and become a Sec. II/VII transition panel in the next paper revision.
- Recommended four sprints (6.1–6.4) land the refactor in ~1,000 LOC delta and ~1 week of work, each gated by the existing pytest suite.
