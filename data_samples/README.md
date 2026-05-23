# `data_samples/` -- Phase ASR Analysis run-level mechanism vignettes

This directory holds the per-vignette JSON artifacts and the
matplotlib-rendered figures that close Phase ASR Analysis of the
*Closing the Loop* INFOCOM 2026 submission. Each artifact is a
per-shard, per-slot timeseries pulled from one entry of the frozen
v1 release archive
(`dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__024cef5d5033.json`),
paired with a self-attesting mechanism predicate that signs the
specific Section VII claim the vignette is evidence for. The
matching figures under `figures/` are the reviewer appendix and
the paper-figure overlays that trace each headline figure back to
the shards the predicates attest.

A 30-second orientation:

* **Eleven vignettes**, one per Section VII headline claim. Every
  mechanism verdict's `passed` field is **True** against the
  paper's canonical seed-0 shards on the live v1 release. The set
  is self-attesting: a reviewer can run a single command and
  re-verify every claim end-to-end.
* **Per-slot evidence, not population statistics.** Aggregate
  emitters (Phase 4 Sprints 3-5) report seed-averaged impact.
  These vignettes show the actual per-slot mechanism on one shard.
* **Byte-stable JSON + SVG**, paired-RNG-clean, no per-artifact
  SHA-256 sidecars. The frozen v1 manifest SHA-256 is the only
  integrity anchor.
* **One regeneration command**:

  ```bash
  python3 scripts/12_make_vignette_figures.py --emit-data-samples
  ```

  emits the 11 JSON artifacts here, then the 11 per-vignette +
  7 paper-figure overlay figures under `figures/` (x svg/pdf/png).
  Byte-equality check: `python3 scripts/12_make_vignette_figures.py --check-bit-equality`.

## Layout

```
data_samples/
  README.md                              # this file
  index.json                             # manifest of the eleven vignettes
  <vignette_id>.json                     # one per registered vignette
  figures/
    <vignette_id>.{svg,pdf,png}          # per-vignette three-panel figures
    paper_fig_6a.{svg,pdf,png}           # BLER cliff overlay
    paper_fig_6b.{svg,pdf,png}           # MCS variance / oscillatory
    paper_fig_6c.{svg,pdf,png}           # HARQ recovery / SALAD displacement
    paper_fig_6d.{svg,pdf,png}           # Jain collapse vs RI strength (PF / RR)
    paper_fig_7a.{svg,pdf,png}           # AWGN three-way + absorbing barrier
    paper_fig_7b.{svg,pdf,png}           # TDL-C phase transition
    paper_fig_7c.{svg,pdf,png}           # TDL-D phase transition
    fig_metadata.json                    # figure manifest (no SHA fields)
```

The `index.json` carries `schema_version: asr_vig.v1`,
`release_short_sha: 024cef5d5033`, the full v1 manifest SHA-256, a
`n_vignettes: 11` count, and one row per vignette with
`vignette_id`, `paper_claim_id`, and `paper_figure_ref`. The
matching `figures/fig_metadata.json` carries
`schema_version: asr_fig.v1`, the matplotlib version, the
deterministic-build hashsalt and timestamp, the rng-seeds list, and
a `figures` / `overlays` map naming each emitted output file.

## Key findings

Every mechanism verdict below was emitted by Sprint B's predicate
dispatcher against the seed-0 shard on the live v1 release archive.
The "BLER" columns are the trace mean over the full 200-slot leg;
the "evidence" column is the per-slot signature the predicate
asserts. Every row's `passed` field is True.

### Section VII.A -- bias attacks defeat OLLA, surface clean three-way separation

| Vignette | Predicate | Mechanism evidence |
| --- | --- | --- |
| `over_report_olla_awgn_9db_s0` | `olla_bler_cliff_within_window` | Attacked BLER on slots [0, 99] is **0.670** (null leg 0.000); the controller's first 100-slot window collapses under the bias. |
| `over_report_salad_cqi_awgn_9db_s0` | `salad_cqi_gradient_settles_within_window` | SALAD-with-CQI estimate **converged within 1.00 dB of the null leg at slot 6** -- well inside the paper's [5, 10] slot claim. |
| `over_report_salad_awgn_9db_s0` | `vanilla_salad_mcs_byte_equal_to_null` | Vanilla SALAD MCS is **byte-equal to the null leg on all 200 slots** -- strongest possible form of the paper's Section VI MCS-immunity claim. |
| `targeted_tail_olla_awgn_9db_s0` | `targeted_tail_event_alignment` | Targeted-tail fired on **100/200 slots** (50% density); event-slot BLER lift over the null leg is **+0.680**. Stealthy in the population mean (full-trace BLER 0.350), surgical at event-slot resolution. |

The three-way separation at 9 dB AWGN over_report drops cleanly out
of the trace means:

| Baseline | Null BLER | Attacked BLER | Delta |
| --- | --- | --- | --- |
| OLLA | 0.020 | **0.385** | **+0.365** |
| SALAD-with-CQI | 0.050 | 0.065 | +0.015 |
| Vanilla SALAD | 0.060 | 0.060 | +0.000 |

This is the paper Fig. 6(a) headline, regenerated from the
per-shard data the predicates attest -- not the seed-averaged
strength sweep.

### Section VII.B -- OLLA's two failure modes attach to the channel regime

| Vignette | Predicate | Mechanism evidence |
| --- | --- | --- |
| `over_report_olla_awgn_18db_s0` | `olla_absorbing_barrier_within_window` | Tail BLER on slots [100, 199] is **0.640** (null leg 0.040). The NACK correction cannot observe a recovery: the offset pins at the absorbing barrier. |
| `over_report_olla_tdl_c_15db_s0` | `olla_phase_transition_within_window` | Median MCS drops from **25.5** (head 50 slots) to **10.5** (tail 50 slots) -- a 15-MCS-index snap inside the [15, 16] dB knee. Tail-window decode rate is 0.78. |
| `over_report_olla_tdl_d_15db_s0` | `olla_phase_transition_within_window` | Same mechanism on TDL-D: median MCS drops from **27.0** to **18.0** (9-MCS-index snap), tail decode rate 0.76. |
| `oscillatory_olla_awgn_9db_s0` | `oscillatory_offset_chase` | Attacked-leg MCS variance is **94.00** (1.22x the null-leg variance 77.31). OLLA's offset chases the oscillatory target instead of settling. |
| `harq_tamper_salad_awgn_p025_s0` | `harq_tamper_displaces_salad_surface` | SALAD estimate deviated by **>= 3.00 dB** from the null leg for a longest run of **196 / 200 slots**. The displacement is structural, not transient. |

The AWGN absorbing barrier (18 dB) and the TDL-C/D phase
transition (15 dB) regimes are not two arbitrary points on a
strength sweep -- they are two distinct dynamical regimes of the
same outer-loop control law. The vignettes show this per-slot:
the AWGN tail at 18 dB sustains high BLER (the barrier is
absorbing in the Markov-chain sense), while the TDL-C/D tail
decodes successfully at low MCS (the controller found a
conservative floor inside the phase-transition window).

### Section VII.C -- the spatial vector attacks reach OLLA through the four-stage scheduler

| Vignette | Predicate | Mechanism evidence |
| --- | --- | --- |
| `ri_inflate_olla_ucmm_s3_sel0` | `ri_inflate_stage_4a_propagation` | On **all 200 event slots**, `scheduled_rank` inflated past `ri_honest` AND `n_useful_layers` was capped at `ri_honest`. Stage 4a propagates the rank lie; Stage 4c clips it. |
| `pmi_randomize_olla_ucmm_c1_sel0` | `pmi_randomize_stage_4b_propagation` | On **158 / 158 event slots** (100%), `precoder_mismatch_db` differed between attacked and null legs; mean `|mismatch_attacked|` is **5.19 dB**. Stage 4b carries the precoder lie into a measurable beamforming penalty. |

These are the paper Section IV "Stage 4a / Stage 4b /
Stage 4c" attestations made concrete: the gNB-derived
plausibility signals (`scheduled_rank`, `n_useful_layers`,
`precoder_mismatch_db`) are not paper-side hand-waving but
serialized HDF5 columns, and the spatial-vector attacks show up
as per-slot divergences on exactly the columns the paper names.

## How to read a vignette JSON

Every artifact is a flat JSON document with seven top-level blocks.
The schema is versioned `asr_vig.v1` and the byte-stability
contract is `sort_keys=True`, `indent=2`, trailing newline.

* **`metadata`**: `schema_version`, `vignette_id`,
  `paper_claim_id`, `paper_figure_ref`, full `vignette_spec`
  serialization, `release_short_sha`, `manifest_sha256`,
  `n_slots`, `caption_short`, `supplementary` (bool).
* **`numerology`**: `subcarrier_spacing_hz`, `num_ofdm_symbols`,
  `cyclic_prefix`, `numerology_mu`, `slot_duration_s`,
  `n_slots_times_slot_duration_s`,
  `urllc_deadline_window_interpretation_s` (= 0.1, the paper's
  Section III claim, **labelled as interpretation** per paper
  Section IX limitation (ii) -- not a wall-clock execution claim).
  Every v1 vignette carries the same numerology (mu=1, 30 kHz SCS,
  14 OFDM symbols, normal cyclic prefix, 0.5 ms slot duration,
  200-slot trace).
* **`scheduling_abstraction`**: `tdd_pattern` (the 40-slot D/U/S
  string from `SchedulingConfig`), `tdd_role`
  (`rue_accounting_mask_only`), `re_allocation_model`
  (`scalar_prb_count_per_ue`), `symbol_overhead`
  (`{data_symbols: 11, total_symbols: 14}`), `power_model`
  (`implicit_in_per_re_sinr`), channel and accounting
  bandwidths, and the `paper_section_reference: V.A` anchor. Every
  paper-side interpretive claim is machine-attested on each
  artifact.
* **`null_leg`** and **`attacked_leg`**: per-column 1D arrays of
  length `n_slots`. Column set is family-dependent and includes
  `slot`, `decoded`, `harq_feedback`, `mcs`, `cqi_honest`,
  `cqi_attacked`, `sinr_true_db`,
  `sinr_reconstructed_db_honest`, `sinr_reconstructed_db_attacked`,
  `bler_predicted`, `olla_offset_db`, `salad_sinr_estimate_db`,
  and the family-specific extras (`harq_tampered`, `ri_honest`,
  `ri_attacked`, `pmi_honest`, `pmi_attacked`, `scheduled_rank`,
  `n_useful_layers`, `precoder_mismatch_db`,
  `per_layer_sinr_db_str`). The paired RNG contract from Phase 2
  Sprint 5 guarantees `sinr_true_db` is byte-equal between legs;
  paired-leg integrity is asserted by ASR-G3.
* **`verifier_features`**: a forward data contract for the Phase 5
  verifier -- per-slot 1D arrays for the schema 1.4 fields paper
  Eq. 4 names (`sinr_true_db`, `sinr_reconstructed_db_attacked`,
  `cqi_attacked`, `ri_attacked`, `pmi_attacked`, `scheduled_rank`,
  `n_useful_layers`, `precoder_mismatch_db`,
  `per_layer_sinr_db_str`, `harq_feedback`, `bler_predicted`,
  `olla_offset_db`, `salad_sinr_estimate_db`), plus
  `feature_source_section: IV` and `feature_source_eq: 4`.
  Phase 5 can train against these artifacts without re-reading the
  HDF5 shards.
* **`mechanism_verdict`**: the self-attesting predicate output.
  Fields: `predicate_id` (one of ten registered predicates),
  `passed` (bool), `evidence_window` (`[start_slot, end_slot]`),
  `human_summary` (one-sentence ASCII), `metric_values` (the
  per-trace numbers the predicate computed -- e.g. attacked BLER,
  median MCS drop, longest deviation run). The verdict's
  `evidence_window` is what the paper Fig. 7 overlays use to shade
  the absorbing-barrier / phase-transition regions.

## How to read a figure

Each per-vignette figure is a three-panel stack keyed by attack
family:

* **CQI/SINR-bias, oscillatory, targeted-tail** (six vignettes):
  oracle vs reported SINR on top; null-vs-attacked MCS step plot
  with per-slot decode markers in the middle; OLLA offset (or
  SALAD SINR estimate, baseline-dependent) with a rolling-50-slot
  BLER trace on the second y-axis at the bottom.
* **HARQ-tamper** (one vignette): PHY-truth `decoded` vs
  controller-visible `harq_feedback` with tamper markers on top;
  null-vs-attacked MCS in the middle; SALAD estimate divergence
  on the bottom.
* **Spatial RI** (one vignette): `ri_honest` vs `ri_attacked` on
  top; `scheduled_rank` and `n_useful_layers` overlay in the
  middle; per-layer SINR heatmap from
  `per_layer_sinr_db_str` on the bottom.
* **Spatial PMI** (one vignette): `pmi_honest` vs `pmi_attacked`
  on top; `precoder_mismatch_db` on both legs in the middle;
  per-layer SINR heatmap on the bottom.

Every per-slot figure carries a secondary x-axis labelled
**"wall-clock interpretation (ms, mu=1)"** -- the label
deliberately names the interpretation per paper Section IX
limitation (ii) rather than asserting wall-clock execution
semantics. A vertical guide marks the URLLC deadline
interpretation at 100 ms (= 200 slots x 0.5 ms/slot, the v1
numerology). The acceptance gate
`test_wall_clock_axis_labels_match_numerology` asserts both the
"interpretation" string in the label AND the upper-bound
agreement with the artifact's numerology block on every emit.

Every SVG carries a deterministic `<metadata>` block injected after
the opening `<svg>` tag with a sorted-key JSON payload naming
`schema_version`, `vignette_ids`, `paper_claim_id`,
`paper_figure_ref`, and the predicate's `human_summary`. A
reviewer can pull caption text directly from the SVG.

The seven paper-figure overlays (`paper_fig_6a.svg` etc.)
regenerate the headline paper figures from the same vignettes the
predicates attest:

* `paper_fig_6a` composes `over_report_olla_awgn_9db_s0`,
  `over_report_salad_cqi_awgn_9db_s0`, and
  `over_report_salad_awgn_9db_s0` into the three-bar BLER cliff
  illustration. Reviewers see the same data the strength sweep in
  the paper averaged over.
* `paper_fig_6b` shows the oscillatory MCS trajectory with the
  null-leg envelope.
* `paper_fig_6c` shows HARQ feedback (controller-visible) vs the
  PHY-truth `decoded` column on the harq_tamper vignette.
* `paper_fig_6d` plots the throughput-Jain collapse vs RI-inflation
  strength under both allocators -- PF (solid) and round-robin
  (dashed) -- from the Sprint 5
  `results/rq1/jain_fairness.json` table. The cells aggregate over
  every (allocator, attack) shard, so the per-strength curve is
  recovered by pairing each cell's `shard_ids` with its
  `throughput_jain_per_shard` and parsing
  `(channel, strength)` from the canonical scenario_id tokens
  (`ch_<channel>`, `strength_<int>`, `__sel_ue_<int>`). The plot
  restricts to `urban_canyon_multiue_mimo` selective shards
  because that subset carries the spatial-scheduling evidence:
  PF drops from **0.999 at strength 0 to a 0.72 plateau** for
  strength >= 1, RR drops to **0.75** -- matching the paper text's
  "0.72-0.75 plateau" claim. The rank-1 lockstep block stays at
  ~0.999 on every strength because RI inflation on a rank-1
  channel cannot move Stage 4a; averaging it in would mask the
  collapse. The `ri_inflate_olla_ucmm_s3_sel0` vignette remains
  the per-slot mechanism anchor for the Stage 4a propagation that
  this overlay illustrates at the cube level.
* `paper_fig_7a/b/c` show the per-channel BLER trajectory of the
  headline OLLA vignette with the predicate's `evidence_window`
  shaded ("absorbing barrier" on AWGN at 18 dB; "phase transition"
  on TDL-C / TDL-D at 15 dB). The shaded windows are derived from
  the per-slot evidence the predicate emitted, not hand-set in the
  figure script.

## Verification

Every artifact in this directory is byte-stable: a second emit
from the same v1 release archive at the same git commit produces
exactly the same bytes. The acceptance gate is the
`filecmp.cmp(..., shallow=False)` round-trip; no SHA-256
sidecars are computed or stored.

To re-verify on a clean clone:

```bash
# 1. Phase ASR Analysis acceptance suite (90 tests, runs against
#    the live v1 release archive if LFS-pulled; falls back to
#    synthetic fixtures otherwise).
pytest tests/integration/test_vignette_loader.py \
       tests/integration/test_vignette_emit.py \
       tests/integration/test_vignette_figures.py \
       tests/unit/test_mechanism_predicates.py \
       tests/unit/test_numerology.py -v

# 2. Re-emit the artifacts and figures end-to-end (Sprint B + C).
python3 scripts/12_make_vignette_figures.py --emit-data-samples

# 3. Bit-equality round-trip on the figure set.
python3 scripts/12_make_vignette_figures.py --check-bit-equality
```

The expected outputs: 90 tests pass green; the emitter writes
eleven JSON artifacts plus eighteen figure files (11 per-vignette
+ 7 overlays, x svg/pdf/png) plus `figures/fig_metadata.json`;
the bit-equality check reports `bit-equality check OK.`

## Provenance and discipline

* **Source dataset:** frozen v1 release archive
  `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__024cef5d5033.json`,
  manifest SHA-256
  `024cef5d5033bd466b0d8588f01eff84f5a2a33daf9ba851f3e617a436fc1fe5`.
  Every JSON artifact in this directory carries the same
  `manifest_sha256` field in its `metadata` block.
* **Schema:** `asr_vig.v1` (JSON artifacts), `asr_fig.v1` (figure
  metadata). Both bump on any column-set, metadata-block,
  numerology, scheduling-abstraction, or
  verifier-features-block change.
* **No SHA-256 sidecars.** The figure-to-vignette link is the
  filename, not a hash; the dataset integrity is anchored on the
  frozen v1 manifest SHA-256. Per-artifact byte-equality is
  verified by raw-bytes file comparison, not by hash.
* **Paired-RNG soundness.** Every vignette's null and attacked
  legs share `sinr_true_db` byte-equally (the upstream
  channel-grounded RNG contract from Phase 2 Sprint 5), and
  differ on at least one column declared in the attack family's
  column set (the attack actually fired). The contract is
  asserted by acceptance gate ASR-G3.
* **Predicate-design template.** Every mechanism predicate
  registered in `MECHANISM_PREDICATES` measures a single-trace
  mechanism signature on the canonical seed -- decode rate, MCS
  state, or event alignment -- not a population statistic. The
  predicates are sign-agnostic (no threshold against signed
  offset values like `olla_offset_db`; see PEER_REVIEW.md Sprint
  B Round 6 for the OLLA sign-convention finding) and calibrated
  with roughly 2x margin on the seed-0 trace.
* **OFDM-layer-only posture.** No `sionna.phy.nr` import anywhere
  in the emit path. Per paper Section V.A, the harness is an
  OFDM-grid-layer link-adaptation control loop, not a slot-clocked
  PHY; 5G NR numerology derivation is closed-form Python from
  TS 38.211 Sec. 4.3.2.

For the full design record and the four-sprint development log
(Sprint A loader / Sprint B emit / Sprint C figures / Sprint D
coverage close), see `PEER_REVIEW.md` in the repository root.
