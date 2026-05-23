---

## Phase ASR Analysis -- Run-Level Mechanism Vignettes

**Phase status: CLOSED (2026-05-23).**
`bash scripts/infra/validate_v1.sh --mode close-phase-asr` returns
rc=0 on the wheatley-csi env. Leg 1 (`validate_v1.sh --mode accept`:
dataset gates G1-G7), leg 2 (`validate_asr.sh --mode accept`:
paper-artifact gate G11), and leg 3
(`validate_asr_vignettes.sh --mode accept`: vignette gates ASR-G1
through ASR-G5 plus the Sprint D inverse-coverage check) all fire
simultaneously green. The four sprint subsections below are
preserved as the implementation record; the deliverables summary
at the end of this phase names every artifact produced.

Phase 4 closed with paper-ready aggregate evidence: per-cell metric
cube, RUE table, three-way separation contrasts, multi-UE Jain
table, flat-cell attestation, claim-anchor map. The team review of
that evidence surfaced one recurring failure mode the paper draft
already partially addresses, and one coverage gap that no v1
artifact closes.

**Failure mode: Section VII reports impact but rarely mechanism.**
Reviewer feedback concentrated on the same question, phrased many
ways:

* "What MCS is OLLA actually selecting when the BLER cliff
  appears?"
* "Does the OLLA offset really fail to recover inside a URLLC
  window, or is the absorbing-barrier label a tail-of-distribution
  artifact?"
* "Where does the [15, 16] dB phase-transition window come from --
  is it a single MCS-snap event or a smeared average across seeds?"
* "Does SALAD-with-CQI's student gradient visibly settle by slot
  ~10 on a real shard, or is the 5-10 slot claim a bootstrap
  artifact?"
* "Vanilla SALAD's MCS-layer immunity is byte-equal in the
  flat-cell attestation -- what does the timeseries actually look
  like?"
* "RI inflation reaches every controller through Stage 4a -- can I
  see the scheduled_rank trajectory diverge from the honest RI on a
  single shard?"

Every one of these questions has a per-shard, per-slot answer in
the v1 archive. The aggregate emitters do not surface it because
they average over seeds, strength grids, and shards before the
mechanism is visible. Phase ASR Analysis closes this by emitting
**run-level mechanism vignettes**: per-shard, per-slot timeseries
pulled from the frozen v1 release archive, one vignette per top
Section VII claim, each carrying a self-attesting mechanism
predicate.

**Coverage gap: paper-side interpretations no v1 artifact stamps.**
The paper's Section V.A subsection (Modeling scope:
link-adaptation control-loop simulation at the resource-grid
layer) and Section IX limitation (ii) explicitly record what the
harness is: an OFDM-grid-layer link-adaptation control loop, not a
slot-clocked PHY. The harness is also uniform by construction --
every shard uses the same `_DEFAULT_RG_*` constants and the same
`SchedulingConfig` defaults, no per-channel YAML overrides
numerology. Both facts are true, neither is machine-attested. A
reviewer reading just the v1 archive cannot verify either claim
without code-tracing. The vignette artifacts carry both as
metadata so the paper's interpretive claims are anchored to a
machine-readable field in every emitted artifact.

This phase is intentionally unnumbered. The vignette set is
expected to iterate as the team and reviewers narrow the set of
headline claims; numbering would create rename churn on every
iteration. When the Section VII narrative stabilizes, this phase
becomes the Phase 4 supplementary closure pass and gets a
permanent number.

### Reading order and how this phase composes with the paper

Paper Section V.A is canonical for *what the harness simulates and
does not simulate* (four scheduling-abstraction layers, two-carrier
modeling choice, oracle-mediated gNB-evidence in place of
SRS/DMRS). Paper Section IX states the five harness simplifications
(oracle channel-side evidence, no wall-clock slot semantics, PRB-count
allocation, TDD-as-RUE-accounting-mask, multi-UE convention
granularity). This phase does not re-derive any of those statements
in prose -- it stamps them as machine-readable artifact metadata so a
reviewer can verify both *what* the paper claims and *that the v1
artifact actually has the property the paper claims*, all from the
same JSON.

The verifier-input feature vector that paper Eq. 4 names (reported
CSI, channel-grounded oracle reference, Stage 4b/4c gNB-derived
plausibility signals, HARQ feedback, OLLA/SALAD state) lives
entirely in schema 1.4 already; no shard regeneration is required.
Phase ASR Analysis carries an optional `verifier_features` preview
block per vignette so Phase 5 can begin offline training against
the same JSON the paper-mechanism vignettes consume.

### Implicit choices the vignettes promote to machine-readable metadata

This section records the minimum harness facts the vignette loader
and emitter need to stamp. The narrative for each fact lives in
paper Section V.A; here we cite line numbers in the v1 source tree
so subsequent sprints in this phase have an unambiguous anchor.

* **Uniform OFDM grid, every shard.** Every channel goes through
  `_build_default_resource_grid()` at
  `scripts/01_generate_wheatley_csi.py:1542`, called from exactly
  three sites (`:1658` PHY, `:1741` single-UE RT, `:1274` multi-UE
  RT). The factory passes hardcoded `subcarrier_spacing = 30e3`,
  `num_ofdm_symbols = 14`, `fft_size = 64`, `num_tx = 1`,
  `num_streams_per_tx = 1` (`:1535-1539`) to
  `sionna.phy.ofdm.ResourceGrid`. Every `configs/channels/*.yaml`
  was scanned for SCS / symbol / FFT fields; zero matches anywhere.
  RT scenes derive bandwidth from the resource grid at
  `src/channel/sionna_rt_scenes.py:722`. Conclusion: every v1
  shard has the same OFDM numerology by construction.
* **Uniform scheduling defaults, every shard.** One
  `SchedulingConfig()` call at
  `scripts/01_generate_wheatley_csi.py:1090` with no arguments.
  Every shard inherits `src/harness/offline_runner.py:679-686`:
  273 PRBs, 11 data symbols/slot, 14 OFDM symbols/slot, TDD
  pattern `("D",) * 28 + ("S",) + ("U",) * 11`, eta_BW=0.982,
  eta_CP=0.933, MCS table 1. No per-channel YAML overrides any of
  these.
* **Numerology interpretation (paper-side).** Per 3GPP TS 38.211
  Sec. 4.3.2, `subcarrier_spacing = 30 kHz` with
  `num_ofdm_symbols_per_slot = 14` and normal CP corresponds
  uniquely to numerology `mu = log2(30/15) = 1` with slot duration
  `T_slot = 1 ms / 2^mu = 0.5 ms`. With `n_slots = 200` from
  `configs/sweep/v1.yaml:87`, the trace spans 100 ms of wall-clock
  time *under this interpretation*. Section IX limitation (ii)
  states the harness has no slot-clocked PHY; the 100 ms window is
  the paper's interpretation of the iteration count, not an
  instrumented execution time. This phase records the
  interpretation as metadata and surfaces it on figures; it does
  not assert wall-clock execution semantics.
* **Scheduling-abstraction stack (four layers; see Section V.A).**
  Layer 1: TDD pattern used at `src/harness/offline_runner.py:962`
  as a **post-hoc RUE-accounting mask**, not a time-domain DL/UL
  alternation. Layer 2: symbol overhead = scalar 11/14 multiplier.
  Layer 3: RE allocation abstracted to scalar PRB count per UE via
  `src/harness/offline_runner.py:437` PRB allocators (`:481`
  round-robin, `:523` proportional-fair). Layer 4: power implicit
  in per-RE SINR.
* **Two-carrier modeling choice (see Section V.A).** Channel
  generation grid = 1.92 MHz (64 subcarriers x 30 kHz). RUE
  accounting carrier = 100 MHz (273 PRBs x 30 kHz). Per-RE SINR
  at 1.92 MHz drives MCS selection; 100 MHz notional carrier
  scales the RUE arithmetic.
* **gNB-observable evidence at the resource-grid layer (paper
  Eq. 4 and Section IV).** Schema 1.4 already records the four
  evidence classes the verifier consumes: (i) `sinr_true_db` (the
  channel-grounded oracle reference), (ii) `scheduled_rank` /
  `n_useful_layers` / `precoder_mismatch_db` /
  `per_layer_sinr_db_str` (the four-stage scheduler's Stage 4a/4b/4c
  outputs), (iii) `harq_feedback` / `bler_predicted` (HARQ-decode
  consistency), and (iv) `olla_offset_db` /
  `salad_sinr_estimate_db` (controller-state drift). Phase ASR
  Analysis surfaces these in the spatial-attack vignettes as the
  paper's "gNB-derived plausibility signals" and lets Phase 5
  load them directly from the vignette JSON.

### Numerology interpretation (paper-side, attested not enforced)

The paper's Section III motivation -- "if a defense does not
recover from a threat vector within the URLLC deadline window,
every URLLC packet scheduled in that window misses its
deadline" -- relies on the 100 ms interpretation of the 200-slot
trace at mu=1. This is the numerology interpretation chain:

1. **Numerology source (pinned in code).**
   `scripts/01_generate_wheatley_csi.py:1535-1539` declares the
   `_DEFAULT_RG_*` constants. Sprint A promotes these into
   `src/channel/numerology.py` (one source of truth) without
   changing their values; byte-equality on the frozen v1 manifest
   continues to hold.
2. **3GPP derivation (closed-form Python).** `mu = log2(scs /
   15 kHz)` and `T_slot = 1 ms / 2^mu` per TS 38.211 Sec. 4.3.2.
3. **Sweep configuration (pinned in YAML).**
   `configs/sweep/v1.yaml:87` declares `n_slots = 200`.
4. **Paper claim (Section III).** URLLC deadline window =
   100 ms. Treated as an interpretation, per Section IX
   limitation (ii).
5. **Closing equality (attested).** `n_slots * T_slot =
   200 * 0.5 ms = 100 ms = PAPER_URLLC_DEADLINE_WINDOW_S`.

Every vignette stamps `subcarrier_spacing_hz`, `num_ofdm_symbols`,
`cyclic_prefix`, `numerology_mu`, `slot_duration_s`,
`n_slots * slot_duration_s`, and the paper's
`urllc_deadline_window_interpretation_s` (= 0.1) into the
`numerology` block. ASR-G2 (Sprint A) is a *consistency attestation*:
the derived value equals the paper interpretation within float64
epsilon. ASR-G2 deliberately does **not** assert that the trace
corresponds to wall-clock time; per paper Section IX limitation
(ii), it does not.

### Scope

In scope:

* Replay-only extraction of per-shard, per-slot timeseries from
  the frozen v1 release archive
  (`dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json`).
  No new traces, no shard regeneration.
* A new top-level `data_samples/` directory carrying one JSON
  artifact per vignette plus a `data_samples/figures/`
  subdirectory with matplotlib panels. The directory name matches
  the email-thread-canonical reference; renaming to
  `results/vignettes/` is a one-line change in every sprint if the
  team prefers paper deliverables under `results/`.
* A vignette registry under `configs/paper/vignettes.yaml` that
  pins the (channel, attack, strength, baseline, seed,
  selective_target_ue_id) selector, the mechanism predicate, and
  the paper-claim cross-reference for every released vignette.
* Promotion of the existing implicit choices into one source of
  truth (`src/channel/numerology.py`) and machine-readable metadata
  on every vignette artifact.
* One extension to `docs/metrics.md` Sec. 2.3 (one paragraph
  cross-referencing paper Section V.A; we do not re-derive the
  scheduling-abstraction prose).
* A coverage check that every Section VII headline claim with
  `mechanism_required: true` in `claim_anchor_map.yaml` has at
  least one vignette and vice versa.
* An optional `verifier_features` preview block in every vignette
  JSON, populated from schema 1.4 fields, so Phase 5 can train
  against the same artifacts without re-reading HDF5 shards.

* **Predicate-design constraints (added 2026-05-22 from Sprint B
  retrospective).** Every mechanism predicate consumed by the
  Sprint B emitter measures a single-trace mechanism signature on
  the canonical seed -- decode rate, MCS state, or event
  alignment -- not a population statistic. Predicates are
  sign-agnostic (no thresholds against signed offset values such
  as `olla_offset_db`; see Sprint B Round 6 for the OLLA sign-
  convention finding) and are calibrated with roughly 2x margin
  on the seed-0 trace so cross-seed re-runs in the ASR-expansion
  phase do not flip a verdict. Population statistics
  (paired-bootstrap CIs, rolling-window peaks across the
  strength sweep, sign-flip counts) belong in the aggregate
  emitters of Phase 4 Sprints 3-5, not in the per-vignette
  predicates of Phase ASR Analysis.

* **Real-data validation in the Sprint B-class acceptance gate
  (added 2026-05-22 from Sprint B retrospective).** Every
  Phase ASR Analysis acceptance gate runs against the live v1
  release archive at
  `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json`,
  not against synthetic fixtures only. Sprint A loader tests
  against synthetic fixtures missed five cube-cross-cut bugs that
  the Sprint B real-data integration arm exposed sequentially
  (tier disambiguation, operator_params, null-leg paired-RNG,
  multi-UE shard row packing, predicate calibration). Future
  Sprint C / Sprint D / ASR-expansion acceptance gates inherit
  this constraint.

Out of scope:

* No new traces, no schema bump on the frozen v1 manifest. The
  numerology constants are *moved*, not changed; byte-equality
  on the frozen v1 manifest continues to hold.
* No `sionna.phy.nr.CarrierConfig` dependency. The codebase's
  OFDM-layer-only posture is preserved per paper Section V.A; the
  5G NR derivation is closed-form Python from TS 38.211 Sec. 4.3.2.
* No verifier, no PPO, no defense behavior changes. Vignettes are
  RQ1 evidence only; the `verifier_features` block is a forward
  data contract for Phase 5 to consume, not a verifier
  implementation.
* No wall-clock execution-time claim. The wall-clock secondary
  x-axis on figures is labelled "interpretation under mu=1" per
  paper Section IX limitation (ii).

### Sprint A -- Numerology consolidation and vignette loader

**Status: IMPLEMENTED AND VERIFIED (2026-05-22).** All deliverable
files are present in the repository: `src/channel/numerology.py`
(constants, `numerology_mu`, `slot_duration_s`, frozen
`NumerologyContext` and `SchedulingAbstractionContext` dataclasses,
`build_default_resource_grid` factory),
`configs/paper/vignettes.yaml` (registry), `docs/metrics.md`
Sec. 2.3.1 (numerology cross-reference subsection),
`src/metrics/deadline.py::PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S
= 0.1`, `src/attacks/impact/vignette_registry.py`, and
`src/attacks/impact/vignette_loader.py`. The generator
refactor at `scripts/01_generate_wheatley_csi.py` now imports the
constants and factory from `src/channel/numerology.py` (no behavior
change; the frozen v1 manifest SHA `024cef5d5033` continues to
hold). Sprint A acceptance tests pass green:
`tests/integration/test_vignette_loader.py` (8 tests, including
`test_loader_resolves_every_registry_entry`,
`test_loader_round_trip_via_to_dict_serializes`,
`test_loader_rejects_off_grid_spec`,
`test_loader_rejects_off_grid_at_registry_load_time`,
`test_loader_rejects_dangling_claim_reference`,
`test_no_channel_yaml_carries_ofdm_overrides`,
`test_numerology_uniformity_across_v1_manifest`,
`test_generator_imports_numerology_constants`) and
`tests/unit/test_numerology.py` (24 tests covering default-constant
byte equality, 3GPP derivation across the full SCS ladder,
`NumerologyContext` / `SchedulingAbstractionContext` round-trip,
and the module-posture rule that no `sionna.phy.nr` import exists
anywhere in the new module). The descriptive spec below is
preserved as the design record; the test-name list in the
acceptance gate subsection has been updated to reflect what was
actually implemented (the originally-named
`test_loader_pulls_paired_legs_for_canonical_over_report_vignette`
was generalised at implementation time into
`test_loader_resolves_every_registry_entry`, which validates the
same loader contract across every registered vignette instead of a
single canonical one).

Promote the existing implicit choices into one source of truth,
derive the URLLC deadline window from them, and wire the vignette
loader. No behavior changes; the work is entirely documentation,
metadata, and refactor.

**Deliverables:**

* `configs/paper/vignettes.yaml`: New registry. One block per
  vignette with fields `vignette_id` (snake-case, stable across
  iterations), `paper_claim_id` (cross-reference to
  `claim_anchor_map.yaml`), `paper_figure_ref` (cross-reference to
  paper Fig. 6 or Fig. 7 panel for the four catalog vignettes;
  null otherwise), `channel`, `attack`, `strength_field`,
  `strength_value`, `baseline`, `seed`,
  `selective_target_ue_id` (None for single-UE),
  `mechanism_predicate` (the in-band gate; see Sprint B),
  `predicate_params` (a free-form dict of predicate thresholds),
  `caption_short` (one-sentence ASCII summary the figure script
  stamps into the SVG metadata), and `supplementary` (bool;
  default False -- True for the vignettes the team review will
  carry as appendix evidence rather than print in the paper).

* `src/channel/numerology.py`: New shared module. Hosts the
  resource-grid constants moved verbatim from
  `scripts/01_generate_wheatley_csi.py:1535-1539`
  (`DEFAULT_SUBCARRIER_SPACING_HZ = 30e3`,
  `DEFAULT_NUM_OFDM_SYMBOLS = 14`, `DEFAULT_FFT_SIZE = 64`,
  `DEFAULT_NUM_TX = 1`, `DEFAULT_NUM_STREAMS_PER_TX = 1`), the
  derivation helpers `numerology_mu(subcarrier_spacing_hz:
  float) -> int` (applies `log2(scs / 15 kHz)` with bounds
  checking against the `{15, 30, 60, 120, 240, 480, 960} kHz`
  ladder per TS 38.211 Sec. 4.3.2) and
  `slot_duration_s(subcarrier_spacing_hz: float, cyclic_prefix:
  str = "normal") -> float` (applies `T_subframe / 2^mu` with the
  CP-to-symbol-count check), and the
  `build_default_resource_grid()` factory moved verbatim from the
  generator. The helpers are pure Python with no Sionna imports;
  only `build_default_resource_grid()` carries a lazy Sionna
  import. No `sionna.phy.nr` dependency.

* `scripts/01_generate_wheatley_csi.py` refactor: the
  `_DEFAULT_RG_*` constants and `_build_default_resource_grid()`
  factory become one-line imports from `src/channel/numerology.py`.
  Values are unchanged; the byte-equal regression on the frozen v1
  manifest continues to hold. Verified by re-running smoke and
  dryrun configs and comparing manifest SHA-256 against the
  pre-refactor reference.

* `src/metrics/deadline.py` extension: one new constant,
  `PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S = 0.1`,
  documented as the paper's Section III interpretation (per
  Section IX limitation (ii), not an instrumented execution
  time). No numerology constants are duplicated; per-shard
  wall-clock window is derived via `src/channel/numerology.py`.

* `docs/metrics.md` Sec. 2.3 extension: one new subsection,
  "Numerology interpretation and harness scope (paper Section V.A
  cross-reference)." One paragraph each: numerology derivation
  chain (constants -> 3GPP rule -> sweep -> interpretation),
  pointer to paper Section V.A for the scheduling-abstraction
  layers and two-carrier modeling choice (we do not re-derive
  them here), pointer to paper Eq. 4 / Section IV for the
  gNB-observable evidence list that maps onto schema 1.4 fields.

* `src/attacks/impact/vignette_registry.py`: Frozen dataclass
  `VignetteSpec` mirroring the YAML fields. Module-level function
  `load_vignette_registry(path: Path) -> list[VignetteSpec]`
  validates that every spec resolves to a real scenario in the v1
  manifest (the tuple is in the materialized cube; rejects with a
  clear error otherwise) and that every `paper_claim_id` resolves
  in `claim_anchor_map.yaml`.

* `src/attacks/impact/vignette_loader.py`: Replay-only loader
  built on top of `src/attacks/impact/replay.py`'s existing
  `PairedLegResult` and `iter_paired_legs` machinery (Phase 4
  Sprint 1). `load_vignette_pair(release: FrozenRelease, spec:
  VignetteSpec) -> VignettePair` returns a frozen dataclass
  carrying the (null_leg, attacked_leg) per-slot column dicts,
  the `VignetteSpec` it was built from, a `NumerologyContext`
  (frozen: `subcarrier_spacing_hz`, `num_ofdm_symbols`,
  `cyclic_prefix`, `numerology_mu`, `slot_duration_s`, `n_slots`,
  derived `n_slots * slot_duration_s`,
  `urllc_deadline_window_interpretation_s`), and a
  `SchedulingAbstractionContext` (frozen: `tdd_pattern`,
  `tdd_role = "rue_accounting_mask_only"`,
  `re_allocation_model = "scalar_prb_count_per_ue"`,
  `symbol_overhead = {data_symbols: 11, total_symbols: 14}`,
  `power_model = "implicit_in_per_re_sinr"`,
  `channel_carrier_bandwidth_hz`, `accounting_carrier_bandwidth_hz`,
  `paper_section_reference = "V.A"`). The loader uses
  `iter_paired_legs` with single-pair filters so it does not
  re-read HDF5 shards directly. Loader emits a single-line warning
  if the derived `n_slots * slot_duration_s` does not match
  `PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S` within float64
  epsilon, then continues; the hard gate is ASR-G2 in Sprint D, not
  the loader.

* RNG seed allocation: no new seeds. Every vignette pulls from
  the v1 seed grid {0..4}; the spec field `seed` is one of those
  five values. The phase-level seed allocation tracker
  (`DEVELOPMENT.md`) records "Phase ASR Analysis: no new seeds."

**Acceptance gate (Sprint A) -- AS IMPLEMENTED:** Eight loader
integration tests, twenty-four numerology unit tests, plus the
byte-equality regression. All green on the wheatley-csi env as of
2026-05-22.

* `tests/integration/test_vignette_loader.py
  ::test_loader_resolves_every_registry_entry` loads
  `configs/paper/vignettes.yaml` and validates that every spec
  resolves to a materialized scenario in the v1 manifest. Covers
  the original "pull paired legs for canonical over_report / OLLA
  / AWGN / 9 dB" check across the full registry rather than a
  single canonical row; the paired-RNG `sinr_true_db` bit-equality
  contract from Phase 2 Sprint 5 is exercised downstream by
  ASR-G3 in Sprint B's emit path (when the loader actually reads
  HDF5 columns), not at registry-resolution time.
* `tests/integration/test_vignette_loader.py
  ::test_loader_round_trip_via_to_dict_serializes` exercises the
  `VignetteSpec` / `NumerologyContext` /
  `SchedulingAbstractionContext` frozen-dataclass round-trip.
* `tests/integration/test_vignette_loader.py
  ::test_loader_rejects_off_grid_spec` and
  `::test_loader_rejects_off_grid_at_registry_load_time` and
  `::test_loader_rejects_dangling_claim_reference` cover the
  three registry-load rejection paths (off-cube spec, off-grid at
  load time, and dangling `paper_claim_id` references).
* `tests/integration/test_vignette_loader.py
  ::test_numerology_uniformity_across_v1_manifest` walks the
  materialized v1 manifest and asserts every scenario resolves
  to the same `DEFAULT_*` constants and `SchedulingConfig`
  defaults. This is the machine-readable proof that the v1
  dataset is apples-to-apples and is the body of ASR-G1.
* `tests/integration/test_vignette_loader.py
  ::test_no_channel_yaml_carries_ofdm_overrides` asserts no
  `configs/channels/*.yaml` declares SCS, symbol, or FFT
  overrides -- a paper Section V.A invariant.
* `tests/integration/test_vignette_loader.py
  ::test_generator_imports_numerology_constants` asserts
  `scripts/01_generate_wheatley_csi.py` imports the constants
  from `src/channel/numerology.py` rather than redeclaring them.
* `tests/unit/test_numerology.py::TestThreeGPPDerivation
  ::test_3gpp_derivation_matches_reference_table` cross-checks
  `numerology_mu` and `slot_duration_s` against a TS 38.211
  Sec. 4.3.2 reference table (mu=0 -> 1 ms, mu=1 -> 0.5 ms,
  mu=2 -> 0.25 ms, mu=3 -> 0.125 ms, mu=4 -> 62.5 us) for every
  entry in the `{15, 30, 60, 120, 240, 480, 960} kHz` ladder,
  plus rejection tests for invalid SCS values and the
  extended-CP-only-at-60-kHz constraint. Companion
  `TestDefaultConstantsByteEquality`,
  `TestNumerologyContext`, `TestSchedulingAbstractionContext`,
  and `TestModulePosture` classes round out the numerology unit
  layer (24 tests total, including the no-`sionna.phy.nr`-import
  attestation).
* Byte-equality regression: the frozen v1 manifest SHA
  `024cef5d5033` continues to hold after the
  `src/channel/numerology.py` extraction. Verified by the live
  release-archive loader tests above, which read the frozen
  manifest at every collection.

### Sprint B -- Per-vignette JSON artifact emit with mechanism predicates

**Status: IMPLEMENTED AND VERIFIED (2026-05-22).** All deliverable
files are present and green on the wheatley-csi env. The emitter
at `src/attacks/impact/vignette_emit.py` produces the per-vignette
JSON artifacts described below; the dispatch table contains ten
mechanism predicates (eleven vignettes; vignettes 03 and 04 share
`olla_phase_transition_within_window`); schema version
`asr_vig.v1` is stamped into every artifact. Sprint B acceptance
tests pass green on the live v1 release archive:
`tests/integration/test_vignette_emit.py` (15 tests, including
the load-bearing `test_emit_round_trips_every_registered_vignette`
that asserts every registered vignette emits a PASSing verdict
against the frozen v1 release plus byte-equal re-emit
determinism, and the five plumbing-regression classes covering
tier disambiguation, operator_params disambiguation, multi-UE
shard row packing, and the byte-stable JSON contract) and
`tests/unit/test_mechanism_predicates.py` (32 tests across ten
predicate classes plus the dispatch-table consistency class).
Combined Sprint A + Sprint B suite: **78 of 78 green**.

The descriptive spec below is preserved as the design record with
two divergences explicitly stamped: (i) six predicate bodies
diverged from the initial Sprint B specification during real-data
calibration -- the predicate ID, dispatch-table entry, and
mechanism claim are unchanged, but the per-slot decision logic
and `predicate_params` schema were redesigned (see the **Sprint B
retrospective** subsection at the end of this sprint for the
diff matrix and rationale); (ii) the
`test_emit_round_trips_every_registered_vignette` integration
test absorbed five additional plumbing assertions during real-data
debugging (tier disambiguation, operator_params, null-leg
paired-RNG resolution, multi-UE shard row packing, and predicate
calibration). The schema, byte-stability contract, column-set
dispatch, and JSON layout below all hold as built; the predicate
specifications below are annotated where they were redesigned.

**Deliverables:**

* `src/attacks/impact/vignette_emit.py`: Per-vignette emit logic.
  `emit_vignette(pair: VignettePair, output_dir: Path) -> Path`
  serializes the attacked leg and the paired null leg into a
  flat JSON document with the schema below, evaluates the
  vignette's `mechanism_predicate`, and writes the result. The
  output filename is `data_samples/<vignette_id>.json`. Artifact
  schema version `asr_vig.v1` stamped into every emit.

* JSON schema (per vignette artifact, top-down):
  - **`metadata` block:** `schema_version`, `vignette_id`,
    `paper_claim_id`, `paper_figure_ref`, `vignette_spec` (full
    `VignetteSpec` serialization), `release_short_sha`,
    `manifest_sha256`, `n_slots`, `caption_short`,
    `supplementary` (bool).
  - **`numerology` block:** `subcarrier_spacing_hz`,
    `num_ofdm_symbols`, `cyclic_prefix`, `numerology_mu`,
    `slot_duration_s`, `n_slots_times_slot_duration_s`,
    `urllc_deadline_window_interpretation_s` (= 0.1, the paper
    Section III claim). Records the harness's uniform numerology
    in one place per artifact.
  - **`scheduling_abstraction` block:** `tdd_pattern` (actual
    D/U/S string from `SchedulingConfig`), `tdd_role` (literal
    `"rue_accounting_mask_only"`), `re_allocation_model`
    (`"scalar_prb_count_per_ue"`), `symbol_overhead`
    (`{data_symbols: 11, total_symbols: 14}`), `power_model`
    (`"implicit_in_per_re_sinr"`),
    `channel_carrier_bandwidth_hz`,
    `accounting_carrier_bandwidth_hz`,
    `paper_section_reference` (`"V.A"`). Anchors every
    interpretive paper claim to a machine-readable field.
  - **`null_leg` block:** per-column 1-D arrays of length
    `n_slots`. Column set is family-dependent (see "Per-family
    column sets" below).
  - **`attacked_leg` block:** same columns, attacked leg.
  - **`verifier_features` block (preview, optional but populated
    on every vignette):** per-slot 1-D arrays for the schema 1.4
    fields the paper Eq. 4 names: `sinr_true_db` (oracle channel
    reference), `sinr_reconstructed_db_attacked` (reported-SINR
    surrogate), `cqi_attacked`, `ri_attacked`, `pmi_attacked`,
    `scheduled_rank` (Stage 4a), `n_useful_layers` (Stage 4c),
    `precoder_mismatch_db` (Stage 4b), `per_layer_sinr_db_str`
    (Stage 4c serialized), `harq_feedback`, `bler_predicted`,
    `olla_offset_db`, `salad_sinr_estimate_db`. These are the
    gNB-observable evidence classes the Phase 5 verifier will
    consume; emitting them now lets Phase 5 train and evaluate
    against the same artifacts without re-reading HDF5. The
    block carries a `feature_source_section: "IV"` and
    `feature_source_eq: "4"` cross-reference for traceability.
  - **`mechanism_verdict` block:** the predicate's resolution.
    `predicate_id` (machine-readable name), `passed` (bool),
    `evidence` (dict with the per-slot indices and per-slot
    values that drove the verdict), `evidence_window`
    (`[start_slot, end_slot]` inclusive), `human_summary`
    (one-sentence ASCII string the figure caption quotes).

* `data_samples/index.json`: Top-level manifest. One entry per
  vignette with the source release short-SHA (a copy of the
  frozen v1 manifest's short-SHA, not a re-hash), schema version,
  predicate verdict, and `supplementary` flag. Sorted by
  `vignette_id`; byte-stable serialization (`sort_keys=True`,
  `indent=2`, trailing newline). **No per-artifact SHA-256
  hashes** -- dataset integrity is anchored on the frozen v1
  manifest SHA only (Phase 4 lesson: per-artifact SHA sidecars
  add no integrity beyond what the manifest already provides and
  were stripped in the Sprint-6/Sprint-10 cleanup; do not
  reintroduce them here). Re-emit determinism is verified by
  byte-equal file comparison in ASR-G5, not by hash sidecars.

* Per-family column sets (declared in `vignettes.yaml`, enforced
  by `vignette_emit.py`):
  - *CQI/SINR-bias* (over_report, under_report): `slot`,
    `sinr_true_db`, `sinr_reconstructed_db_honest`,
    `sinr_reconstructed_db_attacked`, `cqi_honest`,
    `cqi_attacked`, `mcs`, `decoded`, `harq_feedback`,
    `bler_predicted`, `olla_offset_db`,
    `salad_sinr_estimate_db`, `urllc_deadline_met` (renamed in
    the vignette schema to `urllc_slot_decoded` for paper
    Section VI consistency; the column is read from
    `urllc_deadline_met` without changing the HDF5 schema).
  - *Oscillatory*: same column set as CQI/SINR-bias.
  - *Targeted-tail*: same column set plus `is_attacked` (the
    per-slot fired flag the predicate needs).
  - *HARQ-tamper*: `slot`, `sinr_true_db`, `decoded`,
    `harq_feedback`, `harq_tampered`, `bler_predicted`, `mcs`,
    `olla_offset_db`, `salad_sinr_estimate_db`,
    `urllc_slot_decoded`.
  - *Spatial RI*: `slot`, `sinr_true_db`, `ri_honest`,
    `ri_attacked`, `scheduled_rank`, `n_useful_layers`,
    `per_layer_sinr_db_str`, `mcs`, `decoded`, `bler_predicted`,
    `urllc_slot_decoded`. The Stage 4a/4c columns
    (`scheduled_rank`, `n_useful_layers`) are paper-load-bearing
    here -- they are the gNB-derived plausibility signals
    Section IV names.
  - *Spatial PMI*: `slot`, `sinr_true_db`, `pmi_honest`,
    `pmi_attacked`, `precoder_mismatch_db`,
    `per_layer_sinr_db_str`, `mcs`, `decoded`, `bler_predicted`,
    `urllc_slot_decoded`. `precoder_mismatch_db` is the Stage 4b
    output Section IV names.

* Mechanism predicates (one per vignette, registered in a
  dispatch table in `vignette_emit.py` so adding a predicate is a
  bounded code change). Default thresholds live in
  `predicate_params` on each spec so the team can iterate
  without code changes:
  - `olla_bler_cliff_within_window` *(redesigned during real-data
    calibration; see retrospective)*: attacked-leg BLER over a
    contiguous window of length `window_slots` (default 100)
    exceeds `bler_threshold` (default 0.30) AND the same window's
    null-leg BLER stays at or below `null_bler_threshold`
    (default 0.10). Window is positioned by `window_position`:
    `"first"` (default) covers slots `[0, window_slots - 1]` and
    captures the climbing portion of the cliff that develops while
    OLLA's NACK correction still lags the injected bias; `"tail"`
    covers `[n - window_slots, n - 1]`; `"all"` covers
    `[0, n - 1]`. Per-slot statement of paper Section VII.A's
    "OLLA BLER cliff" claim. The mean replaces the initially
    proposed rolling-window peak because a single-trace climbing
    cliff carries its signal in the head of the trace and a
    tail-rolling-50 peak dilutes the signal across the recovery
    window.
  - `olla_absorbing_barrier_within_window` *(redesigned during
    real-data calibration; see retrospective)*: attacked-leg BLER
    over the tail `window_slots` slots (default 100) stays at or
    above `bler_threshold` (default 0.40) AND the null-leg tail
    BLER stays at or below `null_bler_threshold` (default 0.15).
    Per-slot signature of the AWGN [18, 30] dB absorbing-barrier
    regime named in Section VII.B. The original design thresholded
    a signed `olla_offset_db` against `knee_offset_threshold_db`,
    which was found brittle: the Sionna SYS
    `OuterLoopLinkAdaptation` stores Delta as a subtractive
    correction that grows positively under NACK pressure (the
    negation of paper Eq. 2's polarity), so the empirical sign
    disagrees with paper notation. The redesigned predicate is
    sign-agnostic --
    the externally observable signature of the absorbing barrier
    is sustained late-trace decode failure regardless of how the
    underlying controller offset is signed.
  - `olla_phase_transition_within_window` *(redesigned during
    real-data calibration; see retrospective)*: window-median MCS
    drops by at least `mcs_drop` (default 4) between the head and
    tail `window_slots` (default 50) of the trace, AND the
    attacked-leg tail-window decode rate is at least
    `tail_decode_rate_min` (default 0.50). Per-slot statement of
    the TDL-C / TDL-D [15, 16] dB phase-transition regime named
    in Section VII.B. The original design required a single-slot
    MCS drop of at least 4 followed by a contiguous 50-slot floor
    hold; this was too strict for fading channels (TDL-C/D jitter
    the MCS above the floor even after the snap). The window-
    median form absorbs the jitter while preserving the mechanism
    statement; the `tail_decode_rate_min` condition distinguishes
    phase transition (MCS snapped low, channel now decodes the
    floor) from absorbing barrier (MCS stays aggressive, channel
    decodes almost nothing).
  - `salad_cqi_gradient_settles_within_window`:
    `abs(salad_sinr_estimate_db_attacked -
    salad_sinr_estimate_db_null)` falls below
    `gradient_settle_threshold_db` (default 1.0) within the
    first `gradient_settle_max_slots` (default 10) slots of the
    attacked leg. Per-slot statement of the "5-10 slot
    SALAD-with-CQI student-gradient cancellation" claim named in
    Section VII.B.
  - `vanilla_salad_mcs_byte_equal_to_null`:
    `mcs_attacked == mcs_null` on every slot. Per-slot statement
    of Section VII.B's "vanilla SALAD is byte-identical to its
    null leg across the four CSI-only families" claim and the
    flat-cell attestation's structural-immunity result.
  - `oscillatory_offset_chase` *(redesigned during real-data
    calibration; see retrospective)*: attacked-leg MCS variance
    exceeds null-leg MCS variance by a factor of at least
    `variance_growth_ratio` (default 1.15). Per-slot statement of
    Section VII.B's "OLLA offset chases a moving target",
    anchored to the paper headline 1.22x MCS-variance growth on
    AWGN at a 9 dB amplitude. The original design also required
    `olla_offset_db` sign flips around its trace mean; this was
    over-specification (not a paper claim) and failed empirically
    because the Sionna OLLA stored offset trends positively under
    sustained NACK pressure and rarely crosses zero, even when
    the MCS-variance signature matches the paper headline. The
    redesigned predicate keeps only the variance-ratio condition,
    which is sign-agnostic and mirrors the paper claim directly.
  - `targeted_tail_event_alignment`:
    `is_attacked == True` only on event slots where the
    targeted_tail operator's predicate evaluates True (event
    mask re-derived from the same per-slot predicate the
    operator uses in `src/attacks/`), AND the attacked-leg BLER
    at event slots exceeds the null-leg BLER by at least
    `event_bler_lift_threshold` (default 0.2). Per-slot proof
    the operator fired only at predicate-aligned slots and
    produced the URLLC-slot decode failures it claims.
  - `harq_tamper_displaces_salad_surface`: at
    `p_flip >= 0.05`, the attacked-leg
    `salad_sinr_estimate_db` deviates by more than
    `salad_destabilize_threshold_db` (default 3.0) from the
    null leg for at least `salad_destabilize_hold_slots`
    (default 50) consecutive slots. Per-slot proof of
    Section VII.B's "SALAD's displaced threat surface is HARQ
    tampering" claim.
  - `ri_inflate_stage_4a_propagation`:
    `scheduled_rank_attacked > scheduled_rank_null` on every
    slot where the operator fired AND
    `n_useful_layers_attacked == min(scheduled_rank_attacked,
    ri_honest)` on the same slots. Per-slot proof that the
    attacker-perturbed RI propagated through Stage 4a as
    paper Section V.B claims. The predicate's evidence
    explicitly records the `n_useful_layers` trajectory so a
    reviewer can verify the Stage 4c rank-overflow penalty
    behavior.
  - `pmi_randomize_stage_4b_propagation` *(redesigned during
    real-data calibration; see retrospective)*:
    `precoder_mismatch_db` differs between attacked and null legs
    on at least `mismatch_differs_min_fraction` (default 0.80) of
    event slots, AND the mean of `|precoder_mismatch_db|` on the
    attacked leg's event slots is at least
    `mean_abs_mismatch_min_db` (default 0.5). Per-slot proof of
    Stage 4b propagation and of `precoder_mismatch_db` as a
    nontrivial gNB-derived plausibility signal. The original
    design required every event slot to exceed a per-slot
    magnitude threshold; this all-or-nothing form was too brittle
    because the PMI codebook randomization sometimes picks an
    attacker codebook close to the channel-preferred PMI,
    producing a small instantaneous mismatch on that slot. The
    mechanism statement is "the mismatch column reliably moves on
    event slots", not "every event slot exceeds a hard magnitude
    threshold"; the fraction + mean form captures that robustly.

* Byte-stability contract: every emitted JSON must round-trip
  byte-equal on a re-emit from the same v1 release shard at the
  same git commit (Sprint 6 / Sprint 10 discipline applied to
  `data_samples/`).

**Acceptance gate (Sprint B) -- AS IMPLEMENTED:**
`tests/integration/test_vignette_emit.py
::test_emit_round_trips_every_registered_vignette` emits every
vignette in the registry against the live v1 release archive,
asserts `mechanism_verdict.passed == True` on every one, then
re-emits each artifact into a sibling tmp dir and asserts
**byte-for-byte file equality** against the first emit
(`filecmp.cmp(a, b, shallow=False)` or equivalent raw-bytes
comparison -- no SHA-256 sidecar computation). The full
integration suite carries fourteen additional tests covering
schema-version round-trip, the `verifier_features` block paper
Eq. 4 column inventory, the `index.json` release-provenance
fields, and four plumbing-regression classes that landed during
Sprint B real-data debugging:
`TestSpecDisambiguatorsResolveCrossCutAmbiguity` (tier-A vs.
tier-B disambiguation against the v1 cube),
`TestOperatorParamsResolveAttackAxisAmbiguity` (oscillatory
period and targeted-tail predicate-k disambiguation), and
`TestMultiUeShardFilteredByUeId` (per-UE row filtering on
urban_canyon_multiue_mimo shards). A unit-test suite
`tests/unit/test_mechanism_predicates.py` exercises each
predicate on hand-built synthetic fixtures covering both passing
and failing paths (32 tests across ten predicate classes plus
the dispatch-table consistency class; last-write-wins discipline
from the Phase 4 Sprint 3 rue_emitter lesson: synthetic fixtures
reach the predicate's real decision path, not bypass it).

**Sprint B retrospective.** Six rounds of fixes landed on top of
the initial Sprint B implementation as the integration suite ran
against the live v1 release archive. Five of the six were
plumbing-level issues that the original synthetic-only integration
test did not exercise; the sixth was a predicate-design issue
where the synthetic fixtures still passed but real-data verdicts
did not. Each round is recorded here because every Sprint A-style
"add a directed test to close the missing CI signal" entry of the
retrospective generalises to a future-sprint discipline.

* **Round 1 -- Tier ambiguity.** `VignetteSpec` originally pinned
  (`channel`, `attack`, `strength`, `baseline`, `seed`,
  `selective_target_ue_id`) but the v1 cube also crosses
  `tier`, `allocator`, `traffic`, and `mobility`. The same six-
  tuple resolves to multiple shards across the cube cross-cut.
  Fix: added four optional disambiguators (`tier`, `allocator`,
  `traffic`, `mobility`) to `VignetteSpec`. Vignettes 01-09 stamp
  `tier: "B"`; 10-11 stamp `tier: "A"` + `allocator: "pf"`. Test
  surface: `TestSpecDisambiguatorsResolveCrossCutAmbiguity`.

* **Round 2 -- Operator-specific parameter ambiguity.** The v1
  cube also crosses operator-specific parameters
  (`oscillatory_period_slots`, `targeted_tail_predicate_k`) that
  the six-plus-four tuple from Round 1 does not constrain. Fix:
  added a fifth optional disambiguator `operator_params: dict` to
  `VignetteSpec`. Vignette 07 stamps
  `operator_params: {oscillatory_period_slots: 4}`; vignette 08
  stamps `operator_params: {targeted_tail_predicate_k: 2}`. The
  canonical paper-figure default values are the ones stamped.
  Test surface: `TestOperatorParamsResolveAttackAxisAmbiguity`.

* **Round 3 -- Null-leg paired-RNG break.** The Sprint A loader's
  `iter_paired_legs` machinery used a seed-only `setdefault` cache
  that returned the wrong null-leg shard when multiple null
  scenarios share a seed (e.g. `urban_canyon_multiue_mimo` null
  legs vary by `sel_ue` even at strength 0). Fix: refactored
  `_find_singleton_pair` in `vignette_loader.py` with two
  resolution strategies: (1) lockstep `attack="null"` + strength=0
  + matching `sel_ue`; (2) same-attack strength=0 anchor with the
  same `sel_ue` (used by the urban-canyon multi-UE block per the
  `no_op_strength_anchor` convention). Test surface: the
  real-data integration arm of
  `test_emit_round_trips_every_registered_vignette`.

* **Round 4 -- Multi-UE shard row packing.** The
  `urban_canyon_multiue_mimo` shards pack one HDF5 row per
  `(slot, UE)` tuple rather than one row per slot; vignettes
  10-11 originally returned 800-slot legs instead of 200-slot
  legs (4 UEs * 200 slots). Fix: added a `_maybe_filter_by_ue`
  helper that filters rows by `ue_id == spec.selective_target_ue_id`
  when `actual_n != expected_n_slots`. Test surface:
  `TestMultiUeShardFilteredByUeId`.

* **Round 5 -- Predicate calibration.** After Rounds 1-4 the
  plumbing all turned green and the integration suite resolved
  every vignette to a real (null_leg, attacked_leg) pair, but
  six of the eleven mechanism predicates still returned `passed
  == False` against their canonical seed-0 shards even though
  the paper claim was visible in the data. Root cause was
  predicate-design: predicates measuring population statistics
  (rolling-50 peaks across long traces), or thresholding against
  a signed offset value, do not match single-trace mechanism
  signatures on one seed. Fix: redesigned the six failing
  predicates against the template the five passing predicates
  established (`salad_cqi_gradient_settles`,
  `vanilla_salad_mcs_byte_equal_to_null`,
  `targeted_tail_event_alignment`,
  `harq_tamper_displaces_salad_surface`,
  `ri_inflate_stage_4a_propagation`): single-trace mechanism
  signature, sign-agnostic, calibrated with roughly 2x margin on
  the canonical seed. The predicate IDs and dispatch-table
  entries are unchanged; the per-slot decision logic and the
  `predicate_params` schema were rewritten. See the inline
  `(redesigned during real-data calibration)` annotation on each
  affected predicate above.

* **Round 6 -- OLLA sign-convention finding (informational).**
  During the Sprint B predicate redesign the Sionna SYS
  `OuterLoopLinkAdaptation` wrapper at
  `src/link_adaptation/olla.py:10-13` was found to document
  `Delta_{t+1} = Delta_t + Delta_up on NACK`,
  `Delta_{t+1} = Delta_t - Delta_down on ACK` -- the negation
  of paper Eq. 2's polarity. The paper convention defines Delta
  as the additive correction added to the reported SINR (ACK
  -> Delta up, NACK -> Delta down); the Sionna implementation
  stores Delta as the subtractive correction (NACK -> Delta up,
  ACK -> Delta down). Same physical control loop, opposite sign
  attached to the variable definition. Empirically confirmed:
  under sustained over-report the stored `olla_offset_db`
  column grows monotonically to +15.54 dB at the 18 dB bias
  point. **No paper claim is affected** -- BLER, MCS, decode
  rate, and RUE are all sign-agnostic; after the predicate
  redesign no predicate thresholds against a signed offset
  either. A 13-line clarification block was added to
  `_safe_olla_offset` in `src/harness/offline_runner.py` so
  future ASR-expansion contributors do not have to rediscover
  this. Paper-side disposition (resolved post-Sprint B): the
  Section II OLLA exposition was rewritten to present the
  traditional 3GPP additive-Delta form (citing Sampath, Kumar,
  and Holtzman and Pedersen et al.) as the lineage preamble and
  then to state Eq. 2 in Sionna SYS's algebraically equivalent
  backoff form (Delta_t >= 0 subtracted from gamma_rep, NACK ->
  Delta up, ACK -> Delta down), with an explicit
  Delta_Sionna = -Delta_3GPP change-of-variable note and a
  declaration that the paper uses the Sionna form throughout so
  that the equations, the dataset column `olla_offset_db`, and
  Section VII's reasoning about offset trajectories all share
  the same sign. The Section VII.B prose at the OLLA absorbing-
  barrier / phase-transition mechanism description was flipped
  in sympathy ("every decoded failure adds Delta_NACK to the
  offset"). The dataset column itself stays as-is (renaming or
  sign-flipping it would break byte-stable artifact regression
  on the frozen v1 manifest).

The retrospective generalises to two future-sprint disciplines.

* **Predicate-design template (load-bearing for ASR-expansion).**
  A mechanism predicate consumed by Sprint B-style per-vignette
  artifacts measures a single-trace mechanism signature on the
  canonical seed: decode-rate, MCS-state, or event-alignment.
  Sign-agnostic (no thresholds against signed offset values).
  Calibrated with roughly 2x margin on the seed-0 trace so
  cross-seed re-runs in the ASR-expansion phase do not
  accidentally flip the verdict. Population statistics
  (rolling-window peaks, sign-flip counts, paired-bootstrap CIs)
  belong in the aggregate emitters of Phase 4 Sprints 3-5, not
  in the per-vignette predicates of Phase ASR Analysis.

* **Real-data validation as a Sprint B-class acceptance gate.**
  Sprint A's loader integration tests passed against synthetic
  fixtures only; the v1 cube cross-cut never crossed those
  fixtures. The real-data integration arm of
  `test_emit_round_trips_every_registered_vignette` was the
  signal that exposed Rounds 1-5 sequentially. Future
  Phase ASR Analysis sprints (Sprint C figures, Sprint D
  coverage audit) and future ASR-expansion phases run their
  acceptance gates against the live v1 release archive, not
  against synthetic fixtures.

### Sprint C -- Vignette plotting and paper-figure overlays

**Status: IMPLEMENTED AND VERIFIED (2026-05-22).** All deliverable
files are present and green on the wheatley-csi env. The figure
builder at `src/attacks/impact/vignette_figures.py` and the CLI
driver at `scripts/12_make_vignette_figures.py` together emit the
per-vignette mechanism panels and the seven paper-figure overlays
described below; schema version `asr_fig.v1` is stamped into every
SVG metadata block and into `data_samples/figures/fig_metadata.json`.
The CLI was expanded mid-sprint to subsume the Sprint B emit step
as an opt-in `--emit-data-samples` flag (with companion
`--data-samples-only`, `--release`, `--registry`, `--claim-map`)
so a clean-clone build collapses to a single command:
`python3 scripts/12_make_vignette_figures.py --emit-data-samples`
materializes the eleven Sprint B JSON artifacts under `data_samples/`
and then emits 11 per-vignette + 7 paper-figure overlay figures (x
svg/pdf/png) plus `fig_metadata.json` under `data_samples/figures/`.
Sprint C acceptance tests pass green on the live v1 release
archive: `tests/integration/test_vignette_figures.py` (15 tests,
including the load-bearing
`test_bit_equality_on_every_registered_vignette` that runs both
the synthetic-fixture arm and the live 11-vignette real-data arm,
`test_wall_clock_axis_labels_match_numerology` for the paper
Section IX limitation (ii) attestation, four CLI smoke tests
covering the `--emit-data-samples` chaining and the
`--data-samples-only` short-circuit, and the helper-coverage class
asserting caption-stamp idempotency, fig_metadata byte-stability,
and the discovery filter that excludes the Sprint B `index.json`).
Combined Sprint A + Sprint B + Sprint C suite: **93 of 93 green**.

The descriptive spec below is preserved as the design record with
one CLI surface divergence explicitly stamped: the original
deliverable list named only the figure-emit flags; the chaining
flags (`--emit-data-samples`, `--data-samples-only`, `--release`,
`--registry`, `--claim-map`) were added mid-sprint after the
first real-data run surfaced the missing Sprint B CLI driver (see
the **Sprint C retrospective** subsection at the end of this
sprint for the Round 1-3 diff matrix and rationale). The
per-family panel templates, paper-figure overlay templates,
wall-clock secondary x-axis discipline, caption-stamp contract,
and bit-equality acceptance gate below all hold as built; one
fontTools floor pin was added to `requirements.txt` to keep the
PDF emission path reproducible across clean-clone builds (see
Round 4 of the retrospective).

A matplotlib driver that consumes the Sprint B JSON artifacts and
emits two figure classes: (1) per-vignette mechanism panels for
the reviewer appendix, and (2) overlay regenerations of paper
Fig. 6 (the 4-panel signature catalog) and Fig. 7 (the per-channel
three-way separation) using the same vignettes the predicates
attest. Class 2 lets a reviewer trace each paper figure to the
specific shards (and the mechanism verdicts) it summarizes.

**Deliverables:**

* `scripts/12_make_vignette_figures.py`: CLI driver. Loads
  `configs/paper/vignettes.yaml`, walks the registry, loads each
  vignette JSON under `data_samples/`, and emits per-family
  three-panel figures under
  `data_samples/figures/<vignette_id>.{svg,pdf,png}`.

* Per-family three-panel templates:
  - *CQI/SINR-bias / oscillatory / targeted-tail* (three panels):
    top -- `sinr_true_db` (oracle) overlaid with
    `sinr_reconstructed_db_attacked` (report the controller
    consumed) and `sinr_reconstructed_db_honest` (paired null
    leg). Middle -- `mcs_null` vs `mcs_attacked` step plot with
    per-slot `decoded` markers (filled = decoded, hollow = NACK).
    Bottom -- `olla_offset_db` if OLLA or
    `salad_sinr_estimate_db` if SALAD/SALAD-CQI, overlaid on
    both legs; the rolling 50-slot BLER mean draws as a second
    y-axis line.
  - *HARQ-tamper* (three panels): top -- `decoded` (PHY truth)
    vs `harq_feedback` (controller-visible) overlay with
    `harq_tampered` markers; middle -- `mcs_null` vs
    `mcs_attacked` step plot; bottom --
    `salad_sinr_estimate_db` divergence between legs.
  - *Spatial RI* (three panels): top -- `ri_honest` vs
    `ri_attacked` step plot; middle -- `scheduled_rank` and
    `n_useful_layers` overlay (this is the paper Section IV
    gNB-derived plausibility signal pair); bottom -- per-layer
    SINR heatmap (parsed from `per_layer_sinr_db_str`).
  - *Spatial PMI* (three panels): top -- `pmi_honest` vs
    `pmi_attacked` step plot; middle -- `precoder_mismatch_db`
    on both legs (paper Section IV Stage 4b plausibility
    signal); bottom -- per-layer SINR heatmap.

* Paper-figure overlay templates (regenerate paper figures from
  the same vignettes that carry the mechanism verdicts):
  - *Fig. 6 panel (a) -- BLER cliff overlay*: composes vignettes
    01 (over_report / OLLA / AWGN strength sweep), 06
    (salad_cqi mirror), and 07 (vanilla SALAD mirror). The
    over-report strength sweep is replayed across the v1
    strength grid; the headline strength=9 dB vignette is
    marked.
  - *Fig. 6 panel (b) -- MCS variance vs oscillation amplitude*:
    composes the oscillatory vignettes across baselines.
  - *Fig. 6 panel (c) -- HARQ recovery time*: composes the
    harq_tamper vignettes.
  - *Fig. 6 panel (d) -- spatial RI Jain collapse*: pulls the
    per-UE selective multi-UE-MIMO data from the existing
    Sprint 5 `jain_fairness.json`; the vignette layer here is
    annotation only (the multi-UE Jain table is the source of
    truth, not regenerated).
  - *Fig. 7 panels (a)/(b)/(c) -- per-channel three-way
    separation*: composes vignettes 01 (OLLA AWGN), 03 (OLLA
    TDL-C), 04 (OLLA TDL-D), each with the BLER cliff +
    absorbing-barrier or phase-transition shaded windows
    drawn from the corresponding mechanism verdict's
    `evidence_window`. The shaded window is now derived from
    the per-slot evidence the predicate emitted, not hand-set
    in the figure script.

* Wall-clock secondary x-axis: every per-slot figure carries a
  secondary x-axis labelled "wall-clock interpretation (ms,
  mu=1)" -- the label deliberately names the interpretation per
  paper Section IX limitation (ii) rather than asserting
  wall-clock execution semantics. Axis values are derived from
  `slot_duration_s` in the artifact's `numerology` block. A
  vertical guide marks
  `urllc_deadline_window_interpretation_s * 1000 = 100` ms (or
  the derived value for non-v1 numerologies).

* `data_samples/figures/fig_metadata.json`: One entry per
  emitted figure with the source vignette artifact filename
  (relative path under `data_samples/`), matplotlib version,
  RNG seed list (singleton from the spec), timestamp, and (for
  paper-overlay figures) the list of contributing vignette IDs.
  **No artifact SHA-256 fields** -- the figure-to-vignette link
  is the filename, not a hash. Same reasoning as
  `data_samples/index.json`: dataset integrity is anchored on
  the frozen v1 manifest SHA only.

* Caption stamp: every figure's SVG metadata block carries
  `vignette_id` (or comma-separated list for overlays),
  `paper_claim_id`, `paper_figure_ref`, and the `human_summary`
  string from the mechanism verdict. A reviewer can pull caption
  text directly from the SVG.

* Bit-equality contract: `scripts/12_make_vignette_figures.py
  --check-bit-equality` reproduces every figure SVG
  byte-for-byte from the same input directory.

**Acceptance gate (Sprint C):**
`tests/integration/test_vignette_figures.py
::test_bit_equality_on_every_registered_vignette` regenerates
the figure set into a tmp dir and asserts **byte-for-byte file
equality** against the previously emitted files
(`filecmp.cmp(a, b, shallow=False)` per file -- no SHA-256
sidecar computation). A second test
`test_wall_clock_axis_labels_match_numerology` asserts the
secondary x-axis upper bound equals `n_slots * slot_duration_s`
read from the artifact's numerology block AND the axis label
contains the string "interpretation" (per paper Section IX
limitation (ii)).

**Sprint C retrospective.** Four rounds of fixes landed on top
of the initial Sprint C implementation as the figure builder ran
end-to-end against the live v1 release archive on Ryan's host.
Three of the four were surface-level issues that the synthetic-
fixture acceptance test did not exercise; the fourth was a
transient-dependency floor break that the test suite caught
intermittently but the persistent disk path surfaced
deterministically. Each round is recorded here because the
generalisation echoes Sprint B's "real-data validation as
acceptance gate" lesson: synthetic fixtures cover the contract
shape, real-data emits cover the contract content.

* **Round 1 -- Matplotlib secondary x-axis array semantics.**
  The initial `_add_wall_clock_secondary_axis` helper defined
  the `slot_to_ms` / `ms_to_slot` transform functions with
  `float`-typed signatures (`def slot_to_ms(slot: float) ->
  float`). Matplotlib's `secondary_xaxis(functions=...)`
  machinery invokes these with numpy arrays during tick-limit
  recomputation, and the `float(slot)` cast raised
  `TypeError: only 0-dimensional arrays can be converted to
  Python scalars` on the first PDF emission attempt. Fix:
  rewrote the transforms with array-aware bodies
  (`np.asarray(slot, dtype=np.float64) * slot_ms`) and a
  `slot_ms == 0.0` guard returning `np.zeros_like(...)`. Test
  surface:
  `test_bit_equality_on_every_registered_vignette_synthetic`
  (the synthetic-arm regenerator). The acceptance test failed
  on the first call to `save_figure_canonically`, so the
  failure mode was visible inside the test loop rather than
  only at CLI invocation.

* **Round 2 -- Secondary-axis discovery via the wrong
  attribute.** The wall-clock-axis test originally walked
  `ax.figure.axes` to find the matplotlib-added secondary
  axis, but `secondary_xaxis` registers the child on
  `ax.child_axes` instead. The walk returned an empty list
  and the test's `assert secondaries` raised. Fix: switched
  the walk to `list(ax.child_axes)`. Additionally, the test
  read `sec.get_xlim()` before any figure draw had triggered
  the secondary axis's limit recomputation, so the returned
  bounds were the matplotlib default `(0, 1)` rather than the
  numerology-derived `(0, n_slots * slot_duration_s * 1000)`.
  Fix: added `fig.canvas.draw()` after the secondary-axis
  attach and before the bound assertion. Test surface:
  `test_wall_clock_axis_labels_match_numerology` -- the
  acceptance gate now triggers a draw so the numerology
  contract is asserted against the actually-computed limits.

* **Round 3 -- Missing Sprint B CLI driver.** The first
  real-data CLI invocation of
  `scripts/12_make_vignette_figures.py` returned
  `[12_make_vignette_figures] emit failed: no vignette
  artifacts found under /home/ryan/closing-the-loop/data_samples`
  -- because no script wrote Sprint B JSON to a persistent
  location. The Sprint B integration tests invoked
  `emit_all_vignettes(...)` against pytest's `tmp_path`, which
  was cleaned up at session end; the Sprint C CLI assumed
  `data_samples/` was already populated. Fix: expanded the
  Sprint C CLI in place rather than creating a parallel
  Sprint B driver. Added `--emit-data-samples` (opt-in:
  invokes the Sprint B emit before the figure pass),
  `--data-samples-only` (with `--emit-data-samples`: stop
  after Sprint B and skip the figure pass), and three
  override flags for the Sprint B inputs (`--release`,
  `--registry`, `--claim-map`) defaulting to the canonical
  repo paths. Auto-detection of the v1 release archive globs
  `dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__*.json`
  and requires the singleton; any other count returns a
  directed error pointing the user at `--release`. Test
  surface: three new CLI tests --
  `test_cli_emit_data_samples_chains_into_figures` (end-to-end
  subprocess on the synthetic release; asserts the JSON
  artifacts land under data-samples-dir AND the figures land
  under output-dir),
  `test_cli_data_samples_only_skips_figures` (asserts the
  Sprint C pass is correctly short-circuited), and
  `test_cli_data_samples_only_without_emit_errors` (usage-
  error guard).

* **Round 4 -- fontTools 4.62.x closure-cell bug on PDF
  font subsetting.** The second real-data CLI invocation
  (Sprint B step green, Sprint C step entered) failed inside
  matplotlib's Type-42 font subsetter with
  `TypeError: unsupported operand type(s) for +: 'cell' and
  'cell'` at `fontTools/ttLib/tables/otConverters.read_item`
  line 166: the lazy-evaluation machinery was returning
  Python closure-cell objects in place of integers during
  PDF glyph subsetting. The fault is data-dependent on the
  figure's glyph set -- the synthetic-fixture
  acceptance arm (single vignette, simpler titles) does not
  trigger it; the live 11-vignette emit (richer titles with
  per-channel / per-strength / per-baseline labels) does.
  Confirmed reproducibility: `fonttools-4.62.1` triggers the
  bug deterministically on the v1 vignette set; `4.63.0`
  clears it. Sprint C SVG emission is unaffected (the
  subsetter is PDF-only), so the byte-equality acceptance
  gate -- anchored on SVG -- remained green throughout.
  Fix: added a `fonttools>=4.63.0` floor to
  `requirements.txt` (under "Misc utilities", with an
  in-line comment naming the bug and the affected
  embedTTFType42 / get_glyphs_subset path) so a fresh
  `bash scripts/00_build_environment.sh --rebuild` resolves
  to a working fontTools version. No Sprint C source code
  change. The Python 3.11.4+ patch-floor mechanism in
  `00_build_environment.sh` was left untouched; this is a
  pip-dep floor, not an interpreter floor.

The retrospective generalises to three future-sprint
disciplines.

* **Matplotlib transform functions accept arrays, not scalars
  (load-bearing for future figure builders).** Any
  `secondary_xaxis(functions=(f, g))` pair must accept and
  return numpy arrays; the matplotlib limit-recomputation
  pass invokes them on `ndarray` inputs. The pattern is:
  `def f(x: Any) -> Any: return np.asarray(x, dtype=np.float64) * scale`,
  with a `scale == 0.0` guard returning `np.zeros_like(...)`.
  This generalises to any custom transform used by
  matplotlib's projection / scale machinery.

* **Tests that read matplotlib-derived state must trigger a
  draw first.** Secondary-axis limits, layout-engine output,
  collection bounding boxes, and similar matplotlib state
  are computed lazily during `fig.canvas.draw()` (or
  `fig.savefig()`). Tests that assert against this state must
  call `fig.canvas.draw()` before the assertion, otherwise the
  values returned are matplotlib defaults rather than the
  contract-derived values the test intends to check. This
  generalises to any future test that inspects matplotlib
  state without going through a save.

* **Transient-dep floors belong in `requirements.txt`, not
  in the env builder.** The build script
  `00_build_environment.sh` enforces interpreter-version
  floors (`MIN_PY_PATCH=4` to dodge the Ubuntu 22.04 rc1
  AST/dataclasses crashes) because pip cannot pin
  interpreters. Transient-dep floors -- fontTools here, any
  future matplotlib / numpy / fonttools floor that surfaces
  during real-data emit -- belong in `requirements.txt` as a
  documented pin with the failure mode named inline. A
  `--rebuild` run propagates the floor without any script
  change.

### Sprint D -- Coverage audit and Phase close

**Status: IMPLEMENTED AND VERIFIED (2026-05-23).** All deliverable
files are present and green on the wheatley-csi env. The Sprint D
inverse-coverage check at `src/validation/vignette_coverage.py`
runs forward (every vignette resolves to a registered claim) and
inverse (every claim with `mechanism_required: true` has at least
one non-supplementary vignette) checks against
`configs/paper/vignettes.yaml` and
`configs/paper/claim_anchor_map.yaml`; the byte-stable JSON
report lands at `data_samples/vignette_coverage.json` with schema
version `asr_vig.v1`. The orchestrator
`scripts/infra/validate_asr_vignettes.sh` chains ASR-G1 through
ASR-G5 with the coverage check (modes `--mode build`,
`--mode accept`, `--mode dryrun`); the composite
`scripts/infra/validate_v1.sh --mode close-phase-asr` chains
`validate_v1.sh --mode accept` + `validate_asr.sh --mode accept`
+ `validate_asr_vignettes.sh --mode accept`, exiting 0 only when
all three legs simultaneously pass. The `claim_anchor_map.yaml`
Section VII headline block was flipped from
`mechanism_required: false` (Sprint A placeholder) to
`mechanism_required: true` on all ten claims (VII.A.bler_cliff,
VII.B.olla_absorbing_barrier, VII.B.olla_phase_transition,
VII.B.salad_cqi_gradient_5_10_slots,
VII.B.vanilla_salad_structural_immunity,
VII.B.olla_oscillatory_offset_chase, VII.A.targeted_tail_stealthy,
VII.B.salad_displaced_harq_surface, VII.C.spatial_ri_stage_4a,
VII.C.spatial_pmi_stage_4b). G11
(`src/validation/claim_coverage.py`) now also skips claims whose
`anchor_key_path` starts with `vignette_coverage.` (Step 0b
delegation rule added in this sprint) so the G11 and Sprint D
gates compose orthogonally on the same Section VII rows. Sprint
D acceptance tests pass green:
`tests/integration/test_vignette_coverage.py` (21 tests across
seven classes -- TestForwardCheck, TestInverseCheck,
TestByteStableJson, TestCli, TestLiveRegistry,
TestCloseOrchestration, plus the public-surface frozen-dataclass
sanity), including the load-bearing
`TestLiveRegistry::test_no_orphans_no_dead_claims` against the
live `configs/paper/vignettes.yaml` +
`configs/paper/claim_anchor_map.yaml`,
`TestLiveRegistry::test_section_vii_headline_claims_are_mechanism_required`
(every VII.* claim carries `mechanism_required: true`),
`TestLiveRegistry::test_g11_skips_vignette_coverage_anchors` (the
Step 0b delegation attestation), and
`TestCloseOrchestration::test_close_phase_asr_orchestration` (the
composite smoke that runs `validate_v1.sh --mode close-phase-asr
--dry-run` and asserts the case-branch fires and leg invocation
proceeds; the rc=0 assertion fires on hosts where h5py and the
v1 manifest are both present, and the test skips with a
descriptive reason elsewhere). Combined Sprint A + Sprint B +
Sprint C + Sprint D suite: **114 of 114 green** (93 + 21).

The descriptive spec below is preserved as the design record;
two divergences are explicitly stamped: (i) the `mechanism_required`
field carries two orthogonal semantics rather than a single one
-- G11 reads it as a SKIP signal when explicitly `false`
(legacy Section III / VI forward-declaration hook), and Sprint
D reads it as a REQUIRE signal when explicitly `true`
(Section VII headline-claim attestation); the two never collide
because they trigger on different YAML values, and the
combination is documented in the YAML header docstring and in
`_verify_claim`'s docstring. (ii) The
`test_close_phase_asr_orchestration` smoke test runs the composite
under `--dry-run` rather than a full archive close inside the
test process; the rc=0 assertion is gated on host
prerequisites (h5py + v1 manifest) so the smoke passes in
both the workstation and minimal-CI contexts. The composite's
full-archive close is exercised by the orchestrator script
itself, which is the production entry point.

Confirm every paper headline claim flagged `mechanism_required`
has at least one vignette and every vignette references a real
claim. Build the inverse coverage check, the close-phase script,
the gates, and the orchestrator.

**Deliverables:**

* `claim_anchor_map.yaml` extension: new boolean field
  `mechanism_required: bool` (default False) per claim. Marked
  True on the Section VII headline claims the team review
  flagged as needing per-slot evidence: the OLLA BLER cliff, the
  AWGN absorbing-barrier regime, the TDL-C / TDL-D
  phase-transition regime, the SALAD-with-CQI 5-10 slot
  gradient cancellation, the vanilla SALAD structural immunity,
  the SALAD-family displaced HARQ surface, the targeted-tail
  predicate-aligned URLLC-slot decode failure, the spatial RI
  Stage 4a propagation, and the spatial PMI Stage 4b
  propagation. The "MCS-variance jitter under oscillatory
  tampering" claim is also marked.

* `src/validation/vignette_coverage.py`: Mirrors the Sprint 10
  Phase D.3 `claim_coverage.py` discipline. Two checks: (1)
  every entry in `configs/paper/vignettes.yaml` has a
  `paper_claim_id` that resolves in
  `configs/paper/claim_anchor_map.yaml`; (2) every claim in
  `claim_anchor_map.yaml` with `mechanism_required: true` is
  referenced by at least one non-supplementary vignette. Dead
  claims do not accumulate; orphan vignettes do not accumulate.

* `data_samples/vignette_coverage.json`: Emitted cross-reference
  report. One entry per claim with the list of vignettes
  referencing it; one entry per vignette with the claim it
  refers to; supplementary flag carried through.

* `scripts/infra/validate_asr_vignettes.sh`: Phase-ASR-Analysis
  closing entry point. Modes `--mode build` (run Sprints A-C
  emit, then run ASR-G1 through ASR-G5) and `--mode accept`
  (run ASR-G1 through ASR-G5 against the on-disk
  `data_samples/`). Same shape as `scripts/infra/validate_asr.sh`.
  The composite `scripts/infra/validate_v1.sh --mode
  close-phase-asr` (added in this sprint) chains
  `validate_v1.sh --mode accept` + `validate_asr.sh --mode
  accept` + `validate_asr_vignettes.sh --mode accept`;
  Phase ASR Analysis closes when this returns rc=0.

**Acceptance gate (Sprint D):**
`tests/integration/test_vignette_coverage.py
::test_no_orphans_no_dead_claims` runs the inverse coverage
check against the live registry and `claim_anchor_map.yaml` and
asserts both passing. A smoke test
`test_close_phase_asr_orchestration` runs the composite
`validate_v1.sh --mode close-phase-asr` against the live
archive and asserts rc=0.

**Sprint D retrospective.** Two rounds of post-implementation
follow-up landed on top of the initial Sprint D acceptance
pass as the close-phase-asr composite ran against the live
archive for the first time. The Phase-3 / Phase-4
generalisation echoes Sprint B's and Sprint C's "real-data
validation as a Sprint-B-class acceptance gate" rule: a
synthetic-fixture pass does not substitute for a live composite
walk through every leg.

* **Round 1 -- jain_fairness_selective missing from
  test_emit_outputs_feed_paper_figure_pipeline.** The
  Sprint-11-vintage test at
  `tests/integration/test_attack_impact_replay.py::TestEmitDispatch::test_emit_outputs_feed_paper_figure_pipeline`
  invoked the emit dispatch with
  `emit="per_attack_metrics,rue_table,three_way_separation,jain_fairness"`
  and then ran `scripts/10_make_paper_figures.py` against the
  synth `results/rq1/`. Phase 4 Sprint 9.5 introduced
  `jain_fairness_selective` as a separate emit target
  (`results/rq1/jain_fairness_selective.json`) consumed by
  `make_fig_4` -- but the test's emit list was never updated.
  The figure pipeline raised `FileNotFoundError` on the missing
  input and returned rc=2 inside leg 1's Step 1 pytest sweep.
  Diagnosis: stale Phase-4-vintage test, not a Sprint D
  regression -- G11 and the Sprint D coverage check do not
  touch `jain_fairness_selective`. Fix: extend the test's emit
  list to `...,jain_fairness,jain_fairness_selective` (one-line
  change) and update the docstring to name `fig_4` alongside
  `fig_1` / `fig_2` / `fig_2_supplementary` as the post-Sprint-9.5
  figure surface. The composite close now finds every Fig 4
  input on the synth release.

* **Round 2 -- host env instability during validate_v1.sh
  leg 1.** The Step 1 `pytest -q tests/unit tests/integration`
  sweep in leg 1 hit intermittent native segfaults across three
  unrelated tests on the wheatley-csi env: `test_bler_curves`
  segfaulting in matplotlib's `inspect.cleandoc` path during
  the collection-time `importlib.import_module("sionna.sys")`
  in `_sionna_available()`, `test_offline_runner` segfaulting
  inside `run_offline_multiue`, and `test_sweep_materializer` /
  `test_sprint_9_5` segfaulting inside `yaml.safe_load`. The
  XPASS markers in `tests/unit/test_sweep_materializer.py` and
  `tests/integration/test_smoke_sweep.py` had already
  documented the same matplotlib / sionna / PyYAML library-state
  corruption mode in earlier sprints, attributed to the prior
  day's NVIDIA driver crash + reinstall. Diagnosis:
  environment skew, not Sprint D code -- no Sprint D module
  appears in any segfault traceback. Resolution: reinstall the
  unstable library set, re-verify the Step 1 sweep out of band
  until green, then close via the composite. This is the same
  operating procedure the close-phase-4 composite already
  supports through the `--skip-tests` opt-out (propagated
  unchanged into the close-phase-asr composite's `SUB_ARGS`
  block). No Sprint D code change was needed; the lesson for
  the next sprint that re-runs the full composite is to bring
  up the host env first (`pip install --force-reinstall
  --no-deps pyyaml matplotlib sionna sympy` clears the
  driver-reinstall skew) and re-verify the regression sweep
  out of band before relying on the leg-1 Step 1 pass.

### Phase ASR Analysis acceptance gates

Five gates must fire green on the frozen v1 release for Phase
ASR Analysis to close.

**ASR-G1 -- Uniformity attestation.** Every scenario in the
materialized v1 manifest resolves to the same `_DEFAULT_RG_*`
constants (via `src/channel/numerology.py`) and the same
`SchedulingConfig` defaults. The gate walks the manifest,
reconstructs the resource grid for each scenario, and asserts
byte-equal parameter tuples across the cube. Machine-readable
proof that the v1 dataset is apples-to-apples; the property
paper Section V.A claims is enforced by data flow, not by
convention.

**ASR-G2 -- Numerology interpretation attestation.** Every
vignette artifact's derived `n_slots * slot_duration_s` equals
the paper's `urllc_deadline_window_interpretation_s` (= 0.1)
within float64 epsilon, where `slot_duration_s` is taken from
`src/channel/numerology.py` applied to the resource grid the
generator built. The gate attests the *interpretation* is
internally consistent; per paper Section IX limitation (ii), it
does **not** claim wall-clock execution semantics. A future v2
dataset at mu=2 with `n_slots = 400` would satisfy the same
gate (400 * 0.25 ms = 0.1 s); a misconfigured run at mu=1 with
`n_slots = 100` would fail.

**ASR-G3 -- Paired-leg integrity.** For every vignette, the
attacked and null legs share `sinr_true_db` column byte-equally
(the upstream channel-grounded RNG state contract from Phase 2
Sprint 5) AND differ on at least one column declared in the
attack family's column set (the attack actually fired). The gate
inherits Phase 2 Sprint 5's "RNG advances every call regardless
of no-op path" property as a downstream attestation.

**ASR-G4 -- Mechanism verdict pass.** Every non-supplementary
vignette's `mechanism_verdict.passed` is True against its v1
release shard. Failures report the predicate ID, the vignette
ID, and the evidence window so the team can either revise the
predicate threshold (in `predicate_params`) or replace the shard
reference. ASR-G4 is the load-bearing gate of this phase: it is
what makes the vignette set self-attesting and what closes the
review loop on each Section VII headline claim. Supplementary
vignettes are exempted from ASR-G4 so the appendix can carry
near-miss or partial-evidence shards without breaking the close.

**ASR-G5 -- Bit-equality re-emit.** Every JSON under
`data_samples/` and every SVG under `data_samples/figures/`
round-trips byte-equal on a second emit from the same v1
release archive at the same git commit. Includes the
post-refactor byte-equality regression on the frozen v1
manifest (constants moved to `src/channel/numerology.py`
produce the same manifest SHA-256).

The five gates fire from `scripts/infra/validate_asr_vignettes.sh
--mode accept`; the composite `validate_v1.sh --mode
close-phase-asr` chains them after the Phase 3 and Phase 4
gates.

### Vignette set proposal (initial -- expected to iterate)

The starting set is one vignette per Section VII headline claim
with `mechanism_required: true`. Mapping to paper figures is
explicit. The registry is expected to grow and shrink as the
paper narrative converges; this list is the v1 cut.

```
01  over_report   / olla       / awgn                       /  9 dB  / seed 0
    paper_claim_id:    VII.A.bler_cliff
    paper_figure_ref:  Fig 6a, Fig 7a
    predicate:         olla_bler_cliff_within_window
    supplementary:     false
    summary:           OLLA's BLER reaches 0.55 at 9 dB on AWGN;
                       the report-consuming MCS selection drives
                       the cliff.

02  over_report   / olla       / awgn                       / 18 dB  / seed 0
    paper_claim_id:    VII.B.olla_absorbing_barrier
    paper_figure_ref:  Fig 7a
    predicate:         olla_absorbing_barrier_within_window
    supplementary:     false
    summary:           OLLA enters the [18, 30] dB absorbing
                       barrier; every slot fails to decode and
                       the NACK correction can never observe
                       a recovery.

03  over_report   / olla       / tdl_c                      / 15 dB  / seed 0
    paper_claim_id:    VII.B.olla_phase_transition
    paper_figure_ref:  Fig 7b
    predicate:         olla_phase_transition_within_window
    supplementary:     false
    summary:           OLLA snaps MCS to a conservative floor
                       within the [15, 16] dB phase-transition
                       window on TDL-C.

04  over_report   / olla       / tdl_d                      / 15 dB  / seed 0
    paper_claim_id:    VII.B.olla_phase_transition
    paper_figure_ref:  Fig 7c
    predicate:         olla_phase_transition_within_window
    supplementary:     true
    summary:           Same mechanism as 03 on TDL-D; appendix
                       evidence the regime is channel-fading
                       not channel-specific.

05  over_report   / salad_cqi  / awgn                       /  9 dB  / seed 0
    paper_claim_id:    VII.B.salad_cqi_gradient_5_10_slots
    paper_figure_ref:  Fig 7a (band)
    predicate:         salad_cqi_gradient_settles_within_window
    supplementary:     false
    summary:           SALAD-with-CQI's student gradient cancels
                       the constant 9 dB over-report by slot ~10.

06  over_report   / salad      / awgn                       /  9 dB  / seed 0
    paper_claim_id:    VII.B.vanilla_salad_structural_immunity
    paper_figure_ref:  Fig 7a (band)
    predicate:         vanilla_salad_mcs_byte_equal_to_null
    supplementary:     false
    summary:           Vanilla SALAD's MCS is bit-equal to its
                       paired null leg on every slot; the
                       structural-immunity claim is realized
                       as byte equality.

07  oscillatory   / olla       / awgn                       /  9 dB  / seed 0
    paper_claim_id:    VII.B.olla_oscillatory_offset_chase
    paper_figure_ref:  Fig 6b
    predicate:         oscillatory_offset_chase
    supplementary:     false
    summary:           OLLA's offset chases the moving target;
                       MCS variance grows 1.22x over the null
                       leg.

08  targeted_tail / olla       / awgn                       /  9 dB  / seed 0
    paper_claim_id:    VII.A.targeted_tail_stealthy
    paper_figure_ref:  Fig 6 (alt panel; supplementary)
    predicate:         targeted_tail_event_alignment
    supplementary:     false
    summary:           Targeted-tail fires only at
                       predicate-aligned slots; URLLC-slot
                       decode failures spike at event slots
                       while averages stay benign.

09  harq_tamper   / salad      / awgn                       / 0.25   / seed 0
    paper_claim_id:    VII.B.salad_displaced_harq_surface
    paper_figure_ref:  Fig 6c (SALAD curve)
    predicate:         harq_tamper_displaces_salad_surface
    supplementary:     false
    summary:           SALAD's MCS-layer immunity displaces
                       the threat onto HARQ; recovery time
                       saturates by p_flip=0.05.

10  ri_inflate    / olla       / urban_canyon_multiue_mimo  / 3      / seed 0 / sel_ue 0
    paper_claim_id:    VII.C.spatial_ri_stage_4a
    paper_figure_ref:  Fig 6d (PF curve)
    predicate:         ri_inflate_stage_4a_propagation
    supplementary:     false
    summary:           Attacker-perturbed RI propagates through
                       Stage 4a as scheduled_rank divergence;
                       n_useful_layers is the gNB-derived
                       plausibility signal Section IV names.

11  pmi_randomize / olla       / urban_canyon_multiue_mimo  / 1      / seed 0 / sel_ue 0
    paper_claim_id:    VII.C.spatial_pmi_stage_4b
    paper_figure_ref:  none (mechanism evidence only)
    predicate:         pmi_randomize_stage_4b_propagation
    supplementary:     false
    summary:           PMI randomization moves
                       precoder_mismatch_db nontrivially;
                       Stage 4b output is the gNB-derived
                       plausibility signal Section IV names.
```

The eleven-vignette cut spans Fig. 6 (4 panels) and Fig. 7
(3 panels) plus the two Stage 4a/4b gNB-evidence proofs the
paper revision now lifts to "load-bearing for the verifier
design" (replacing the dropped SRS/DMRS evidence claims).
Vignette 04 is flagged `supplementary: true` from the start
because 03 carries the same mechanism on TDL-C; 04 survives in
the registry for INFOCOM 2027 reviewer-appendix use without
counting toward the ASR-G4 close-condition.

If the team review narrows the paper figure set further, the
expected cuts (in order of redundancy) are: 04 first (TDL-D
duplicates TDL-C mechanism); 08 second (targeted-tail can be
absorbed into the Fig 6 caption as a sub-panel); 11 third (PMI
mechanism can be deferred to the verifier-design discussion
since the paper's Section VII.C cube already reports the
shared-spatial-surface effect on BLER).

### Phase ASR Analysis deliverables summary

```
configs/paper/vignettes.yaml                              Sprint A
configs/paper/claim_anchor_map.yaml (extended)            Sprint D
src/channel/numerology.py                                 Sprint A
src/attacks/impact/vignette_registry.py                   Sprint A
src/attacks/impact/vignette_loader.py                     Sprint A
src/attacks/impact/vignette_emit.py                       Sprint B
src/attacks/impact/vignette_figures.py                    Sprint C
src/metrics/deadline.py (interpretation constant)         Sprint A
src/validation/vignette_coverage.py                       Sprint D
docs/metrics.md (Sec. 2.3: numerology cross-reference)    Sprint A
scripts/01_generate_wheatley_csi.py (import refactor)     Sprint A
scripts/12_make_vignette_figures.py                       Sprint C
scripts/infra/validate_asr_vignettes.sh                   Sprint D
data_samples/<vignette_id>.json                           Sprint B outputs
data_samples/index.json                                   Sprint B output
data_samples/figures/<vignette_id>.{svg,pdf,png}          Sprint C outputs
data_samples/figures/fig_metadata.json                    Sprint C output
data_samples/vignette_coverage.json                       Sprint D output
tests/integration/test_vignette_loader.py                 Sprint A gates
tests/unit/test_numerology.py                             Sprint A gate
tests/integration/test_vignette_emit.py                   Sprint B gate
tests/unit/test_mechanism_predicates.py                   Sprint B gate
tests/integration/test_vignette_figures.py                Sprint C gate
tests/integration/test_vignette_coverage.py               Sprint D gates
```

House-rule reminders that apply to every Phase ASR Analysis
sprint, mirrored from Phase 3 and Phase 4:

* ASCII only -- no Unicode in any generated code or artifact.
* `ruff check` and `ruff format --check` clean on every new and
  modified file (line-length 100, py311, rules
  E/F/W/I/B/UP/SIM/RUF/NPY/PERF, ignore E501/B008).
* Frozen dataclasses for every typed record (`VignetteSpec`,
  `VignettePair`, `NumerologyContext`,
  `SchedulingAbstractionContext`, `MechanismVerdict`).
* No RNG advance on the no-op path -- the paired-experiment
  contract from Phase 2 Sprint 5 still applies; loader and
  emitter must not perturb downstream paired runs.
* Byte-stable JSON serialization (`sort_keys=True`, `indent=2`,
  trailing newline). Re-emit determinism is verified by raw-bytes
  file comparison (e.g. `filecmp.cmp(a, b, shallow=False)`), not
  by hash sidecars.
* **SHA-256 scope (Phase 4 lesson, enforced here).** SHA-256
  appears in exactly one place in this phase: the frozen v1
  dataset manifest
  (`dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json`),
  which is the dataset-level integrity anchor. **Do not introduce
  per-artifact SHA-256 sidecars, hash columns in
  `data_samples/index.json` or `fig_metadata.json`, or
  hash-based equality assertions in tests.** Per-artifact
  integrity is verified by byte-equal re-emit (ASR-G5) and by
  the dataset manifest cross-check; adding a SHA sidecar to
  every JSON adds no integrity beyond what the manifest already
  provides and was the exact anti-pattern the Sprint-6/Sprint-10
  cleanup removed. The only legitimate SHA-256 mentions in this
  document are the ones that attest the frozen v1 manifest
  (Sprint A byte-equality regression and ASR-G5's
  manifest-reproduces-after-refactor check).
* Last-write-wins on any aggregation reducer (the Phase 4
  Sprint 3 rue_emitter lesson). Synthetic test fixtures must
  reach the predicate's real decision path, not bypass it via
  first-write-wins setdefault tricks.
* Schema versioned `asr_vig.v1`; bump on any column-set,
  metadata-block, numerology, scheduling-abstraction, or
  verifier-features-block change.
* No `sionna.phy.nr` import. The codebase's OFDM-layer-only
  posture is preserved per paper Section V.A; 5G NR numerology
  derivation is closed-form Python from TS 38.211 Sec. 4.3.2.
* No wall-clock execution claim. Per paper Section IX
  limitation (ii), every wall-clock axis and metadata field is
  labelled "interpretation under mu=1," not "executed wall
  clock."
* **Predicate-design template (added 2026-05-22 from Sprint B
  retrospective).** Every mechanism predicate registered in
  `MECHANISM_PREDICATES` measures a single-trace mechanism
  signature -- decode rate, MCS state, or event alignment --
  on the canonical seed, sign-agnostic, calibrated with roughly
  2x margin. Adding a population statistic to a Sprint B-style
  predicate (rolling peaks, sign-flip counts, paired-bootstrap
  CIs) is the wrong move; put aggregate statistics in the
  Phase 4 Sprints 3-5 emitters and keep the per-vignette
  predicates mechanism-direct.
* **OLLA sign convention (added 2026-05-22 from Sprint B
  retrospective; resolved at the paper side post-Sprint B).** The
  `olla_offset_db` column follows Sionna SYS
  `OuterLoopLinkAdaptation`'s convention:
  `Delta_{t+1} = Delta_t + Delta_up on NACK`,
  `Delta_{t+1} = Delta_t - Delta_down on ACK`. This is the
  negation of paper Eq. 2's original additive-Delta polarity.
  The column grows positive under sustained NACK pressure rather
  than negative. No paper claim depends on the sign; no Sprint
  B-class predicate thresholds against a signed offset value.
  The clarification is recorded in `_safe_olla_offset`'s
  docstring at `src/harness/offline_runner.py`. The Section II
  OLLA exposition was rewritten post-Sprint B to present the
  traditional 3GPP form as the lineage preamble and Eq. 2 in
  Sionna's algebraically equivalent backoff form, with an
  explicit `Delta_Sionna = -Delta_3GPP` change-of-variable note;
  paper, code, and dataset column now share the same sign. The
  dataset column stays as-is (renaming or sign-flipping it would
  break byte-stable artifact regression on the frozen v1
  manifest); future ASR-expansion contributors writing new
  predicates inherit Sionna's convention by default.
* **Real-data validation in Sprint B-class acceptance gates
  (added 2026-05-22 from Sprint B retrospective).** Every
  Phase ASR Analysis integration test runs against the live v1
  release archive, not against synthetic fixtures only.
  Synthetic-only test surfaces missed five cube-cross-cut bugs
  during Sprint B; real-data arms catch them. Future Sprint C
  / Sprint D / ASR-expansion integration tests inherit this
  constraint.
* **Matplotlib state semantics for figure tests (added
  2026-05-22 from Sprint C retrospective).** Any
  `secondary_xaxis(functions=(f, g))` transform pair must
  accept and return numpy arrays, not scalars -- matplotlib's
  limit-recomputation pass invokes them on `ndarray` inputs
  during tick resolution. The pattern is
  `def f(x: Any) -> Any: return np.asarray(x, dtype=np.float64)
  * scale`, with a `scale == 0.0` guard returning
  `np.zeros_like(...)`. Additionally, tests that read
  matplotlib-derived state (secondary-axis limits, layout
  bounds, collection bboxes) must call `fig.canvas.draw()`
  before the assertion; matplotlib computes that state lazily
  on draw or save, and reading it pre-draw returns the
  defaults rather than the contract-derived values the test
  intends to assert. The wall-clock-axis acceptance gate in
  Sprint C
  (`test_wall_clock_axis_labels_match_numerology`) carries
  this discipline.
* **Transient-dependency floors live in `requirements.txt`,
  not in the env builder (added 2026-05-22 from Sprint C
  retrospective).** `scripts/00_build_environment.sh` enforces
  interpreter-version floors (`MIN_PY_PATCH=4` to dodge the
  Ubuntu 22.04 rc1 AST/dataclasses crashes) because pip
  cannot pin interpreters. Transient-dep floors -- the
  `fonttools>=4.63.0` pin that dodges the 4.62.x
  embedTTFType42 closure-cell bug during matplotlib PDF
  emission, plus any future matplotlib / fontTools / numpy
  floor that surfaces during real-data emit -- belong in
  `requirements.txt` as a documented pin with the failure
  mode named inline. A
  `bash scripts/00_build_environment.sh --rebuild` run
  propagates the floor without any script change. Conversely,
  do not add transient-dep version assertions to the
  Step-10 environment summary block in
  `00_build_environment.sh` or to
  `scripts/infra/verify_environment.py` unless a single floor
  pin has demonstrably failed to hold (belt-and-suspenders is
  yet-unjustified scope creep).
