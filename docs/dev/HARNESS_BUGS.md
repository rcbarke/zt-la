# HARNESS_BUGS.md

## Document Purpose

This is the formal root-cause record for three independent implementation
bugs identified and fixed in the Wheatley-CSI offline harness during the
2026-05-22 -- 2026-05-25 Sprint 9.5 bug hunt. Each bug rendered a class of
scientific claim unsupportable on the pre-fix dataset; the v1.2 freeze
(following the full regen) is the first dataset release that supports the
paper's three-way controller-separation claim across every Tier-A and
Tier-B (channel, attack, baseline) cell.

The document is structured as one section per bug. Each section is
self-contained: a reader six months from now should be able to understand
what went wrong, why existing tests missed it, what was changed, and what
the regen implications were, without consulting any conversation context.

A cross-cutting "patterns and mitigations" section at the end catalogs
the common failure modes and lists the regression tests / acceptance
gates added to prevent reintroduction.

---

## Discovery Sequence

```
2026-05-22  Sprint 9.5 Phase A           BUG #3 (urban canyon SINR pipeline)
2026-05-25  AM  Mechanism-vignette QA    BUG #1 (OLLA delta_up compression)
2026-05-25  PM  Post-regen diagnostic    BUG #2 (Stage 4d controller-input bypass)
```

All three bugs were discovered post-Sprint-9.4 within a 96-hour window
during preparation of the INFOCOM 2027 paper's mechanism vignettes
(`data_samples/`). The first sighting in each case was an anomaly in a
per-shard time series that contradicted a published or derivable physical
expectation.

---

## Summary Table

| # | Bug | Subsystem | Discovery anchor | Severity | Affected dataset cells (v1.1) |
|---|-----|-----------|------------------|----------|------------------------------|
| 1 | OLLA `delta_up` 9x compression | Link-adaptation YAML | Fig. 7(a) vignette showed BLER cliff persisting > 100 slots | High: rendered OLLA cliff numbers off by a factor of ~9 in slot count | 4,481 OLLA scenarios (all channels) |
| 2 | Stage 4d controller-input bypass | Multi-rank scheduler | TDL-C OLLA offset bit-identical across 15 over_report strengths | Critical: CSI-bias attacks invisible to the controller on every multi-rank channel | CSI-bias attacks (over_report, under_report, oscillatory, targeted_tail) x multi-rank channels (TDL-C, TDL-D, CDL-A, urban_canyon_multiue_mimo) |
| 3 | Urban-canyon SINR pipeline (3 defects) | Sionna RT channel realization | Every `urban_canyon_multiue` null-leg cell at BLER = 1.0 | Critical: every multi-UE shard rendered unusable | 5,712 urban_canyon_multiue scenarios (lockstep `tier_a_multiue` block + Phase B `tier_a_multiue_selective_csi` block) |

The three bugs are independent in their mechanisms but compose: prior to
the v1.2 regen, the harness produced a dataset in which OLLA's response
to CSI tampering was both **9x slower than it should be** (Bug 1) and
**completely absent on multi-rank channels** (Bug 2), while the multi-UE
fairness analysis ran on **floor-clamped junk SINR** (Bug 3).

---

# Bug 1: OLLA `delta_up` 9x Magnitude Compression

## Symptom

The canonical Fig. 7(a) mechanism vignette
(`data_samples/over_report_olla_awgn_9db_s0.json`) showed OLLA's BLER
cliff persisting essentially flat across the full 200-slot trace, with
the controller's offset climbing imperceptibly. The published claim in
the paper draft was that a 9 dB sustained over_report would drive OLLA's
BLER to 54-60% by slot ~10 and persist there through the trace; the
trace instead showed OLLA still chasing the bias at slot 200 with the
offset at less than 1 dB of accumulated compensation, despite ~100 NACKs.

A `2026-05-25` diagnostic over the canonical seed confirmed: OLLA's
offset took approximately 80 successfully-NACKed slots to absorb 9 dB
of bias, where the standards-compliant value at Sionna SYS's
`OuterLoopLinkAdaptation` default would be **9 NACKs**. Empirically,
the actual `delta_up` value was off by exactly 9x.

## Root Cause: Sionna SYS Sign Convention vs 3GPP Sign Convention

Sionna SYS implements OLLA in the **positive-backoff form** (see
`third_party/sionna/src/sionna/sys/link_adaptation.py` lines 308-313 and
326). In this form:

```
sinr_eff_olla = sinr_eff_reported - delta_offset    # subtract backoff margin
delta_offset += delta_up    on NACK   (backoff grows; conservative)
delta_offset -= delta_down  on ACK    (backoff shrinks; aggressive)
```

The Sampath ratio for asymptotic convergence to a target BLER `tau` is

```
delta_down / delta_up = tau / (1 - tau)
```

At `tau = 0.1` (URLLC operating point), this gives `delta_down / delta_up
= 1/9`, so at the Sionna default `delta_up = 1.0 dB` the corresponding
`delta_down` = `0.111 dB`.

The pre-fix YAML at `configs/baselines/olla.yaml` had:

```yaml
delta_up: 0.111   # WRONG -- this is the value of delta_down at tau=0.1
```

The author of the YAML appears to have confused `delta_up` with the
3GPP-convention "ACK adjustment magnitude" (which IS `0.111 dB` at
`tau=0.1`). In the 3GPP convention, `delta_t` is a signed correction
ADDED to the reported SINR (positive on ACK, negative on NACK); the
positive-direction step is the ACK step. In the Sionna positive-backoff
convention, `delta_up` is the NACK step (offset grows on NACK).

The two conventions are mathematically equivalent (`delta_Sionna_t =
-delta_3GPP_t`) but the parameter names map to opposite sign-direction
events. The YAML was written to the 3GPP naming and Sionna interpreted it
as positive-backoff, compressing the NACK step by a factor of 9.

## Affected Dataset Scope

Every OLLA shard in v1.0 / v1.1 was affected:

- All 4,481 OLLA scenarios across all channels (AWGN, TDL-C, TDL-D,
  CDL-A, urban_canyon_multiue, urban_canyon_multiue_mimo)
- All attack operators (the compression bug is OLLA-internal, independent
  of attack type)
- All seeds

The 8,962 SALAD and SALAD-CQI shards were unaffected (those controllers
use the `delta_nack` parameter through a different code path that was
correctly set to `1.0`).

## Why Existing Tests Missed It

1. **YAML override mismatch in unit tests.** Every unit and integration
   test exercising OLLA constructed the `OLLALinkAdapter` directly with
   an explicit `delta_up=1.0` kwarg, bypassing the YAML. Six tests
   (`tests/integration/test_paired_run.py:193` and five others) carried
   an inline comment `delta_up = 1.0 dB matches the paper`, which was
   technically correct but masked the fact that the YAML drove production
   data with the wrong value.

2. **No CI gate over Sionna OLLA semantics.** The harness had no
   acceptance gate asserting that OLLA's recovery time from an N-dB step
   disturbance was approximately N NACKs at `tau = 0.1`. Without such a
   property test, a 9x compression of the NACK step looked superficially
   like "OLLA is just slow."

3. **Mechanism vignettes weren't generated until Sprint 9.5.** The
   `data_samples/` per-shard time-series artifacts were the first place
   the OLLA offset trajectory was visualized at single-slot resolution
   against a known-physics expectation. Aggregate metrics (BLER, RUE
   waste) hide the slot-count signature.

## Fix

Single-line YAML correction at `configs/baselines/olla.yaml`:

```yaml
# Sionna SYS OuterLoopLinkAdaptation NACK step. In Sionna's positive-
# backoff form, delta_up is added to the offset on NACK and delta_down
# subtracted on ACK. At tau = 0.1 the Sampath ratio fixes
# delta_down / delta_up = 1/9, so delta_down = 0.111 dB is derived
# inside Sionna from this delta_up and the configured target BLER.
# DO NOT set delta_up to 0.111 (the value of delta_down at tau = 0.1);
# that compresses the NACK step by 9x and is the 2026-05-25 v1.1 bug.
delta_up: 1.0
```

Plus a comment header documenting the convention so future contributors
don't repeat the confusion.

## Validation

After the fix, the canonical Fig. 7(a) vignette shows OLLA's offset
climbing from 0 to ~7.8 dB over the first ~25 slots, BLER spiking to
~0.67 in the first 100-slot window, then settling. This matches the
standards-compliant expectation of approximately 9 NACKs per dB of
accumulated compensation.

The published Fig. 7(a) caption was updated to reflect the corrected
offset trajectory (`olla_offset_at_end` increased from < 1 dB to ~7.8 dB
on the canonical seed) and the new transient-vs-steady-state framing in
Section VII.B.

## Regression Coverage

- `tests/integration/test_paired_run.py:193` (existing): asserts
  `delta_up = 1.0` at construction.
- **New (recommended for v1.2):** an acceptance gate asserting that the
  OLLA offset converges to within 1 dB of the injected step disturbance
  within `b * 1.1 + 5` slots for a step of `b` dB, on AWGN at the
  Sionna SYS default `tau = 0.1`. This pins the Sampath-ratio physics
  to dataset content rather than just to constructor kwargs.

## Regen Scope (Bug 1 alone)

Originally 4,481 OLLA scenarios. The full v1.2 regen (driven jointly by
Bugs 1, 2, and 3) covers all 13,443 scenarios.

---

# Bug 2: Stage 4d Controller-Input Bypass on Multi-Rank Channels

## Symptom

A `2026-05-25` post-OLLA-delta_up-fix diagnostic
(`scripts/infra/diagnose_olla_delta_up_fix.py`) showed that on TDL-C and
TDL-D, the OLLA offset trajectory was **bit-identical to 10 decimal
places** between the null leg (strength=0) and a +30 dB over_report leg:

```
TDL-C seed 0:  olla_offset_at_end = 1.1111078262329102  at strength 0
TDL-C seed 0:  olla_offset_at_end = 1.1111078262329102  at strength 30
```

The mean delta-CQI scaled linearly with strength (`+9` at 9 dB,
`+30` at 30 dB), confirming the attack operator was firing on the report.
But OLLA's response was indistinguishable from "no attack reached the
controller at all."

Initial hypothesis (rejected on close inspection): CQI quantizer
saturation. Counter-evidence: AWGN's honest CQI was inferred to be ~9
(saturation gap to 15 = +6), TDL-C's was ~7.5 (saturation gap = +7.55),
so TDL-C had MORE headroom for over_report to bite than AWGN -- yet AWGN
showed a clean cliff and TDL-C showed nothing.

A second diagnostic (`scripts/infra/diagnose_attack_application.py`)
walked the manifest entry-by-entry. It confirmed every shard had unique
content (distinct SHA-256 prefix per strength), distinct paths, distinct
attacked CQI columns, and that the over_report operator was correctly
modifying the reported SINR by the configured strength on every slot.
The diagnostic verdict was `H1: diagnostic bug` (the first diagnostic
had a path-resolution issue) -- but inspecting the per-shard OLLA offset
trajectory inside the verification diagnostic showed they too were
bit-identical across strengths. The conclusion: **the data was correctly
generated, and OLLA was genuinely not responding to the attack on
multi-rank channels.** The reason had to live in the per-slot wiring
between `attacked.sinr_reconstructed_db` and `controller.select_mcs`.

## Root Cause: Sprint 9.2 Four-Stage Scheduler Wiring Regression

The Sprint 9.2 four-stage scheduler was introduced to model spatial
attack surfaces (RI inflation, PMI randomization). It added a Stage 4c
that computes a per-layer SINR distribution from `sinr_true_db`:

```python
# src/harness/offline_runner.py, Stage 4c (correct):
per_layer_sinr_db, n_useful_layers = compute_per_layer_sinr_db(
    total_sinr_db=float(sinr_true_db),    # channel-grounded truth
    scheduled_rank=int(scheduled_rank),
    true_rank=int(rank),
    per_layer_mismatch_db=per_layer_mismatch_db,
    singular_values_db=singular_values_db,
)
```

This per-layer vector was correctly designed to feed **Stage 5 BLER
outcome**: decode physics happens at the true per-layer SINR with rank-
overflow and codebook-mismatch penalties applied.

The Stage 4d wiring then **also fed `mean(per_layer_sinr_db)` to the
controller's `select_mcs`** for every channel that didn't hit the
SISO + `ignore_report` byte-equality branch:

```python
# Stage 4d (THE BUG):
if str(rank_selection_policy) == "ignore_report" and str(codebook_name) == "siso":
    sinr_for_controller = float(attacked.sinr_reconstructed_db)   # v1.1 path -- correct
elif int(n_useful_layers) == 1:
    sinr_for_controller = float(per_layer_sinr_db[0])              # truth, not report
else:
    sinr_for_controller = float(np.mean(per_layer_sinr_db[: int(n_useful_layers)]))  # truth, not report
```

Because `per_layer_sinr_db` is derived from `sinr_true_db`, the
controller on TDL-C, TDL-D, CDL-A, and `urban_canyon_multiue_mimo`
**never saw the attacker-perturbed report**. Every CSI-bias attack
(over_report, under_report, oscillatory, targeted_tail) silently no-oped
at the MCS-selection layer on every multi-rank channel.

The schema docstring at `WheatleyCSIRecord.sinr_reconstructed_db_attacked`
already documented the correct contract -- *"what the link-adaptation
controller consumed this slot (dB)"* -- and the Stage 4d implementation
just diverged from it.

## Why Existing Tests Missed It

1. **G7 sub-assertions tested spatial attacks only.** The Sprint 9.2 G7
   acceptance suite (`tests/integration/test_sprint_9_2_g7.py`) tested
   RI inflate, PMI randomize, and the MILCOM Fig. 7 case 9 calibration.
   All three exercise the spatial-attack path (Stage 4a + Stage 4b +
   Stage 4c + Stage 5), which is unaffected by the Stage 4d bug.
   No G7 sub-assertion exercised a CSI-bias attack on a multi-rank
   channel.

2. **G7(5) byte-equality covered only SISO.** The "CSI-only over_report
   should still propagate to MCS" closing assertion in
   `test_g7_subassertion_5_legacy_policy_byte_equality` only ran on
   AWGN + `ignore_report` + SISO -- the exact branch the bug preserved.

3. **Aggregate gate (b) test was numerically marginal.** Pre-OLLA-fix,
   the slow delta_up=0.111 OLLA accumulated visible RUE waste even from
   noise alone, so the paired-bootstrap directional CI on TDL-C / TDL-D
   was technically positive (driven by SALAD's slightly-lower null-leg
   RUE), masking that the attacked-leg OLLA wasn't responding. Post-OLLA-
   fix, the gate failed on TDL-C/TDL-D, which is what triggered the
   investigation.

## Fix Iteration

### Initial fix (Option A) -- correct intent, wrong layer

The first fix unconditionally collapsed Stage 4d to use
`attacked.sinr_reconstructed_db`:

```python
# Option A:
sinr_for_controller = float(attacked.sinr_reconstructed_db)
```

This restored CSI-bias propagation to the controller on every channel.
However, it broke G7 sub-assertion 3 (MILCOM Fig. 7 case 9 null-leg
calibration: BLER < 0.15): the null leg on rank-2 channels now had the
controller seeing the full reported SINR (22 dB) instead of the per-
layer mean (19 dB on rank-2), driving a ~2 MCS-index increase that
pushed null-leg BLER from ~0.10 to 0.195. The fix worked but
disrespected the architectural symmetry the Sprint 9.2 design intended.

### Final fix (Option B) -- correct intent, correct layer

The architecturally honest fix is that **Stage 4c needs to compute two
per-layer SINR vectors**: one from the truth (for Stage 5 decode) and
one from the report (for Stage 4d controller input):

```python
# Stage 4c-true (existing, unchanged): per-layer SINR for Stage 5 BLER outcome.
# Uses sinr_true_db with rank-overflow penalty and codebook-mismatch penalty.
per_layer_sinr_db, n_useful_layers = compute_per_layer_sinr_db(
    total_sinr_db=float(sinr_true_db),
    scheduled_rank=int(scheduled_rank),
    true_rank=int(rank),
    per_layer_mismatch_db=per_layer_mismatch_db,
    singular_values_db=singular_values_db,
)

# Stage 4c-reported (NEW): per-layer SINR from the controller's perspective.
# The controller sees the attacker-perturbed report AS truth, so:
#   * total_sinr_db = attacked.sinr_reconstructed_db (the report)
#   * scheduled_rank == true_rank (no overflow penalty in the report's view)
#   * per_layer_mismatch_db = 0  (no codebook mismatch in the report's view)
if int(scheduled_rank) > 0:
    _zero_mismatch_for_reported_view = np.zeros(int(scheduled_rank), dtype=np.float64)
    per_layer_sinr_db_reported, _ = compute_per_layer_sinr_db(
        total_sinr_db=float(attacked.sinr_reconstructed_db),
        scheduled_rank=int(scheduled_rank),
        true_rank=int(scheduled_rank),
        per_layer_mismatch_db=_zero_mismatch_for_reported_view,
        singular_values_db=None,
    )
    sinr_for_controller = float(np.mean(per_layer_sinr_db_reported))
else:
    sinr_for_controller = float(attacked.sinr_reconstructed_db)
```

Properties Option B preserves:

- **SISO byte-equality.** `split(s, 1, 1, [0]) = [s]`, mean = `s`. The
  SISO + `ignore_report` path is unchanged byte-for-byte.
- **G7(3) null-leg calibration.** On the null leg
  `attacked.sinr_reconstructed_db == honest.sinr_reconstructed_db`,
  which after the per-layer split matches the pre-fix Sprint 9.2 value.
  The MILCOM Fig. 7 case 9 null-leg BLER is unchanged.
- **CSI-bias propagation.** Paired-leg shifts in
  `attacked.sinr_reconstructed_db` propagate 1:1 into the controller
  input (delta-propagation property tested in the unit suite).
- **RI/PMI spatial attacks.** Continue to drive Stage 5 BLER outcome
  via the truth-derived per-layer vector with rank-overflow and
  codebook-mismatch penalties. G7(1), G7(2), G7(4) pass unchanged.

## Affected Dataset Scope

CSI-bias attacks on multi-rank channels:

- Tier-B: `tdl_c`, `tdl_d` x {`over_report`, `under_report`,
  `oscillatory`, `targeted_tail`} x {`olla`, `salad`, `salad_cqi`}
  x 5 seeds x strength grids
- Tier-A: `cdl_a` x same
- Tier-A: `urban_canyon_multiue_mimo` x same (none materialized
  in v1.1 -- the rank-2 MIMO channel only carries spatial attacks
  in the v1 sweep, so this coverage gap accidentally prevented
  bug-affected shards on that channel)

Unaffected (no regen needed for this bug alone):

- AWGN -- ue_rank=1, hits the v1.1 byte-equality branch.
- `urban_canyon_multiue` -- rank-1 SISO per UE.
- All RI/PMI/HARQ attacks on any channel -- propagate through
  Stage 4a/4b/5, not through Stage 4d.

## Regression Coverage Added

- `tests/unit/test_stage_4d_controller_sinr.py` (5 tests):
  - SISO + null: `sinr_eff_db_reported == attacked.sinr_reconstructed_db`
  - Rank-2 + null: `sinr_eff_db_reported == attacked - 10*log10(rank)`
    (Option B per-layer split signature)
  - Rank-2 + over_report: paired-leg delta-propagation property
    (`controller_input_shift == reported_shift` slot-by-slot)
  - SISO + over_report and rank-2 + over_report: MCS divergence
    between null and attacked legs

- `tests/integration/test_csi_bias_reaches_controller_multirank.py`
  (5 tests):
  - Multi-rank + over_report: paired-leg MCS divergence, directional
    sign (MCS up under over_report)
  - Multi-rank + under_report: paired-leg MCS divergence, opposite
    sign (MCS down under under_report)
  - Multi-rank null baseline non-degenerate (guards against vacuous
    passes if the mock controller falls through to mcs_min)
  - SISO branch still propagates post-fix (catches accidental SISO
    regression from the unconditional fix)
  - Stage 5 BLER outcome continues to use `sinr_true_db` (guards
    against accidentally routing the attacked SINR into decode physics)

---

# Bug 3: Urban-Canyon SINR Pipeline -- Three Independent Defects

## Symptom

Every `urban_canyon_multiue` scenario in the v1.0 dataset reported
BLER = 1.0 on every slot, including the null leg. The Jain fairness
acceptance gate (e), the multi-UE Jain analysis, and the per-UE
selective tampering analysis all collapsed: there was no signal to
measure because nothing decoded.

Initial hypothesis (rejected after two iterations): BS transmit-power
calibration was wrong, raising the noise floor relative to the receive
signal. Each iteration of the calibration fix (increasing
`bs_power_dbm` from `10` to `46` to `80` dBm) produced byte-identical
SINR distributions, which is itself a clue: nothing in the SINR
pipeline actually depended on `bs_power_dbm`.

## Root Cause: Three Stacked Defects

A read-through RCA against the post-regen shards identified three
distinct defects, each independently capable of producing the BLER=1.0
signature.

### Defect 3a: Global vs Per-UE Power Normalization

`compute_effective_sinr_per_slot` assumes a unit-power channel contract:
`E[|h|^2] = 1`. AWGN, TDL, and CDL channels satisfy this by construction
(Sionna PHY normalizes the TR 38.901 PDPs).

Sionna RT's `paths.cfr()`, however, returns the electromagnetically-
simulated CFR with **absolute path loss baked into the magnitudes**.
For the urban-canyon 88-m link this produces `mean(|h|^2) ~ 1e-7`.
Multiplied by `mean_snr_lin = 10^(12 dB / 10) = 16`, the result was
~1.6e-6, at the `eps_db = 1e-6` underflow guard. The downstream
`torch.clamp` pinned `sinr_true_db` at `-60 dB` for every slot.

The first Sprint 9.5 fix added a global `normalize_cfr_to_unit_power`
helper that reduces `mean(|h|^2)` over the entire 7-D channel tensor.
This was necessary but **NOT sufficient**: the global reduction
includes the UE axis, so all 4 UEs share one power scalar. A UE
with a stronger geometry pulls the scalar up and starves the others.
Sionna's own `paths.cfr(normalize=True)` normalizes per-receiver, not
globally.

**Fix.** `normalize_cfr_to_unit_power` gained a `per_ue=True` mode
that reduces over every axis except the UE axis. The RT cache fill
site at `src/channel/sionna_rt_scenes.py::_rt_cache_get_or_build`
was updated to pass `per_ue=True`. Each UE now independently
satisfies `E[|h|^2] = 1`, so each UE's linear trajectory-mean
effective SINR equals `mean_snr_db` exactly.

### Defect 3b: Trajectory Geometry / NLoS Shadow

Per-UE normalization fixes the linear-domain mean but does not bound
the dB-domain mean or the per-slot dynamic range. Several trajectories
in the original bank ran far off the main street (the worst started
55 m down a side street, deep in NLoS shadow). ~80% of that UE's
trajectory energy sat in 2 LoS slots; the remaining ~98% of slots
were 30+ dB down. Gate (k) and BLER outcomes see the per-slot dB
values and genuinely could not pass on such a UE -- the per-slot
SINR variation alone exceeded any controller's response budget.

**Fix.** The trajectory bank in
`src/channel/sionna_rt_scenes.py::urban_street_canyon_preset` was
replaced with 5 distinct LoS-preserving variants. Every UE stays on
or near the main street (BS distance ~25-52 m). Post-fix validated
operating points: every UE lands at arithmetic-mean SINR ~9.6-11.7 dB,
5-16 dB trajectory range, zero slots below -2 dB -- structurally
comparable to the TDL-C / CDL-A reference channels.

### Defect 3c: Seed-Invariant RT Channel

The urban-canyon scene is purely specular (no diffuse / scattering /
refraction). Sionna RT's path solver is deterministic on such scenes:
the `seed` kwarg controls nothing stochastic in the channel itself.
The runner also never forwarded `seed_idx` to the preset, so every
sweep seed used the identical trajectory layout. Net effect: every
seed of every cell shared one byte-identical channel; the "5 seeds"
provided zero channel diversity. Paired-bootstrap CIs were therefore
running over a single channel realization with only HARQ-RNG
variation between seeds, which understated the true variance.

**Fix.** The runner
(`scripts/01_generate_wheatley_csi.py::_execute_multiue_scenario`)
now forwards `seed_idx = spec.seed` to the preset. The preset indexes
its 5-variant trajectory bank by `seed_idx % 5`. Distinct sweep seeds
now get genuinely distinct channel realizations. HARQ and
measurement-noise RNGs continue to vary per seed as before,
independent of geometry.

## Why Existing Tests Missed It

1. **Acceptance gate (k) was originally set at BLER < 0.50.** The
   urban-canyon BLER=1.0 floor was visible in the dataset but the
   gate threshold was too loose to catch it as a hard failure.
   The Sprint 9.5 Phase A fix tightened gate (k) to BLER < 0.15 and
   added the "no slots below -2 dB" trajectory-range invariant.

2. **No pre-regen validation of Sionna RT power normalization.**
   The RT cache was treated as a black-box channel realization. The
   contract `mean(|h|^2) == 1` per UE was never asserted as a
   precondition before the channel entered the SINR pipeline. The
   Sprint 9.5 Phase A fix added
   `scripts/infra/validate_rt_sinr.py` with four explicit contract
   checks (C1 per-UE linear mean, C2 dB-domain mean above floor,
   C3 trajectory range bounded, C4 seed diversity present), and
   gated the third regen on all four going green.

3. **Misleading metadata field.** A `bs_power_dbm` field on the
   urban-canyon YAML appeared to be a calibration knob; in reality
   Sionna RT's `paths.cfr()` returns the unit-tx CFR and the
   operating point is set entirely by `mean_snr_db` after per-UE
   unit-power normalization. The first three calibration attempts
   (10 -> 46 -> 80 dBm) all produced byte-identical output, which
   should have been an immediate red flag. The field is retained
   in v1.2 as honest metadata for the paper's implementation-details
   section but does NOT enter the SINR pipeline.

## Affected Dataset Scope

5,712 urban_canyon_multiue scenarios:

- 312 lockstep `tier_a_multiue` (all 4 UEs share the same attack
  operator)
- 5,400 selective `tier_a_multiue_selective_csi` (single target UE
  receives the attack)

Every one of these scenarios was previously hitting the SINR floor
and produced BLER = 1.0. The Phase B selective set could not have
produced meaningful per-UE differentiation pre-fix because every UE's
SINR was clamped to the same -60 dB floor value.

Unaffected:

- All Sionna PHY channels (AWGN, TDL-C, TDL-D, CDL-A) -- unit-power
  by construction.
- `cdl_a_rt` (the single-UE RT channel) -- bypasses the multi-UE
  RT cache and the global normalization helper, so its v1.1 shards
  remain byte-equal.

## Regression Coverage Added

- `tests/unit/test_normalize_cfr_to_unit_power.py` (8 tests):
  Pins the contract `mean(|h|^2) == 1` for both global and per-UE
  modes; asserts that per-UE mode preserves per-UE independence
  (one UE's power scalar cannot affect another UE's normalization).

- `tests/integration/test_sprint_9_5.py` (32 tests):
  End-to-end coverage of the diagnostic, the trajectory bank, gate
  (k) tightening, and the Jain fairness analysis on the rebuilt
  channel.

- `scripts/infra/validate_rt_sinr.py` (pre-regen gate):
  C1-C4 contracts must report green before any urban-canyon regen
  proceeds. This is now run as a CI gate before
  `01_generate_wheatley_csi.py` dispatches an RT scenario.

---

# Cross-Cutting Patterns and Mitigations

## Failure Mode Catalog

| Pattern | Bug instances | Mitigation |
|---------|---------------|------------|
| **YAML / constructor convention mismatch** | Bug 1 (Sionna OLLA naming) | Header comments on every YAML documenting the Sionna parameter semantics; CI property test of OLLA recovery time vs step disturbance. |
| **Refactor moves authority but tests follow the old surface** | Bug 2 (Sprint 9.2 four-stage scheduler) | Schema-docstring contracts are now load-bearing assertions; tests target the documented column semantics rather than the implementation. |
| **Channel-realization invariants not asserted upstream of dataset entry** | Bug 3 (urban_canyon E[|h|^2] != 1) | Pre-regen validation script with contract checks (C1-C4) gates RT-driven scenarios. |
| **Unit tests bypass YAML / config** | Bug 1 (every OLLA test passed `delta_up=1.0` directly) | Add at least one integration test per controller that constructs the controller via the same YAML-loading path the runner uses. |
| **Aggregate metrics mask structural absence** | Bug 2 (gate (b) directional CI was technically positive on TDL even though the attack was invisible to OLLA) | Per-slot and per-shard predicate tests (mechanism vignettes) added to `data_samples/` for every headline claim. |
| **Loose acceptance-gate thresholds** | Bug 3 (gate (k) at BLER < 0.50 missed BLER=1.0 floor) | Gates tightened to physically-meaningful bounds, not "looser than the worst observed value". |

## Common Detection Signal

In all three bugs, the discovery anchor was **a single shard inspected
at single-slot resolution against a derivable physical expectation**:

- Bug 1: Fig. 7(a) OLLA offset trajectory in `data_samples/over_report_olla_awgn_9db_s0.json`
  showed offset climbing too slowly.
- Bug 2: TDL-C OLLA offset trajectory bit-identical across 15 over_report
  strengths in the post-OLLA-fix diagnostic JSON.
- Bug 3: BLER=1.0 on every urban_canyon_multiue null-leg slot.

The cross-cutting lesson: aggregate metrics (paired-bootstrap CIs,
average BLER, RUE-waste-share) can pass while the underlying mechanism
is completely broken. The `data_samples/` mechanism-vignette artifact
class introduced in Sprint 9.5 is now treated as load-bearing for every
headline claim, not as a presentation enhancement.

## Sprint 9.5 Mitigations Now Active

1. **Pre-regen validation gates** (`scripts/infra/validate_rt_sinr.py`,
   future analog for non-RT channels). Channel-realization contracts
   are asserted before any sweep dispatch.

2. **YAML convention headers.** Every baseline and channel YAML carries
   a comment block documenting the Sionna / 3GPP / harness semantics
   of every parameter, with explicit "DO NOT confuse with ..." entries
   for the parameters that have multiple naming conventions in the
   literature.

3. **Mechanism vignettes** under `data_samples/` for every Section VII
   headline claim. Each vignette is a per-slot time series + a
   self-attesting predicate that mechanically certifies the headline
   number on the canonical seed.

4. **Stage 4d contract regression suite** (this bug-hunt's deliverable).
   The Stage 4d controller-input wiring now has unit and integration
   regression coverage on both SISO and multi-rank paths, with both
   per-slot equality assertions (where applicable) and delta-propagation
   property assertions (where rank-aware aggregation makes raw equality
   inappropriate).

5. **Schema docstring as contract.** The
   `WheatleyCSIRecord.sinr_reconstructed_db_attacked` docstring
   (*"what the link-adaptation controller consumed this slot"*) was
   already correct pre-bug-2; the fix restored implementation conformance
   to documented contract. Future refactors must update the docstring
   if they change the contract, and tests target the documented
   semantics.

---

# v1.2 Regen Scope and Sign-Off Checklist

## Scope

All 13,443 scenarios in the v1 sweep are regenerated under the
combined v1.2 logic:

- OLLA `delta_up = 1.0` (Bug 1 fix)
- Stage 4d per-layer mean of attacker-perturbed report (Bug 2 fix)
- Urban-canyon per-UE normalization + LoS trajectory bank + seed
  forwarding (Bug 3 fix)

The dataset short SHA changes from v1.1 (`024cef5d5033`) to v1.2 (TBD
post-regen). Every shard's SHA-256 changes; v1.1 byte-equality is
intentionally NOT preserved.

## Pre-Regen Gate Checklist

- [ ] `pytest tests/unit/ tests/integration/ -v` reports 0 failures
- [ ] `scripts/infra/validate_rt_sinr.py` reports C1-C4 green on
      every multi-UE RT scenario
- [ ] `ruff check src/ tests/ scripts/` reports 0 errors
- [ ] `ruff format --check src/ tests/ scripts/` reports 0 errors
- [ ] OLLA `delta_up` confirmed at `1.0` in `configs/baselines/olla.yaml`
- [ ] Stage 4d controller-input wiring confirmed at Option B in
      `src/harness/offline_runner.py`
- [ ] Urban-canyon trajectory bank confirmed at 5 LoS-preserving
      variants in `src/channel/sionna_rt_scenes.py`
- [ ] Schema version bumped (proposed: `1.5`)
- [ ] DEVELOPMENT.md updated with v1.2 freeze entry

## Post-Regen Validation Checklist

- [ ] 13 acceptance gates (a)-(m) all pass on the regenerated manifest
- [ ] Gates (b) and (j) re-anchored against post-fix data (the v1.1
      thresholds were calibrated against bugged behavior and need
      empirical recalibration)
- [ ] Mechanism vignettes under `data_samples/` regenerated for every
      Section VII headline; predicate verdicts confirmed
- [ ] §VII headline numbers updated in the paper draft against the
      v1.2 data
- [ ] Release archive `wheatley_csi_v1__<new_short_sha>.json` written
      to `dataset/wheatley_csi/manifests/v1/release/`
- [ ] DEVELOPMENT.md v1.2 freeze entry includes the new short SHA

---

# Document Provenance

- **Created.** 2026-05-25
- **Author.** Sprint 9.5 bug-hunt session record
- **Scope.** All Wheatley-CSI offline-harness bugs identified between
  2026-05-22 and 2026-05-25.
- **Successor document.** When the v1.2 regen completes, this document
  is augmented (not replaced) with post-regen empirical results in
  a sibling `HARNESS_BUGS_v1_2_validation.md` artifact. The bug RCAs
  themselves remain in this file as the permanent record.
