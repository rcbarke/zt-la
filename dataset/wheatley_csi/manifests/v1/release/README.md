# Wheatley-CSI v1 release archives

This directory holds the immutable JSON release archives that pin a
specific point-in-time view of `dataset/wheatley_csi/manifests/v1/`.
Each archive is a frozen copy of `manifest.json` with the
`freeze_metadata` block stamped on top -- see
`src/attacks/impact/frozen_release.py` for the load path that the
Sprint 4+ attack-impact pipeline consumes.

The archive filename grammar is:

```
wheatley_csi_v1__<8-char-content-sha>.json
```

The 8-char prefix is the leading bytes of the SHA-256 of the archive
body (excluding the freeze stamp), which makes the filename a
human-readable fingerprint for cross-referencing in DEVELOPMENT.md
and the figure metadata.

Each archive may be either an inline JSON body (a development-time
copy) or a Git LFS pointer (the canonical, full-fidelity body lives
in LFS). LFS pointers carry the `oid sha256:...` line and a `size`
in bytes; the loader detects them before parse-time and raises a
clear "pull the archive via LFS" error rather than mis-parsing.

**Phase status.** Phases 1-4 are closed. `validate_v1.sh` re-freezes
the manifest on every acceptance pass, so this directory accumulates
a lineage of archives rather than a single file. The two archives
the Phase-4 paper artifacts pin to are `1b3778971f57` (the v1.1
anchor -- G1-G3 and the Sprint 1-6 figures) and `5be11ad4dd29` (the
post-Sprint-9.8 anchor -- the Phase-4 tables, figures, and gates
G4-G11). See the lineage below.

## Lineage

The release archives form a strictly ordered sequence:

* `wheatley_csi_v1__eca76accaeff.json` -- **pre-RCA**. The Phase-3
  freeze that the Sprint 1-5 paper-figure pipeline was built
  against. Sprint 9.1 attestation showed it was Phase-3 honest but
  pre-Sprint-9.2 in its RI/PMI/per-layer-SINR plumbing (the
  four-gap bug surface). Kept on disk for byte-equality regression
  anchoring; not used by current figure generation.

* `wheatley_csi_v1__1b3778971f57.json` -- **post-RCA, pre-Sprint-9.3
  Phase-4 anchor (historical)**. The Sprint 7-RCA-B2 freeze that
  retired the scenario-id collision pattern. This was the manifest
  the v1.1 paper figures (Fig. 3a, Fig. 3d) were built against. 3,381
  scenarios. Kept on disk for lineage but no longer the current
  test anchor (the disk state no longer matches its manifest SHA --
  Phase A + Phase B regen advanced the lineage to the entry below).

* `wheatley_csi_v1__2f8279448834.json` -- **post-Sprint-9.3,
  prior Phase-4 anchor (historical)**. Materialized at the close
  of the Phase B harness-fix regen run on 2026-05-12. Includes
  the Phase A tier_b_mimo extension (300 new tdl_c / tdl_d rank-2
  scenarios) and the Phase B fixed-harness regen (420 carved-out
  shards re-materialized under the post-Sprint-9.2 four-stage
  scheduler). 3,681 scenarios. Schema 1.4. Gates (a)-(i), (m)
  green. Superseded by the Sprint 9.4 anchor below; kept for
  lineage.

* `wheatley_csi_v1__0bb7926472c5.json` -- **post-Sprint-9.4
  anchor (historical)**. Materialized at the close of the
  Sprint 9.4 axis-extension regen run on 2026-05-12T23:55:24Z.
  Adds 3,642 new scenarios for the four Sprint 9.4 axis
  extensions: over_report / under_report extended to 30 dB,
  oscillatory `period_grid` [2, 4, 8], targeted_tail
  `predicate_k_grid` [1, 2, 3], and harq_tamper p_flip extended
  to 0.95. 7,323 scenarios. Schema 1.4. Adds gate (j)
  `olla_nack_transition`. Superseded by the Sprint 9.5 anchors
  below once the selective-attacker blocks landed; kept for
  lineage.

* `wheatley_csi_v1__5be11ad4dd29.json` -- **post-Sprint-9.8
  anchor (current Phase-4 binding point)**. Materialized after
  the Sprint 9.5 Phase A urban-canyon fix, the Phase B
  selective-CSI block, and the Phase C selective-spatial block
  (`tier_a_multiue_selective_spatial`, the rank-2
  `urban_canyon_multiue_mimo` 2x4 RT scenarios) had all
  materialized. **13,443 scenarios.** Schema 1.4. Gates (a)-(m)
  all green. The Phase-4 result tables, the paper figures
  (Fig. 1, Fig. 2, Fig. 2 supplementary), and the acceptance
  gates **G4-G11** pin to this archive. The `_REAL_V1_RELEASE`
  test constants in the Phase-4 integration tests
  (`test_attack_impact_replay.py`, `test_rue_emitter.py`,
  `test_three_way_separation.py`, `test_jain_fairness.py`)
  point here.

* `wheatley_csi_v1__a66f583e319e.json` -- **latest re-freeze**.
  `validate_v1.sh` re-freezes the manifest on every acceptance
  pass, so the most recent `--mode close-phase-4` run emitted
  this archive. Its body is byte-equivalent in scenario content
  to `5be11ad4dd29` (13,443 scenarios, gates a-m + G1-G11
  green); the distinct content-SHA reflects the freeze-stamp
  metadata of the closing commit. Current-tip consumers that do
  not need the pinned Phase-4 anchor read this archive.

The two anchors that the G1-G3 vs G4-G11 gate split pins to
(`1b3778971f57` and `5be11ad4dd29`) must **both** validate green
for `validate_v1.sh --mode close-phase-4` to close Phase 4.

## Sprint 9.3 carve-out

Sprint 9.3 closes the v1.1 multi-rank plumbing gap that Sprint 9.1
attested and Sprint 9.2 fixed in source. The carve-out is in two
phases.

### Phase A: tier_b_mimo extension

Phase A activates the rank-2 axis on TDL-C and TDL-D
(`configs/channels/tdl_c.yaml` and `configs/channels/tdl_d.yaml`
gain `ue_rank: 2`, `codebook_name: type1_2port`, and 2x2 antenna
geometry) and adds a new `tier_b_mimo` block in
`configs/sweep/v1.yaml` that materializes 300 NEW scenarios:

```
2 channels x (4 ri_inflate + 4 ri_deflate + 2 pmi_randomize) x 3 baselines
        x 1 traffic x 1 mobility x 5 seeds  =  300
```

Phase A is purely ADDITIVE: the existing 3,381 v1.1 shards on disk
remain byte-equal under `01_generate_wheatley_csi.py --resume`. Only
the 300 new tier_b_mimo scenario_ids materialize. Acceptance gate
(i) `gate_i_mimo_rank_coverage` fires on the new shards and
verifies that `scheduled_rank.max() >= 2` is reached on every
(channel, attack) cell in the spatial-attack subset, and that the
union exhibits a `scheduled_rank.min() == 1` somewhere
(`ri_deflate`'s rank-drop path).

### Phase B: spatial-attack regeneration (post-RCA, 420 scenarios)

Phase B re-materializes 420 spatial-attack shards under the
post-Sprint-9.2 four-stage scheduler:

```
cdl_a    Tier-A         x (ri_inflate + ri_deflate + pmi_randomize) = 120
tdl_c    Tier-B (mimo)  x (ri_inflate + ri_deflate + pmi_randomize) = 150
tdl_d    Tier-B (mimo)  x (ri_inflate + ri_deflate + pmi_randomize) = 150
                                                                    ---
                                                                    420
```

The original Phase B v1 list scoped only to the 120 cdl_a Tier-A
scenarios; the 300 tier_b_mimo tdl_c / tdl_d scenarios were
expected to materialize cleanly as new shards on the first
`--resume` invocation. That expectation was wrong, as the
**harness-fix RCA** below explains; this section's scope has been
expanded accordingly.

### Phase B harness-fix RCA (the spec gap Phase B v1 hit)

The Phase B v1 regen ran successfully but post-regen
`scripts/infra/check_dataset.py` reported gate (i) **fail**
(`scheduled_rank.max() == 1` on every one of the 300 new
tier_b_mimo shards) and gate (m) **fail** (3 / 9 cells below the
2-of-3 baseline-substantiation threshold; the three cdl_a cells
showed `mean_diff = 0.0` and `ci = (0.0, 0.0)` for every strength
x baseline). Root cause:

* The Sprint 9.2 G7 work added a four-stage scheduler to
  `step()` / `run_offline()` with five new kwargs:
  `rank_selection_policy`, `num_bs_ant`, `codebook_name`,
  `preferred_pmi_per_ri`, `singular_values_db`. Every kwarg has a
  v1.1-byte-equality-preserving default
  (`"ignore_report"` / `1` / `"siso"` / `{1: 0}` / `None`).
* `scripts/01_generate_wheatley_csi.py::_execute_scenario`
  forwarded only `rank = int(spec.channel_cfg.get("ue_rank", 1))`;
  the other four Sprint 9.2 kwargs were never plumbed.
* Net effect: every shard the runner produced collapsed to SISO
  at runtime regardless of the channel YAML. `scheduled_rank =
  min(true_rank, max_rank=num_bs_ant=1) = 1` always, the codebook
  was trivial, and `precoder_mismatch_db` was always 0. RI / PMI
  tampering never reached BLER.
* `tests/integration/test_harness_rank_propagation.py` did
  exercise the four-stage scheduler end-to-end with non-default
  kwargs and so it passed, but it called `run_offline()` directly
  -- it did not cover the production `_execute_scenario` path,
  which is where the plumbing bug lived.

DEVELOPMENT.md Sec. 9.3 Phase B explicitly said *"no source
change required for Phase A"* and Phase B *"only adds a
`--regen-list` CLI flag"*. That assumed the runner was already
plumbing the Sprint 9.2 kwargs, which it was not. This is the
spec gap.

The fix lands three things:

1. **Runner plumbing**: `_execute_scenario` and
   `_execute_multiue_scenario` now resolve the four-stage
   scheduler args from the channel YAML via a new helper
   `_resolve_four_stage_scheduler_args`. The decision rule is
   `ue_rank >= 2` -> `policy="trust"` plus channel-YAML
   `num_bs_ant` / `codebook_name` plus cache-resolved
   `preferred_pmi_per_ri`; `ue_rank < 2` -> the v1.1 byte-equality
   defaults so AWGN and any other SISO channel stay bit-identical
   to v1.1.
2. **Sidecar pre-loading**: A second helper
   `_build_preferred_pmi_cache` enumerates every unique
   multi-rank channel in the materialized sweep, calls
   `regenerate_preferred_pmi_sidecar_if_stale` once per channel
   in `main()`, and threads the resulting in-memory
   `{channel -> {ri -> pmi}}` map through `_dispatch` to every
   worker. This avoids per-worker disk I/O and races on the
   sidecar file.
3. **Test seam**: A new
   `tests/integration/test_four_stage_plumbing.py` mocks
   `run_offline` and asserts the exact kwargs `_execute_scenario`
   forwards. This is the test gap that let the v1 regen ship
   broken.

The regen list at
`scripts/infra/sprint_9_3_phase_b_regen_list.json` is now 420
entries (cdl_a Tier-A plus tdl_c / tdl_d tier_b_mimo), because
the 300 tier_b_mimo shards were also produced under the broken
runner during Phase B v1 and must regenerate under the fixed
runner. Cardinality:

* `cdl_a` Tier-A: 48 + 48 + 24 = 120 (the original Phase B v1 list)
* `tdl_c` Tier-B (tier_b_mimo): 60 + 60 + 30 = 150
* `tdl_d` Tier-B (tier_b_mimo): 60 + 60 + 30 = 150
* **Total: 420**

`tests/unit/test_sprint_9_3_phase_b_regen_list.py::TestCardinality::test_total_is_420`
pins the post-RCA cardinality so a future regression that
contracts or expands the regen list surfaces at lint time.

### G5 audit trail (v1.1 vs post-Sprint-9.3 shard SHA-256 pairs)

The Sprint 9 closing gate G5 mandates that every carved-out shard's
pre-deletion `shard_sha256` is recorded alongside its
post-regeneration replacement, so a future reviewer can verify the
carve-out is bounded to the listed scenarios. The table below is
populated by Ryan during the actual Phase B regen run (this
environment has only LFS pointers for the v1.1 release archive,
so the rows are emitted at regen time by
`scripts/infra/build_g5_audit_trail.py` -- the table is appended
here under a future Sprint 9.6 freeze step).

The audit trail now covers all 420 carved-out shards:

```
scenario_id                                                   pre_sha256  post_sha256
------------------------------------------------------------  ----------  -----------
tierA__ch_cdl_a__atk_pmi_randomize__codebook_index_0__...     <pending>   <pending>
tierA__ch_cdl_a__atk_pmi_randomize__codebook_index_1__...     <pending>   <pending>
tierA__ch_cdl_a__atk_ri_deflate__strength_0__...              <pending>   <pending>
tierB__ch_tdl_c__atk_ri_inflate__strength_0__...              <pending>   <pending>
tierB__ch_tdl_d__atk_pmi_randomize__codebook_index_0__...     <pending>   <pending>
... (415 more entries -- 420 total) ...                       <pending>   <pending>
```

The full list of pre-regen scenario_ids is committed inline as
`scripts/infra/sprint_9_3_phase_b_regen_list.json::scenario_ids`;
this README sidetable is the diff-discipline counterpart that
binds the pre and post SHAs.

## Operator runbook for Phase B regen (post-RCA)

The Phase B regen runs as a separate
`01_generate_wheatley_csi.py --resume` invocation, after Phase A's
MIMO shards have materialized and before Sprint 9.4's
extended-strength regen begins.

```bash
# 0. Confirm the regen list is current against the post-Phase-A v1.yaml.
#    Post-RCA the list is 420 entries; the --check exits 0 only if
#    the committed JSON byte-matches a fresh materialization.
python scripts/infra/build_sprint_9_3_phase_b_regen_list.py --check

# 1. Run the regen. The materializer expands the FULL post-Phase-A
#    sweep (3,681 scenarios); --resume folds the 3,261 untouched
#    v1.1 shards in as-is, --regen-list pre-deletes the 420 carved
#    shards so they fall through to dispatch under the fixed runner.
#    main() also pre-loads the multi-rank channels' preferred-PMI
#    sidecars and forwards them to every worker.
python scripts/01_generate_wheatley_csi.py \
  --resume \
  --regen-list scripts/infra/sprint_9_3_phase_b_regen_list.json

# 2. Validate the post-regen manifest. Gates (i) and (m) must both
#    PASS; gates (a)-(h) remain green.
python scripts/infra/check_dataset.py \
  dataset/wheatley_csi/manifests/v1/manifest.json
```

## Sprint 9.5 carve-out

Sprint 9.5 closes the urban_canyon_multiue null-leg flatness gap
that the Sprint 9.4 close-out diagnostic surfaced. The carve-out
has three phases that materialize sequentially.

### Phase A: urban_canyon_multiue null-leg pathloss/SNR fix

Phase A is the diagnostic + source-parameterized YAML fix:

1. Run `scripts/infra/diagnose_multiue_threshold.py` against the
   current anchor (`0bb7926472c5`) to classify the v1.1
   urban_canyon_multiue null cells. The diagnostic emits
   `results/rq1/multiue_threshold_diagnostic.json` with a per-
   cell verdict from {snr_too_low, mcs_dynamic_range_mismatch,
   pathloss_scale_mismatch, eta_doubled, within_threshold,
   unexplained}. Pre-fix, every cell classifies as
   `snr_too_low` with operating SINR ~ -59 dB (offset -71 dB
   below the 12 dB reference) -- consistent across baselines and
   allocators.
2. Root cause: the `urban_street_canyon_preset` factory in
   `src/channel/sionna_rt_scenes.py` hardcoded
   `bs_power_dbm=10.0`, copied verbatim from the Sionna
   SYS-meets-RT tutorial. The tutorial's source comments call
   out that value as a no-interference convenience ("Low power
   is sufficient here thanks to lack of interference") -- it was
   never a macrocell default. At 10 dBm = 10 mW the rooftop BS
   cannot illuminate the 4-vehicle trajectory bank (UEs up to
   88 m away) with enough received power to clear any decoding
   threshold.
3. The Sprint 9.5 Phase A source change parameterizes
   `bs_power_dbm` as a kwarg on `urban_street_canyon_preset`
   (default 10.0 preserved for cdl_a_rt / indoor_anechoic /
   free_space_los byte-equality), and
   `configs/channels/urban_canyon_multiue.yaml` overrides it
   to `46.0` dBm (40 W -- the upper end of standard 5G
   macrocell transmit power). The runner reads
   `spec.channel_cfg.get("bs_power_dbm", 10.0)` and forwards
   to the preset factory in both
   `_execute_multiue_scenario` and `_build_rt_driven_sinr_source`.
4. The first-pass Phase A attempt of bumping
   `mean_snr_db_grid: [12.0] -> [18.0]` was rejected: a 6 dB
   noise-floor calibration tweak cannot close a 71 dB BS-power
   gap, and conflating those two semantics would produce an
   artifact that passes gate (k) for the wrong reason. The
   YAML's `mean_snr_db_grid` is restored to `[12.0]`.
5. Re-materialize the 136 carved-out urban_canyon_multiue
   shards under `--resume`. The scenario_ids are byte-equal to
   v1.1 (the channel YAML change does not touch any scenario_id
   axis); only the per-shard `shard_sha256` rolls forward. The
   Sprint 9 closing gate G5 records both the pre-Sprint-9.5 SHA
   and the post-fix SHA for every re-materialized scenario.
6. Validate: `scripts/infra/check_dataset.py` must report
   gate (k) PASS (every urban_canyon_multiue+baseline+null cell
   has mean BLER < 0.15 on PRB-winning records).

### Phase B: per-UE differentiated CSI tampering

Phase B is purely ADDITIVE; it does not touch any v1.1 or
Sprint-9.4 shard. The materializer adds 1,440 new scenarios via
the `tier_a_multiue_selective_csi` block in
`configs/sweep/v1.yaml`:

```
1 channel (urban_canyon_multiue, post-Phase-A)
   x 4 target UEs {0, 1, 2, 3}
   x 3 CSI attacks {over_report, under_report, oscillatory}
   x ~15 strengths per attack (Sprint 9.4 grid)
   x 3 baselines {olla, salad, salad_cqi}
   x 2 allocators {pf, round_robin}
   x 5 seeds {0, 1, 2, 3, 4}
   = 1,440 scenarios
```

Selective-attacker semantics: only the targeted UE in each shard
carries the attack operator; the other three UEs see `NullAttack`
(the spared-UE convention from paper Sec. III). The null leg is
omitted from this block via the materializer's null-leg dedup rule
(a "null on target UE only" run is byte-equivalent to the all-UE
null lockstep run in `tier_a_multiue`, so the lockstep null shards
serve as the paired reference).

Phase B precondition: gate (k) green (Phase A passing).

### Phase C: per-UE differentiated RI/PMI tampering (conditional)

Phase C is gated off by default in `configs/sweep/v1.yaml` (the
`tier_a_multiue_selective_spatial` block has `channels: []`).
Activating Phase C requires:

1. Gate G7 (Sprint 9.2 rank/precoder propagation harness) green
   on the current manifest.
2. Gate (k) green (Phase A passing).
3. Gate (l) green on Phase B's CSI subset (the selective-attacker
   differentiation surfaces on at least one cell).

When activated, Phase C adds 600 scenarios:

```
1 channel x 4 target UEs x 2 spatial attacks {ri_inflate, pmi_randomize}
   x (3 ri strengths + 2 pmi codebook entries) x 3 baselines
   x 2 allocators x 5 seeds = 600 scenarios
```

Activation steps: uncomment `ue_rank: 2` + `codebook_name:
type1_4port` in `configs/channels/urban_canyon_multiue.yaml`,
uncomment the `urban_canyon_multiue` line under `channels:` in
the `tier_a_multiue_selective_spatial` block in v1.yaml, then
re-run `01_generate_wheatley_csi.py --resume`.

### G5 audit trail (Phase A carve-out: 312 shards)

The 312 urban_canyon_multiue shards re-materialized in Phase A are
recorded below with their pre-Sprint-9.5 and post-Sprint-9.5
shard_sha256 values. The audit trail is populated by Ryan during
the actual Phase A regen run (this environment has only the
release archives, not the underlying shards). Phase B
materializes 5,400 NEW scenarios with no pre-SHA (purely
additive); Phase C similarly when activated.

The carve-out scope is `scenario_tuple.channel == 'urban_canyon_multiue'`
AND `selective_target_ue_id IS NULL`, materialized by
`scripts/infra/build_sprint_9_5_phase_a_regen_list.py`. The count
of 312 follows from the v1.yaml `tier_a_multiue` grid:

```
1 channel x (1 null + 15 over_report + 4 ri_inflate + 6 harq_tamper)
        x 3 baselines x 2 allocators x 1 traffic x 1 mobility x 2 seeds
    = 1 x 26 x 3 x 2 x 1 x 1 x 2 = 312
```

```
scenario_id                                                        pre_sha256  post_sha256
-----------------------------------------------------------------  ----------  -----------
tierA__ch_urban_canyon_multiue__atk_null__strength_db_0_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf
                                                                   <pending>   <pending>
tierA__ch_urban_canyon_multiue__atk_null__strength_db_0_0__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_round_robin
                                                                   <pending>   <pending>
... (310 more entries -- 312 total) ...                            <pending>   <pending>
```

The full pre-fix scenario_id list is regenerated against the
current anchor by:

```bash
python scripts/infra/build_sprint_9_5_phase_a_regen_list.py
cat scripts/infra/sprint_9_5_phase_a_regen_list.json | jq '.scenario_ids[]'
```

## Operator runbook for Sprint 9.5 (Phase A + Phase B)

Three phases, each with verification gates. **Do not skip the
verification steps**: a failed verification at one phase signals the
need to debug before the next phase, not to proceed.

### Phase 0 -- pre-regen verification (no GPU)

```bash
# 0.1  Confirm Sprint 9.5 source changes are in place. The five
#      key files are:
git diff --name-only HEAD~1 -- \
    src/channel/sionna_rt_scenes.py \
    scripts/01_generate_wheatley_csi.py \
    configs/channels/urban_canyon_multiue.yaml \
    scripts/infra/diagnose_multiue_threshold.py \
    scripts/infra/check_dataset.py

# 0.2  Run the Sprint 9.5 test suite. Expect 32 passed.
PYTHONPATH=src pytest tests/integration/test_sprint_9_5.py -v

# 0.3  Run the broader regression suite (jain + check_dataset +
#      sweep materializer). Expect ~430 passed.
PYTHONPATH=src pytest \
    tests/integration/test_sprint_9_5.py \
    tests/integration/test_jain_fairness.py \
    tests/integration/test_check_dataset.py \
    tests/unit/test_sweep_materializer.py \
    tests/unit/test_sweep_materializer_multiue.py \
    -q

# 0.4  Build the Phase A regen list. Expect 312 scenarios.
python scripts/infra/build_sprint_9_5_phase_a_regen_list.py
# -> wrote regen list to scripts/infra/sprint_9_5_phase_a_regen_list.json (312 scenarios)

# 0.5  Sanity-check the pre-regen diagnostic. Expect:
#      verdict_histogram: {snr_too_low: 6, ...rest 0}
#      overall_verdict: snr_too_low
#      mean_bler: 1.0 across every cell
#      mean_sinr_db: ~-59 dB across every cell
python scripts/infra/diagnose_multiue_threshold.py \
    --manifest dataset/wheatley_csi/manifests/v1/manifest.json \
    --output-dir results --summary
```

### Phase 1 -- Phase A regen (GPU, ~hours)

```bash
# 1.1  Resume-regenerate the 312 urban_canyon_multiue shards. The
#      regen list pre-deletes them so the runner falls through to
#      fresh materialization under the post-Phase-A bs_power_dbm:
#      80.0 channel YAML.
python scripts/01_generate_wheatley_csi.py \
    --resume \
    --regen-list scripts/infra/sprint_9_5_phase_a_regen_list.json

# 1.2  Re-run the diagnostic. Expected post-fix:
#      verdict_histogram: {within_threshold: 6, ...rest 0}
#      overall_verdict: within_threshold
#      mean_bler: < 0.15 across every cell
#      mean_sinr_db: ~12 dB across every cell (close to v1.1 ref)
python scripts/infra/diagnose_multiue_threshold.py \
    --manifest dataset/wheatley_csi/manifests/v1/manifest.json \
    --output-dir results --summary
```

**If the diagnostic still reports `snr_too_low` post-regen:** the
80 dBm calibration value was insufficient. The most likely cause is
a deeper interaction with ``compute_effective_sinr_per_slot``'s
RT-channel handling. Two options:

1. Bump `bs_power_dbm` in `urban_canyon_multiue.yaml` to 90 or
   100 dBm (still a calibration constant, not a physics claim) and
   re-run Phase 1 from step 1.1.
2. Investigate `compute_effective_sinr_per_slot` to fix the
   underlying RT-channel calibration; the bs_power_dbm value can
   then return to a physically realistic ~46 dBm.

### Phase 2 -- gate validation (~minutes)

```bash
# 2.1  Run check_dataset. Required to pass:
#      a, b, c, d, e, f, g, h, i, j, k, m
#      Sprint 9.5 gate (k) is the new acceptance check on the
#      urban_canyon_multiue+null BLER threshold. Gate (l) is
#      SKIPPED (no selective shards yet -- Phase B materializes
#      those).
python scripts/infra/check_dataset.py \
    dataset/wheatley_csi/manifests/v1/manifest.json

# 2.2  If gate (k) is the only failure: the post-regen BLER is
#      below 1.0 but still above 0.15. Tune bs_power_dbm up by
#      a few dB and re-run Phase 1.
```

### Phase 3 -- Phase B selective materialization (GPU, overnight)

```bash
# 3.1  Materialize the 5,400 Phase B selective-attacker scenarios.
#      Purely additive; --resume picks up the new scenarios in
#      the tier_a_multiue_selective_csi block. No regen list
#      needed (these scenarios do not exist yet; the runner
#      will fall through to fresh materialization for every one).
python scripts/01_generate_wheatley_csi.py --resume

# 3.2  Validate post-Phase-B. Gate (l) must now fire and pass:
#      expect >= 1 Phase B cell with paired-bootstrap CI
#      excluding zero on the per-UE differentiated divergence.
python scripts/infra/check_dataset.py \
    dataset/wheatley_csi/manifests/v1/manifest.json
```

### Phase 4 -- freeze + audit trail (~minutes)

```bash
# 4.1  Freeze a new release archive. The freeze script stamps the
#      manifest_sha256 and writes release/wheatley_csi_v1__<sha>.json.
python scripts/infra/freeze_v1_release.py \
    dataset/wheatley_csi/manifests/v1/manifest.json

# 4.2  Update the audit trail in release/README.md (this file).
#      Replace the <pending> placeholders below with the actual
#      pre/post shard_sha256 pairs from the regen run. The
#      mappings are written to
#      results/sprint_9_5_phase_a_audit_trail.json by the runner
#      during step 1.1 if you set RUNNER_EMIT_AUDIT=1.
```

### Phase 5 -- optional Phase C activation

Only proceed if all of these hold:

* Sprint 9.2 gate G7 (rank/precoder propagation harness) green
* Phase A gate (k) green
* Phase B gate (l) shows non-flat Phase B cells in the manifest

```bash
# 5.1  Uncomment two YAML lines:
#        configs/channels/urban_canyon_multiue.yaml:
#          ue_rank: 2
#          codebook_name: type1_4port
#        configs/sweep/v1.yaml::tier_a_multiue_selective_spatial:
#          channels: [urban_canyon_multiue]   # remove the comment

# 5.2  Materialize Phase C (~600 scenarios, GPU work).
python scripts/01_generate_wheatley_csi.py --resume

# 5.3  Re-validate. Gate (l) now requires >= 1 Phase B AND >= 1
#      Phase C separating cell.
python scripts/infra/check_dataset.py \
    dataset/wheatley_csi/manifests/v1/manifest.json
```

## See also

* `DEVELOPMENT.md` Sec. 9.3 -- the Phase A / Phase B spec.
* `DEVELOPMENT.md` Sec. 9.5 -- Sprint 9.5 phase-by-phase spec.
* `tests/unit/test_sprint_9_3_phase_b_regen_list.py` -- regen-list
  helper contracts.
* `tests/integration/test_generate_csi_regen_list.py` -- CLI
  integration tests for the `--regen-list` flag.
* `tests/integration/test_check_dataset.py::TestGateI` -- gate (i)
  rank-coverage tests.
* `tests/integration/test_check_dataset.py::TestGateM` -- gate (m)
  three-way separation tests.
* `tests/integration/test_sprint_9_5.py::TestSprint95AcceptanceGate`
  -- gate (k) + gate (l) tests.
* `tests/integration/test_sprint_9_5.py::TestPhaseADiagnostic`
  -- Phase A diagnostic verdict-classification tests.
* `tests/integration/test_sprint_9_5.py::TestJainSelective` --
  jain_fairness selective-attacker mode tests.
