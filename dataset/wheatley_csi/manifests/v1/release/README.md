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
  current Phase-4 anchor**. Materialized at the close of the
  Phase B harness-fix regen run on 2026-05-12. Includes the Phase
  A tier_b_mimo extension (300 new tdl_c / tdl_d rank-2 scenarios)
  and the Phase B fixed-harness regen (420 carved-out shards re-
  materialized under the post-Sprint-9.2 four-stage scheduler).
  3,681 scenarios. This is the manifest the Sprint 4+ attack-impact
  pipeline and the v1 frozen-release tests now load from. The
  ``_REAL_V1_RELEASE`` test constants in
  ``tests/integration/test_attack_impact_replay.py``,
  ``tests/integration/test_rue_emitter.py``, and
  ``tests/integration/test_three_way_separation.py`` point at this
  archive.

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

## See also

* `DEVELOPMENT.md` Sec. 9.3 -- the Phase A / Phase B spec.
* `tests/unit/test_sprint_9_3_phase_b_regen_list.py` -- regen-list
  helper contracts.
* `tests/integration/test_generate_csi_regen_list.py` -- CLI
  integration tests for the `--regen-list` flag.
* `tests/integration/test_check_dataset.py::TestGateI` -- gate (i)
  rank-coverage tests.
* `tests/integration/test_check_dataset.py::TestGateM` -- gate (m)
  three-way separation tests.
