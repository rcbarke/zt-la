# Wheatley-CSI v1 release archives

This directory holds the immutable JSON release archives that pin a
specific point-in-time view of `dataset/wheatley_csi/manifests/v1/`.
Each archive is a frozen copy of `manifest.json` with a
`freeze_metadata` block stamped on top; `src/attacks/impact/frozen_release.py`
is the load path the attack-impact pipeline uses to bind to one.

A release archive is the canonical input every Phase 5+ run reads.
Pinning to a frozen archive — rather than the live manifest — is what
makes the paper's figures, tables, and acceptance gates reproducible
from a single commit.

## Archive filename grammar

```
wheatley_csi_v1__<short-sha>.json
```

The `<short-sha>` is the leading 12 hex characters of the SHA-256 of
the archive body (computed before the freeze stamp is applied), so the
filename is a stable, human-readable fingerprint for cross-referencing
in `DEVELOPMENT.md`, figure metadata, and the lineage below.

Each archive is stored as a Git LFS object; the working tree carries a
small LFS pointer (an `oid sha256:...` line plus a byte `size`). The
loader detects a pointer before parsing and raises a clear "pull the
archive via LFS" error rather than mis-parsing it, so a fresh clone
without `git lfs pull` fails loudly instead of silently.

## Release lineage

`validate_v1.sh` re-freezes the manifest on every acceptance pass, so
this directory accumulates an ordered lineage of archives rather than a
single file. Scenario counts grow `3,381 → 3,681 → 7,323 → 13,443`
across the Sprint 9 carve-outs.

- **`wheatley_csi_v1__eca76accaeff.json` — pre-RCA Phase-3 freeze.**
  The freeze the Sprint 1–5 figure pipeline was originally built
  against. Later attestation showed it predated the Sprint 9.2
  rank/precoder/per-layer-SINR plumbing. Retained only as a
  byte-equality regression anchor; not used by current figure
  generation.

- **`wheatley_csi_v1__1b3778971f57.json` — the v1.1 anchor.** 3,381
  scenarios. The manifest the Sprint 1–6 figure and metric pipeline
  was built against (the early-draft Fig. 3a / 3d layouts). Acceptance
  gates **G1–G3** pin here; it is a permanent test anchor and is not
  superseded.

- **`wheatley_csi_v1__2f8279448834.json` — post-Sprint-9.3
  (historical).** 3,681 scenarios, schema 1.4. Adds the `tier_b_mimo`
  rank-2 extension (300 new TDL-C / TDL-D scenarios) and re-materializes
  420 spatial-attack shards under the Sprint 9.2 four-stage scheduler.
  Superseded; retained for lineage.

- **`wheatley_csi_v1__0bb7926472c5.json` — post-Sprint-9.4
  (historical).** 7,323 scenarios, schema 1.4. Adds the three Sprint 9.4
  strength-grid axis extensions: over/under-report extended to 30 dB,
  an oscillatory `period_grid` of {2, 4, 8}, and a targeted-tail
  `predicate_k_grid` of {1, 2, 3}. Introduces gate (j). Superseded;
  retained for lineage.

- **`wheatley_csi_v1__5be11ad4dd29.json` — post-Sprint-9.8, the current
  Phase-4 binding point.** **13,443 scenarios**, schema 1.4, all 13
  acceptance gates (a–m) green. Adds the Sprint 9.5 selective-attacker
  blocks: `tier_a_multiue_selective_csi` (5,400 scenarios) and
  `tier_a_multiue_selective_spatial` (720 scenarios, on the rank-2 2×4
  `urban_canyon_multiue_mimo` channel). The Phase-4 result tables, the
  paper figures (Fig. 1, Fig. 2, Fig. 2 supplementary), and gates
  **G4–G11** pin here; the `_REAL_V1_RELEASE` constants in the Phase-4
  integration tests point here.

- **`wheatley_csi_v1__a66f583e319e.json` — latest re-freeze.** Emitted
  by the most recent `validate_v1.sh --mode close-phase-4` pass. Its
  scenario content is byte-equivalent to `5be11ad4dd29` (13,443
  scenarios, gates a–m and G1–G11 green); the distinct content-SHA
  reflects only the freeze-stamp metadata of the closing commit.
  Current-tip consumers that do not need the pinned Phase-4 anchor read
  this archive.

Phase 4 closes only when **both** pinned anchors validate green:
`1b3778971f57` for G1–G3 and `5be11ad4dd29` for G4–G11. See
`docs/reproducing_results.md` §3.12 for the full gate set.

## How v1 grew — the Sprint 9 carve-outs

Sprint 9 expanded v1 from the 3,381-scenario v1.1 anchor to the final
13,443-scenario release in three carve-outs:

- **Sprint 9.3** activated the rank-2 MIMO axis. It added the
  `tier_b_mimo` block (TDL-C / TDL-D at rank 2) and re-materialized the
  spatial-attack shards under the Sprint 9.2 four-stage scheduler, so
  attacker-perturbed RI and PMI reach scheduler-visible metrics.

- **Sprint 9.4** extended four attack strength grids — over/under-report
  to 30 dB, an oscillatory period axis, and a targeted-tail
  predicate-density axis. A proposed harq-tamper `p_flip` extension was
  withdrawn, because `p_flip` is a flip probability bounded to [0, 0.5].

- **Sprint 9.5** corrected a SINR-floor artifact on the urban-canyon
  multi-UE channel (per-UE unit-power CFR normalization plus a revised
  trajectory bank), then added the two selective-attacker blocks, in
  which a single target UE is tampered while the others report
  honestly: `tier_a_multiue_selective_csi` on `urban_canyon_multiue`,
  and `tier_a_multiue_selective_spatial` on the new rank-2
  `urban_canyon_multiue_mimo` channel.

Most of this growth is **additive**: new scenario tuples materialize
under fresh, disjoint scenario IDs alongside the untouched v1.1 shards.
Where a fix changes existing shards, only the affected scenario IDs are
carved out and re-materialized. Each carved shard's pre- and
post-regeneration SHA-256 is recorded so the carve-out scope is
auditable and bounded to the listed scenarios.

## Regenerating the release

`scripts/infra/validate_v1.sh` runs the full pipeline — lint, tests,
smoke, dryruns, the v1 build, the 13 acceptance gates, and the freeze —
and is idempotent: a second run skips the long build, scans for stale or
corrupt shards, backfills via `--resume`, reruns the gates, and
re-freezes. `freeze_v1_release.py` writes one archive per accepted
manifest, which is why the lineage above accumulates.

Carved-shard regeneration uses an explicit regen list
(`scripts/01_generate_wheatley_csi.py --resume --regen-list ...`); the
lists for each Sprint 9 carve-out live under `scripts/infra/`. The
per-sprint regeneration runbooks and the full development history are
in `DEVELOPMENT.md`.

## See also

- `docs/reproducing_results.md` — end-to-end replication, including
  the Phase-4 gate set (§3.12).
- `configs/sweep/README.md` — the six `v1.yaml` materializer blocks and
  their cardinalities.
- `dataset/README.md` — per-block dataset geometry.
- `docs/srk_notes.md` §4 — the Tier-A / Tier-B (online-eligible) split.
- `DEVELOPMENT.md` §9.3, §9.5 — the Sprint 9 carve-out specifications
  and operator runbooks.
