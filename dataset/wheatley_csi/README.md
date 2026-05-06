# `dataset/wheatley_csi/`

Output and helper-stub directory for the Wheatley-CSI dataset.

## Canonical artifacts

* **Schema** -- canonical at `src/harness/schema.py`. Defines
  `WheatleyCSIRecord`, `SCHEMA_VERSION`, `ATTACK_LABEL_REGISTRY`,
  `CHANNEL_REGISTRY`, `BASELINE_REGISTRY`, plus the
  `save_trace_hdf5` / `load_trace_hdf5` round-trip.
* **Generator** -- canonical at
  `scripts/01_generate_wheatley_csi.py`. Reads
  `configs/sweep/{smoke,v1}.yaml`, emits per-scenario HDF5
  shards plus per-scenario `provenance.json` files, then
  aggregates per-shard summaries into `manifests/<sweep>/manifest.json`.

## Manifest layout

Each manifest at `manifests/<sweep>/manifest.json` carries:

* `manifest_format_version`: stable string (`"v1"` as of Sprint 7);
  bumped independently of `schema_version` so the manifest
  cadence and the per-record HDF5 cadence can evolve in
  isolation.
* `schema_version`: from `src.harness.schema.SCHEMA_VERSION`.
* `sweep_name`, `git_commit`, `versions`, `n_scenarios`.
* `scenarios`: sorted list of per-scenario summary dicts. Each
  entry carries `scenario_id`, `tier`, `shard_path`,
  `provenance_path`, `n_records`, `slot_count`,
  `wall_clock_seconds`, `online_eligible`, `shard_sha256`
  (hex digest of the on-disk HDF5 file), `scenario_tuple`
  (the full sweep-axis tuple), and `error`.

The Sprint 7 `scripts/infra/check_dataset.py` runner reads this
manifest and runs seven acceptance gates (Boccuzzi RUE
regression, directional-signature gates, RI-tampering
signature, HARQ-tampering signature, multi-UE Jain-fairness,
manifest-checksum integrity, bit-equality regression). On
green, `scripts/infra/freeze_v1_release.py` stamps
`frozen=true` / `frozen_at` / `manifest_sha256` and writes a
release archive at `manifests/v1/release/wheatley_csi_v1__<short-sha>.json`.

## Phase 5+ stubs

`loaders.py` and `splits.py` are empty stubs reserved for the
verifier-training pipeline (Phase 5) and the train/val/test
partitioning hooks (Phase 7). They are intentionally kept here
rather than under `src/` so the dataset directory is the
single point of truth for "what does a downstream consumer
see when they `pip install` the dataset wheel". They are
unreferenced by any current code path; populating them is a
Phase 5 / Phase 7 task and not part of Sprint 7's scope.

## Removed in Sprint 7

`schema.py` and `generate.py` previously existed here as
zero-byte placeholders. They are redundant with the canonical
files above and would be confusing to maintain in two places
(any divergence between `dataset/wheatley_csi/schema.py` and
`src/harness/schema.py` would silently break manifest
contracts the gates assume). Sprint 7 removes them with:

```bash
rm dataset/wheatley_csi/schema.py dataset/wheatley_csi/generate.py
```
