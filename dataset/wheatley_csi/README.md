# `dataset/wheatley_csi/`

Output and helper-stub directory for the **Wheatley-CSI** dataset (*Wireless Heterogeneous Evidence for Adversarial Trust in Link-adaptation Evaluation*). This is the consumer-facing layout: a `pip install` of the dataset wheel surfaces the manifest tree, the loaders, and the splits modules from this directory.

**Public dataset:** [Wheatley-CSI v1 on Kaggle](https://www.kaggle.com/datasets/rcbarke/wheatley-csi-v1-cd0bf4a889c0/data) (5.02 GB, 28,695 scenarios, schema v1.5, release `cd0bf4a889c0`). Git LFS pointers in the repository are not usable JSON or HDF5 data. Restore the Kaggle files according to the [top-level instructions](../../README.md#wheatley-csi-dataset) before loading traces. Please cite the [accepted INFOCOM 2027 paper](../../README.md#citation) in research using this dataset.

For the broader v1 release narrative (28,695-scenario cardinality, the thirteen acceptance gates, tier rationale, release lineage), see `../README.md`.

---

## 1. Canonical artifacts

* **Schema** — canonical at `src/harness/schema.py`. Defines `WheatleyCSIRecord`, `SCHEMA_VERSION`, `ATTACK_LABEL_REGISTRY`, `CHANNEL_REGISTRY`, `BASELINE_REGISTRY`, `ALLOCATOR_REGISTRY`, `RANK_SELECTION_POLICY_REGISTRY`, plus the `save_trace_hdf5` / `load_trace_hdf5` round-trip. The current schema version is **`1.5`** (Revision Phase R0).
* **Generator** — canonical at `scripts/01_generate_wheatley_csi.py`. Reads `configs/sweep/{smoke,dryrun_tier_a,dryrun_multiue,v1}.yaml`, emits per-scenario HDF5 shards plus per-scenario `provenance.json` files, then aggregates per-shard summaries into `manifests/<sweep>/manifest.json`.
* **Materializer** — `src/harness/sweep.py`. Turns sweep YAMLs into deterministic `ScenarioSpec` lists. Same YAML at the same git commit produces byte-equal output (gate (g)).

---

## 2. Manifest layout

Each manifest at `manifests/<sweep>/manifest.json` carries:

* `manifest_format_version` — stable string (`"v1"`); bumped independently of `schema_version` so the manifest cadence and the per-record HDF5 cadence can evolve in isolation.
* `schema_version` — from `src.harness.schema.SCHEMA_VERSION` (currently `"1.5"`).
* `sweep_name`, `git_commit`, `versions`, `n_scenarios`.
* `scenarios` — sorted list of per-scenario summary dicts. Each entry carries `scenario_id`, `tier`, `shard_path`, `provenance_path`, `n_records`, `slot_count`, `wall_clock_seconds`, `online_eligible`, `shard_sha256` (hex digest of the on-disk HDF5 file), `scenario_tuple` (the full sweep-axis tuple including `num_ues`, `allocator`, `selective_target_ue_id`, mobility profile, and seeds), and `error`.

`scripts/infra/check_dataset.py` reads this manifest and runs thirteen acceptance gates (a–m): Boccuzzi RUE regression, paired-bootstrap directional CSI signature, multi-rank coverage under RI inflation, strength-monotonic HARQ-tamper divergence on vanilla SALAD, multi-UE Jain-fairness sanity, manifest-checksum integrity, byte-equality regression, scenario-id uniqueness, MIMO rank coverage, OLLA NACK transition, urban-canyon multi-UE null threshold, per-UE differentiated separation, and three-way separation on multi-rank channels. On green, `scripts/infra/freeze_v1_release.py` stamps `frozen=true` / `frozen_at` / `manifest_sha256` and writes a release archive at `manifests/v1/release/wheatley_csi_v1__<short-sha>.json`.

The frozen release archive is the downstream replay anchor. The current public release is `manifests/v1/release/wheatley_csi_v1__cd0bf4a889c0.json` (schema v1.5), superseding the earlier v1.2 anchor `wheatley_csi_v1__57942482e4f4.json`. Use checkpoints and traces with matching release fingerprints.

---

## 3. Schema fields (v1.5)

The per-slot record has the following columns, all stored as 1-D HDF5 datasets of length `N_records` under the root group. Each scheduling slot contributes one record per UE; for single-UE scenarios `ue_id == 0` and `allocator_id == 0` ("none"). For multi-UE Tier-A scenarios `ue_id ∈ [0, num_ues)` and `allocator_id ∈ {1: pf, 2: round_robin}`.

| Group | Fields |
|---|---|
| **Slot/UE identity** | `slot`, `ue_id` (v1.2+) |
| **Channel-grounded `x_t`** | `sinr_eff_db_true` |
| **Reported `x̂_t`** | `sinr_eff_db_reported`, `cqi_honest`, `cqi_attacked`, `ri_honest`, `ri_attacked` (v1.1+), `pmi_honest`, `pmi_attacked` (v1.1+), `is_dl_layer_count` (v1.1+) |
| **gNB evidence** | (Phase 5 features will be derived from existing channel + HARQ columns; no separate SRS/DMRS columns yet) |
| **HARQ / decoding** | `harq_feedback`, `harq_tampered` (v1.1+, distinct from `harq_feedback`), `bler_predicted`, `bler_observed` |
| **Four-stage scheduler** (v1.4+) | `scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`, `rank_selection_policy_id` |
| **Channel selectivity (`f_ch`, v1.5+)** | `sinr_selectivity_std_db`, `sinr_deep_fade_p10_db`, `sinr_freq_spread_db`, `coherence_slot_corr`, `sinr_time_delta_db`, `n_deep_fade_subcarriers` |
| **Scheduler action** | `mcs`, `num_allocated_re`, `baseline_id`, `allocator_id` (v1.3+) |
| **Controller state** | `olla_offset_db`, `salad_sinr_estimate_db`, `salad_bias_score` |
| **Attack labels** | `attack_label_id`, `attack_strength`, `is_attacked` |
| **Deadline outcome** | `deadline_outcome` |
| **Run categoricals** | `channel_id` |

Categorical columns (`attack_label_id`, `channel_id`, `baseline_id`, `allocator_id`, `rank_selection_policy_id`) are stored as small unsigned integers backed by a sidecar registry persisted as an HDF5 root attribute. Integer-on-disk gives fast loads and one-hot embedding in the verifier; the registry preserves the human-readable label for inspection and debugging.

The root group also carries `schema_version`, `attack_label_registry`, `channel_registry`, `baseline_registry`, `allocator_registry` (all JSON-encoded), and `run_metadata` (JSON-encoded free-form: seeds, channel/baseline/attack names, OLLA params, etc.).

### 3.1 Schema version history

| Version | Sprint | What changed |
|---|---|---|
| `1.0` | Phase 2 Sprint 5 | Baseline (28 fields, 4 attack classes, 2 baselines) |
| `1.1` | Phase 3 Sprint 0 | RI/PMI honest+attacked columns; `harq_tampered` boolean; `is_dl_layer_count`; `harq_tamper` / `ri_inflate` / `ri_deflate` / `ri_oscillatory` / `pmi_randomize` / `composite` attack labels; `salad_cqi` baseline |
| `1.2` | Phase 3 Sprint 3 | `ue_id` column for multi-UE runner; single-UE writers default `ue_id` to `0` and remain bit-equivalent in every other column |
| `1.3` | Phase 3 Sprint 8 | `allocator_id` column for multi-UE PF / round-robin / "none"; `pf` / `round_robin` added to `BASELINE_REGISTRY` (reserved); `ALLOCATOR_REGISTRY` introduced |
| `1.4` | Phase 4 Sprint 9.2 | Four-stage scheduler columns (`scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`, `rank_selection_policy_id`); `RANK_SELECTION_POLICY_REGISTRY` introduced; `urban_canyon_multiue_mimo` channel-registry slot (6) added in Sprint 9.5/9.8 |
| `1.5` | Revision Phase R0 | Six additive channel-selectivity (`f_ch`) fields; pre-v1.5 shards receive sentinel values when loaded by the v1.5 reader. |

Legacy v1.3 shards read under the v1.4 reader see the four-stage-scheduler columns synthesized to their sentinel values (`scheduled_rank=1`, `precoder_mismatch_db=0.0`, `per_layer_sinr_db_str="0.0"`, `n_useful_layers=1`, `rank_selection_policy_id=0`), so legacy readers round-trip cleanly.

---

## 4. Reading a shard

```python
from src.harness.schema import load_trace_hdf5

records, registries, run_metadata = load_trace_hdf5("manifests/v1/<scenario_id>.h5")

# records is list[WheatleyCSIRecord], one per (slot, UE) pair
# registries: {"attack_label": {0: "null", 1: "over_report", ...}, "channel": ..., "baseline": ..., "allocator": ...}
# run_metadata: {"seeds": {...}, "olla_params": {...}, "scenario_tuple": {...}}

# Materialize the (x_t, x̂_t) gap that defines the threat surface:
honest_sinr_db   = [r.sinr_eff_db_true     for r in records]   # x_t
reported_sinr_db = [r.sinr_eff_db_reported for r in records]   # x̂_t (post-attack)
delta_sinr_db    = [t - r for t, r in zip(honest_sinr_db, reported_sinr_db)]
```

For consumers that want only a subset of columns (e.g. the verifier's reported-only ablation that only needs `cqi_attacked`, `ri_attacked`, `pmi_attacked`, `harq_feedback`, `bler_predicted`), the per-column HDF5 layout means partial reads do not pay for the full record. Compound HDF5 dtypes were considered and rejected for exactly this reason.

---

## 5. Phase 5 loaders + splits (populated Sprint 5.3)

`loaders.py` and `splits.py` are the verifier-training data surface. They
are kept here rather than under `src/` so the dataset directory is the single
point of truth for "what does a downstream consumer see when they `pip
install` the dataset wheel" -- the package is registered as
`dataset.wheatley_csi` (`pyproject.toml`), so `import
dataset.wheatley_csi.loaders` resolves off the installed distribution. Both
stay numpy + stdlib at import time; `h5py` and `torch` are imported lazily
inside the readers / bundle materializer so unit tests build bundles from
vignette previews without the LFS archive.

- `loaders.py` -- `load_columns_from_hdf5` / `load_columns_from_vignette`
  read a shard or a `data_samples/*.json` `verifier_features` preview into a
  `name -> array` mapping; `load_sample_from_{hdf5,vignette}` run them through
  the single `verifier.features.build_verifier_features` front end into a
  `ScenarioSample`; `build_bundle` stacks samples into a torch-free
  `FeatureBundle` (`X`/`y` + per-slot scenario index for group-aware
  bootstrap). The vignette path injects the scalar `is_attacked` /
  `attack_label_id` the preview lacks.
- `splits.py` -- `make_splits` (blocked K-fold: block on scenario, never
  slot; the default `pair_group` policy co-locates a null leg and every
  attacked leg it is paired with in one fold, removing correlated-slot and
  paired-leg leakage) and `make_ood_attack_split` (train-on-seen /
  test-on-unseen-attack-family, for RQ2 generalization). Every assignment is
  a seeded permutation of a sorted block list, so provenance is byte-stable
  at a fixed seed.

The verifier trains six feature-fusion ablations against the `is_attacked`
authority-gating label (stratified by `attack_label_id` for eval; the
verifier is *not* trained as an attack classifier):

| Ablation | Active evidence stream | Oracle-mediated |
|---|---|---|
| `reported_only` | `reported` (CQI/PMI temporal jumps) | no |
| `harq_only` | `harq_bler` (ACK/NACK surprise, rolling BLER, RUE growth) | no |
| `srs_dmrs_only` | `channel_ref` (oracle SINR residual from `sinr_true_db`) | yes |
| `four_stage_spatial_only` | `four_stage_spatial` (RI/PMI) | yes |
| `olla_salad_state_only` | `controller_state` (OLLA/SALAD drift) | no |
| `full_fusion` | all five | yes |

The Phase 7 PPO actor-critic used the same shards as offline replay buffers (`ppo_zt_la.env.ScenarioReplay.from_columns` over the 22 schema-1.4 replay columns), with the frozen Phase-5 verifier checkpoint scoring each report before the actor selects a bounded MCS / rank correction. Note the mechanism vignettes under `data_samples/` are detection-side artifacts carrying family-specific columns plus the `verifier_features` preview — they do NOT carry the full schema-1.4 replay column set, so they feed the verifier loaders but not `ScenarioReplay` (the loader raises `EnvConfigError` naming the missing columns by design).

---

## 6. Removed in Sprint 7

`schema.py` and `generate.py` previously existed here as zero-byte placeholders. They are redundant with the canonical files at `src/harness/schema.py` and `scripts/01_generate_wheatley_csi.py`, and would be confusing to maintain in two places (any divergence between `dataset/wheatley_csi/schema.py` and `src/harness/schema.py` would silently break manifest contracts the gates assume). Sprint 7 removed them with:

```bash
rm dataset/wheatley_csi/schema.py dataset/wheatley_csi/generate.py
```

This README and `loaders.py` / `splits.py` are the only files that should ever live directly under `dataset/wheatley_csi/` outside of `manifests/`.
