# `configs/verifier/`

Zero-Trust CSI Verifier hyperparameter configs (Phases 5-6, complete). The
detectors trained under these configs are frozen -- checkpoints and
per-ablation `theta_trust` calibrations live under
`results/checkpoints/verifier/`, the stratified Phase-6 eval they closed
RQ2 with is `results/rq2/detection_metrics.json`, and
`results/rq2/rq2_gate_report.json` records RQ2-G1..G4 green (full-fusion
FAR/FRR median 0.000; targeted-tail miss median and worst 0.000 at
theta_trust ~= 0.47). Each YAML resolves
to `verifier.train.VerifierExperimentConfig` via
`verifier.train.load_experiment_config`, which deep-merges an `extends:`
chain (base first) and constructs the nested frozen configs. The verifier's
central novelty is a Mixture-of-Experts (MoE) anomaly-detection ensemble;
the ablation configs below select which evidence streams the experts
consume.

**Design goal: hyperparameter tuning is a YAML edit, not a code rewrite**
(`OFFLINE_DEFENSE.md` Sprint 5.3 / 5.4 / 6.1). Every model, optimization,
split, calibration, and detection knob is a field in `_base.yaml`; the six
ablation cells override only `name:` and `ablation:`.

| YAML | Active evidence stream(s) | Expert(s) | Oracle-mediated |
|---|---|---|---|
| `_base.yaml` | (shared hyperparameters; not a runnable cell) | -- | -- |
| `reported_only.yaml` | `reported` (CQI/PMI temporal jumps) | `ReportedExpert` | no |
| `harq_only.yaml` | `harq_bler` (ACK/NACK surprise, rolling BLER, RUE growth) | `HarqBlerExpert` | no |
| `srs_dmrs_only.yaml` | `channel_ref` (oracle SINR residual) | `ChannelRefExpert` | **yes** |
| `four_stage_spatial_only.yaml` | `four_stage_spatial` (RI/PMI) | `SpatialPlausibilityExpert` | **yes** |
| `olla_salad_state_only.yaml` | `controller_state` (OLLA/SALAD drift) | `ControllerStateExpert` | no |
| `full_fusion.yaml` | all five | all five + gate | **yes** |

The three non-oracle cells (`reported_only`, `harq_only`,
`olla_salad_state_only`) give the Foresight online run a non-oracle
detection baseline to diff its cuSense DMRS delay-Doppler evidence against
(`OFFLINE_DEFENSE.md` Sec. 0.2, RQ2-G4).

## Config sections (all in `_base.yaml`)

- `model` -- MoE architecture (maps 1:1 to `verifier.models.VerifierConfig`):
  `expert_hidden`, `gate_hidden`, `activation`, `dropout`, `seed`.
- `train` -- optimization: `epochs`, `batch_size`, `lr`, `optimizer`,
  `pos_weight` (`auto` -> `n_neg/n_pos`), `early_stopping_metric`/`_patience`,
  `seed`, `device`.
- `split` -- `dataset.wheatley_csi.splits`: `mode` (`kfold`/`ood`), `folds`,
  `block_policy` (`pair_group` co-locates paired legs), `window`,
  `held_out_families` (ood).
- `calibration` -- Sprint 5.4 `theta_trust` sweep: `theta_min/max/steps`,
  `ece_bins`, `objective`, `targeted_tail_predicate_k`.
- `detection` -- Sprint 6.1 stratified eval: `bootstrap_resamples`,
  `ci_level`, `min_verdicts_floor`, `stratify_by`.

## Driver

```bash
# LFS-free smoke (vignette previews), full ablation grid:
python scripts/03_train_verifier.py --vignette-dir data_samples --ablation all

# Frozen-release replay (the detectors the paper reports):
python scripts/03_train_verifier.py \
    --manifest dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__57942482e4f4.json \
    --ablation all --seeds 5
```

Checkpoints + byte-stable training-provenance JSON land under
`results/checkpoints/verifier/<ablation>/`; an `emit_summary.json` records
the dispatch parameters. Two runs at a fixed seed produce byte-identical
provenance (the Sprint 5.3 re-run gate).
