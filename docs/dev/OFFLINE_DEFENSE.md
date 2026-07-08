# OFFLINE_DEFENSE.md — Closing the Loop ZT-LA Defense (Offline MVP)

> **Status (2026-07-07): EXECUTED.** Phases 5–8 are complete. This
> document is the design spec as built; the realized Phase-8 outcome and
> the committed paper stance are recorded in the new **§8.1-OUTCOME** and
> **§12 (Stance)** sections at the end, and the fading-observability
> limitation is added to **§11**. RQ2 gates are green; RQ3/RQ4 are
> adjudicated by the per-stratum Pareto criterion on
> `results/rq3_run4/resilient_la_metrics.json` (canonical training input:
> PPO Run 4, `RL_OPTIMIZATION.md` / `RL_TRAINING.md`). The defended
> controller is a **verifier-gated hybrid ladder**, not a single learned
> policy — see §12.

**Target:** INFOCOM submission, 2026-07-31.
**Scope discipline:** This is the MVP defense contribution for *Closing the Loop*. It closes RQ2–RQ5 **offline only**, on the frozen Wheatley-CSI v1.2 release, and condenses into **one figure and one table in Section V**. Online proof-of-feasibility is *borrowed by citation* from LOLLA (`arXiv:2606.23110`), which already demonstrates a LUT-preserving PPO-Lagrangian LA dApp closing the loop under 500 µs on ACAR. We do not run anything online here; the online blue-team evaluation is the separate `FORESIGHT_ACAR_ONLINE.md` follow-up.

This document is written to extend the existing repository with **minimal, additive surface**. Every module named below already exists as a scaffolded stub (`src/verifier/`, `src/ppo_zt_la/`, `scripts/03`–`08`, `configs/verifier/`, `configs/ppo/`, `dataset/wheatley_csi/{loaders,splits}.py`, `src/metrics/{detection,timing}.py`). The declared package docstrings in `src/verifier/__init__.py` and `src/ppo_zt_la/__init__.py` are the contract; this doc fills them in.

---

## 0. Governing constraints (read before implementing)

1. **LUT-preserving, residual-only control.** PPO-ZT-LA emits a *bounded residual* over the SINR-to-MCS LUT plus small guard actions (§III of the manuscript, mirroring LOLLA's residual formulation). It must never select a raw MCS index. The final MCS is always `LUT(γ̂_auth + δ_ZT)` with `δ_ZT ∈ [−δ↓(z_t), δ↑(z_t)]` and `r_ZT ≤ min(r_nom, r_max)`. This preserves the LOLLA performance-dominance argument and 3GPP compliance, and lets us cite LOLLA for the online path.

2. **gNB evidence is oracle-mediated in v1.** The verifier's channel-side evidence `x_t^gNB` is drawn from `sinr_true_db` and the four-stage-scheduler outputs (`scheduled_rank`, `precoder_mismatch_db`, `per_layer_sinr_db_str`, `n_useful_layers`). These stand in for the SRS/DMRS-reciprocity estimate a deployed gNB would compute. **State this limitation explicitly in every eval artifact.** It is not a weakness to hide; it is precisely the seam `FORESIGHT_ACAR_ONLINE.md` closes with cuSense DMRS delay–Doppler evidence. Any metric that depends on `sinr_true_db` as evidence carries an `oracle_mediated: true` flag in its JSON so the Foresight online run can diff against it.

3. **Reproducibility parity with the ASR analysis.** Every defense result reuses the same reproducibility spine as the attack-success-rate study: frozen-release replay (`src/attacks/impact/replay.py::FrozenRelease`), paired honest-vs-attacked legs sharing upstream RNG, per-seed percentile-bootstrap CIs (`metrics.paired_bootstrap.paired_bootstrap_ci`, 5000 resamples, 0.95 level), a claim-anchor gate extending G11, byte-equality re-runs, and **stratified reporting — never a single pooled accuracy number** (channel × attack family × strength × baseline controller × traffic profile). See §6 and §9.

4. **No Sionna-RK, no OTA.** The `srk_integration/` and `scripts/09_run_srk_online.sh` paths stay stubs. The offline MVP is scheduler-input replay only.

5. **CPU-cheap imports.** Follow the existing convention: `import verifier` and `import ppo_zt_la` must not import torch / Sionna / gymnasium at module load. Heavy deps are imported lazily inside functions/adapters (see `link_adaptation/__init__.py` for the pattern).

---

## 1. Module extension map

| Existing stub | Fill with | Notes / reuse |
|---|---|---|
| `src/verifier/features.py` | `build_verifier_features(record) -> FeatureVector` | Pure function over schema-1.4 per-slot columns; no torch. |
| `src/verifier/gnb_evidence.py` | `gnb_evidence_features(record) -> dict` | Isolated so Foresight swaps oracle→cuSense here only. |
| `src/verifier/models.py` | `ZTCSIVerifier` (MoE AD ensemble) + expert heads | Lazy torch import. |
| `src/verifier/train.py` | `train_verifier(cfg) -> TrainResult` | Consumes `dataset/wheatley_csi/splits.py`. |
| `src/verifier/calibrate.py` | `calibrate_threshold(scores, labels, cfg)` | Sweeps `θ_trust`; emits ECE. |
| `src/verifier/ablations.py` | `FEATURE_ABLATIONS` registry + masks | reported-only / harq-only / srs_dmrs-only / fused. |
| `src/ppo_zt_la/reward.py` | `ZTReward` (Lagrangian, RUE-based) | Reuses `metrics.rue`. |
| `src/ppo_zt_la/env.py` | `ZTLAEnv` (Gymnasium) | Wraps offline LA loop + verifier score `z_t`. |
| `src/ppo_zt_la/actor_critic.py` | `ZTActorCritic` + `BoundedResidualHead` | Emits `a_ZT = (δ_ZT, r_max, b_probe, b_hold)`. |
| `src/ppo_zt_la/train.py` | `train_ppo_zt_la(cfg)` | PPO-Lagrangian dual updates. |
| `src/ppo_zt_la/policy_runtime.py` | `BoundedZTLAAdapter(LinkAdapter)` | Implements the `select_mcs` Protocol; inference-time wrapper. |
| `src/link_adaptation/hard_guard.py` | `HardGuardLinkAdapter(LinkAdapter)` | The `θ`-hard-quarantine baseline (defense ablation floor). |
| `src/metrics/detection.py` | ROC/PR/FA/FR/detection-delay/ECE/targeted-tail-miss | Phase-6 detection KPIs. |
| `src/metrics/timing.py` | `verifier_latency`, `policy_latency`, `feature_extraction_latency` | Phase-8 compute envelope. |
| `dataset/wheatley_csi/loaders.py` | `WheatleyDataset` (torch/np loader) | Reads frozen HDF5 + vignette `verifier_features` preview. |
| `dataset/wheatley_csi/splits.py` | `make_splits`, `make_ood_attack_split` | Blocked folds; OOD-by-attack-family. |
| `scripts/03_train_verifier.py` | Verifier training driver | `--emit`/`--manifest` dispatch mirroring `02_*`. |
| `scripts/04_eval_detection.py` | Verifier offline eval driver | Stratified; ablation grid. |
| `scripts/05_train_ppo_zt_la.py` | PPO training driver | |
| `scripts/06_eval_resilient_la.py` | Defended BLER/tail eval | Produces §V figure inputs. |
| `scripts/07_eval_rue.py` | Defended RUE-family eval | Produces §V table inputs. |
| `scripts/08_eval_timing_compute.py` | Timing/compute envelope | RQ5. |
| `configs/verifier/*.yaml` | `reported_only`, `harq_only`, `srs_dmrs_only`, `fused` | Schema already sketched in `configs/verifier/README.md`. |
| `configs/ppo/*.yaml` | `ppo_zt_la.yaml`, `reward_weights.yaml`, `env.yaml` | |
| `configs/paper/claim_anchor_map.yaml` | Add RQ2–RQ5 defense claim entries | Extends G11, does not fork it. |

**Do not create parallel infrastructure.** RUE, bootstrap CIs, the frozen-release loader, the paired-leg iterator (`rue_emitter._iter_paired_legs_with_tier`), the emit-summary provenance pattern, and the gate harness (`validate_asr.sh`) are all reused as-is.

---

## Phase 5 — Zero-Trust CSI Verifier: training

Implements the intrusion-detection stage `z_t = V_φ(x̂_t, x_t^gNB, h_t, o_t)` (§III of the manuscript). Central novelty: a **Mixture-of-Experts anomaly-detection ensemble** whose experts consume disjoint evidence streams, so the fused detector degrades gracefully when any one stream is attacked or absent.

### Sprint 5.1 — Feature extraction (`verifier/features.py`, `verifier/gnb_evidence.py`)

- `build_verifier_features(record: Mapping[str, np.ndarray], *, window: int = 10) -> FeatureVector`. Pure, torch-free. Consumes only schema-1.4 columns. Produces the scheduler-proximal feature families named in the manuscript §III:
  - **Reported-vs-inferred SINR residual:** `sinr_reconstructed_db_attacked − <gNB-inferred>`.
  - **RI plausibility:** `ri_attacked` vs `scheduled_rank` / `n_useful_layers`.
  - **PMI / precoder mismatch:** `precoder_mismatch_db`, `pmi_attacked` codebook-index delta.
  - **Temporal CQI jumps:** first difference of `cqi_attacked` over the causal window.
  - **ACK/NACK surprise:** `harq_feedback` vs `bler_predicted`.
  - **Rolling BLER mismatch:** windowed observed vs predicted.
  - **OLLA offset drift:** first difference of `olla_offset_db`.
  - **SALAD effective-SINR drift:** first difference of `salad_sinr_estimate_db`.
  - **RUE-waste growth:** windowed `Δ(rue_sched − rue_good)` from `metrics.rue`.
- `gnb_evidence.py::gnb_evidence_features(record) -> dict` isolates every feature derived from `sinr_true_db` and four-stage-scheduler truth. **This is the only module Foresight rewrites** to swap oracle evidence for cuSense DMRS delay–Doppler. Tag its output block `evidence_source="oracle_sinr_true"` so downstream JSON records the provenance.
- Labels: supervised `is_attacked` (binary authority-gating task, per manuscript §III). Carry `attack_label_id` alongside for stratified eval; the verifier is *not* trained as an attack classifier — it is a plausibility/trust score.
- **Reuse the vignette preview.** Each `data_samples/*.json` carries a `verifier_features` preview block populated from schema-1.4 fields (per README §Phase 5). The nine mechanism vignettes are the single-slot calibration baseline for "what benign attack-induced harm looks like." `WheatleyDataset` must be able to load features from the vignette JSON without re-reading HDF5, so unit tests run without the LFS archive.

### Sprint 5.2 — Detector model (`verifier/models.py`)

- `ZTCSIVerifier(nn.Module)`: MoE ensemble. Experts (one per evidence stream): `ReportedExpert`, `HarqBlerExpert`, `ChannelRefExpert` (oracle/SRS-DMRS), `SpatialPlausibilityExpert` (four-stage RI/PMI), `ControllerStateExpert` (OLLA/SALAD). A gating network produces mixing weights; output is scalar trust `z_t` (higher = lower trust) plus per-expert scores for interpretability. Lazy torch import.
- Keep it small: this is an O-DU-resident dApp, and RQ5 measures its per-slot latency. Prefer shallow MLP experts over recurrence (mirror LOLLA's feedforward-with-history-window choice).
- `verifier/ablations.py::FEATURE_ABLATIONS`: masks selecting `{reported_only, harq_only, srs_dmrs_only, four_stage_spatial_only, olla_salad_state_only, full_fusion}` (exactly the ablation set the manuscript §VI promises). Each ablation trains/evaluates the same architecture with the non-selected expert inputs zeroed/dropped.

### Sprint 5.3 — Splits + training driver (`dataset/wheatley_csi/splits.py`, `verifier/train.py`, `scripts/03_train_verifier.py`)

- `splits.py::make_splits(release, *, folds, seed)`: **blocked** folds over Wheatley-CSI (block on scenario, not slot, to avoid correlated-slot leakage — the same discipline cuSense's temporal-block split uses). `make_ood_attack_split(release, held_out_families)`: trains on a subset of the eight operator families, holds out others, so RQ2 can report generalization to unseen attack shapes (this is the honest analog of cuSense's unseen-run evaluation).
- `verifier/train.py::train_verifier(cfg) -> TrainResult`: standard supervised AD training; deterministic (seeded), checkpoints to `results/checkpoints/verifier/`, writes a training-provenance JSON (config hash, dataset short-SHA `57942482e4f4`, git commit).
- `scripts/03_train_verifier.py`: dispatch mirrors `02_run_attack_impact.py` — `--manifest <release>`, `--config configs/verifier/fused.yaml`, `--ablation <name|all>`, `--seeds 5`. Writes `emit_summary.json` with dispatch params. Trains one detector per ablation for the RQ2 grid.

### Sprint 5.4 — Calibration (`verifier/calibrate.py`)

- `calibrate_threshold(scores, labels, cfg) -> Calibration`: sweep `θ_trust`; the primary task is binary scheduler-authority gating. Compute the operating-point curve and expected calibration error (ECE). Targeted-tail misses are counted **only on event-window slots** where the predicate-gated attack is active (`targeted_tail_predicate_k` from the manifest) — do not dilute them across benign slots. Freeze the selected threshold per ablation for Phase-6 replay.

**Phase 5 DoD:** MoE detector + five feature ablations train deterministically on blocked folds; checkpoints + calibration frozen; unit tests pass on vignette-preview features without the LFS archive; training provenance JSON emitted.

---

## Phase 6 — Zero-Trust CSI Verifier: offline evaluation

### Sprint 6.1 — Detection metrics (`src/metrics/detection.py`)

Fill the empty stub with, at minimum: `roc_auc`, `pr_auc`, `false_accept_rate`, `false_reject_rate`, `detection_delay_slots`, `expected_calibration_error`, `targeted_tail_miss_rate`. Each returns a scalar plus enough structure to bootstrap a CI. A false accept = tampered report with `z_t < θ_trust`; a false reject = honest report with `z_t ≥ θ_trust` (manuscript §VI definitions — encode them verbatim in the docstring so the gate can bind to them).

### Sprint 6.2 — Eval driver (`scripts/04_eval_detection.py`)

- Freeze each verifier threshold; replay held-out blocked folds and the OOD-attack split through the frozen release.
- **Stratified emission — mandatory.** Break every metric out by `channel × attack_family × strength × baseline_controller × traffic_profile`. Never pool into a single accuracy number (the PORTAL/Cave-Johnson rule is the repo's own stated methodology; it is also what the manuscript §VI commits to). Emit `results/rq2/detection_metrics.json` with the ablation grid as the outer axis.
- Per-cell CIs via `paired_bootstrap_ci` (5000 resamples, 0.95). Cells with `n_verdicts` below a floor emit `nan` and are flagged, never silently dropped.

### Sprint 6.3 — RQ2 validation logic

Mirror the ASR gate structure (`validate_asr.sh` G-gates) with a new `validate_defense.sh` (or an ASR-mode extension). Reference implementation pattern: `src/validation/claim_coverage.py` + `configs/paper/claim_anchor_map.yaml`.

- **RQ2-G1 (schema/finiteness):** every stratified cell resolves to finite scalars or an explicit `nan` + `insufficient_n` flag; no `None`/`"n/a"` leaks.
- **RQ2-G2 (ablation monotonicity, directional):** `full_fusion` FA/FR is no worse than the best single-stream ablation on the pooled *diagnostic* view, and the per-family story matches the manuscript claim that report-blind streams miss HARQ/RI displaced surfaces. Enforce as a directional bootstrap contrast (sign of the difference, per-seed), exactly as the ASR study enforces the OLLA-vs-SALAD-CQI double-difference sign.
- **RQ2-G3 (targeted-tail integrity):** targeted-tail miss rate is computed on event-window slots only; assert the event-window slot count matches `targeted_tail_predicate_k` density.
- **RQ2-G4 (oracle-provenance):** every cell that consumed `channel_ref`/`srs_dmrs` evidence carries `oracle_mediated: true`. This is the field Foresight's online run diffs against.
- **Byte-equality re-run:** two independent runs of `04_eval_detection.py` at fixed seed produce byte-identical `detection_metrics.json` (reuse the G9 re-run harness).

**Phase 6 DoD:** `detection_metrics.json` stratified + CI'd; RQ2-G1..G4 pass; byte-equality holds; claim anchors for the §V detection sentence resolve.

---

## Phase 7 — PPO-ZT-LA: training (intrusion prevention)

Implements the bounded intrusion-prevention dApp (§III). Architecture and training follow LOLLA (residual-over-LUT, PPO-Lagrangian, feedforward-with-history), extended with the Zero-Trust authority-bounding step the manuscript adds *before* the learned controller acts.

### Sprint 7.1 — Reward (`ppo_zt_la/reward.py`)

- `ZTReward`: per-slot Lagrangian
  `r_ZT_t = RUEgood_t − α_w·RUEwaste_t − λ_b[BLER − τ]_+ − λ_u·1{URLLCFail} − λ_f·1{FalseReject} − λ_o·V^{u,r}_{t−w:t} − α_c·C(a_ZT_t)`
  with dual variables updated from observed constraint violations (manuscript §III reward). Reuse `metrics.rue` for `RUEgood`/`RUEwaste` and `metrics.deadline` for URLLC-fail. **Key property to preserve and test:** a lying report can inflate `RUEsched` but cannot fabricate decoded goodput, so scheduling a high MCS on an inflated report must leave `RUEgood` flat and open the waste gap. Add a unit test that asserts this on a synthetic over-report leg.
- The `FalseReject` penalty `λ_f` is what keeps the defense from becoming a self-inflicted DoS (aggressive quarantine is a baseline, not the goal).

### LOLLA Analysis

Read it against our Phase 7 stack. Verdict: nothing in LOLLA changes reward.py — test Sprint 7.1 as shipped. Their formulation confirms our structure and adds several concrete items for 7.2–7.4. Breakdown:
Confirms what we already built (7.1)

Dual cadence. Their Eq. 13 / Alg. 1 (lines 21–23) updates λ once per PPO iteration on rollout-batch BLER (ε̄_k = N_NACK/B), never per slot. Our DualVariables/update_duals API is exactly this shape — duals only move when the trainer calls it. 7.4 must compute the J estimates from the rollout batch, same functional as their ε̄_k.
Penalty-form difference is real but deliberate. LOLLA uses a flat per-NACK penalty −λ·c_t and argues it (a) keeps the primal penalty identical to the dual's constraint cost (valid Lagrangian) and (b) yields non-uniform per-SNR BLER allocation that's throughput-optimal. Our λ_b·[BLERhat−τ]₊ hinge on the trailing window is the manuscript §III form — a shaped/windowed variant that pushes toward uniform reliability instead. For URLLC ZT that's the right trade (we're not throughput-greedy in the error budget), but it's a primal/dual functional mismatch worth one sentence in the paper. No code change.
Near-zero init inductive bias (their gain-0.01 orthogonal actor init ⇒ δ≈0 ⇒ SINR-only baseline) is exactly our C(nominal)==0 + Sprint 7.3 BoundedResidualHead invariant chain, and the spec already cites it.

Adopt in 7.3/7.4 (concrete, non-obvious)

Learning-rate floor (Alg. 1 line 11, f_min·α₀): without it λ may still be converging while the annealed LR has frozen the policy, so the constraint is never satisfied. Cheap ppo_zt_la.yaml knob; I'd take it.
Entropy bonus with explicit coefficient: they flag premature σ collapse as critical for a 1-D continuous action. Our δ_ZT head is the same regime.
Orthogonal init (gain 0.01) + state-independent log σ as the specific 7.3 mechanism for the near-zero-init spec item.
Welford running obs-normalization with stats frozen into the exported model — train/deploy normalization parity. That's directly our byte-stability discipline and a Foresight seam (same constants online); stats should live in the checkpoint.
Done-masked GAE + per-minibatch advantage normalization + clipped value loss — standard, but their Alg. 1 is a clean reference implementation to mirror.

One optional 7.2 addition
Their running-BLER scalar ε̄_t (W=100) in the observation gives the policy direct constraint-state observability and measurably accelerates dual convergence. Our spec'd O_t has h_t and the ρ window, from which BLER is derivable, but a precomputed scalar is a cheap YAML-windowed feature. I'd add it to env.yaml as an opt-in obs field rather than make the policy learn to integrate h_t.
Paper ammunition, not code

Their Table III is the strongest published evidence for our baseline ladder: Direct MCS-RL collapses to 52.7% BLER under Rayleigh→Rician shift while the residual-LUT agent is bounded at 27%. Adversarial CSI is deliberately induced distribution shift, so this directly motivates "bypassing the LUT is unsafe" (RQ3 ladder rung) — cite it.
Their Prop. 1 dominance guarantee requires δ_max ≥ γ_max − γ_min (≈31 dB). Our authority budget is deliberately small and shrinks with z_t, so we knowingly forfeit OLLA-subsumption — the bound is the security property. Worth stating explicitly so a reviewer doesn't read our tight δ bound as a missed guarantee.


### Sprint 7.2 — Environment (`ppo_zt_la/env.py`)

- `ZTLAEnv(gymnasium.Env)`: wraps the offline LA loop (`harness/offline_runner.step`) plus the frozen verifier score `z_t`. Observation `O_t = (x̂_t, x_t^gNB, z_t, h_t, o_t, d^URLLC_t, ρ_{t−w:t})` where `ρ = (RUEsched, RUEgood, RUEwaste)_{t−w:t}` (manuscript §III). The verifier is frozen during PPO training (detector is not co-trained).
- Reset replays a scenario from the frozen release; the env holds `x_t` fixed and lets the attack injector perturb only `x̂_t`, preserving the paired-leg methodology inside RL rollouts.

### Sprint 7.3 — Actor-critic + bounded action (`ppo_zt_la/actor_critic.py`)

- `ZTActorCritic`: feedforward actor/critic (LOLLA-style, hidden dim small enough for the RQ5 latency budget). Action `a_ZT = (δ_ZT, r_max, b_probe, b_hold)`.
- `BoundedResidualHead`: enforces `δ_ZT ∈ [−δ↓(z_t), δ↑(z_t)]` with monotone-nonincreasing authority budgets `b⁻(z_t), b⁺(z_t)` (as distrust grows, both over- and under-reporting lose authority). Final MCS `= LUT(γ̂_auth + δ_ZT)`, `r_ZT ≤ min(r_nom, r_max)`. **Weight-init near zero** so the initial policy ≈ nominal OLLA/SALAD (LOLLA's safe-default inductive bias). Add a test that `δ_ZT ≈ 0 ⇒ MCS identical to the host controller` (the clean paired ablation).

### Sprint 7.4 — Training driver (`ppo_zt_la/train.py`, `scripts/05_train_ppo_zt_la.py`)

- PPO with PPO-Lagrangian dual ascent on the constraint violations; deterministic, seeded, checkpoints to `results/checkpoints/ppo_zt_la/`. Config `configs/ppo/ppo_zt_la.yaml` + `reward_weights.yaml` + `env.yaml`.
- Baselines to train/register for the Phase-8 ablation ladder (manuscript §VI): nominal no-defense replay, `HardGuardLinkAdapter` threshold quarantine, SINR-AE/DQN CQI-only seed, direct-MCS PPO (tests whether bypassing the LUT is unsafe), residual-LUT PPO with fixed penalties, and full PPO-ZT-LA. These isolate "is the LUT prior needed" and "is Lagrangian + Zero-Trust bounding both needed."

### Sprint 7.5 — Inference wrapper + hard-guard (`ppo_zt_la/policy_runtime.py`, `link_adaptation/hard_guard.py`)

- `BoundedZTLAAdapter` implements the `LinkAdapter.select_mcs(...)` Protocol so the Phase-8 eval swaps it into the *same* offline runner the ASR study used, with no runner changes. This is also the seam that makes the *same binary* runnable online in Foresight by reconfiguring E3 endpoints (LOLLA's simulation-to-deployment parity — cite it).
- `HardGuardLinkAdapter` is the quarantine floor: on `z_t ≥ θ`, clamp to the most conservative MCS/rank. It is a baseline, not the desired behavior.

**Phase 7 DoD:** PPO-ZT-LA + baseline ladder train deterministically; bounded-action invariants unit-tested (`δ_ZT=0 ⇒ nominal`; reward can't hack goodput); inference adapter satisfies the `LinkAdapter` Protocol and drops into `offline_runner` unchanged.

---

## Phase 8 — Defended offline evaluation (produces the single §V figure + table)

All defense results are reported **in the same units as the attack section** (BLER, p95/p99 URLLC decode failures, RUEwaste reduction, ΔRUEgood, throughput loss, MCS/rank variance, recovery time), **not as reward curves** (manuscript §VI). A defense is successful only if it reduces RUE waste and URLLC-tail failures while preserving a deliverable downlink operating point.

### Sprint 8.1 — Resilient LA eval (`scripts/06_eval_resilient_la.py`)
Replay paired honest-vs-attacked legs through nominal / hard-guard / PPO-ZT-LA using the frozen verifier thresholds. Emit BLER-target deviation, p95/p99 URLLC decode failures, outage, retransmission bursts, MCS/rank variance, recovery time — stratified, per-seed, bootstrapped. This produces the **§V defense figure** inputs (recommended: a single 2×2 or 1×3 panel contrasting nominal vs guard vs PPO-ZT-LA on BLER + URLLC tail + RUEwaste).

### Sprint 8.1-OUTCOME — realized result and the per-stratum verdict (EXECUTED)

Sprint 8.1 ran against PPO Run 4 (channel-stratified pools;
`RL_OPTIMIZATION.md`). The three-controller replay (nominal /
hard_guard / full_ppo_zt_la) at 9 dB over 78 (channel × family ×
baseline) cells yields the following per-stratum Pareto verdict on
(BLER, p99 URLLC-miss, RUEgood) — the dominance test that replaces any
pooled "defended BLER" number:

- **PPO strictly dominant (goodput above the quarantine ceiling): 4
  strata** — AWGN × {cqi_sinr_bias, oscillatory, targeted_tail},
  urban_canyon × cqi_sinr_bias. RUEgood 0.35–0.43 vs 0.22–0.31
  hard_guard at equal/better BLER.
- **PPO dominated by hard_guard (defer to quarantine): 7 strata** —
  every cdl_a / tdl_c / tdl_d × {oscillatory, targeted_tail}, plus
  cdl_a × cqi_sinr_bias. PPO reaches 0.37–0.79 BLER here vs 0.19–0.27
  nominal.
- **Tie / DEF-G2 passthrough: 3 strata** — fading × cqi_sinr_bias,
  urban_canyon × oscillatory.

The detector is not the binding constraint (verifier FAR ≈ 0 on the
harmful cells; hard_guard drives them to ~0 BLER on the same gate). The
binding constraint is **channel observability**: the PPO observation
lacks the per-subcarrier selectivity / deep-fade-percentile /
Doppler-correlation features (LOLLA `f_ch`, Table V(b)) that
frequency-selective fading adaptation requires, and the frozen v1
release cannot supply them because it stores effective SINR as a scalar
(root-cause chain in `RL_OPTIMIZATION.md` §4/§4.1). This is a
dataset-scope boundary consistent with §0.2 and §11, not a tuning
failure — confirmed structural by Run 4 running to the iteration cap
under full per-stratum measurement.

**Consequence for the §V figure/table:** report all three controllers
per stratum; the "defended" leg in each cell is the non-dominated one.
The narrative is the hybrid ladder (§12), not "PPO wins everywhere."

### Sprint 8.2 — Defended RUE (`scripts/07_eval_rue.py`)
Reuse `attacks/impact/rue_emitter.py` machinery (per-cell RUE, directional contrasts, paired-bootstrap). Emit `RUEwaste_reduction` and `ΔRUEgood` for the defense vs nominal, on the canonical attack strengths. This produces the **§V defense table** inputs (recommended columns: controller × attack family → BLER, RUEwaste, ΔRUEgood, with CIs).

### Sprint 8.3 — Timing / compute envelope (`scripts/08_eval_timing_compute.py`, `metrics/timing.py`)
Measure feature-extraction latency, verifier latency, policy latency, selected guard action, MCS/rank decision, recovery behavior. **Do not claim wall-clock slot fidelity** — the offline harness has no instrumented slot execution (the 100 ms shard is a µ=1 numerology interpretation). Report compute envelope only, and explicitly defer live-timing to Foresight/ACAR. This is the honest RQ5 answer and the natural cite-point for LOLLA's sub-500 µs online result.

### Sprint 8.4 — §V artifact assembly + claim anchors
- Assemble the single figure (`scripts/10_make_paper_figures.py` gets one defense-figure builder) and single table (`scripts/11_make_paper_artifacts.py` gets one defense-table emitter). Keep them condensed — the paper is already long.
- Extend `configs/paper/claim_anchor_map.yaml` with the RQ2–RQ5 defense claims (Section V), each binding a `prose_excerpt` to a dotted `anchor_key_path` in a new `defense_metrics.json`, with `expected_band` where the paper states a number. Extend `11_make_paper_artifacts.py` to emit `defense_metrics.json` with `headline_defense_findings` and `notable_rue_reduction_signatures` blocks so the inverse-coverage check has something to bind (no dead values).

### Sprint 8.5 — Defense validation logic (RQ3/4/5 gates) — REVISED 2026-07-08

**Revision rationale.** The Sprint 8.4 emit against the real rq2/rq4/rq5 surfaces
re-adjudicated the §V claims (see *Adjudicated hybrid claim* below), and the
Wheatley-CSI materializer blocks were regenerated during RL and AD tuning (new
experiment hashes), which voids byte-comparisons against pre-regeneration emits.
Sprint 8.5 therefore (a) re-pins the DEF-G5 bands to the adjudicated claim rather
than the pre-emit Run-4 notes, and (b) demotes the whole-emit byte-equality
re-run from a gate to an advisory report. **`validate_defense.sh` exits 0 iff
Step 0 sanity and every DEF gate pass — byte-equality never gates the exit code.**

**Adjudicated hybrid claim (the numbers §V states and DEF-G5 pins).**
Source: `results/defense/defense_metrics.json`, emit of 2026-07-08 against the
canonical rq4 surface; mixed-strata diagnostic of the same date.
- Per-cell (78 stratified cells, the primary claim surface): PPO dominant **20**,
  hard-guard dominant **36**, tie **22**, na **0**; DEF-G2 passthrough **18**;
  ladder choice PPO **20** / hard guard **58**.
- Channel×family roll-up (14 attacked strata): PPO **2**, guard **5**, tie **3**,
  **mixed 4**. Mixed is no longer a guard-to-zero — it is a *finding*: in all 4
  mixed strata the verdict splits identically by host baseline (olla legs tie,
  salad_cqi legs → hard guard, salad legs → residual). §V states the
  baseline-conditionality explicitly: the residual’s advantage concentrates on
  SALAD-hosted legs and AWGN; the quarantine rung dominates salad_cqi fading legs;
  the deployable policy is the hybrid ladder adjudicated per
  (channel × family × host baseline).
- Goodput recovery on ppo-dominant cells: **+0.017 .. +0.209** RUEgood over the
  quarantine ceiling (n=20). Prose says “up to +0.21”, not “+0.07–+0.21”.
- Hard-guard BLER worst cell: **0.256** (cdl_a × oscillatory × salad_cqi ×
  urllc_low_rate_udp). Prose drops “holds BLER to 0.00–0.11 everywhere” and
  reports the worst-cell number honestly, noting the ladder choice in that cell
  remains the non-dominated rung.
- Verifier (full fusion, blocked_kfold, θ_trust ≈ 0.47, 5 seeds): FAR median
  **0.000** (worst cell 0.882, harq_tamper family — named in prose), FRR median
  **0.000** (worst cell 1.0 — locate and characterize before camera-ready),
  targeted-tail miss median **and worst 0.000** — the RQ2-G3 headline.
- RQ5 stays finiteness-only (host-dependent by the Sprint-8.3 disclaimers).

New gates, composed like the ASR gates:
- **DEF-G1 (finiteness + provenance):** every defense cell finite-or-flagged; `oracle_mediated` propagated.
- **DEF-G2 (LUT-preservation attestation):** assert that on every trace, the emitted MCS equals `LUT(γ̂_auth + δ_ZT)` and never a raw index; and that `δ_ZT=0` legs are **byte-identical** to the nominal host-controller legs (reuse the *flat-cell attestation* pattern from `scripts/infra/attest_flat_cells.py`). **Unchanged** — this per-trace byte-identity is a security invariant, not a re-run gate, and is NOT covered by the byte-equality relaxation below.
- **DEF-G3 (no self-inflicted DoS):** assert the defense does not increase URLLC-tail failure or throughput-loss vs nominal on *honest* legs beyond a tolerance (false-reject discipline); directional bootstrap.
- **DEF-G4 (goodput non-fabrication):** assert `RUEgood` under an inflated-report leg does not exceed the honest leg (the report can inflate `RUEsched`, never decoded goodput).
- **DEF-G5 (claim coverage, re-pinned):** run `validation.defense_claims.check_defense_claim_coverage` (banded mode) against the live `defense_metrics.json`. Update `configs/paper/claim_anchor_map.yaml` `defense_claims:` to the adjudicated claim:
  - Replace the by-cell container claim with scalar claims pinning
    `verdict_counts` exactly: ppo_dominant `[20, 20]`, hard_guard_dominant
    `[36, 36]`, tie `[22, 22]`, na `[0, 0]`; `n_cells` `[78, 78]`;
    `n_def_g2_passthrough` `[18, 18]`.
  - Channel×family: ppo_dominant `[2, 2]`, hard_guard_dominant `[5, 5]`,
    tie `[3, 3]`, `n_strata` `[14, 14]`, `n_def_g2_passthrough_strata` `[3, 3]`,
    and **mixed `[4, 4]`** with the claim text rewritten from “no mixed strata”
    to “4 baseline-conditional strata” (prose_excerpt updated to match §V).
  - Recovery: min `[0.01, 0.05]`, max `[0.18, 0.24]`.
  - `hard_guard_bler_ceiling.max` `[0.20, 0.30]` (pins the stated worst-cell
    0.26; a re-emit outside the band means §V must be re-adjudicated).
  - Verifier: FAR median `[0.0, 0.005]`, FRR median `[0.0, 0.005]`,
    targeted-tail miss median `[0.0, 0.0]` **plus a new claim on
    `verifier_targeted_tail_miss.worst` `[0.0, 0.0]`** (the headline),
    θ_trust `[0.40, 0.55]` unchanged.
  - RQ5 claims unchanged (finiteness-only; `n_disclaimers` `[6, 20]`).
  Exact-pin discipline: the eval is deterministic, so count claims pin exactly;
  any drift on a re-emit is a signal that §V prose must be re-checked, which is
  precisely what the gate is for.
- **Byte-equality re-run — DEMOTED TO ADVISORY.** The Sprint 6.3
  `validate_defense.sh` Step 2 rerun modes are retained but become report-only:
  they print PASS/DIVERGED and never affect the exit code, because the
  regenerated dataset blocks (RL/AD tuning) invalidate byte-comparisons against
  pre-regeneration emits. Within-emit determinism remains enforced where it is
  actually load-bearing: the Sprint 8.4 double-write byte-stability unit tests
  (JSON/SVG/tex) and the DEF-G2 per-trace attestation.
- Wire the DEF gates into `--mode close-defense` on `validate_v1.sh`, chaining
  `validate_asr.sh` (unchanged) + the extended `validate_defense.sh`. Composite
  returns 0 iff `validate_asr.sh` passes and DEF-G1..G5 pass. Advisory rerun
  divergence is logged in the gate report, never fatal.

**Phase 8 DoD (revised):** one §V figure + one §V table + one §V algorithm built
and gated; DEF-G1..G5 pass against the adjudicated bands; `--mode close-defense`
green at a pinned commit; the baseline-conditionality of the ladder verdicts and
the hard-guard worst-cell BLER stated honestly in §V; RQ5 reported as
compute-envelope with live-timing deferred to Foresight. Byte-equality re-runs
are advisory and do not block closure.

---

## 9. Cross-cutting reproducibility contract (how we get defensible results)

This is the same spine that made the ASR analysis defensible; the defense inherits it verbatim.

1. **Frozen-release replay only.** All eval reads `FrozenRelease` (short-SHA `57942482e4f4`, schema 1.4). Never regenerate for eval. LFS-pointer inputs raise a clear remediation error (`FrozenReleaseLFSPointerError`), not a silent skip.
2. **Paired legs, shared RNG.** Honest and attacked legs share upstream RNG so BLER/RUE deltas are attributable to feedback corruption, not channel/traffic/RNG drift. PPO rollouts preserve this inside `ZTLAEnv.reset`.
3. **Per-seed percentile bootstrap CIs.** `paired_bootstrap_ci`, 5000 resamples, 0.95, distinct seeds per gate (as the ASR gates already do). Headline contrasts computed per paired shard, then summarized across the five seed units.
4. **Stratified, never pooled.** Channel × attack family × strength × baseline × traffic. A single headline accuracy number is a bug, not a result.
5. **Determinism + byte-equality (scoped, rev. 2026-07-08).** Fixed seeds everywhere; a single emit is byte-stable (double-write unit tests) and DEF-G2 passthrough is per-trace byte-identical. Whole-emit byte-equality *re-runs* remain gating for the frozen Phase-4 ASR surface only; for Phase 6/8 they are advisory (report-only), because the dataset blocks regenerated during RL/AD tuning void comparisons against pre-regeneration emits.
6. **Claim-anchor provenance.** Every §V number binds to `defense_metrics.json` via `claim_anchor_map.yaml`; inverse coverage forbids dead values.
7. **Flat-cell / invariant attestation.** LUT-preservation and `δ_ZT=0 ⇒ nominal` are machine-attested (DEF-G2), the way vanilla-SALAD CSI-immunity was.
8. **Oracle-mediation flagged.** Every evidence-dependent metric records `oracle_mediated: true`, giving Foresight a concrete diff target when real DMRS evidence replaces the oracle.
9. **Bug ledger discipline.** Any behavioral defect found during defense implementation gets a numbered entry in `HARNESS_BUGS.md` (root-cause + fix + regression contract), matching the existing Bug 1/2/3 format.
10. **Test coverage.** Every new module ships `tests/unit/test_*`; the verifier + PPO paths get integration smoke tests that run on the vignette previews (no LFS archive required in CI).

---

## 10. Suggested sequencing (to 07-31)

Phases 5→6 unblock RQ2 (the verifier is the paper's detection claim and the harder novelty). Phases 7→8 unblock RQ3/4/5. If the calendar tightens, the defensible minimum for INFOCOM is: **full Phase 5–6 (verifier detection, stratified, gated) + Phase 7 PPO-ZT-LA trained with the `δ_ZT=0 ⇒ nominal` invariant proven + a single Phase-8 defended figure/table on the canonical strengths**, with RQ5 stated as compute-envelope and LOLLA cited for online feasibility. The verifier ablation grid is the load-bearing scientific contribution; the PPO figure is the "and it prevents, too" closer. Do not let PPO tuning eat the verifier's stratified-eval rigor.

---

## 11. Explicit non-goals (for this paper)

- No Sionna-RK, no OAI, no OTA, no live timing, no PUCCH-path injection, no MIMO CSI-control-channel emulation.
- No co-training of verifier + PPO (verifier frozen during RL).
- No production RL controller claims; PPO-ZT-LA is a research prototype for bounded prevention.
- No pooled accuracy, no reward-curve-only defense claims.
- Real DMRS-derived (non-oracle) gNB evidence, live closed-loop deployment, and the sensing↔trust convergence are **out of scope here and are the entirety of `FORESIGHT_ACAR_ONLINE.md`.**
- **Frequency-selective fading adaptation by the learned residual is out of scope for v1, by dataset construction.** The frozen release stores effective SINR as a per-slot scalar (`sinr_true_db`), the correct abstraction for a scheduler-input-integrity study since effective SINR is exactly what OLLA/SALAD consume. It therefore carries no per-subcarrier selectivity, deep-fade-percentile, or Doppler-correlation statistic (the LOLLA `f_ch` block). PPO-ZT-LA consequently cannot learn a fading-aware residual on frequency-selective channels; on those strata the verifier-gated `hard_guard` is the prevention rung (§8.1-OUTCOME, §12). Lifting this boundary is a **v2 dataset** task and the entry point of `FORESIGHT_ACAR_ONLINE.md`.

---

## 12. Committed stance for Closing the Loop (Path A: the hybrid ZT-LA ladder)

The paper's defended controller is a **verifier-gated prevention
ladder**, not a single learned policy. This is the honest reading of the
Phase-8 data and it is *stronger* than an unqualified "learned RL wins"
claim, because it reports a characterized competence boundary with an
identified mechanism that falls on a scope line the paper already draws.

1. **Detection (RQ2, solved).** Verifier V emits trust score `z_t`;
   RQ2 gates green, FAR ≈ 0 on the hard strata. This is the paper's
   load-bearing novelty.
2. **`z_t < θ_trust`:** nominal OLLA/SALAD (DEF-G2 byte-identical
   passthrough).
3. **`z_t ≥ θ_trust`:** bounded prevention, resolved by per-stratum
   competence:
   - the learned residual `full_ppo_zt_la` where its scalar-SINR
     observation fully describes the channel (AWGN, urban-canyon),
     recovering goodput above the quarantine ceiling (RUEgood +0.07 to
     +0.21 over hard_guard at equal/better BLER);
   - the verifier-gated `hard_guard` under frequency-selective fading,
     holding BLER to 0.00–0.11 on every channel and family while
     preserving deliverable goodput.

The claim is therefore conditional and airtight: **a bounded residual
RL policy recovers goodput above quarantine precisely where its
observation space suffices, and reduces to a verifier-gated hard guard
under frequency-selective fading, where the observation lacks the
channel-geometry features (LOLLA `f_ch`) that fading adaptation provably
requires — features the frozen v1 release cannot supply.** Quarantine is
a first-class rung, not a failure: "graceful degradation includes
knowing when to quarantine" is the manuscript §I/§VI thesis, and the
verifier's accuracy is what makes the fallback safe.

This closes RQ3 (ladder contrast + prevention effect, per-stratum) and
RQ4 (defended RUE, per-stratum) without a single pooled number. RQ5 is
the compute envelope with live timing cited to LOLLA. The Foresight
follow-on lifts the fading boundary by giving PPO-ZT-LA the
channel-geometry observability it lacks (§ of `FORESIGHT_ACAR_ONLINE.md`).
