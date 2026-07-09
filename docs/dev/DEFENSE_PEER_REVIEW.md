# DEFENSE_PEER_REVIEW.md -- INFOCOM revision: scope, RL-KPI contract, and the phase/sprint execution plan

**Status: EXECUTION (scoped, sequenced).** This document (a) records which
defense-peer-review enhancements land in the INFOCOM revision versus the
Foresight follow-on, (b) fixes the explicit RL-KPI contract that the revision
must generate and where each KPI lands in the paper, and (c) sequences the whole
regeneration as numbered **phases and sprints**, each with deliverables, unit
tests, acceptance criteria, and a definition of done, suitable to feed one sprint
at a time to a coding agent.

Companion planning docs: `results/rq3/RL_OPTIMIZATION.md` (the closed Phase-8
fading-observability finding), `docs/dev/OFFLINE_DEFENSE.md` (sprint gates and the
Sec. 12 hybrid-ladder stance), `FORESIGHT_ACAR_FRAMEWORK.md` (the current
follow-on plan; `FORESIGHT_ACAR_ONLINE.md` is its superseded predecessor), and
`ADVERSARIAL_COMPETITIVE_MDP.md` (the deferred learned-adversary paper).

Companion source anchors referenced throughout:
`src/channel/sionna_models.py` (PHY CFR generation and the scalar-SINR collapse
seam `compute_effective_sinr_per_slot`; `SionnaPHYDrivenSinrSource`),
`src/channel/sionna_rt_scenes.py` (RT CFR generation; `SionnaRTSinrSource` and
the module-level `_rt_cache_get_or_build` -- the *second* SINR-collapse callsite),
`src/harness/schema.py` (the versioned per-slot record),
`src/harness/offline_runner.py` (the `SinrSource` protocol),
`src/ppo_zt_la/env.py` (the base observation and `ObservationConfig`),
`src/ppo_zt_la/reward.py` (the Lagrangian constraints), and
`scripts/06_eval_resilient_la.py` (the per-stratum metric surface).

**Sandbox/host split (unchanged, and it defines who runs each sprint).**
`[SANDBOX]` sprints are code + local validation the coding agent produces and
proves on small-N data; every deliverable is a complete-file replacement staged
to `/mnt/user-data/outputs/<sprint>/` mirroring the repo path, ruff-clean,
ASCII-only in source, byte-stable JSON. `[HOST]` sprints are the heavy path
(full regeneration, ASR, PPO/DQN training, full eval) that Ryan runs on
`is-win-14` (RTX 4090, LFS archive, checkpoint lineage); the coding agent's job
for a `[HOST]` sprint is only the driver/parser/gate code, which must already be
green from the preceding `[SANDBOX]` sprints.

---

# PART I -- SCOPE AND DECISIONS (agreed; unchanged in substance)

## 0. Framing: what this revision is and is not

Joe's standing feedback is that the current draft is "two papers in one." The
paper/next-paper boundary is the primary sequencing constraint. The single
sentence that governs every decision below:

> **INFOCOM gets a fading-aware defense that trains on directly-injected channel
> ground truth; Foresight gets the same signal derived from real DMRS/SRS
> estimation. The contribution of this paper is not channel estimation, so
> splicing ground truth now is legitimate; the contribution of Foresight is
> precisely to remove that splice.**

This is the seam the codebase already draws with `oracle_mediated: true`. The v1
verifier flags two streams as oracle-mediated (`channel_ref`,
`four_stage_spatial` in `src/verifier/features.py::ORACLE_MEDIATED_STREAMS`);
Foresight's cuSense swap removes the oracle from exactly those two. The RL
agent's new `f_ch` block is a **third** oracle-mediated consumer, and the plan
keeps it labelled as such so the anti-overclaim posture does not regress.

Joe's other two points are constraints, not tasks:

- **The Sionna DU-low abstraction is a reportable simplification, not a bug, but
  it may change.** Report it as a modeling-scope choice (already in Sec. V.A /
  Sec. IX(ii)); build nothing that depends on it being permanent.
- **RUE and direct channel ground-truth injection are both endorsed.** The RUE
  derivation must define every term on first use and argue toward the headline
  at each stage (a writing task tracked against the final draft, Phase R4).

## 0.1 Verdict summary

| # | Enhancement | Verdict for INFOCOM | Lands in |
|---|---|---|---|
| 1 | CFR ground-truth injection + fading-aware RL agent | **IN -- load-bearing.** Only item that can change headline defense results. | Phases R0, R1, R3 |
| 2 | Simpler DQN baseline + learner ablation | **IN -- cheap and defensive.** Closes the "why not just DQN" reviewer question. | Phases R1, R3 |
| 5a | RL performance-metric expansion (explicit KPI set) | **IN -- rigor.** Was "more RL analytics"; now the Part II KPI contract. | Phases R2, R3, R4 |
| 5b | SALAD-style sliding HARQ/BLER window (verifier expert) | **IN as a bounded ablation, likely null.** | Phases R1, R3 |
| 3 | Agentic RL adversary / adversarial Markov game | **OUT -- second contribution ("two papers").** | `ADVERSARIAL_COMPETITIVE_MDP.md` |
| 4 | CFR-aware ACAR / cuSense study | **OUT -- already Foresight.** | `FORESIGHT_ACAR_FRAMEWORK.md` |

**Coverage note against Joe's list.** Joe's five INFOCOM-remaining items map as:
inject CFR ground truth (item 1 -> Phase R0), retrain agents (item 1 -> Phase
R3.4), sliding HARQ/BLER window (item 5b -> R1.4/R3.3, scoped to the *verifier's
HARQ/BLER expert*), simpler DQN baseline (item 2 -> R1.3/R3.4), and a few more RL
metrics (item 5a -> Part II + Phase R2). Every item is sequenced below with an
acceptance gate.

## 4. Scoped OUT (recorded with entry points)

### 4.1 Enhancement 3 -- Agentic RL adversary / adversarial Markov game
Out of this paper: a learned attacker co-adapting against the defense turns the
fixed eight-operator family (Wheatley-CSI Fig. 1) into a game -- a distinct
contribution and the "two papers" risk. The clean formulation is a two-player
**constrained adversarial Markov game** (attacker perturbs `x_hat_t` at the same
scheduler-input seam; reward is the negated defender harm terms plus a stealth
cost). **Terminology guard (Joe RUE thread):** never "competitive MDP"/"CMDP" --
CMDP is the single-agent constrained MDP the defender already solves. Full scope
in `ADVERSARIAL_COMPETITIVE_MDP.md`; it consumes the Run-5 defense as its fixed
first opponent, so it is a natural follow-on once Phase R3.4 lands.

### 4.2 Enhancement 4 -- CFR-aware ACAR / cuSense study
Owned end-to-end by `FORESIGHT_ACAR_FRAMEWORK.md` (Phases F1-F6). Coordination
notes: (i) the six-scalar `f_ch` contract (Part II / R0.2) is frozen here and
referenced from Foresight, not redefined there; (ii) **Aerial Framework (offline
CUDA L1, no Omniverse Nucleus) is not AODT (T2 twin) is not ACAR (T3 live HIL)** --
only HIL emits live-timing claims.

---

# PART II -- THE EXPLICIT RL-KPI CONTRACT (closes item 5)

This part replaces the previous "more RL analytics" placeholder. It fixes the
exact KPIs the revision generates for the RL contribution, each with a formula, a
computation site, an aggregation rule, a paper home, and an acceptance criterion.
The RL contribution is a *constrained* controller (Lagrangian PPO with the
bounded LUT-preserving residual), so the headline KPIs are constraint-adherence
and intervention economy, not raw throughput. "A few more" is deliberate (Joe):
K1, K2, K4, K5, K6 are genuinely new named KPIs; K3 and K7 formalize metrics the
eval already computes; K8 is the condensing figure.

Reported controllers (the RL ablation set) are fixed once here and reused by
every KPI: `nominal` (no defense), `hard_guard` (verifier-gated quarantine),
`direct_mcs_rl` (unbounded continuous residual, the LOLLA-style contrast already
in the repo), `dqn` (new discrete-MCS learner, item 2), `full_ppo_zt_la_9d`
(Run-4 observation, no `f_ch`), `full_ppo_zt_la_fch` (Run-5, `f_ch`). Every KPI
is reported per `(channel x attack_family)` stratum with 5-seed paired-bootstrap
CIs; pooled numbers, where given, are explicitly labelled and never replace the
stratified table.

## K1 -- Per-constraint satisfaction rate

- **Definition.** For each Lagrangian constraint J in `{J_BLER <= tau,
  J_p99_URLLC <= eps_tail, J_FR <= eps_fr, J_osc <= eps_osc}`
  (`src/ppo_zt_la/reward.py`, tau = 0.1), the fraction of eval scenarios in the
  stratum whose realized J satisfies its bound. Four rates per (controller x
  stratum).
- **Computed in.** New `constraint_satisfaction_rates(columns, thresholds)` in
  `src/metrics/rl_kpis.py`; called from `scripts/06_eval_resilient_la.py`
  per-scenario, aggregated in the cell assembler.
- **Paper home.** New **Table IV (RL constraint & intervention economy)**,
  columns c1-c4.
- **Acceptance.** All six controllers reported; `full_ppo_zt_la_fch` >=
  `full_ppo_zt_la_9d` on `J_BLER`-satisfaction in the flat-fading strata
  (AWGN, urban-canyon); the frequency-selective strata are allowed to show the
  deferral pattern (that is the ladder finding, not a KPI failure).

## K2 -- Intervention rate and honest-leg false-reject rate

- **Definition.** On attacked legs, the fraction of DL slots where the guard
  engaged (`delta_zt_db != 0` OR the hard-guard clamp fired). On honest legs, the
  false-reject rate (fraction of honest slots quarantined). The pair answers
  "does the controller act only when it should?"
- **Computed in.** `06_eval` records a per-slot `delta_zt_db` and an `intervened`
  bool in the defended-leg column bundle (the eval already steps the policy and
  has `raw_action`); `intervention_rate(columns)` and `false_reject_rate(columns)`
  in `src/metrics/rl_kpis.py`.
- **Paper home.** Table IV, columns c5-c6; the honest-leg FR sentence in Sec.
  VI-B ("the ladder never quarantines an honest report often enough to become a
  self-inflicted DoS").
- **Acceptance.** Honest-leg FR <= `eps_fr` on every stratum (no self-inflicted
  DoS -- this is the DEF-G3 discipline surfaced as a KPI); attacked-leg
  intervention rate > 0 wherever the verifier FAR is near zero (the guard is not
  inert where it should act).

## K3 -- MCS/rank stability under attack (formalized)

- **Definition.** `mcs_variance`, `mcs_oscillation_rate`, `rank_oscillation_rate`
  under each attack family (already emitted by `06_eval`), reported per
  (controller x stratum) as an explicit residual-vs-DQN jitter contrast.
- **Computed in.** Existing `src/metrics/stability.py`; no new metric code, only
  promotion into the RL KPI table and figure.
- **Paper home.** Fig. 6 (already a row) + Table IV column c7 (oscillatory
  stratum only, the family where jitter is the story).
- **Acceptance (falsifiable).** Under oscillatory tampering, the bounded residual
  `full_ppo_zt_la_fch` shows MCS variance <= `dqn`. Report the number either way;
  a residual that jitters *more* than discrete DQN is a reportable finding
  against the residual-design claim.

## K4 -- Goodput recovery above quarantine (the ladder number, named)

- **Definition.** `delta_rue_good_above_quarantine = RUEgood(controller) -
  RUEgood(hard_guard)` per stratum (positive = the controller recovers goodput
  the quarantine baseline left on the table). This is the ladder's headline
  quantity; formalize it as a first-class KPI rather than a caption aside.
- **Computed in.** `src/metrics/rue.py::delta_rue_good` (exists) wired into
  `06_eval` as a paired controller-vs-hard_guard contrast per stratum.
- **Paper home.** Fig. 6 caption + the Sec. VI-B "recovers goodput above
  quarantine" range; Table IV column c8.
- **Acceptance.** `full_ppo_zt_la_fch` >= 0 on the flat-fading strata and
  reproduces the committed range (the Run-4 headline was +0.017..+0.209; Run-5
  either matches or the decision gate R3.4 re-pins it to the adjudicated value --
  requirements relax to fit real data).

## K5 -- Policy action entropy at convergence

- **Definition.** The Gaussian-policy differential entropy at the selected
  checkpoint (the state-independent `ln sigma` head in
  `src/ppo_zt_la/actor_critic.py`), per learner. Lower entropy = a more
  deterministic guard; pairs with K2 (a low-intervention, low-entropy policy is
  the desired "quiet unless attacked" behavior).
- **Computed in.** Emitted by `scripts/05_train_ppo_zt_la.py` into the run's
  `training_diagnostics.json`; no eval-time cost.
- **Paper home.** A compact **training-diagnostics table** (Sec. VI-B or an
  appendix) alongside K6; one sentence in Sec. VI-B.
- **Acceptance.** Reported for `full_ppo_zt_la_{9d,fch}`, `direct_mcs_rl`; DQN
  reports its exploration schedule endpoint (epsilon) as the analog. No pass/fail
  threshold -- this is a characterization KPI.

## K6 -- Convergence iteration and learning-curve stability

- **Definition.** `convergence_iteration` (first iteration the constrained
  objective becomes feasible and stays feasible to the cap) and
  `auc_learning_curve` (normalized area under the per-iteration eval-return
  curve, a training-stability proxy). Per learner. This is the sample-efficiency
  contrast PPO-residual vs DQN.
- **Computed in.** `05_train_ppo_zt_la.py` (PPO/Direct-MCS-RL) and the new DQN
  trainer (R1.3) both emit these into `training_diagnostics.json`.
- **Paper home.** Training-diagnostics table (with K5).
- **Acceptance.** PPO reaches feasibility at or before the iteration cap on the
  flat strata; DQN's convergence/stability is reported for contrast (the expected
  headline is "the bounded residual is more sample-stable than discrete DQN," but
  report what happens).

## K7 -- Goodput non-fabrication invariant (attested KPI)

- **Definition.** `RUEgood <= RUEsched` on every attacked leg (an inflated report
  can raise scheduled RUE but never decoded goodput). This is the DEF-G4
  invariant; surface it as an attested KPI ("holds on N/N attacked legs").
- **Computed in.** Existing DEF-G4 attestation in the RUE eval; the KPI is the
  pass count.
- **Paper home.** One attested sentence in Sec. VI-B (closes the reward-hacking
  path).
- **Acceptance.** 100% of attacked legs satisfy the inequality; any violation
  fails loud and blocks the emit (it would indicate a decode-accounting bug).

## K8 -- URLLC deadline-slack CDF, split by observability regime (the condensing figure)

- **Definition.** The distribution of per-URLLC-packet deadline slack (signed
  slots-to-deadline) under {`nominal`, `hard_guard`, `full_ppo_zt_la_fch`},
  pooled **within** the flat-fading regime (AWGN + urban-canyon) and, separately,
  within the frequency-selective regime (TDL-C/D, CDL-A). Two panels, two pooled
  CDFs; never one CDF across the whole grid (that would erase the ladder
  boundary).
- **Computed in.** New `make_fig_urllc_cdf` sibling to `make_fig_defense` in
  `src/attacks/impact/defense_artifacts.py`, fed from the per-packet
  `urllc_packet_present`/`urllc_deadline_met` columns (`src/metrics/deadline.py`),
  not from cell means (a CDF over 5 seed-means is a staircase, not a CDF).
- **Paper home.** New condensing figure (supplements Fig. 6; does not replace the
  per-stratum grid).
- **Acceptance.** In the flat regime the residual's slack CDF stochastically
  dominates the quarantine CDF; in the frequency-selective regime the two CDFs
  cross (the crossing *is* the ladder boundary, visually). The regime-membership
  set (which channels are flat vs frequency-selective) is pinned in
  `configs/paper/claim_anchor_map.yaml` so a re-emit that silently re-pools fails
  loud.

## KPI-to-artifact summary

| KPI | New code? | Emitting stage | Paper artifact |
|---|---|---|---|
| K1 constraint satisfaction | yes (`rl_kpis.py`) | R3.4 eval | Table IV c1-c4 |
| K2 intervention / honest FR | yes (col + `rl_kpis.py`) | R3.4 eval | Table IV c5-c6; Sec VI-B |
| K3 MCS/rank stability | no (promote) | R3.4 eval | Fig. 6; Table IV c7 |
| K4 delta-RUEgood above quarantine | no (wire `delta_rue_good`) | R3.4 eval | Fig. 6 caption; Table IV c8; Sec VI-B |
| K5 action entropy | yes (trainer emit) | R3.4 train | training-diag table |
| K6 convergence / LC stability | yes (trainer emit) | R3.4 train | training-diag table |
| K7 non-fabrication attested | no (surface DEF-G4) | R3.4 eval | Sec VI-B sentence |
| K8 URLLC deadline-slack CDF | yes (`make_fig_urllc_cdf`) | R3.5 figures | new CDF figure |

---

# PART III -- EXECUTION PLAN: PHASES AND SPRINTS

Numbering is `Phase R0..R4`, sprints `R<phase>.<n>`. `R` = revision, chosen to
avoid collision with the existing dataset Phases 1-9, the Foresight F-phases, and
the adversary A-phases. Feed one sprint at a time. Each `[SANDBOX]` sprint lists
**Deliverables** (complete files), **Unit tests** (named, must be added/updated),
**Acceptance criteria** (measurable), and **Definition of done** (the green
statement). Each `[HOST]` sprint lists **Command**, **Gate**, **Adjudication**,
and **DoD**.

Global invariants every `[SANDBOX]` sprint inherits (do not restate per sprint):
frozen dataclasses; byte-stable JSON (`sort_keys=True, indent=2`, trailing
newline); ASCII-only source; ruff clean (line-length 100, py311); no
`sionna.phy.nr` imports; complete-file replacements only, staged to
`/mnt/user-data/outputs/<sprint>/` mirroring repo paths.

## Phase R0 -- Dataset feature plumbing (schema 1.4 -> 1.5) `[SANDBOX]`

Goal: record the six-scalar `f_ch` block that the scalar-SINR collapse currently
discards, additively and reversibly, with exact AWGN sentinels. No learner or
data touched yet.

**Load-bearing constraint -- identical telemetry across BOTH channel source
families.** The v1 matrix is split across two source classes, and `f_ch` must be
emitted identically regardless of which one produced a scenario:

| `source_family` | Channels (v1 matrix) | Source class | Module | Reduction callsite that discards `h_freq` today |
|---|---|---|---|---|
| `phy` | `awgn`, `tdl_c`, `tdl_d`, `cdl_a` | `SionnaPHYDrivenSinrSource` | `src/channel/sionna_models.py` | `SionnaPHYDrivenSinrSource._regenerate` |
| `rt` | `cdl_a_rt`, `urban_canyon_multiue`, `urban_canyon_multiue_mimo` | `SionnaRTSinrSource` | `src/channel/sionna_rt_scenes.py` | `_rt_cache_get_or_build` (module-level cache) |

Three facts make this a phase-goal, not an afterthought:

1. **Two discard sites, one shared reduction.** `compute_effective_sinr_per_slot`
   is a shared pure function, but it is *called from two places* -- the PHY
   source's `_regenerate` and the RT module's `_rt_cache_get_or_build` -- each of
   which keeps only the `[num_slots, num_ut]` scalar and throws `h_freq` away.
   Wiring the PHY seam alone leaves the three RT channels (the urban-canyon
   frequency-selective geometry the whole enhancement exists to capture) emitting
   sentinel/empty `f_ch`. Both callsites must retain and expose the block.
2. **The RT cache is scalar-typed and shared across UEs.** `_RT_SINR_CACHE:
   dict[..., np.ndarray]` stores the scalar SINR only, and the multi-UE RT
   generator builds one `SionnaRTSinrSource` **per UE**. The cached value must
   become `(sinr_2d, fch_block)` and the cache read/write/eviction updated, or
   `f_ch` is silently absent on every cache **hit** (which is most urban-canyon
   cells, since the path solver is amortized across attack/baseline/traffic axes).
3. **Normalization asymmetry.** The RT callsite applies
   `normalize_cfr_to_unit_power(h_freq, per_ue=True)` **before** the reduction;
   the PHY callsite does not (TR 38.901 PDPs are already unit-power). For `f_ch`
   to be *identical telemetry* (comparable selectivity / deep-fade statistics
   across channels), it must be computed from the **same tensor that produced
   `x_t` on that path** -- i.e. post-normalization on RT, on the raw tensor on
   PHY. This invariant is the definition of "identical telemetry regardless of
   source" and is asserted directly in R0.2.

**Design that satisfies all three (one computation, two wirings).** Put the
`f_ch` math in one pure function co-located with the reduction seam (either
`compute_effective_sinr_per_slot(..., return_fch=False)` returning
`(sinr_2d, fch_2d)` when asked, so the scalar-only default stays byte-identical,
or a sibling `compute_fch_block(h_freq, *, mean_snr_db, ...)`), and call it from
**both** `_regenerate` and `_rt_cache_get_or_build` on the tensor each already
feeds to the reduction. This keeps a single computation and guarantees the
normalization invariant for free.

### Sprint R0.1 -- Schema Block 10 + version bump + sentinel synthesis
- **Deliverables.**
  - `src/harness/schema.py`: add Block 10 (six `f_ch` fields) to
    `WheatleyCSIRecord` with SISO/AWGN sentinel defaults; bump
    `SCHEMA_VERSION = "1.5"`; extend `load_trace_hdf5` to synthesize the sentinel
    columns on any pre-1.5 shard that omits them (mirroring the Sprint-9.2 column
    synthesis).
  - Field names fixed here (referenced everywhere downstream):
    `sinr_selectivity_std_db`, `sinr_deep_fade_p10_db`, `sinr_freq_spread_db`,
    `coherence_slot_corr`, `sinr_time_delta_db`, `n_deep_fade_subcarriers`.
- **Unit tests.** `tests/unit/test_harness_schema.py`:
  - `test_schema_version_1_5` asserts `SCHEMA_VERSION == "1.5"`.
  - `test_block10_roundtrip` writes/reads a record with `f_ch` set and asserts
    field-for-field equality.
  - `test_pre_1_5_shard_sentinel_synthesis` loads a synthetic 1.4 record (no
    Block 10) and asserts the six columns are synthesized to sentinels.
  - `test_1_4_bytes_unchanged_under_1_5_reader` asserts a frozen 1.4 fixture
    round-trips **byte-identically** under the 1.5 reader (additive-only proof).
- **Acceptance criteria.** All four tests pass; `SCHEMA_VERSION == "1.5"`; a 1.4
  fixture is byte-identical after a 1.5 read/write; no existing schema test
  regresses.
- **DoD.** `pytest tests/unit/test_harness_schema.py tests/unit/test_manifest_schema.py`
  green; ruff clean; the 1.4-byte-identity test is present and green.

### Sprint R0.2 -- `f_ch` computation at the shared collapse seam, wired through BOTH source families
- **Deliverables.**
  - `src/channel/sionna_models.py` (the computation, once): add the pure `f_ch`
    computation co-located with the reduction seam. Preferred form:
    `compute_effective_sinr_per_slot(..., return_fch: bool = False)` returns
    `(sinr_2d, fch_2d)` when `return_fch=True` and the bare scalar otherwise, so
    the scalar-only default is byte-identical for every existing caller;
    equivalently, a sibling `compute_fch_block(h_freq, *, mean_snr_db, ...)`. The
    six scalars are computed from `per_re_sinr` / `h_freq` **before** the
    `per_slot_lin = per_re_sinr.mean(dim=(2,3))` collapse. The scalar `x_t` (the
    mean) is unchanged.
  - `src/channel/sionna_models.py` (PHY wiring): in
    `SionnaPHYDrivenSinrSource._regenerate`, request the block on the same
    `h_freq` already passed to the reduction, retain it on the source, and add a
    `fch_vector(t)` accessor mirroring the `[idx, ue_id]` semantics of
    `sinr_db(t)`.
  - `src/channel/sionna_rt_scenes.py` (**RT wiring -- the second discard site;
    this is the load-bearing addition**): change `_rt_cache_get_or_build` to
    compute the block on the **post-`normalize_cfr_to_unit_power`** `h_freq` (the
    exact tensor it already reduces), change the `_RT_SINR_CACHE` value type and
    cache read/write/eviction from `np.ndarray` to a `(sinr_2d, fch_block)`
    struct, and add the matching `fch_vector(t)` accessor to `SionnaRTSinrSource`
    (per-UE indexing, mirroring its `sinr_db`). Do the same for the analytic
    fallback sources in `src/harness/offline_runner.py` so every `source_family`
    -- including `analytic` -- returns a well-defined block (sentinels for the
    analytic surrogate).
  - `src/harness/offline_runner.py`: extend the `SinrSource` protocol with the
    **sibling** `fch_vector(t)` accessor (not a change to the `sinr_db(t)` scalar
    contract). Every concrete source (`SionnaPHYDrivenSinrSource`,
    `SionnaRTSinrSource`, `ConstantSinrSource`, `StochasticSinrSource`) satisfies
    it.
  - **Normalization invariant (write it into the docstring at both callsites).**
    `f_ch` is computed from the same tensor that produced `x_t` on that path:
    post-normalization on RT, on the raw (already unit-power) tensor on PHY. This
    is what makes the block comparable channel-to-channel.
- **Unit tests.** `tests/unit/test_sionna_models_fch.py` (new, PHY + shared math):
  - `test_awgn_sentinels_exact` on an AWGN CFR asserts selectivity == 0.0,
    freq_spread == 0.0, p10 == mean, `coherence_slot_corr` == 1.0,
    `n_deep_fade_subcarriers` == 0 (exact-value gates, fail-loud).
  - `test_cdl_a_phy_selectivity_positive` asserts a CDL-A **PHY** CFR yields
    `sinr_selectivity_std_db > 0` and `n_deep_fade_subcarriers > 0`.
  - `test_xt_unchanged` asserts the returned scalar `x_t` equals the pre-change
    `mean(dim=(2,3))` value bit-for-bit on a fixed CFR fixture, and that the
    `return_fch=False` default path is byte-identical to the pre-change function.
  - `test_fch_channel_only` asserts the block is invariant to MCS/report/attack
    inputs (functions of `h_freq`/`per_re_sinr` + calibration SNR only).
  - `test_phy_source_exposes_fch_vector` asserts `SionnaPHYDrivenSinrSource`
    satisfies the extended protocol and `fch_vector(t)` indexes per-UE like
    `sinr_db(t)`.
  - `tests/unit/test_sionna_rt_fch.py` (new, **RT path -- the coverage the
    old plan missed**):
    - `test_rt_urban_canyon_selectivity_positive` asserts an **RT-sourced**
      urban-canyon scenario yields `sinr_selectivity_std_db > 0`, populated
      (non-sentinel) `f_ch`, and `n_deep_fade_subcarriers > 0`.
    - `test_rt_cache_hit_preserves_fch` builds two `SionnaRTSinrSource` instances
      in the same `(scene, rg, num_slots, seed, sinr_config, device)` partition,
      forces a cache **hit** on the second, and asserts the block is returned
      (not just the scalar) -- guards the scalar-typed-cache regression.
    - `test_rt_source_exposes_fch_vector` asserts `SionnaRTSinrSource` satisfies
      the extended protocol with correct per-UE indexing.
  - `tests/unit/test_fch_phy_rt_parity.py` (new, **the parity gate**):
    - `test_fch_scale_parity_phy_vs_rt` computes `f_ch` for `cdl_a` (PHY) and
      `cdl_a_rt` (RT) at a matched calibration point and asserts the block
      statistics are on the same scale (e.g. selectivity within a documented
      tolerance band, both non-sentinel), proving the normalization invariant
      holds across the source boundary rather than each path carrying a
      different absolute reference.
    - `test_every_source_family_returns_block` parametrizes over
      `{phy, rt, analytic}` and asserts each returns a finite-or-sentinel
      six-scalar block through `fch_vector`.
- **Acceptance criteria.** The `f_ch` math is computed once and consumed by
  **both** `_regenerate` and `_rt_cache_get_or_build`; AWGN sentinels exact;
  CDL-A **PHY** and urban-canyon **RT** are both selective with populated blocks;
  RT cache hits preserve the block; PHY/RT scale-parity holds at a matched point;
  `x_t` bit-unchanged and the scalar-only default byte-identical; the block is
  channel-only; every `source_family` returns a well-defined block.
- **DoD.** All three new test files green (`test_sionna_models_fch.py`,
  `test_sionna_rt_fch.py`, `test_fch_phy_rt_parity.py`); the RT cache-hit test and
  the PHY/RT parity test are present and green; `x_t`-unchanged and
  default-byte-identical tests present and green; ruff clean.

### Sprint R0.3 -- Runner + generator wiring to stamp the columns (PHY and RT paths)
- **Deliverables.**
  - `src/harness/offline_runner.py`: stamp the six columns per `(slot, ue)` from
    the `fch_vector(t)` accessor, source-family-agnostic (the runner must not
    branch on PHY vs RT -- it consumes the protocol).
  - `scripts/01_generate_wheatley_csi.py`: thread the columns into the emitted
    shard for **both** the PHY single-source path and the **RT multi-UE path**
    (the per-UE `SionnaRTSinrSource` loop must stamp each UE's block into that
    UE's record; this is the site where a PHY-only patch would silently drop RT
    coverage). Stamp `fch_source = "sionna_truth"` provenance so the Foresight
    `cusense_dmrs` variant is a labelled sibling later.
- **Unit tests.** `tests/integration/test_generate_smoke_fch.py` (new):
  - `test_smoke_shard_phy_has_fch_columns` generates a tiny **PHY** (e.g.
    `tdl_c`) shard and asserts all six columns present, finite-or-sentinel, and
    `fch_source == "sionna_truth"`.
  - `test_smoke_shard_rt_has_fch_columns` generates a tiny **RT** (urban-canyon)
    shard and asserts all six columns present, **non-sentinel** (selectivity
    > 0), and `fch_source == "sionna_truth"` -- this is the coverage the smoke
    gate must include so Gate 0 cannot go green on PHY-only data.
  - `test_smoke_shard_rt_multiue_per_ue_block` on a multi-UE RT scenario asserts
    each UE record carries its own `f_ch` block (per-UE stamping, not a shared
    row).
- **Acceptance criteria.** Small-N smoke shards for **both** a PHY and an RT
  channel generate and load with the six columns populated; RT columns are
  non-sentinel; multi-UE RT stamps per-UE; provenance stamped.
- **DoD.** All three smoke integration tests green; both a PHY and an RT smoke
  shard round-trip under the 1.5 reader; ruff clean.

### Sprint R0.4 -- Gate-0 validation harness
- **Deliverables.**
  - `scripts/infra/validate_gate0_fch.sh` (new): orchestrates R0.1-R0.3 checks
    into one go/no-go gate, running **both** a PHY and an RT smoke shard so the
    gate cannot pass on PHY-only coverage.
  - `scripts/infra/check_fch_source_coverage.py` (new): asserts that for a
    generated smoke set, **every `source_family` in the manifest**
    (`phy` and `rt`, and `analytic` if present) emits `f_ch`, and that at least
    one **RT** channel's block is **non-sentinel** (selectivity > 0) -- the
    fail-loud inverse of the AWGN exact-sentinel gate, guarding the exact regression
    where an RT channel silently ships empty telemetry.
  - `scripts/infra/check_verifier_surface_frozen.py` (new): asserts
    `ORACLE_MEDIATED_STREAMS` and `FEATURE_STREAMS` in
    `src/verifier/features.py` are byte-unchanged from the frozen v1 set (the
    "no `f_ch` in the detector" invariant).
- **Unit tests.** `tests/unit/test_verifier_surface_frozen.py` (new):
  - `test_oracle_streams_unchanged`, `test_feature_streams_unchanged` pin the
    exact stream tuples.
  - `tests/unit/test_fch_source_coverage.py` (new): `test_all_source_families_emit_fch`
    and `test_rt_channel_block_non_sentinel` exercise
    `check_fch_source_coverage.py` on a fixture manifest.
- **Acceptance criteria (Gate 0, must be green before any regeneration).** unit
  tests pass; schema round-trips 1.4 shards byte-identically under 1.5; AWGN
  `f_ch` sentinels exact; small-N smoke shards for **both** a PHY **and** an RT
  channel generate and load with the new columns; every `source_family` emits a
  block and at least one RT channel is non-sentinel; PHY/RT scale-parity (R0.2)
  green; ruff clean; verifier feature set provably unchanged.
- **DoD.** `bash scripts/infra/validate_gate0_fch.sh` exits 0; the frozen-surface
  test and the `f_ch`-source-coverage test are present and green; the gate log
  records that both a PHY and an RT smoke shard were validated; Gate 0 recorded
  as passed in the sprint log.

## Phase R1 -- Learners and configs `[SANDBOX]`

Goal: widen what the RL agent observes (opt-in), add the DQN learner, and add the
verifier HARQ-history ablation flag. No action-head change; no verifier feature
change.

### Sprint R1.1 -- `ObservationConfig.include_fch` + observation widening
- **Deliverables.**
  - `src/ppo_zt_la/env.py`: add `include_fch: bool = False` (default false so
    existing configs/checkpoints stay loadable); when true, `_obs_width` grows by
    6 and `_observation` appends the six-scalar block from the new columns.
    **Action head untouched** (`BoundedResidualHead`, `LUT(gamma_hat_auth +
    delta_ZT)` preserved).
- **Unit tests.** `tests/unit/test_environment.py` (extend):
  - `test_obs_width_default_unchanged` asserts width is identical to Run-4 when
    `include_fch=False`.
  - `test_obs_width_plus_six_when_fch` asserts `+6` and correct append order.
  - `test_fch_false_bit_identical_to_run4` asserts a fixed obs vector is
    bit-identical to the pre-change path when `include_fch=False` (checkpoint
    loadability guarantee).
  - `test_action_head_unchanged` asserts `delta_ZT=0` still yields a bit-exact
    passthrough MCS.
- **Acceptance criteria.** default path bit-identical to Run-4; `+6` when enabled;
  action head unchanged.
- **DoD.** Extended env tests green; the bit-identity-when-disabled test present
  and green; ruff clean.

### Sprint R1.2 -- `ppo_zt_la_run5.yaml`
- **Deliverables.**
  - `configs/ppo/ppo_zt_la_run5.yaml`: `extends: ppo_zt_la.yaml`;
    `name: ppo_zt_la_run5`; Run-4 body plus `stratify_channels: true`,
    `include_fch: true`, `early_stop.n_eval_episodes: 64`; checkpoints under
    `ppo_zt_la_run5__*` (do not clobber Run 4).
- **Unit tests.** `tests/unit/test_ppo_config_load.py` (extend or new):
  - `test_run5_loads_and_resolves_extends` asserts the config loads through
    `load_ppo_config`, resolves the `extends:` chain, and reports
    `include_fch=True`, `stratify_channels=True`, `n_eval_episodes=64`.
- **Acceptance criteria.** Run-5 config loads and reports the three deltas;
  Run-4 config still loads unchanged.
- **DoD.** Config-load test green; Run-4 provenance untouched; ruff clean.

### Sprint R1.3 -- DQN learner + config (item 2)
- **Deliverables.**
  - `src/ppo_zt_la/dqn.py` (new): a discrete-action DQN over the 28-entry MCS
    LUT, sharing the **same observation, reward, and Lagrangian mechanism** as
    PPO-ZT-LA (only the learner differs; env/reward/obs byte-identical).
  - `scripts/05b_train_dqn.py` (new sibling trainer) OR a `--learner dqn` flag in
    `scripts/05_train_ppo_zt_la.py` (prefer the sibling to keep the PPO path
    untouched); emits the same `training_diagnostics.json` schema as PPO for K5/K6.
  - `configs/ppo/dqn_run5.yaml`: same env/reward/obs as Run 5; runnable with
    `include_fch` both false and true.
- **Unit tests.** `tests/unit/test_dqn_learner.py` (new):
  - `test_dqn_shares_env_reward_obs` asserts the DQN env/reward/obs objects are
    the same classes/configs as the PPO path (the only moving part is the
    learner).
  - `test_dqn_discrete_action_in_lut_range` asserts emitted MCS indices are in
    `[0, 27]` and LUT-valid.
  - `test_dqn_diagnostics_schema` asserts the DQN `training_diagnostics.json`
    carries `convergence_iteration`, `auc_learning_curve`, and the epsilon
    endpoint (K5/K6 analogs).
- **Acceptance criteria.** DQN shares env/reward/obs with PPO; emits LUT-valid
  discrete MCS; emits the diagnostics schema.
- **DoD.** DQN tests green on a 1-iteration smoke train; PPO trainer path
  unchanged (its tests still green); ruff clean.

### Sprint R1.4 -- Verifier HARQ/BLER history-window ablation flag (item 5b)
- **Deliverables.**
  - `src/verifier/features.py`: add an **opt-in** flag that replaces the scalar
    causal summaries in the HARQ/BLER expert (`acknack_surprise_causal_mean`,
    `rolling_bler_mismatch`, `rue_waste_growth`) with an explicit last-`x`-slot
    history vector (`x in {5, 10, 20}`) into the same shallow MLP expert. Default
    off; **the frozen v1 feature set is unchanged when the flag is off** (R0.4
    invariant still holds).
  - No RNN in this sprint. A GRU is considered only if the vector materially
    beats the summaries (decided at R3.3), and only with the RQ5 latency cost
    quantified.
- **Unit tests.** `tests/unit/test_verifier_features.py` (extend):
  - `test_harq_history_flag_off_is_frozen_set` asserts the feature set is
    byte-identical to v1 when the flag is off.
  - `test_harq_history_vector_shape` asserts the `x`-slot history vector has the
    right width for `x in {5,10,20}` when the flag is on.
- **Acceptance criteria.** flag-off is provably the frozen set; flag-on produces
  the correctly-shaped history vector; the sibling detector trains.
- **DoD.** Extended verifier-feature tests green; frozen-set-when-off test present
  and green; ruff clean.

## Phase R2 -- RL KPIs, CDF, figures, tables `[SANDBOX]`

Goal: produce every KPI in Part II as code + tests on small-N fixtures, so the
`[HOST]` runs in Phase R3 only need to execute against the real shards.

### Sprint R2.1 -- RL KPI metric module (K1, K2, K4, K7)
- **Deliverables.**
  - `src/metrics/rl_kpis.py` (new): `constraint_satisfaction_rates(columns,
    thresholds)` (K1), `intervention_rate(columns)` + `false_reject_rate(columns)`
    (K2), and a thin `delta_rue_good_above_quarantine(honest, test, hard_guard,
    params)` wrapper over `rue.delta_rue_good` (K4). K7 is the surfaced DEF-G4
    pass-count.
  - `scripts/06_eval_resilient_la.py`: record per-slot `delta_zt_db` and
    `intervened` in the defended-leg column bundle; call the new metrics; add
    K1/K2/K4 to the per-cell metric block; surface the K7 attestation count.
- **Unit tests.** `tests/unit/test_rl_kpis.py` (new):
  - `test_constraint_satisfaction_bounds` on a synthetic cell with known BLER/p99
    verifies the four rates.
  - `test_intervention_rate_zero_when_passthrough` asserts a `delta_zt=0` trace
    reports intervention 0.0 and FR 0.0 on an honest leg.
  - `test_delta_rue_good_sign` asserts positive when the controller beats the
    guard.
  - `test_non_fabrication_holds` asserts K7 flags any `RUEgood > RUEsched` leg
    loud.
- **Acceptance criteria.** each KPI reproduces its hand-computed value on a
  fixture; K7 fails loud on an injected violation.
- **DoD.** KPI test file green; `06_eval` emits K1/K2/K4 blocks and the K7 count
  on a small-N fixture; ruff clean.

### Sprint R2.2 -- Training-diagnostics KPIs (K5, K6)
- **Deliverables.**
  - `src/ppo_zt_la/diagnostics.py` (new or extend the trainer): compute
    `policy_action_entropy` (K5) from the `ln sigma` head at checkpoint,
    `convergence_iteration` and `auc_learning_curve` (K6) from the per-iteration
    eval-return log; write `training_diagnostics.json` (byte-stable).
  - Wire into `scripts/05_train_ppo_zt_la.py` and the DQN trainer (R1.3) so both
    emit the same schema.
- **Unit tests.** `tests/unit/test_training_diagnostics.py` (new):
  - `test_entropy_matches_closed_form` on a fixed `ln sigma`.
  - `test_convergence_iteration_detects_feasible_run` on a synthetic feasibility
    log.
  - `test_diagnostics_schema_matches_across_learners` asserts PPO and DQN emit an
    identical key set.
- **Acceptance criteria.** entropy matches closed form; convergence detection
  correct; schema identical across learners.
- **DoD.** Diagnostics tests green; both trainers emit the schema on a
  1-iteration smoke; ruff clean.

### Sprint R2.3 -- `make_fig_urllc_cdf` (K8)
- **Deliverables.**
  - `src/attacks/impact/defense_artifacts.py`: `make_fig_urllc_cdf` sibling to
    `make_fig_defense`, fed from per-packet `urllc_packet_present` /
    `urllc_deadline_met` columns; two panels (flat regime, frequency-selective
    regime); curves for `nominal`, `hard_guard`, `full_ppo_zt_la_fch`.
  - `scripts/10_make_paper_figures.py`: expose behind a `--fig-urllc-cdf` opt-in
    (mirror the `--fig-defense` shim).
  - `configs/paper/claim_anchor_map.yaml`: add the regime-membership set
    (flat = {awgn, urban_canyon}; frequency_selective = {tdl_c, tdl_d, cdl_a}) so
    re-pooling fails loud.
- **Unit tests.** `tests/unit/test_fig_urllc_cdf.py` (new):
  - `test_regime_split_pools_only_within_regime` asserts flat-panel data contains
    no frequency-selective channel and vice versa.
  - `test_cdf_monotone_nondecreasing` asserts each emitted CDF is a valid CDF.
  - `test_lfs_pointer_guard` asserts the builder fails loud on an LFS-pointer
    input (reuse the existing guard).
- **Acceptance criteria.** regime pooling is provably within-regime; CDFs are
  valid; LFS guard fires.
- **DoD.** CDF figure tests green on a small-N fixture; anchor-map regime set
  present; ruff clean.

### Sprint R2.4 -- `make_fig_defense` augmentation + Table IV builder + anchors
- **Deliverables.**
  - `src/attacks/impact/defense_artifacts.py`: extend `make_fig_defense` to carry
    the six-controller learner contrast (`nominal, hard_guard, direct_mcs_rl,
    dqn, full_ppo_zt_la_9d, full_ppo_zt_la_fch`) and a Pareto-frontier overlay;
    keep the per-stratum grid + Pareto stars (do not collapse it).
  - New `make_table_rl_kpi` (Table IV) builder emitting the K1/K2/K3/K4 columns
    per (controller x stratum) as `.tex` + `.md` + `.json`.
  - New training-diagnostics table builder (K5/K6) as `.tex` + `.md` + `.json`.
  - `configs/paper/claim_anchor_map.yaml`: add anchor entries for every Table IV
    cell and the K4/K8 headline ranges (banded, so a re-emit outside band forces
    a prose re-check -- the existing DEF-G5 discipline).
- **Unit tests.** `tests/unit/test_rl_kpi_artifacts.py` (new):
  - `test_table_iv_has_all_controllers_and_kpis`.
  - `test_table_iv_bytes_stable` (double-write byte-identity).
  - `test_claim_anchor_entries_present` asserts every Table IV cell has an anchor.
- **Acceptance criteria.** Table IV renders all six controllers x K1-K4; byte
  stable; every cell anchored; Fig. 6 still emits the per-stratum grid.
- **DoD.** Artifact tests green; anchor map covers Table IV + K4/K8; ruff clean.

---
## Phase R3 -- Host heavy path (train-once cycle) `[HOST]`

Ryan runs these on `is-win-14` (`wheatley-csi` conda env, `PYTHONPATH=src`, tmux
+ timestamped tee). The coding agent's deliverables for Phase R3 are already
produced and green from R0-R2 (drivers, gates, parsers); each sprint below is an
execution + adjudication step. Honor every go/no-go gate; do not proceed on red.

### Sprint R3.1 -- Full dataset regeneration (v1.5 SHA)
- **Command.** Update `regenerate_dataset.sh` version strings to v1.5; uncomment
  the Phase-0 clear block (wipe `dataset/wheatley_csi/v1` + manifests); run the
  four-phase driver: PHY blocks (AWGN, TDL-C/D, CDL-A) at `--n-jobs 12`, then the
  RT block (urban_canyon_multiue + MIMO sibling) at `--n-jobs 4` (Dr.Jit JIT-cache
  ceiling). ~7-9 h; disown for overnight.
- **Gate 1.** shard count == 28,695 (driver asserts, surfaces per-scenario FAILED
  lines); zero LFS pointer stubs; new short SHA recorded;
  `python3 scripts/infra/check_dataset.py dataset/wheatley_csi/manifests/v1/manifest.json`
  passes; **`f_ch` source-family coverage on the FULL release:** run
  `check_fch_source_coverage.py` (R0.4) over the whole manifest, not just the
  smoke set -- every channel carries the six columns, AWGN/analytic are exact
  sentinels, and **every RT channel (`cdl_a_rt`, `urban_canyon_multiue`,
  `urban_canyon_multiue_mimo`) is non-sentinel on at least the selectivity and
  deep-fade axes.** This catches a per-cell RT regression a small-N smoke shard
  can miss.
- **Adjudication.** Re-pin the frozen-manifest reference and `dataset/README.md`
  to the new SHA. A short count is a hard failure, not a re-pin.
- **DoD.** 28,695 shards at one new SHA; Gate 1 green; SHA recorded in the run log
  and `dataset/README.md`.

### Sprint R3.2 -- ASR re-run
- **Command.** `scripts/02_run_attack_impact.py` over v1.5, then rebuild ASR
  artifacts/vignettes (`10_make_paper_figures.py`, `11_make_paper_artifacts.py`,
  `12_make_vignette_figures.py`).
- **Gate 2.** `scripts/infra/validate_asr.sh --mode accept` (G11) green; vignette
  gates (ASR-G1..G5 + inverse-coverage) green.
- **Adjudication.** Table II headline numbers should reproduce within seed noise
  (attacks are unchanged). A material move is a finding to adjudicate against
  `RL_OPTIMIZATION.md` / `OFFLINE_DEFENSE.md`, not a silent re-pin.
- **DoD.** ASR acceptance + vignette gates green; Table II reproduced-or-adjudicated.

### Sprint R3.3 -- Verifier retrain + re-eval + HARQ-history ablation
- **Command.** `03_train_verifier.py` then `04_eval_detection.py` on v1.5
  (feature set FROZEN; this run recomputes against the new SHA, it does not admit
  `f_ch`). Freeze thresholds before eval (block on scenario, not slot). Then run
  the item-5b HARQ history-window flag (R1.4) as a **sibling** detection run for
  `x in {5,10,20}`, compared against the frozen fusion.
- **Gate 3 (RQ2).** FAR/FRR/targeted-tail-miss medians reproduce the frozen
  Phase-6 gates within seed noise at `theta_trust ~= 0.47`.
- **Adjudication.** HARQ-history result: if the vector does **not** materially
  beat the causal summaries (expected), report the null as justification for the
  shallow no-recurrence design; only if it wins do we consider a GRU with the RQ5
  latency cost quantified. Any detection drift adjudicated, not re-pinned silently.
- **DoD.** Gate 3 green; HARQ-history ablation produced with a null-or-win verdict
  recorded; verifier oracle surface still frozen (R0.4 check re-run green).

### Sprint R3.4 -- PPO Run 5 + DQN + resilient-LA/RUE eval (DECISION GATE)
- **Command.**
  - Pre-register the Run-5 outcome tree in `RL_OPTIMIZATION.md` **before**
    dispatch (train-once discipline).
  - Train PPO-ZT-LA Run 5 (`05_train_ppo_zt_la.py` +
    `configs/ppo/ppo_zt_la_run5.yaml`), preserving Run-4 checkpoints. Train DQN
    (`05b_train_dqn.py` + `dqn_run5.yaml`) with `include_fch` both false and true.
    All trainers emit `training_diagnostics.json` (K5/K6).
  - Re-evaluate `06_eval_resilient_la.py` (now emitting K1/K2/K4/K7) and
    `07_eval_rue.py` across the 78 (channel x family x baseline) strata for all
    six controllers; re-run `08_eval_timing_compute.py` (RQ5 stays
    compute-envelope-only; `oracle_mediated: true` preserved; note the `f_ch`
    block adds a genie-mediated feature to the envelope).
- **Gate 4 (decision gate).** Compare Run-5 per-stratum (BLER, p99 URLLC miss,
  RUEgood, and now K1/K2/K4) against the Phase-8 Run-4 table:
  - **Improved:** frequency-selective strata BLER falls toward/below nominal and
    Pareto verdicts flip from `hard_guard` toward `full_ppo_zt_la_fch`. -> This is
    the headline improvement; update the hybrid-ladder stance
    (`OFFLINE_DEFENSE.md` Sec. 12), refresh Fig. 6 and the claim-anchor map.
  - **No improvement:** fading features insufficient at the resource-grid layer.
    -> Keep the hybrid-ladder stance, report the characterized boundary honestly,
    hand the lift to Foresight (`FORESIGHT_ACAR_FRAMEWORK.md` Phase F3). Still a
    clean result.
  - **Either way:** requirements relax to fit real data, never the reverse. If a
    band fails, relax the band to the adjudicated claim and record it (the Sprint
    8.5 DEF-G5 precedent). K4's committed range is re-pinned here to the Run-5
    number.
- **Adjudication.** Record the resolved branch (improved / characterized-boundary)
  and every re-pinned band in `RL_OPTIMIZATION.md` with the Run-4-vs-Run-5 delta
  table; a silent re-pin is forbidden. If DQN(+f_ch) beats the residual on any
  stratum, that is a reportable finding against the residual-design claim, not a
  reason to drop DQN.
- **DoD.** Run-5 + DQN checkpoints exist (Run-4 preserved); the 78-cell cube
  carries all Part-II KPIs for six controllers; Gate 4 resolved with the
  pre-registered tree; the decision (improved / characterized-boundary) recorded
  in `RL_OPTIMIZATION.md`.

### Sprint R3.5 -- RL KPI tables + figures emit
- **Command.** Build Table IV (`make_table_rl_kpi`), the training-diagnostics
  table, the augmented Fig. 6 (`make_fig_defense`), and the URLLC deadline-slack
  CDF (`make_fig_urllc_cdf`) against the single v1.5 SHA.
- **Gate 5.** DEF-G1..G5 green against the live `defense_metrics.json` (banded
  claim coverage incl. the new Table IV / K4 / K8 anchors); K7 non-fabrication
  attestation 100% on attacked legs; K8 regime pooling provably within-regime.
- **Adjudication.** Any Table IV / K4 / K8 anchor outside band forces a prose
  re-check (DEF-G5 discipline) and a re-pin to the adjudicated value.
- **DoD.** All RL artifacts emitted from one SHA; Gate 5 green; anchors re-pinned;
  figures/tables staged for the manuscript.

## Phase R4 -- Paper integration and close `[SANDBOX + writing]`

### Sprint R4.1 -- Manuscript edits (explicit targets)
- **Deliverables (LaTeX diffs, applied by Ryan from `patch --fuzz=0` diffs).**
  - **Sec. VI-B additions:** the constrained-controller KPI paragraph (K1
    constraint-satisfaction; K2 intervention economy + honest-leg FR = "no
    self-inflicted DoS"; K7 non-fabrication sentence); the K4 "recovers goodput
    above quarantine" range re-pinned to Run-5.
  - **New Table IV** (RL constraint & intervention economy: six controllers x
    K1-K4) inserted in Sec. VI-B.
  - **New training-diagnostics table** (K5/K6) in Sec. VI-B or an appendix,
    including the DQN contrast (the "why not just DQN" answer).
  - **Fig. 6** caption updated for the six-controller contrast + Pareto overlay;
    **new URLLC deadline-slack CDF figure** (K8) added with a caption stating the
    regime split *is* the ladder boundary.
  - **DQN baseline** named in the RL methodology text (Sec. VI-B) and in the
    baselines list, framed as the discrete-MCS off-policy contrast to the bounded
    on-policy residual.
  - **Sec. V.A / Sec. IX(ii):** the `f_ch` genie-injection platform-limitation
    paragraph (oracle-mediated third consumer; Foresight removes it).
- **Unit tests / checks.** LaTeX diffs verified brace-balanced and ASCII-clean;
  every new numeric traces to a `claim_anchor_map.yaml` entry (the "no orphan
  number" check); double-blind handling of per-run figures noted.
- **Acceptance criteria.** every headline number in the new tables/figures binds
  to an anchor; all terms defined on first use; Table IV + CDF + training-diag
  table render.
- **DoD.** Diffs stack cleanly under `patch --fuzz=0`; no orphan numbers; the RL
  section reads as an explicit-KPI contribution, not "more analytics."

### Sprint R4.2 -- Doc updates + Joe deliverable
- **Deliverables.** Update `RL_OPTIMIZATION.md` (Run-5 record + resolved tree),
  `OFFLINE_DEFENSE.md` (stance + DEF-G* bands), and this document's status line.
  Package the Run-5 outcome (improved or characterized-boundary) + the DQN
  ablation + the new RL KPI table for Joe.
- **Acceptance criteria.** all three companion docs reflect the Run-5 outcome;
  the Joe package states the item-1 result and the item-2 DQN contrast.
- **Checks (doc sprint; no code tests).** cross-doc terminology grep passes
  (no "CMDP"/"competitive MDP" outside the terminology-guard text; Foresight refs
  point at `_FRAMEWORK`); every number in the Joe package traces to a
  `claim_anchor_map.yaml` entry; this document's status line updated.
- **DoD.** Companion docs updated; Joe deliverable assembled; this document's
  status line moved to CLOSED once R4.1 lands.

---

# PART IV -- GATES AND DEPENDENCY GRAPH

```
Phase R0 (schema + f_ch plumbing) --[Gate 0]-->
Phase R1 (learners + configs) -----------------> both are SANDBOX; must be green
Phase R2 (KPIs + CDF + figures) ---------------> before any HOST run
   |
   v
R3.1 regen v1.5 --[Gate 1]--> R3.2 ASR --[Gate 2]--> R3.3 verifier+HARQ --[Gate 3]-->
R3.4 PPO Run5 + DQN + eval --[Gate 4: DECISION]--> R3.5 RL artifacts --[Gate 5]-->
   |
   v
Phase R4 (paper integration + close)
```

- **Gate 0** (before any regeneration): R0.1-R0.4 green; schema 1.4 byte-identity;
  AWGN sentinels exact; verifier surface frozen; smoke shard loads.
- **Gate 1**: 28,695 shards, one new SHA, zero LFS stubs, dataset check passes, full-release `f_ch` coverage (every RT channel non-sentinel).
- **Gate 2**: ASR acceptance + vignette gates; Table II reproduced-or-adjudicated.
- **Gate 3**: RQ2 detection medians reproduce at `theta_trust ~= 0.47`;
  HARQ-history null-or-win recorded; verifier surface still frozen.
- **Gate 4** (decision): Run-5 vs Run-4 per-stratum incl. K1/K2/K4; resolve the
  pre-registered tree; re-pin bands to real data.
- **Gate 5**: DEF-G1..G5 banded coverage incl. Table IV / K4 / K8 anchors; K7
  100%; K8 within-regime pooling.

R1 and R2 have no data dependency and can be built in parallel with R0 after
R0.1 fixes the schema field names; only the `[HOST]` phase is strictly serial.

---

# PART V -- ONE-SCREEN CHECKLIST

Code (SANDBOX, coding agent):
- [ ] R0.1 schema 1.4 -> 1.5, Block 10 (`f_ch`), sentinel synthesis, 1.4-byte-identity test.
- [ ] R0.2 `f_ch` computed once at the shared seam, wired through BOTH `sionna_models.py` (PHY) and `sionna_rt_scenes.py` (RT `_rt_cache_get_or_build` + struct cache); `x_t` bit-unchanged; AWGN sentinels exact; urban-canyon RT non-sentinel; PHY/RT scale-parity + RT-cache-hit tests green; normalization invariant asserted.
- [ ] R0.3 runner/generator stamp columns for PHY and RT (per-UE on multi-UE RT) + `fch_source="sionna_truth"`; both a PHY and an RT smoke shard load with populated (RT non-sentinel) columns.
- [ ] R0.4 Gate-0 harness runs a PHY *and* an RT smoke shard; `check_fch_source_coverage.py` asserts every `source_family` emits `f_ch` and >=1 RT channel is non-sentinel; verifier-surface-frozen test.
- [ ] R1.1 `ObservationConfig.include_fch`; default bit-identical to Run-4; action head untouched.
- [ ] R1.2 `ppo_zt_la_run5.yaml` (fch + stratify_channels + n_eval_episodes=64); Run-4 preserved.
- [ ] R1.3 DQN learner + config (item 2); same env/reward/obs; emits diagnostics schema.
- [ ] R1.4 verifier HARQ history-window flag (item 5b); frozen set when off.
- [ ] R2.1 `rl_kpis.py` (K1/K2/K4/K7) wired into `06_eval`; per-slot `delta_zt`/`intervened` recorded.
- [ ] R2.2 training-diagnostics (K5/K6) emitted by both trainers, identical schema.
- [ ] R2.3 `make_fig_urllc_cdf` (K8), regime split pinned in `claim_anchor_map.yaml`.
- [ ] R2.4 `make_fig_defense` six-controller contrast + Pareto; Table IV + training-diag table; anchors.

Host (Ryan, is-win-14):
- [ ] R3.1 regen 28,695 shards -> one new SHA (Gate 1); full-release `f_ch` source-family coverage, every RT channel non-sentinel.
- [ ] R3.2 ASR re-run reproduced-or-adjudicated (Gate 2).
- [ ] R3.3 verifier re-eval frozen-feature + HARQ history ablation null-or-win (Gate 3).
- [ ] R3.4 PPO Run 5 + DQN(+/-fch) + 78-cell eval with all KPIs; DECISION GATE resolved (Gate 4).
- [ ] R3.5 Table IV + CDF + Fig. 6 emitted from one SHA (Gate 5); K7 100%.

Paper (SANDBOX + writing):
- [ ] R4.1 Sec VI-B KPI paragraph; Table IV; training-diag table; DQN named; Fig. 6 + CDF; no orphan numbers.
- [ ] R4.2 companion docs updated; Joe deliverable; status -> CLOSED.

Discipline (all phases):
- [ ] Requirements relax to fit real data; never adjust data to fit requirements.
- [ ] Verifier oracle surface unchanged (`channel_ref` + `four_stage_spatial`); no `f_ch` in the detector.
- [ ] Items 3 (agentic adversary) / 4 (cuSense) deferred; Foresight refs point at `FORESIGHT_ACAR_FRAMEWORK.md`.
- [ ] Terminology: two-player follow-on is a "constrained adversarial Markov game," never "CMDP"; Aerial Framework != AODT != ACAR.
