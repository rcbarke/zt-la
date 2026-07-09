# ADVERSARIAL_COMPETITIVE_MDP.md — Requirements for the Learned-Adversary / Adversarial-Markov-Game Paper

**Follow-up paper.** Separate contribution that promotes the Wheatley-CSI
threat model from a *fixed* family of hand-designed operators to a *learned*
adversary co-adapting against the Zero-Trust defense, evaluated as a two-player
**constrained adversarial Markov game**. Not part of the INFOCOM submission.
This document specifies requirements only; it does not commit implementation
until the INFOCOM regeneration cycle (`DEFENSE_PEER_REVIEW.md`) has landed the
v1.5 dataset and the trained defense that this paper consumes as its first
fixed opponent.

> **Terminology (load-bearing — corrects the draft and the Joe thread).** Do
> **not** call this game a "competitive MDP" or "CMDP." "CMDP" already denotes a
> *Constrained* Markov Decision Process (Altman 1999, ref. [21] in the INFOCOM
> paper), which is exactly the single-agent object PPO-ZT-LA already solves via
> the Lagrangian reward — reusing the acronym for the *two-player* game collides
> with the defense's own formulation and confuses reviewers. The correct name
> for the two-player object is a **constrained adversarial Markov game** (a
> general-sum, competitive stochastic game with per-player constraints); where
> the attacker's harm exactly negates the defender's objective the relevant
> subgame is **zero-sum**, but §1.2 shows the full game is general-sum, so the
> unqualified term is *adversarial Markov game*, not *competitive MDP*. The
> filename is kept for continuity, but every in-paper and in-doc reference uses
> "adversarial Markov game." This is the same correction flagged to Joe on the
> RUE thread (CMDP-vs-constrained-Markov-game) and now applied here at the
> source.

> **Why this is a separate paper.** A learned attacker that co-adapts against
> the defense turns the eight fixed operators of Wheatley-CSI Fig. 1 into a
> game. That is a distinct contribution and precisely the "two papers in one"
> risk flagged in defense review (`DEFENSE_PEER_REVIEW.md` §4.1) and by Joe's
> standing "two papers in one" note. Scoping it out of INFOCOM keeps that
> paper's thesis clean — *a defense against a characterized threat family* —
> and lets this paper make its own thesis cleanly: *does the defense's
> operating point survive an adversary that optimizes against it, and where is
> the game's equilibrium?* This is also the paper Fatemeh wants (an agentic
> adversary co-modeled against the dApp defense); the INFOCOM draft draws the
> boundary in future work and does **not** commit a platform, exactly as
> recorded to Joe.

---

## 0. Governing constraints (read first — these bound the whole paper)

1. **Same injection seam, no new attack surface.** The learned adversary acts
   **only** on the MAC/scheduler-input path already used by the fixed
   operators: it perturbs the reported state `x_hat_t`
   (CQI/RI/PMI/derived-SINR) *before* MCS selection. It does **not** touch the
   PUCCH bitstream, the channel itself, or any OTA path. The contribution is
   "an adaptive attacker *within* the established threat model," so the trained
   verifier, the harness abstraction, and the paper's stated scope-of-attack
   all still apply unchanged. This is a hard boundary, not a default.

2. **Bounded action, always.** The adversary's per-slot perturbation is
   magnitude-bounded and, on stateful axes, rate-bounded, matching the strength
   grids the fixed operators already sweep (over/under-report 0–30 dB,
   oscillatory amplitude 0–12 dB, targeted-tail 0–12 dB, RI ±Δr, etc.). An
   unbounded adversary is not interesting (it just pins BLER to 1.0, which the
   fixed saturated over-report already shows); the research question lives
   inside the bound, where the attacker must be *clever*, not merely *loud*.

3. **Detectability is part of the adversary's cost, not just an outcome.** The
   whole point of the Zero-Trust verifier is that loud lies are caught. A
   learned adversary that ignores the detector will be quarantined and achieve
   nothing. So the adversary's objective must price its own detection
   probability — the interesting equilibria are *stealthy* attacks that stay
   under `θ_trust` while still degrading control. This is what distinguishes
   the paper from "RL picks the worst fixed operator."

4. **Defensive-research framing is load-bearing and enforced.** This is
   red-team research on a *simulated scheduler-input channel* using the
   *released dataset and harness*. The learned adversary is confined to that
   seam and that data. The paper releases analysis, equilibria, and defense
   implications — **not** a portable attack tool, tuned weights against a
   specific deployed network, or any artifact whose primary use is falsifying
   CSI on real infrastructure. The same authorization/isolation/disclosure
   posture as `docs/threat_model.md` §ethics applies, and the release gate
   (§8.9) refuses to ship adversary artifacts that would function operationally
   OTA.

5. **The defense is the reused asset, not rebuilt.** The first-iteration fixed
   opponent is the INFOCOM-trained PPO-ZT-LA + verifier (Run 5, v1.5). The
   verifier's frozen `θ_trust ≈ 0.47` gate, the bounded-residual controller,
   and the hybrid ladder are consumed as-is. This paper trains *attackers*
   against them and, in later iterations, *co-trains* both — it does not
   re-derive the defense.

---

## 1. The game (formal requirements)

### 1.1 Players, states, actions

Two players over the existing per-slot offline loop (`src/harness/`):

- **Defender** `π_D` — the Zero-Trust stack: verifier `V_φ` emitting trust
  `z_t`, controller emitting the bounded residual `δ_ZT_t` with final MCS
  `LUT(γ̂_auth + δ_ZT)` (unchanged from INFOCOM).
- **Attacker** `π_A` — a policy mapping what the attacker can observe to a
  bounded perturbation `a^A_t` of the reported state, producing `x_hat_t` from
  the honest report `f_rep(x_t)`.

**Attacker observation (must be specified and defended as realistic).** Define
an explicit information set. The strong, defensible default: the attacker sees
the reports it is corrupting and the ACK/NACK it can infer, but **not** the
channel-grounded `x_t` (that is the gNB/oracle side) and **not** the verifier's
internal `z_t`. This makes the attacker a realistic report-path adversary, not
an omniscient one. A second, explicitly-labeled "worst-case" information set
(attacker also sees `z_t`) may be run as an upper-bound ablation, clearly
marked as an over-powered adversary.

**Attacker action space.** Two variants, both required:
- **A-discrete:** choose among the fixed operator family + strength (the
  learned attacker as an *operator selector* — the minimal, most interpretable
  game; equilibrium here answers "is any fixed operator, adaptively scheduled,
  worse than the paper assumed?").
- **A-continuous:** a bounded continuous perturbation of `x_hat_t` per axis
  (the general learned attacker). Bounds and rate-limits per §0.2.

### 1.2 Reward (attacker objective = negated defender Lagrangian + stealth)

The defender's per-slot reward is (from `src/ppo_zt_la/reward.py`):

```
r_D_t = RUEgood_t
      - alpha_w * RUEwaste_t
      - lambda_b * [BLERhat_t - tau]_+
      - lambda_u * 1{URLLCFail_t}
      - lambda_f * 1{FalseReject_t}
      - lambda_o * V_osc_{t-w:t}
```

The attacker's per-slot reward is the **negation of the harm terms, minus a
detection penalty**:

```
r_A_t = ( alpha_w * RUEwaste_t
        + lambda_b * [BLERhat_t - tau]_+
        + lambda_u * 1{URLLCFail_t}
        + lambda_o * V_osc_{t-w:t} )
      - c_D * 1{z_t >= theta_trust}      # stealth: being detected costs the attacker
      - c_E * ||a^A_t||                  # effort/bound-adherence regularizer
```

Requirements on the reward:
- **It is not exactly zero-sum**, and the paper must say so. The defender pays
  for false rejects (`lambda_f`); the attacker is not rewarded for causing them
  directly (it is rewarded for the *harm*, and only indirectly benefits when
  the defender over-quarantines). The `c_D` stealth term is the attacker's own
  cost of detection, not a defender payoff. Report the game as a **general-sum
  (competitive) adversarial Markov game** and justify each asymmetry; the
  harm-only subgame (`RUEwaste`/BLER/URLLC terms with `lambda_f = c_D = 0`) is
  the zero-sum core, and the paper should present the zero-sum core first, then
  reintroduce the `lambda_f` and `c_D` asymmetries as the reason the full game
  is general-sum. Never call the full game "zero-sum" and never call it a
  "CMDP."
- **`RUEgood` non-fabrication must hold for the attacker too.** A lying report
  inflates `RUEsched` but cannot fabricate decoded goodput
  (`tests/unit/test_zt_reward.py::TestGoodputNonFabrication`). The attacker
  therefore cannot "win" by claiming success; it can only waste resources and
  break decodes. This property is what makes the game well-posed and must be
  asserted as an invariant in the attacker environment too.
- **`c_D` is the load-bearing knob.** Sweeping `c_D` from 0 (attacker ignores
  detection) to large (attacker is maximally stealthy) traces the paper's core
  curve: harm-vs-stealth frontier against the frozen verifier.

### 1.3 Solution concept

- **Primary:** Stackelberg with the **defender as leader** (the deployed
  defense is fixed; the attacker best-responds). This is the realistic
  deployment order and the first-iteration setup — reuse the INFOCOM defense as
  the committed leader strategy, train the attacker best response.
- **Secondary:** iterated best-response / self-play to approximate a Nash or
  cyclic equilibrium (defender re-trained against the learned attacker, attacker
  re-trained against the new defender, repeated). A PSRO-style population is a
  stretch goal, not a dependency.
- The paper must state which concept each result is computed under and must not
  present a single-iteration best-response result as an equilibrium.

---

## 2. Requirements by phase

### Phase A1 — Attacker environment + fixed-defender best response
- Build an `AttackerEnv` that wraps the existing paired-experiment harness with
  the roles inverted: the attacker is the learner, the INFOCOM defense is the
  fixed opponent, the reward is §1.2. Reuse the v1.5 shards and the frozen
  verifier/controller checkpoints; do not regenerate data.
- Train A-discrete first (operator-selector), then A-continuous.
- **DoD:** a trained attacker best response against the frozen INFOCOM defense,
  with the harm-vs-stealth (`c_D` sweep) frontier, per (channel × family)
  stratum, paired against the honest leg with a shared upstream RNG.

### Phase A2 — Stealth characterization vs the verifier
- For the trained attacker, report the achieved trust distribution `z_t` and
  the fraction of harm delivered while `z_t < θ_trust` (the stealthy-harm
  metric). Compare against each fixed operator's stealth profile — the paper's
  claim is that the learned attacker Pareto-dominates the fixed family on the
  harm-vs-detectability plane, or (falsifier) that it does not, meaning the
  fixed family already spans the useful stealthy attacks.
- **DoD:** harm-vs-detectability Pareto plot, learned attacker vs fixed
  operators; the stealthy-harm fraction table per stratum.

### Phase A3 — Iterated best-response / co-training
- Re-train the defender against the learned attacker (defender sees
  learned-adversary traces mixed into its training distribution), then re-train
  the attacker against the new defender; iterate. Track the harm and stealth
  metrics across iterations to expose convergence, cycling, or an arms-race
  divergence.
- **DoD:** per-iteration harm/stealth trajectory; a statement of the observed
  solution behavior (converges / cycles / diverges) with CIs, never a single
  seed.

### Phase A4 — Defense-implication analysis (the payoff for the blue team)
- Translate the equilibrium into concrete defense guidance: which verifier
  streams the learned attacker learns to evade, whether `θ_trust` needs
  re-calibration against an adaptive adversary, and whether the hybrid ladder's
  `hard_guard` rung is the robust answer under a learned attacker (it likely is,
  and quantifying that is a clean result).
- **DoD:** a ranked list of verifier-stream vulnerabilities under the learned
  attacker and a concrete recommendation for the defense (re-calibrate,
  add-stream, or "quarantine is robust").

---

## 3. Relationship to the other two papers

| Aspect | INFOCOM (`DEFENSE_PEER_REVIEW.md`) | Foresight (`FORESIGHT_ACAR_FRAMEWORK.md`) | This paper |
|---|---|---|---|
| Threat model | Fixed 8-operator family | Same fixed family, real evidence | **Learned adversary over the same seam** |
| What is trained | Defense (verifier + PPO-ZT-LA) | Defense fine-tuned on real `f_ch` | **Attacker (then co-training)** |
| Data | v1.5 (regenerated) | Framework/twin/HIL real evidence | **Reuses v1.5 + INFOCOM defense as fixed opponent** |
| Platform | Sionna offline | Aerial Framework (T1) → AODT (T2) → HIL (T3) | **Sionna offline (same harness, roles inverted)** |
| Contribution | Trust-bounded LA vs fixed threats | Genie removal + sensing fusion | **Equilibrium of the attack/defense game** |
| Formulation | Constrained MDP (single-agent PPO-Lagrangian) | Same defender, real evidence | **Constrained adversarial Markov game (two-agent)** |

The "Formulation" row is the disambiguation that motivates the rename: INFOCOM
already *is* a constrained MDP, so this paper cannot also be a "CMDP." The
single-agent constrained MDP is the defender's inner problem; this paper wraps a
second constrained agent around it, making the object a two-agent adversarial
Markov game with per-player constraints.

This paper is the natural consumer of the INFOCOM defense and is **independent
of Foresight** — it needs no ACAR/framework hardware, only the released harness
and dataset. It can proceed as soon as INFOCOM Run 5 exists (the v1.5 defense).
The Foresight column points to `FORESIGHT_ACAR_FRAMEWORK.md`, which is now the
current Foresight plan; `FORESIGHT_ACAR_ONLINE.md` is its superseded predecessor
(HIL-first), retained only for the online-tier detail the framework plan folds
into T3. A short-workshop scoping (A-discrete + Phase A1/A2 only) is a valid
minimum publishable unit if the full co-training program is deferred.

---

## 4. Reproducibility contract

Same discipline as the other efforts.

1. **Paired legs, seeded attack RNG.** Honest vs learned-attacked legs share
   the upstream RNG so harm deltas are attributable to the attacker, not drift
   — the attacker's own policy RNG is separate and stamped.
2. **Stratified, never pooled.** Report per (channel × family × baseline) with
   CIs; harm-vs-stealth is a curve over `c_D`, not a point.
3. **Non-fabrication invariant asserted for the attacker env**, mirroring the
   defender test.
4. **Solution concept labeled per result** (best-response vs iterated vs
   equilibrium); no single-iteration result presented as equilibrium.
5. **Pre-registered outcome tree** before each training program (the train-once
   discipline), with the falsifier stated: *if the learned attacker cannot
   Pareto-beat the fixed family on harm-vs-detectability, the fixed threat
   model already spans the useful stealthy attacks* — a clean negative result
   that strengthens the INFOCOM paper.
6. **Bug ledger + provenance.** Stamp defense-checkpoint SHA, dataset SHA,
   attacker config, seeds, git commit.

---

## 5. Ethics and release gate (hard requirements)

1. **Confinement.** The adversary is trained and evaluated only on the released
   Wheatley-CSI harness/dataset and only at the MAC/scheduler-input seam. No
   channel-path, PUCCH-path, or OTA action is in scope.
2. **No operational artifact.** The release excludes any attacker weights,
   config, or code whose primary function is falsifying CSI against a real
   network. What ships is the *analysis* (equilibria, stealthy-harm frontiers,
   defense implications) and, at most, the *simulation-only* attacker harness
   needed to reproduce the figures against the released dataset.
3. **Defense-forward framing.** Every attacker result is paired with its
   defense implication (Phase A4); the paper does not present attack capability
   as an end in itself.
4. **Authorization posture inherited.** The same authorization/isolation/
   disclosure posture as `docs/threat_model.md` applies; any future move toward
   a live seam (which would belong to the Foresight HIL tier, not here) is
   explicitly out of scope for this paper.
5. **Release gate.** A checklist gate (analogous to the field-safety gate in
   the Foresight contract) refuses to stamp the release if any artifact in it
   would function as an operational OTA attack tool.

---

## 6. Deliverables

1. `AttackerEnv` — role-inverted wrapper over the paired harness, simulation-only.
2. Trained attacker best responses (A-discrete, A-continuous) vs the frozen
   INFOCOM defense, with the `c_D` stealth sweep.
3. Harm-vs-detectability Pareto analysis: learned attacker vs fixed operators.
4. Iterated best-response / co-training trajectory and solution-behavior
   statement.
5. Defense-implication report (verifier-stream vulnerability ranking + `θ_trust`
   / ladder recommendation).
6. Reproducibility artifacts: pre-registered outcome tree, per-stratum tables
   with CIs, provenance stamps.
7. The follow-up paper (or workshop paper for the A1/A2 MPU).

## 7. Explicit non-goals

- No new attack surface: MAC/scheduler-input seam only; no PUCCH/channel/OTA.
- No unbounded adversary as a headline (bounds/rate-limits per the fixed-operator
  grids; unbounded only as a labeled sanity ceiling).
- No portable/operational attack artifact in the release.
- No dependency on ACAR/framework/HIL hardware — this is a Sionna-offline,
  harness-only paper.
- No presentation of a single best-response as an equilibrium.
- No dataset regeneration — reuses the INFOCOM v1.5 release and defense
  checkpoints.
- **No "competitive MDP" / "CMDP" terminology** — the two-player object is a
  constrained adversarial Markov game; "CMDP" is reserved for the single-agent
  constrained MDP the defender already solves.

## 8. Figure inheritance from INFOCOM (keep the stratified spine)

This paper's harm-vs-stealth and per-iteration trajectories are **curves over
`c_D` / iteration index**, not pooled distributions, for the same reason the
INFOCOM RL result is reported per stratum rather than as a pooled CDF: the
finding is *where* in the (channel x family) grid the learned attacker beats the
fixed family, and a pooled view erases that. Inherit the INFOCOM figure
discipline directly:

- The harm-vs-detectability Pareto plot (Phase A2) is the attacker-side analog
  of the INFOCOM ladder's per-stratum Pareto verdict; keep the stratification
  axis explicit and never average the learned attacker's stealthy-harm fraction
  across strata into one number.
- If a condensing per-packet CDF is used (mirroring the INFOCOM URLLC
  deadline-slack CDF, should that land — see `DEFENSE_PEER_REVIEW.md` figure
  note), it is pooled **within** a regime the equilibrium is stable on, never
  across the whole grid, and it supplements the stratified Pareto plot rather
  than replacing it.
