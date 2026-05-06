# Development Strategy
We will separate this project into the following modular phases, which are mapped in ./scripts:

1. Environment Setup (Completed)
2. Sionna + Sionna RT Adversarial CSI pipeline development (ILLA, OLLA, SALAD, and all offline channel models) (Completed)
3. Wheatley-CSI Dataset Generation (in progress; Phase 3 now closes through Sprint 8 validation and v1 freeze)
4. Attack Success Rate Analysis
5. Zero-Trust CSI Verifier AD Training
6. Zero-Trust CSI Verifier AD Evaluation (Offline)
7. PPO-ZT-LA Training
8. PPO-ZT-LA Evaluation (Offline)
9. Online Sionna-RK standup (requires DGX Spark or Jetson Orin)
10. Figure Generator for Paper

Our .zip repo already has a modular code design which stubs all required software architecture. It is paramount to remain organized throughout this project, and iteratively test each piece as we develop in an Agile framework.

## Phase 1
Our first step was simply writing the Python3 Sionna/Sionna RT infrastructure code. Using our .zip repository, we created code which builds a python3 virtual environment named "wheatley-csi", and installs all of the latest Sionna 2.0.1 dependencies and libraries within it. Note we did not actually build the link layer architecture yet, though we wrote everything needed to begin developing in Sionna.

## Phase 2 Design
We are working on implementing the Closing the Loop paper. See Development.MD within the attached repository for the broader development strategy. Let's now work on implementing Phase 2. Note we have broken DSP pipeline generation and dataset generation logic in two so we can first establish the Sionna infra code we will use to generate data, then separate our ablation logic. We should adhere to the paper as closely as possible, using the modular file structure of our repository.

For Phase 2, note that we have Sionna's source code and SALAD's source code available via the third-party subdirectory. I've copied those repositories here. Our implementations within closing-the-loop need to be as faithful as possible.

Sionna 2.0.1 has a expert level tutorial titled "Sionna SYS meets Sionna RT". My thought was that we could follow the architecture explained here to implement our link adaptation test harness. Do note that per the paper, we need to break the measured channel state from the observed channel state (x and x hat) for spoofing.

Devise a strategy to implement and test our Sionna + Sionna RT Adversarial CSI pipeline development (ILLA, OLLA, SALAD, and all offline channel models) as a link adaptation test harness, which we will use to generate our dataset in phase 3.

### Phase 2 Implementation

I'll start by exploring the repository structure to understand your existing work, then devise a strategy that aligns with the paper's architecture and the Sionna SYS+RT tutorial pattern.Now let me examine SALAD's structure since we need to faithfully integrate it:I have the full picture now. I've read your repo's architecture/threat-model/metrics docs, the SYS-meets-RT tutorial, SALAD's `algos/` and `utils/estimators.py`, and Sionna SYS's `link_adaptation.py` / `phy_abstraction.py`. Below is the Phase 2 strategy.

#### Where Phase 2 lands in the larger pipeline

Phase 2's deliverable is the **link-adaptation test harness** — a closed-loop simulator that runs one slot at a time, separates `x_t` from `x̂_t`, exposes a clean attack-injection seam, and emits a structured per-slot trace that Phase 3 will simply *replay over a sweep grid* to materialize Wheatley-CSI. Phase 2 itself does **not** generate the dataset; it produces the deterministic, instrumented engine that Phase 3 calls. Same code path serves Phase 4 (RQ1 attack-impact analysis) and the Phase 5/7 trainers consume its trace schema.

Concretely, by the end of Phase 2 you should be able to run:

```
python -m harness.offline_runner \
    channel=tdl_c attack=over_report.dB6 baseline=olla seeds=[0,1,2]
```

and get a Parquet/HDF5 trace that contains per-slot `x_t`, `x̂_t_honest`, `x̂_t_attacked`, `x_gNB_t`, scheduler action, HARQ outcome, BLER, and the RUE family — paired against an `attack=none` baseline run on identical channel seeds.

#### The augmented control loop

The Sionna SYS-meets-RT tutorial's `step()` function is almost the loop we need, but it deliberately cheats by feeding the *true* effective SINR back to OLLA (`sinr_eff_feedback = torch.where(num_allocated_re > 0, sinr_eff_true, 0)`). That is exactly the line where the paper's `x_t` collapses into `x̂_t`. Our Phase 2 harness breaks that line apart:The diagram below shows how the Phase 2 harness extends the stock SYS+RT loop with the paper's state separation, the attack injection point, and the trace recorder that Phase 3 will consume.

##### Module-by-module file plan

Below is what each Phase-2-relevant file should hold. I've marked the public surface so the contracts are easy to review before we write anything. Files marked **(thin adapter)** vendor third-party code through `third_party/` rather than re-implementing it.

**`src/channel/`** — Stage 1, channel-grounded `x_t`. `sionna_models.py` holds a `StochasticChannel` factory that wraps `sionna.phy.channel.tr38901.{TDL,CDL}` and an AWGN passthrough into a uniform `generate_cfr(num_slots, num_ut, ...) -> torch.Tensor [num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant, num_ofdm_symbols, num_subcarriers]`. `sionna_rt_scenes.py` wraps the `load_scene → PathSolver → paths.cfr()` pipeline from the SYS-meets-RT tutorial behind the same return shape, so the scheduler loop downstream is channel-source-agnostic. `cir_export.py` and `cir_translator.py` stay empty until Phase 9 (SRK CIR translation is offline-irrelevant) but the file map keeps them present so we don't shuffle modules later.

**`src/feedback/`** — Stage 2, honest `x̂_t`. `csi_report.py` exposes a `HonestCSIReport` class that consumes the channel-grounded effective SINR and produces the *benign* reported SINR/CQI/RI/PMI. The faithful model: take per-RE post-equalization SINR from Sionna's `LMMSEPostEqualizationSINR`, average over RE → effective SINR, quantize to 4-bit CQI per 3GPP TS 38.214 Table 5.2.2.1-2 (table_index=1 by default), add Gaussian measurement noise σ_meas (configurable per channel model), and re-expand back to a continuous SINR for OLLA/SALAD consumption. `sinr_estimator.py` holds a small wrapper that converts a CQI back to an SINR estimate via the inverse of the CQI→spectral-efficiency mapping (this is what the gNB scheduler sees). `uci_format.py` stays a stub for Phase 9.

**`src/attacks/`** — Stage 3, the four operators. `base.py` defines an `AttackOperator` ABC: `apply(x_hat: ReportedState, x_true: TrueState, t: int) -> ReportedState` with `params: dict` and `seed: int`. The four concrete operators (`over_report`, `under_report`, `oscillatory`, `targeted_tail`) implement the exact formulas from `docs/threat_model.md` §5. `injector.py` glues them into the harness loop: the injector receives the honest report and the attack config, returns the perturbed report, and emits an attack label that the trace recorder pins to the slot. The injection seam is exactly the line in the tutorial where `sinr_eff_feedback = torch.where(...)` is computed — we replace that with `sinr_eff_feedback = injector(honest_report, x_t, t)`.

**`src/link_adaptation/`** — Stage 4. `inner_loop.py` re-exports `sionna.sys.InnerLoopLinkAdaptation` with a thin SALAD-compatible facade so we can swap controllers behind a common `LinkAdapter.select_mcs(...)` interface. `olla.py` re-exports `sionna.sys.OuterLoopLinkAdaptation` similarly. `salad.py` is the **(thin adapter)** — it imports `SALAD` and `StudentSINREstimator` from `third_party/salad/algos/salad.py` and bridges Sionna's torch tensors to SALAD's numpy ACK/NACK lists. `bler_curves.py` loads the SALAD sigmoid-fit table (`third_party/salad/data/bler_table_sigmoid_fit.csv`) for SALAD's internal model and exposes Sionna's precomputed BLER tables for the ground-truth PHY abstraction; we deliberately keep these two BLER models distinct because that's exactly the asymmetry SALAD assumes (SALAD knows a *model* of the BLER curve; the harness simulates *real* decoding). `hard_guard.py` implements §IV.5.1 of the paper — an MCS cap, rank cap, hold-down window, fallback SINR, and slow-OLLA-step gate that wraps any base controller; this is the rule-based defense baseline used in Phase 4 (RQ3).

**`src/metrics/`** — Stage 7. `bler_outage.py` computes empirical BLER over a sliding window, BLER target deviation, worst-window BLER, and BLER-cliff events directly from the trace. `deadline.py` requires a per-packet deadline budget (set from the traffic config) and yields p50/p95/p99 deadline-miss rates — for Phase 2 we treat any TBLER>τ slot containing a URLLC packet as a deadline miss, with HARQ retransmission accounting added later. `stability.py` computes MCS variance, MCS oscillation count, RI oscillation count, recovery time. `rue.py` implements Eqs. 5–7 verbatim from the paper, parameterized over `(η_BW, η_CP, num_PRB_max, num_sym, TDD pattern)`; under Boccuzzi's example assumptions this regression-tests against the ≈47% baseline and gives us a sanity gate. `detection.py` and `timing.py` stay nearly-empty in Phase 2 (verifier comes in Phase 5, timing telemetry needs the full pipeline lit up).

**`src/harness/`** — orchestration. `offline_runner.py` is the centerpiece. It owns a single function shaped like the SYS-meets-RT `step(...)` but augmented:

```python
def step(h, harq_feedback, sinr_eff_feedback_attacked, num_decoded_bits,
         honest_csi, attack_op, controller, hard_guard=None,
         trace_writer=None, t=0):
    # 1. Channel gain → achievable rate → scheduler → power → precoded SINR
    # 2. PHY abstraction(true_sinr) → harq_feedback, sinr_eff_true   (x_t)
    # 3. honest_report = honest_csi(true_sinr, ...)                   (f_rep)
    # 4. attacked_report = attack_op(honest_report, true_sinr, t)     (x_hat_t)
    # 5. controller(num_allocated_re, attacked_report, harq_feedback) → mcs
    # 6. if hard_guard: mcs = hard_guard(mcs, harq_feedback, ...)     (Phase 4 toggle)
    # 7. trace_writer.append(slot=t, x_t=..., x_hat_t=..., x_gnb=..., mcs=mcs, ...)
    return harq_feedback, sinr_eff_feedback_attacked, num_decoded_bits, mcs, ...
```

`paired_experiment.py` runs the same channel seed twice — once with `attack_op=NullAttack()`, once with the configured attack — and emits paired traces; this is the experimental primitive RQ1 needs. `sweep.py` is a Hydra-driven sweeper across the `(channel × attack × strength × baseline × seed)` grid. `srk_runner.py` and `paired_experiment.py`'s SRK companion stay stubs for Phase 9.

**`configs/`** — one Hydra YAML per channel (`awgn.yaml`, `tdl_c.yaml`, `tdl_d.yaml`, `cdl_a.yaml`), per attack (`null.yaml`, `over_report.yaml` with strength sweep, `under_report.yaml`, `oscillatory.yaml`, `targeted_tail.yaml`), per baseline (`olla.yaml`, `salad.yaml`, `hard_guard_olla.yaml`, `hard_guard_salad.yaml`), and per traffic profile (`urllc_low_rate_udp.yaml`, `embb_tcp.yaml`, `mixed.yaml`). Phase 2 defaults to a single-cell single-UE config (per Ryan's note about RFSim transport limits) so we can run quickly; multi-UE is parameterized but not exercised until Phase 3.

**`third_party/`** — vendor SALAD as a git submodule (or copy in for now) at `third_party/salad/`, and Sionna stays as a pip dep (we don't vendor it because the requirements.txt already pins `sionna==2.0.1`). The `src/link_adaptation/salad.py` adapter does `sys.path.append(...) ; from algos import SALAD`, so SALAD's own internal numpy/scipy stack stays untouched.

#### Implementation order — six small Agile sprints

I'd run Phase 2 as six gated sprints, each ending in a runnable smoke test. The discipline is that no sprint merges until its smoke test passes. This is the only way to keep `x_t` / `x̂_t` separation honest as the code grows.

**Sprint 0 — scaffolding and BLER tables (~½ day).** Wire `src/link_adaptation/bler_curves.py`, copy SALAD into `third_party/salad/`, register the SALAD venv path. Smoke test: `pytest tests/unit/test_bler_curves.py` loads both the Sionna table and the SALAD sigmoid table and round-trips a known `(MCS, SINR_dB) → BLER` pair against a known reference value. Also extend `scripts/infra/verify_environment.py` to exercise SALAD imports.

**Sprint 1 — channel-grounded state (~1 day).** Implement `src/channel/sionna_models.py` and `src/channel/sionna_rt_scenes.py`, both returning `h_freq` in the SYS-meets-RT tutorial's shape. Smoke test: `tests/unit/test_channels.py` runs each channel for 10 slots, asserts shape, asserts power conservation up to expected loss, asserts that two different seeds give different traces and the same seed gives identical traces (reproducibility gate — non-negotiable for paired experiments).

**Sprint 2 — link adaptation baselines (~1–1.5 days).** Wrap Sionna SYS's ILLA/OLLA in `src/link_adaptation/{inner_loop,olla}.py`. Build the SALAD adapter. All three need to expose the same `select_mcs(num_allocated_re, sinr_eff_reported, harq_feedback) -> mcs` signature so they're hot-swappable. Smoke test: `tests/unit/test_link_adaptation.py` runs each controller against a *constant SINR* feed and checks (a) MCS converges, (b) OLLA's offset trajectory matches the analytic ratio `Δ_up/Δ_down = (1−τ)/τ`, (c) SALAD's `bler_target_probe` triggers as expected. This regression-tests fidelity to the SALAD repo before we touch attacks.

**Sprint 3 — honest CSI reporting (~½ day).** Implement `src/feedback/csi_report.py` with the CQI quantization + measurement noise model. Smoke test: `tests/unit/test_csi_report.py` confirms (a) zero noise + zero quantization error reproduces the true SINR exactly, (b) CQI quantization is monotonic and matches 3GPP TS 38.214 Table 5.2.2.1-2 spectral-efficiency targets, (c) noisy reports have the configured σ. This is the gate where the harness is *honest but imperfect* — i.e. `x̂_t ≠ x_t` already even before any attack lands.

**Sprint 4 — adversarial operators (~1 day).** Implement the four attack classes from `docs/threat_model.md` §5. Smoke test: `tests/unit/test_attacks.py` runs each attack on a deterministic honest report and asserts (a) the post-attack delta matches the configured strength bit-for-bit, (b) `NullAttack` is the identity (paired-experiment soundness), (c) targeted-tail fires only when its event predicate is true. Also: the integration test `tests/integration/test_paired_run.py` runs `(channel × OLLA × {null, over_report.6dB})` for 100 slots, paired on seed, and checks that average BLER rises and average MCS rises under attack — Table I's predicted directional effect.

**Sprint 5 — metrics + harness wiring (~1.5 days).** Implement `src/metrics/{bler_outage, stability, rue, deadline}.py` and the offline runner + paired-experiment harness in `src/harness/`. Land the trace schema (HDF5 with a `WheatleyCSIRecord` dataclass keyed off `docs/metrics.md`). Smoke test: `tests/integration/test_offline_runner.py` runs all four channels × all four attacks × {OLLA, SALAD} for a small slot count, dumps the trace, and asserts (a) Boccuzzi's RUE example yields ≈0.47 under the documented assumptions (this is the RUE regression gate), (b) the four attacks produce the directional RUE signatures from `docs/metrics.md` §4.2.5, (c) paired runs differ only in the attack-conditioned columns, (d) trace round-trips through HDF5 losslessly.

The total honest estimate is roughly 5–6 working days for one developer, plus a buffer for the SALAD adapter (numpy ↔ torch tensor plumbing always takes longer than expected). Sprints 0–2 can run in parallel with Sprint 3 if two people work on it; Sprints 4–5 are sequential because they touch the same harness.

## Phase 3 — Wheatley-CSI Dataset Generation

Phase 3 closes the gap between Phase 2's smoke-test-grade harness and a publication-grade adversarial-CSI dataset capable of training the Phase 5 verifier and the Phase 7 PPO actor-critic. The headline deliverable is `dataset/wheatley_csi/manifests/v1/`: a multi-axis sweep over channels × attacks × strengths × baselines × mobility × traffic × seeds, persisted as per-scenario HDF5 shards plus a checksummed manifest. Phase 2 has already frozen the per-slot record schema and the `LinkAdapter.select_mcs` / `AttackOperator.apply` contracts, so Phase 3 lifts a small number of harness restrictions, adds the operators the threat model defines but the harness has not yet implemented, and drives the resulting machinery over a Hydra sweep grid.

### Phase 3 Design

Two architectural realities shape the plan. First, **the offline pipeline (Sionna PHY + SYS + RT) has materially higher fidelity than the online SRK pipeline.** Sionna RT supports site-specific ray-traced propagation, mobility-driven channel evolution, MU-MIMO, and standards-faithful PHY abstractions; Dorcheh et al. (Globecom 2026 submission, *Hierarchical Cooperative MARL for Joint Downlink PRB and Power Allocation*) demonstrate exactly this stack with four mobile UEs in a Sionna RT urban canyon driving a HARQ + OLLA + MCS adaptation loop. Phase 3 should not throttle Wheatley-CSI to what SRK can replay. Second, **the SRK CUDA channel emulator is SISO-only, single-UE-per-O-DU, symbol-static, gain-normalized, and tap-delay-bounded at 256 samples** (per the SRK Channel Emulator guide and `docs/srk_notes.md`). Online evaluation must therefore be a curated subset, not a uniform draw of the offline sweep.

The implication is a **tiered dataset**. Tier-A scenarios use the full offline stack (multi-UE, MU-MIMO, scene-aware, mobility-driven, full attack surface including RI/PMI tampering and rank-spoofing-with-spatial-multiplexing) and stay offline-only; Tier-B scenarios are SRK-replayable (SISO single-UE, AWGN/TDL-C/TDL-D, low-rate UDP) and are tagged `online_eligible: true` in their config so Phase 9 can pull a strict subset without a separate generation pass. The harness emits both tiers from one sweep; the manifest reports the cardinality of each tier so the SRK-online subset is visibly small and reviewers can audit it directly.

Phase 3 also discharges the **structural-immunity finding** from Phase 2's integration-test debugging. SALAD in CQI-agnostic mode is provably MCS-immune to direct CSI-report tampering because it never reads the report. To exercise SALAD's actual attack surface, Phase 3 must add: (a) **RI / PMI tampering operators** that hit the rank/precoder selection path SALAD does not govern, (b) the **SALAD-CQI baseline** that re-introduces the report into the SINR estimate per SALAD's optional offset variant (Wiesmayr et al. 2025, §III-A Remark; the same variant used in Fig. 4b of that paper), and (c) a **HARQ tampering operator** that hits SALAD's *only* input as the dual attack class its design opens up. These three additions also map cleanly onto the threat-model rewrite recommended after the Phase 2 integration-test review.

### Phase 3 Implementation

I'd run Phase 3 as eight gated sprints, each ending in either a unit-test gate, an integration-test gate, or a small dataset slice that materializes on disk. The discipline is the same as Phase 2: no sprint merges until its smoke test passes. The total honest estimate is roughly 11 working days for one developer; Sprints 1, 2, and 3 can parallelize across two people because they touch disjoint modules, but Sprints 4 → 5 → 6 → 7 are sequential because each consumes the previous one's output.

**Sprint 0 — schema, registry, and threat-model housekeeping (~½ day).** The new attack classes need columns the Phase 2 schema does not have. Extend `src/harness/schema.py` with `ri_honest`, `ri_attacked`, `pmi_honest`, `pmi_attacked` (uint8), `harq_tampered` (bool, distinct from `harq_feedback`), and `is_dl_layer_count` to support rank > 1. Add `harq_tamper`, `ri_inflate`, `ri_deflate`, `ri_oscillatory`, `pmi_randomize`, and `composite` entries to `ATTACK_LABEL_REGISTRY`; add `salad_cqi` to `BASELINE_REGISTRY`. Update `docs/threat_model.md` §5 to formalize HARQ tampering as a fifth attack class (per the SALAD-immunity finding's "displaced threat surface" implication) and to expand §5.1 / §5.2 over-/under-reporting to explicitly enumerate the RI-shift variant their formalization already names but the harness has not yet realized. Smoke test: `pytest tests/unit/test_harness_schema.py` already covers round-tripping; extend it to assert the new fields are HDF5-stable and that the registries are consistent under `default_attack_label_registry()` / `default_baseline_registry()`.

**Sprint 1 — missing attack operators (~1.5 days).** Land four new operators in `src/attacks/`: `ri_inflate.py`, `ri_deflate.py`, `pmi_randomize.py`, and `harq_tamper.py`. The RI operators reuse the `shift_report_by_db` pattern from `attacks/base.py` but operate on the integer RI field with bounds clipping (`min(RI_max, RI + Δr)` and `max(1, RI − Δr)`); make them composable with the existing `OverReportAttack` / `UnderReportAttack` so a single test leg can perturb both SINR and rank. `pmi_randomize.py` draws a uniformly random PMI index from the codebook conditioned on the current RI. `harq_tamper.py` is the dual: it takes the post-decode `harq_feedback ∈ {-1, 0, 1}` and probabilistically flips ACK↔NACK at strength `p_flip ∈ [0, 0.5]`. Add a `CompositeAttack` operator that chains operators in declaration order so `over_report+ri_inflate` is one attack from the harness's perspective. Smoke test: `tests/unit/test_attacks_ri.py`, `tests/unit/test_attacks_pmi.py`, `tests/unit/test_attacks_harq.py`, `tests/unit/test_attacks_composite.py`. Each asserts (a) deterministic perturbation under a fixed seed, (b) bounds (RI never exceeds `RI_max`, never falls below 1; PMI is a valid codebook index), (c) `NullAttack` composition is the identity, and (d) the new fields in the trace record correctly carry the honest-vs-attacked split. The existing `tests/integration/test_offline_runner.py::test_directional_rue_signatures` is extended with a SALAD branch that asserts: under `ri_inflate` or `pmi_randomize`, the RUE flavors must *not* collapse to the null-leg values (because these attacks reach a code path SALAD does not govern), unlike the pure-CSI attacks where they do collapse.

**Sprint 2 — SALAD-CQI baseline adapter (~½ day).** Add `SALADCQILinkAdapter` to `src/link_adaptation/salad.py`, structured as a thin variant of `SALADLinkAdapter` that interprets `sinr_eff_db_reported` as a γ^rep offset and feeds `γ^rep + γ̃` into ILLA per Wiesmayr et al. §III-A Remark. This is the realistic TDD-with-CSI-RS deployment mode and the variant the SALAD paper actually uses for its delayed-feedback experiments (Fig. 4b). Wire it into `BASELINE_REGISTRY` and add `configs/baselines/salad_cqi.yaml`. Smoke test: `tests/unit/test_salad_cqi_adapter.py` asserts (a) under no CSI report (`sinr_eff_db_reported = None`), the adapter is bit-equivalent to vanilla `SALADLinkAdapter`, (b) under a constant-offset honest report, the adapter's effective SINR estimate is exactly γ^rep + γ̃ at every step, (c) the adapter exposes the same `last_mcs` / `sinr_estimate_db` properties the trace recorder needs. Extend `tests/integration/test_offline_runner.py::test_directional_rue_signatures` with a `salad_cqi` branch that re-asserts the OLLA-style directional inequalities (because in this mode SALAD *does* consume the report and *does* show the rue_waste signature). This split — vanilla SALAD structurally immune at the MCS layer, SALAD-CQI susceptible like OLLA — is now an empirically-tested property of the harness rather than an inferred one, and gives the paper a clean three-way comparison.

**Sprint 3 — multi-rank, multi-UE runner extension (~1.5 days).** Lift the rank=1 / single-UE pin in `src/harness/offline_runner.py`. The runner becomes a list of UE contexts (`UEContext` dataclass holding per-UE channel, reporter, controller, `_SlotState`, and HARQ rng), iterating over slots-then-UEs and producing one `WheatleyCSIRecord` per (slot, UE) pair. The PRB allocation across UEs follows the Dorcheh et al. (2026) pattern — a quota-resolver pluggable through a `PRBAllocator` protocol — with a default proportional-fair allocator so the multi-UE runs are throughput-grounded rather than RR-bland. Rank > 1 is plumbed through `controller.select_mcs(... rank=...)` for OLLA/SALAD/hard-guard adapters; the underlying Sionna SYS OLLA already supports `num_ut > 1` so the OLLA wrapper just needs to widen its target shape. Add a `Channel` abstraction that returns per-UE CFR slices from a shared CIR (this matches the SRK constraint that all UEs on a cell share one CIR — a property we want to *exercise* offline so the verifier can train against it, not avoid). Smoke test: `tests/integration/test_multiue_runner.py` runs a 4-UE configuration on TDL-C for 200 slots with a PF allocator and asserts (a) total scheduled PRBs per slot does not exceed `N_PRB^max`, (b) Jain's fairness index over smoothed throughput is monotonically improving versus a round-robin allocator on the same channel seed (lifted from the MARL paper's evaluation discipline), (c) every UE's records round-trip through HDF5 with the new `ue_id` column, and (d) the existing single-UE `test_offline_runner.py` suite still passes when `num_ues=1` (the multi-UE extension must be a strict generalization).

**Sprint 4 — Sionna PHY-driven SINR + Sionna RT scene library (~2 days).** Replace the analytic `ConstantSinrSource` / `StochasticSinrSource` with a real Sionna PHY-driven source in `src/channel/sionna_models.py`: produce `h_freq` from each of the 3GPP channel models (AWGN, TDL-A/C/D, CDL-A/B/C/D), feed it through the SYS-meets-RT tutorial's `compute_effective_sinr`, and expose the result through the existing `SinrSource` protocol so nothing else in the harness changes. Build out `src/channel/sionna_rt_scenes.py` with three scene presets: a Sionna RT urban street canyon mirroring the MARL paper's setup (rooftop BS, 4 vehicle UEs on predefined trajectories, 3.5 GHz N78 carrier, 30 kHz SCS, 51 PRBs, 12 data symbols/slot), an indoor anechoic-style preset (single fixed UE, free-space + minor scatter — closest analog to SRK's controllable-RF setup so the SRK-eligible Tier-B subset has a Sionna RT counterpart), and a free-space line-of-sight preset (AWGN-equivalent for Boccuzzi RUE-regression continuity). Mobility is driven by predefined trajectories rather than live ray-tracing updates, which keeps generation throughput-bound and reproducible. Smoke test: `tests/integration/test_sionna_phy_source.py` runs each PHY-driven channel for 50 slots and asserts (a) shape conformance with the SYS-meets-RT tutorial reference, (b) reproducibility under a fixed seed (paired-run soundness), (c) the same harness `step()` consumes the new source without code changes. `tests/integration/test_sionna_rt_scenes.py` runs each scene preset for 50 slots and asserts the per-UE channel norms and Doppler signatures match the scene's analytical expectations.

**Sprint 5 — Hydra sweep + dataset generation script (~2 days).** Land `scripts/01_generate_wheatley_csi.py` driven by Hydra, sweeping over `channels × attacks × strengths × baselines × mobility × traffic × seeds`. The sweep grid is materialized in `configs/sweep/v1.yaml` and respects the tiered design: Tier-A configs include MU-MIMO / multi-UE / CDL-A / scene-aware with `online_eligible: false`; Tier-B configs are constrained to SISO / single-UE / AWGN-TDL-C-TDL-D / low-rate UDP with `online_eligible: true`. Each scenario emits an HDF5 shard plus a per-scenario `provenance.json` that records the resolved Hydra config, the git commit hash, the Sionna / Sionna RT versions, and the channel/attack/traffic seeds. The script is parallelized via `joblib` over scenarios (each scenario is one subprocess; within a scenario the runner is single-threaded so trace order is deterministic) so the full sweep fits inside a single overnight run on an RTX 6000 Ada per the `docs/reproducing_results.md` budget. Smoke test: `scripts/01_generate_wheatley_csi.py --smoke` produces a 12-scenario subset (3 channels × 2 attacks × 2 baselines, single seed, 200 slots each) in under five minutes, and the resulting manifest passes Sprint 7's acceptance gates.

# Phase 3 Sprint 5.5 / 6 / 7 — Revised Strategy (post-smoke)

The Sprint 5 smoke landed cleanly (645/645 unit + integration green; 12 Tier-B
scenarios materialized in 30.6 s serial / 4.14 s max-single-scenario, 165× under
the 5-min CI budget) and surfaced two pieces of runtime data that were not
visible before the live run: a 4× OLLA-vs-SALAD per-scenario wall-clock gap on
identical Tier-B SISO channels, and zero observed cost on the Tier-A
path-solver-bound scenarios because the smoke does not exercise them. The
revisions below take both signals into account: Sprint 5.5 is inserted as a
calibration gate that converts assumed Tier-A wall-clock into measured Tier-A
wall-clock before the overnight commits, Sprint 6 is mechanically unchanged but
re-budgeted against the +801-scenario Tier-B expansion (`seeds_tier_b: [0..4]`,
`harq_tamper.strength_grid` gains `p_flip=0.15`), and Sprint 7's acceptance
gates are tightened from point-estimate to confidence-interval statements so
the seed mass introduced in `configs/sweep/v1.yaml` is actually consumed by the
Sprint 7 gate code rather than averaged-then-discarded.

## Phase 3 — Wheatley-CSI Dataset Generation (rev. post-smoke)

**Sprint 5.5 — calibration and Tier-A wall-clock dry run (~½ day).** The
Sprint 5 smoke supplied per-scenario runtime data for Tier-B only; the v1
overnight commit also depends on Tier-A's CDL-A path-solving / MU-MIMO /
scene-aware wall-clock, which is currently a docstring projection rather than
a measured number. Sprint 5.5 measures it and acts on the result. Concretely:
(a) profile the OLLA `select_mcs` inner loop with `cProfile` against a
single-scenario Tier-B run on TDL-C+null+OLLA to localize the 4× gap surfaced
in the Sprint 5 smoke (the most likely offender per `src/link_adaptation/olla.py`
inspection is per-slot re-instantiation of the SINR-eff lookup table; cache
it at `__init__` if confirmed); (b) run a curated 8-scenario Tier-A dry-run
sweep —`{cdl_a, tdl_c} × {null, over_report.6dB} × {olla, salad} × seed=0`
on the actual RTX 6000 Ada — through the existing
`scripts/01_generate_wheatley_csi.py` runner with `n_slots=200` and record
per-scenario wall-clock to a `dataset/wheatley_csi/manifests/dryrun_tier_a/`
subdirectory; (c) extrapolate to the full Tier-A grid (1,872 scenarios under
the post-smoke v1) and confirm the result fits inside the
`docs/reproducing_results.md` Sec. 3.1 9–13 h budget envelope on the workstation
GPU. Smoke test: `pytest tests/integration/test_tier_a_dryrun.py` (new) asserts
(a) all 8 Tier-A dry-run scenarios produce shards that pass the same Phase 3
schema round-trip checks Sprint 5's `TestPhase3SchemaExtensions` already
exercises, (b) per-scenario wall-clock is recorded in each provenance.json's
`wall_clock_seconds` field as a non-zero value (the field is currently the
deterministic-zero sentinel for Sprint 5 bit-equality reasons; Sprint 5.5
introduces a sibling `dryrun_wall_clock_seconds` field that does *not*
participate in the bit-equality contract), (c) the OLLA cProfile output
contains no per-slot allocation hot spot above 5% of total runtime, (d) the
CDL-A path-solver cache hit-rate logged by `src/channel/sionna_rt_scenes.py`
exceeds 0.9 across the dry-run (this is the same `test_rt_shared_cache`
contract validated in Sprint 5 as a synthetic test, lifted here to the live
scene). If (c) or the (b) extrapolation projects > 16 h, Sprint 5.5 lands the
OLLA fix or revises `seeds_tier_a` / Tier-A `mobility` axes in
`configs/sweep/v1.yaml` *before* the overnight commits; if it projects under
budget with the OLLA gap unfixed, the OLLA optimization is filed as a Phase 4
prerequisite rather than a Phase 3 blocker. This sprint is the gate that
converts the Sprint 5 smoke confidence ("the runner is correct") into the
v1-overnight confidence ("the runner is correct *and* finishes inside the
budget on the actual hardware"). It does not touch the trace schema, the
manifest format, or any acceptance-gate semantics, so it can land between
Sprints 5 and 6 without affecting the downstream sequencing.

**Sprint 6 — CIR translator + SRK-eligible subset.** Approx. 1.5 days, +0.5 day buffer for Tier-B-volume rebudget. Build `src/channel/cir_translator.py` to convert.
Sionna RT CIR exports into the SRK file-loader binary format documented in the
SRK Channel Emulator guide: a `config.json` carrying `num_taps`, `num_cirs`,
`sigma_scaling`, `sigma_max`, plus a `cirs.bin` whose entries match the
documented packed layout (`float norm; float taps[num_taps*2]; uint16_t
tap_indices[num_taps]`). The translator must (a) resample the Sionna RT CIR
to the SRK tap grid, (b) clip tap delays to the 256-sample SRK ceiling and
report the delay-spread truncation in metadata, (c) normalize amplitudes to
stay within RFSim scaling limits with explicit gain-normalization annotations,
(d) preserve the channel/scenario/seed metadata so a Tier-B online run can be
paired with its offline counterpart by manifest lookup. Validate against the
SRK pass-through CIR (`plugins/channel_emulation/data/pass_through_cir/`) as
the round-trip soundness reference: a unity-gain single-tap Sionna RT export,
run through the translator, must reproduce SRK's pass-through binary
byte-for-byte. The post-smoke Tier-B expansion (504 → 1,305 scenarios from
`seeds_tier_b: [0..4]` and the `harq_tamper.p=0.15` addition) means Sprint 6's
SRK-eligible subset grows ~2.6× — the translator must therefore be batch-aware
and translate the full Tier-B set in a single `joblib`-parallel pass from
`scripts/06_eval_resilient_la.py` rather than the per-scenario loop that was
adequate at 504 shards; the translation cost is dominated by Sionna RT CIR
deserialization rather than the format conversion itself, so the parallel
pass must amortize the deserialization across `loky` workers (the same
`test_rt_shared_cache::test_loky_serial_amortization` contract Sprint 5
validated, applied here at translation time). Smoke test:
`tests/srk/test_cir_translator.py` covers (a) pass-through round-trip soundness,
(b) a 16-tap TDL-C CIR translation produces a binary the SRK file loader's
reference Python parser accepts, (c) 257-tap CIRs raise a clear truncation
error rather than silently corrupting, (d) the SRK-eligible subset of
Wheatley-CSI's manifest yields a non-empty translation output with the
per-scenario metadata fully preserved, (e) the batch translator processes the
full 1,305-scenario Tier-B subset in under 4 minutes parallel wall-clock on the
reference workstation (this number is the post-smoke Tier-B parallel
equivalent; if Sprint 5.5 surfaces an OLLA fix that materially shifts Tier-B
generation time, this acceptance number is revised before Sprint 6 closes).
This sprint is flagged as the most fragile in the phase per
`docs/srk_notes.md` Sec. 6, so plan a half-day buffer for SRK-format edge
cases — the Tier-B-volume rebudget does not consume that buffer.

**Sprint 7 — manifest, HDF5 sharding, and CI-based acceptance gates.** ~1.5 days. Land the manifest format in
`dataset/wheatley_csi/manifests/v1/manifest.json`: a JSON document that lists
every scenario shard with its SHA-256, its scenario tuple (channel, attack,
strength, baseline, mobility, traffic, seeds), its `online_eligible` flag, the
slot count, the Phase 3 schema version, and the git commit hash that produced
it. The acceptance gates are run by `scripts/infra/check_dataset.py
manifest.json` and consist of: (a) the **Boccuzzi RUE regression** must hold
on the AWGN+OLLA+null shards at the documented assumptions, with the gate
tightened from the Phase 2 `0.47 ± 0.02` point-estimate band to a paired
bootstrap 95% CI on `RUE_avg` over the 5 Tier-B seeds (lower CI bound ≥ 0.45,
upper CI bound ≤ 0.49), inheriting the Phase 2 factory
`RUEParams.boccuzzi_example()` Sprint 5 already validated; (b) the
**directional-signature gates** from
`tests/integration/test_offline_runner.py::test_directional_rue_signatures`
are lifted from per-scenario point-estimate to a paired-bootstrap CI form —
the inequality `RUE_waste(over_report, OLLA, ch) > RUE_waste(over_report,
SALAD, ch)` must hold with the lower bound of the 95% paired-CI on the
OLLA-minus-SALAD difference strictly positive on every Tier-B channel, and
analogously for `salad_cqi` against `salad` on the same channels (the
SALAD-vanilla branch asserts structural CSI-immunity at the MCS layer; the
SALAD-CQI / OLLA branches assert the OLLA-style directional inequalities; the
5-seed Tier-B mass introduced in `configs/sweep/v1.yaml` is what makes the CI
form tractable inside Sprint 7's wall-clock budget); (c) the **RI-tampering
signature gate** asserts that under `ri_inflate.6dB` on a multi-rank Tier-A
scenario, the rank-honest-vs-attacked column shows ≥ 90% perturbation coverage
— the test that vanilla SALAD's MCS-immunity does not generalize to rank
decisions; (d) the **HARQ-tampering signature gate** asserts that under
`harq_tamper.p=0.20` on vanilla SALAD, the `mcs` column diverges from the
paired null leg in mean absolute distance with the lower 95% CI bound strictly
greater than the corresponding `harq_tamper.p=0.05` divergence (this is the
inflection-resolution claim the `p_flip=0.15` grid point added in
`configs/attacks/harq_tamper.yaml` exists to support — without the
interpolation point at 0.15, the Phase 4 attack-impact figure cannot
distinguish a smooth divergence-with-strength curve from a step discontinuity,
and Sprint 7's gate (d) is the empirical anchor for the paper's "displaced
threat surface" claim); (e) the **multi-UE Jain-fairness sanity** asserts that
the PF allocator on a 4-UE Sionna RT urban-canyon Tier-A scene reaches a Jain
index in [0.85, 1.0] before any attack, a soft regression baseline against the
MARL paper's matched-channel numbers; (f) **manifest-checksum integrity**
verifies every shard's recorded SHA-256 against its on-disk content; and
(g) the **bit-equality regression gate** verifies that re-running
`scripts/01_generate_wheatley_csi.py --smoke` against the Sprint-5-tagged
commit (`c8970bf5...`) produces 12 provenance.json files byte-equal to the
ones written by the live Sprint 5 smoke run (`wall_clock_seconds=0.0` sentinel
intact, sorted keys, trailing newline, all axes recorded), so any future
commit's regression-gate failure is localizable to a specific provenance
field rather than a checksum-of-checksums delta — this gate did not exist in
the original Sprint 7 plan and is added here because Sprint 5 produced the
first concrete bit-equal anchor the rest of Phase 3 / Phase 4 / Phase 7 will
regress against. Once gates (a)–(g) pass, Wheatley-CSI v1 is frozen: the
manifest gets a version tag, a release archive is written, and the manifest
hash is the input to every downstream Phase 5 / Phase 7 / Phase 9 run.

Source basis: `DEVELOPMENT.md` and `SPRINT8_NOTES.md`.

## Phase 3 — Wheatley-CSI Dataset Generation (rev. post-smoke)

**Sprint 7 — manifest, HDF5 sharding, and CI-based acceptance gates.** ~1.5 days. Land the manifest format in `dataset/wheatley_csi/manifests/v1/manifest.json`: a JSON document that lists every scenario shard with its SHA-256, its scenario tuple (channel, attack, strength, baseline, mobility, traffic, seeds), its `online_eligible` flag, the slot count, the Phase 3 schema version, and the git commit hash that produced it. The acceptance gates are run by `scripts/infra/check_dataset.py manifest.json` and consist of: (a) the **Boccuzzi RUE regression** must hold on the AWGN+OLLA+null shards at the documented assumptions, with the gate tightened from the Phase 2 `0.47 ± 0.02` point-estimate band to a paired-bootstrap 95% CI on `RUE_avg` over the 5 Tier-B seeds (lower CI bound ≥ 0.45, upper CI bound ≤ 0.49), inheriting the Phase 2 factory `RUEParams.boccuzzi_example()` Sprint 5 already validated; (b) the **directional-signature gate** is corrected in Sprint 8 from an absolute-waste comparison to an attack-induced-delta comparison. For each Tier-B channel and seed, compute `delta_attack(baseline) = rue_waste(over_report, baseline) - rue_waste(null, baseline)`, then assert that the lower bound of the 95% paired-bootstrap CI on `delta_attack(OLLA) - delta_attack(SALAD)` is strictly positive. This preserves the intended SALAD-immunity claim without incorrectly requiring vanilla SALAD’s absolute null-leg `rue_waste` to be lower than OLLA’s; (c) the **RI-tampering signature gate** asserts that under `ri_inflate.6dB` on a multi-rank Tier-A scenario, the rank-honest-vs-attacked column shows ≥ 90% perturbation coverage — the test that vanilla SALAD's MCS-immunity does not generalize to rank decisions; (d) the **HARQ-tampering signature gate** asserts that under `harq_tamper.p=0.20` on vanilla SALAD, the `mcs` column diverges from the paired null leg in mean absolute distance with the lower 95% CI bound strictly greater than the corresponding `harq_tamper.p=0.05` divergence; (e) the **multi-UE Jain-fairness sanity** now fires non-vacuously by selecting shards with `scenario_tuple.get("num_ues", 1) > 1`, `scenario_tuple.get("allocator") == "pf"`, and `attack == "null"`, then computing Jain’s index from per-UE delivered bits over the run window; (f) **manifest-checksum integrity** verifies every shard's recorded SHA-256 against its on-disk content; and (g) the **bit-equality regression gate** verifies that re-running `scripts/01_generate_wheatley_csi.py --smoke` against the Sprint-5-tagged commit (`c8970bf5...`) produces 12 provenance.json files byte-equal to the ones written by the live Sprint 5 smoke run (`wall_clock_seconds=0.0` sentinel intact, sorted keys, trailing newline, all axes recorded). Once gates (a)–(g) pass, Wheatley-CSI v1 is frozen: the manifest gets a version tag, a release archive is written, and the manifest hash is the input to every downstream Phase 5 / Phase 7 / Phase 9 run.

## Phase 3 Sprint 8 — Multi-UE scenarios, Sprint 7 gate fix, and v1 validation

**Sprint 8 — multi-UE scenario plumbing + Sprint 7 CI gate fix + v1 validation.** ~1.5–2 days, plus overnight validation. Sprint 8 closes two blockers before freezing Wheatley-CSI v1: first, Sprint 7 gate (b) is statistically mis-specified because it compares absolute `rue_waste` between OLLA and SALAD even though vanilla SALAD can have a higher null-leg waste than OLLA under the chosen MCS-selection behavior; second, `v1.yaml` still lacks the multi-UE Tier-A scenarios needed for the 4-vehicle urban-canyon evaluation and for the non-vacuous Jain-fairness gate. The Sprint 8 correction replaces the absolute-waste comparison with an attack-induced delta comparison: for each Tier-B channel and seed, compute `delta_attack(baseline) = rue_waste(over_report, baseline) - rue_waste(null, baseline)`, then assert that the 95% paired-bootstrap CI on `delta_attack(OLLA) - delta_attack(SALAD)` has a strictly positive lower bound. This encodes the actual Sprint 1 finding: OLLA consumes the perturbed CSI report and shifts its operating point, while vanilla SALAD is structurally CSI-immune at the MCS layer.

Concretely, Sprint 8 lands seven deliverables. **D1** updates both `scripts/infra/check_dataset.py` and `tests/integration/test_offline_runner.py` so Sprint 7 gate (b) and the paired offline test use the attack-induced double-difference rather than absolute `rue_waste`. **D2** extends the dataset generator with `num_ues` and `allocator` fields on `ScenarioSpec`; `num_ues=1` preserves Sprint 7 byte-equivalence through `run_offline`, while `num_ues>1` dispatches to `run_offline_multiue`. **D3** adds allocator labels `pf` and `round_robin` as registry-backed multi-UE allocation modes while keeping the inner-controller baseline as OLLA or SALAD. **D4** adds a new `tier_a_multiue` block to `configs/sweep/v1.yaml` covering the 4-UE urban-canyon scene with PF/RR allocation and null, over-report, RI-inflate, and HARQ-tamper attacks. **D5** updates gate (e) so Jain fairness is computed from per-UE delivered bits on non-vacuous multi-UE PF/null shards. **D6** updates `preflight_v1.py` to include a dedicated multi-UE dry run. **D7** adds `scripts/infra/validate_v1.sh` as the single Phase 3 closing workflow.

### Sprint 7 gate (b) statistical fix

The gate moves from “absolute waste” to “attack-induced delta of waste, paired by seed within baseline, then differenced across baselines.”

For each Tier-B channel and each seed in `_SPRINT7_TIER_B_SEEDS = (0, 1, 2, 3, 4)`, compute four `rue_waste` values: `(null, OLLA)`, `(over_report, OLLA)`, `(null, SALAD)`, and `(over_report, SALAD)`. The two attack-induced deltas are:

```text
delta_OLLA  = rue_waste(over_report, OLLA)  - rue_waste(null, OLLA)
delta_SALAD = rue_waste(over_report, SALAD) - rue_waste(null, SALAD)
```

The gate then asserts that `delta_OLLA - delta_SALAD` has a strictly positive 95% paired-bootstrap CI lower bound on every Tier-B channel.

This is the right statistic because vanilla SALAD’s MCS layer is structurally CSI-immune, so its `delta_SALAD` should remain small in expectation regardless of the attack strength. OLLA’s offset update is asymmetric and slow-to-compensate, so its `delta_OLLA` should be positive and larger under over-reporting. The difference of deltas is therefore the empirical anchor of the SALAD-CSI-immunity finding.

The corrected gate does **not** assert anything about the absolute `rue_waste` of either baseline. SALAD’s null-leg waste being above OLLA’s null-leg waste is allowed and observed on TDL-C, TDL-D, and CDL-A; it is a property of the SALAD MCS-selection algorithm under the chosen sigmoid-BLER simulator and is unrelated to attack response.

`_paired_bootstrap_ci` remains unchanged. The Sprint 7 form fed it `[(o - s) for (o, s) in zip(olla_per_seed, salad_per_seed)]`. The Sprint 8 form feeds it `[(do - ds) for (do, ds) in zip(delta_olla_per_seed, delta_salad_per_seed)]`, where each delta is itself a paired attack-vs-null difference within a fixed `(channel, baseline, seed)` cell. The resulting CI is over the per-seed double-difference; `rng_seed=1` is preserved so the bootstrap output is byte-equal to Sprint 7 wherever the underlying samples are identical.

### Multi-UE scenario plumbing

Two optional fields are added to `ScenarioSpec`:

* `num_ues: int = 1` — per-cell UE count. `1` preserves Sprint 7 byte-equivalence; `>1` triggers the multi-UE branch.
* `allocator: str | None = None` — one of `"pf"`, `"round_robin"`, or `None`. `None` keeps the single-UE `_FullCellPRBAllocator`; named values resolve to `ProportionalFairPRBAllocator` or `RoundRobinPRBAllocator`.

In multi-UE scenarios, every UE carries the configured attack operator. This lockstep / mass-tampering convention models a coordinated attack where the entire cell’s CSI feedback is corrupted — for example, a compromised UE-side firmware update rolled out to a fleet, or an AP-/relay-side man-in-the-middle that perturbs CSI-RS-derived feedback before it reaches the gNB. Lockstep tampering is stronger and cleaner than the one-rogue-UE case because a single rogue UE can make PF fairness shifts look like opportunistic reallocation artifacts, while lockstep tampering exposes controller-level mis-adaptation across the full cell. The single-rogue-UE variant is reserved for Phase 4+ heterogeneous attack sweeps once the sweep YAML schema grows a per-UE attack axis.

For `num_ues > 1` on a Sionna RT scene preset, the runner builds one `SionnaRTSinrSource` per UE with `ue_id=i`. Sprint 5’s shared RT path-solver cache still amortizes the expensive ray-tracing call because the partition key `(scene_id, num_slots, seed, sinr_id, device)` excludes `ue_id`; the cache returns the full `[num_slots, num_ut]` SINR matrix and each per-UE source indexes its own column.

A new top-level `tier_a_multiue` block is added to `configs/sweep/v1.yaml`:

```yaml
tier_a_multiue:
  num_ues: 4
  channels: [urban_canyon_multiue]
  attacks: ["null", over_report, ri_inflate, harq_tamper]
  baselines: [olla, salad]
  allocators: [pf, round_robin]
  traffic: [urllc_low_rate_udp]
  mobility: [stationary]

seeds_tier_a_multiue: [0, 1]
```

The materializer expands this into one `ScenarioSpec` per `(channel, attack, strength, baseline, allocator, traffic, mobility, seed)` cell, stamps `num_ues=4` on every spec, and stores the named allocator separately from the inner-controller baseline. Every spec in this block has `tier="A"` and `online_eligible=False`, because RT multi-UE scenes are outside Sprint 6’s SRK-eligible CIR-translator scope.

The `baseline_id` recorded into every HDF5 record remains the inner-controller baseline (`olla` / `salad`), so gate (b) and other inner-controller-anchored gates continue to match their existing shard sets. The allocator surfaces in `scenario_tuple["allocator"]` and as a sibling `allocator_id` column on the records (`uint8`, drawn from the allocator registry: `0=none`, `1=pf`, `2=round_robin`). The `num_ues` value lands in `scenario_tuple["num_ues"]` so gate (e) can filter on it without re-reading the manifest.

### Expected v1 cardinality after Sprint 8

* Tier A single-UE, unchanged: ~1,872 scenarios.
* Tier B single-UE, unchanged: ~1,305 scenarios.
* Tier A multi-UE, new: `1 channel × 17 attack-strength entries × 2 baselines × 2 allocators × 1 traffic × 1 mobility × 2 seeds = 136 scenarios`.

Total v1 cardinality rises to ~3,313 scenarios, about a 4% increase. The 17 attack-strength entries come from the existing per-attack strength grids: `null=1`, `over_report=6`, `ri_inflate=4`, and `harq_tamper=6`.

The 4-vehicle urban-canyon RT path solver dominates the new wall-clock. With Sprint 5’s shared cache amortizing across attack, baseline, allocator, and traffic axes, the 136 multi-UE scenarios share roughly two RT partitions, one per seed. On the i9-14900K + RTX 4090 reference workstation, the multi-UE block is expected to add roughly 30–60 minutes on top of the ~7–11 hour single-UE Tier-A budget. The multi-UE block is therefore GPU-bound on the urban-canyon path solver rather than CPU-bound on the harness `step()` loop.

### Gate (e) Jain-fairness fix-up

Sprint 7 gate (e) previously selected shards whose `baseline` field matched `("pf", "proportional_fair")`. With Sprint 8’s allocator registry, multi-UE shards record their allocator as `scenario_tuple["allocator"]`, sibling to `baseline`. Gate (e) now selects multi-UE shards by:

```python
scenario_tuple.get("num_ues", 1) > 1
scenario_tuple.get("allocator") == "pf"
attack == "null"
```

The Jain index is computed from per-UE delivered bits over the run window. This selector survives the Phase 5+ extension to attacked multi-UE shards because it does not over-fit on the attack axis.

### Validation workflow: `scripts/infra/validate_v1.sh`

`validate_v1.sh` is the Phase 3 closing artifact. It runs lint first, then the smoke sweep, Tier-A dry run, multi-UE dry run, `preflight_v1.py`, the full v1 build, the seven dataset gates, and the freeze step:

```bash
# 0. Lint / format
ruff check
ruff format --check

# 1. Smoke (12 scenarios; ~30 s)
python scripts/01_generate_wheatley_csi.py --smoke

# 2. Tier-A dryrun (8 scenarios; ~5 min)
python scripts/01_generate_wheatley_csi.py +sweep=dryrun_tier_a \
    --output-root dataset/wheatley_csi/manifests/dryrun_tier_a/

# 3. Multi-UE dryrun (4 scenarios; ~10 min)
python scripts/01_generate_wheatley_csi.py +sweep=dryrun_multiue \
    --output-root dataset/wheatley_csi/manifests/dryrun_multiue/

# 4. Run preflight (chains smoke + dryrun + check_dataset gates)
python scripts/infra/preflight_v1.py

# 5. Full v1 build (~9-13 h)
python scripts/01_generate_wheatley_csi.py +sweep=v1

# 6. Acceptance gates (~5 min)
python scripts/infra/check_dataset.py \
    dataset/wheatley_csi/manifests/v1/manifest.json

# 7. Freeze
python scripts/infra/freeze_v1_release.py \
    dataset/wheatley_csi/manifests/v1/manifest.json
```

Each step exits non-zero on failure and `set -e` short-circuits the script. The lint and format gates run first so a CI run that fails style checks never burns the overnight wall-clock.

### Sprint 8 implementation files

Sprint 8 edits:

* `scripts/01_generate_wheatley_csi.py`
* `scripts/infra/check_dataset.py`
* `scripts/infra/preflight_v1.py`
* `src/harness/schema.py`
* `src/harness/sweep.py`
* `configs/sweep/v1.yaml`
* `tests/integration/test_offline_runner.py`
* `tests/integration/test_check_dataset.py`

Sprint 8 adds:

* `scripts/infra/validate_v1.sh`
* `src/metrics/fairness.py`
* `configs/sweep/dryrun_multiue.yaml`
* `configs/baselines/pf.yaml`
* `configs/baselines/round_robin.yaml`
* `configs/channels/urban_canyon_multiue.yaml`
* `tests/integration/test_multiue_scenario_dispatch.py`
* `tests/unit/test_fairness.py`
* `tests/unit/test_sweep_materializer_multiue.py`

All edited and new Python files must pass `ruff check` and `ruff format --check` cleanly before the overnight validation run.

### Sprint 8 test additions

* `tests/unit/test_fairness.py` — 12 tests for Jain index, per-UE delivered-bits aggregation, and edge cases.
* `tests/unit/test_sweep_materializer_multiue.py` — 8 tests for `num_ues` propagation, allocator stamping, deterministic ordering, and Jain scenario-id uniqueness.
* `tests/integration/test_multiue_scenario_dispatch.py` — 6 tests for single-UE byte-equivalence, multi-UE record count, per-UE attack stamping, and allocator selection.
* `tests/integration/test_offline_runner.py` — replace the failing paired-bootstrap CI tests with the attack-induced-delta CI form.
* `tests/integration/test_check_dataset.py` — update gate (b) tests to assert the attack-induced-delta form and add the non-vacuous gate (e) multi-UE test.

### What this leaves to Phase 3 close

After Sprint 8, Phase 3 closes by running `scripts/infra/validate_v1.sh`. The output is the frozen v1 release archive at:

```text
dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__<short-sha>.json
```

That release archive is the input Phase 4+ trains and evaluates against; no further harness work is required to land Phase 3.

#### What this leaves to Phase 4 and beyond

Phase 4 (RQ1 attack-impact analysis) replays the frozen Wheatley-CSI v1 traces through `scripts/02_run_attack_impact.py` and produces the BLER / outage / MCS-stability / RUE / Jain-fairness figures of the paper's Fig. 3(a, d) and the multi-UE scheduler-impact analysis. No new harness work should be required: Phase 3 now closes with `scripts/infra/validate_v1.sh`, which runs the smoke, Tier-A dry run, multi-UE dry run, full v1 sweep, acceptance gates, and freeze step before downstream phases consume the release archive. The post-smoke Tier-B 5-seed mass gives Phase 4’s RUE curves native paired-CI shading, while Sprint 8’s corrected gate (b) ensures the OLLA-vs-SALAD claim is based on attack-induced waste deltas rather than misleading absolute waste comparisons.

Phase 5 (the verifier) consumes the trace shards directly through the schema’s HDF5 reader and trains the four ablation configurations against the tampering-class labels Phase 3 produces. The multi-rank columns landed in Sprint 0 remain the features the verifier’s RI-plausibility head will read, and Sprint 8’s multi-UE Tier-A shards add the missing lockstep-tampering mass: all UEs under coordinated attack, allocator-visible fairness movement, and cell-wide resource-displacement signatures. This matters because the verifier should not only learn whether a report is inconsistent with the channel; it should also learn whether corrupted reports cause scheduler-time harm at the cell level.

Phase 7 (PPO) uses the same shards as offline replay buffers and uses the verifier checkpoint from Phase 5 to score reported CSI online. The multi-UE / scene-aware Tier-A scenarios are now first-class Phase 7 inputs rather than future work: they are where PPO’s reward landscape becomes interesting because the controller must trade BLER, MCS stability, RUE waste, Jain fairness, and bounded action under coordinated multi-UE tampering. Phase 9 (SRK online) remains restricted to the Tier-B subset by manifest lookup, runs the CIR translator on each scenario’s exported CIR using Sprint 6’s batch-aware path, and replays one or two SRK-eligible scenarios against the live SRK gNB. Sprint 8 does not expand SRK eligibility; it makes the offline v1 dataset complete without pretending SRK can support the full multi-UE / RT-scene envelope.

The highest-leverage Phase 3 design decisions are now: (1) the **tiered offline / SRK-eligible split** — committing to MU-MIMO / scene-aware / multi-UE offline rather than artificially throttling to SRK’s SISO single-UE envelope, which unlocks the verifier’s RI-plausibility ablation and the PPO actor’s rank-bounded action space; (2) **HARQ tampering as a first-class attack class** — committing to evaluate the displaced threat surface that the SALAD-immunity finding from Phase 2 surfaces; (3) **CI-based acceptance gates** — tightening RUE and directional-signature claims from point estimates to paired-bootstrap-CI form; and (4) **Sprint 8’s attack-induced-delta correction and multi-UE closure** — replacing the flawed absolute `rue_waste` comparison with the statistic the claim actually needs, while adding the 4-UE urban-canyon PF/RR scenarios that make the Jain-fairness gate non-vacuous. This last change is visible to Phase 4 / 5 / 7 because downstream phases now consume a v1 archive with real multi-UE scheduler-displacement traces, not just single-UE attack-response traces.
