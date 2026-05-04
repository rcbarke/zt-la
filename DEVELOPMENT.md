# Development Strategy
We will separate this project into the following modular phases, which are mapped in `./scripts`:

1. Environment Setup (Completed)
2. Sionna + Sionna RT Adversarial CSI pipeline development (ILLA, OLLA, SALAD, and all offline channel models) (in progress)
3. Wheatley-CSI Dataset Generation
4. Attack Success Rate Analysis
5. Zero-Trust CSI Verifier AD Training
6. Zero-Trust CSI Verifier AD Evaluation (Offline)
7. PPO-ZT-LA Training
8. PPO-ZT-LA Evalution (Offline)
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

The Sionna SYS-meets-RT tutorial's `step()` function is almost the loop we need, but it deliberately cheats by feeding the *true* effective SINR back to OLLA (`sinr_eff_feedback = torch.where(num_allocated_re > 0, sinr_eff_true, 0)`). That is exactly the line where the paper's `x_t` collapses into `x̂_t`. Our Phase 2 harness breaks that line apart:The diagram below shows how the Phase 2 harness extends the stock SYS+RT loop with the paper's state separation, the attack injection point, and the trace recorder that Phase 3 will consume.## Module-by-module file plan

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

#### What this leaves to Phase 3 and beyond

Phase 3 only needs to drive `scripts/01_generate_wheatley_csi.py` over the full Hydra sweep — the harness, attacks, traces, and metrics will all already exist. The verifier (Phase 5) and PPO controller (Phase 7) consume Wheatley-CSI traces, so Phase 2 freezing the trace schema is one of the highest-leverage decisions in the project; I'd put extra eyes on `WheatleyCSIRecord` before writing it. SRK integration (Phase 9) reuses the same `LinkAdapter.select_mcs` interface and the same `AttackOperator.apply` contract — Phase 2's scheduler-input-injection abstraction is intentionally identical to what the SRK MAC injector hook will plug into, so we can validate online behavior against offline traces without rewriting the controllers.

Want me to kick off Sprint 0 (BLER tables + SALAD vendoring + extended sanity check) so we have something concrete to iterate against, or would you prefer to refine the trace schema and the `LinkAdapter` interface contract first since those decisions ripple furthest?
