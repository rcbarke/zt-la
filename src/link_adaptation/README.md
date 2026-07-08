# `src/link_adaptation/`

Stage 4 of the harness — the scheduler control loop (paper §II, §V). Three link-adaptation baselines wired behind a common `LinkAdapter` Protocol so the offline runner can swap them at scenario-resolution time without code change. The package ships ILLA (inner-loop), OLLA (outer-loop, slow-to-compensate), vanilla SALAD (CQI-agnostic, structurally CSI-immune at the MCS layer), and SALAD-CQI (the `γ_rep + γ̃` variant per Wiesmayr et al. 2025 §III-A Remark, adaptively robust to constant report bias). Phase 4 Sprint 9.2 added the four-stage scheduler layer (`rank_selector.py`, `codebook.py`, `precoder.py`, plus `compute_per_layer_sinr_db` in `bler_curves.py`) that converts attacker-perturbed RI/PMI reports into scheduled rank, precoder mismatch, and per-layer SINR. Phase 7 Sprint 7.5 shipped the §IV defensive controllers behind the same Protocol: `hard_guard.py::HardGuardLinkAdapter` here, and `BoundedZTLAAdapter` in `src/ppo_zt_la/policy_runtime.py`.

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `__init__.py` | 141 | ✅ | Defines the `LinkAdapter` Protocol with the canonical `select_mcs(...)` signature plus the HARQ-feedback sentinels `MISSING_HARQ = -1`, `NACK = 0`, `ACK = 1` (Sionna SYS convention; SALAD's native `is_nack` is the inversion of the {NACK, ACK} pair and the SALAD adapter handles the conversion at its boundary) |
| `bler_curves.py` | 470 | ✅ | SALAD sigmoid-fit BLER table loader (reads `third_party/salad/data/bler_table_sigmoid_fit.csv` via `ctl._third_party.salad_root()`) plus Sionna's BLER tables. Provides the `f(SINR_dB, MCS) -> BLER` model that drives ILLA, OLLA, and SALAD's predicted-BLER consistency check. Phase 4 Sprint 9.2 adds `compute_per_layer_sinr_db` (Stage 4c — splits a total SINR across scheduled layers and applies the rank-overflow penalty) |
| `inner_loop.py` | 253 | ✅ | `ILLALinkAdapter` — thin facade over `sionna.sys.InnerLoopLinkAdaptation`. Selects the most spectrally efficient MCS whose predicted BLER does not exceed a target τ. Reference baseline; assumes perfectly honest CSI |
| `olla.py` | 303 | ✅ | `OLLALinkAdapter` — thin facade over `sionna.sys.OuterLoopLinkAdaptation`. Maintains an additive SINR offset Δ_t with asymmetric `Δ_up / Δ_down = (1−τ)/τ` for `bler_target=0.1`. Slow-to-compensate report-consuming controller; the worst-case CSI-tampering victim in scope |
| `salad.py` | 857 | ✅ | Three SALAD variants. `SALADLinkAdapter` — vanilla CQI-agnostic SALAD (HARQ + predicted-BLER only; the structurally CSI-immune mode). `SALADCQILinkAdapter` — `γ_rep + γ̃` student-gradient variant that consumes the report (the realistic TDD-with-CSI-RS deployment per Wiesmayr et al. 2025 Fig. 4b). `SALADOLLAAdapter` — the SALAD-OLLA hybrid included for completeness against the SALAD upstream paper |
| `rank_selector.py` | 188 | ✅ | Stage 4a (Phase 4 Sprint 9.2). `select_transmission_rank` consumes the attacker-perturbed reported RI under one of three rank-selection policies (`ignore_report`, `trust`, `clip_to_true`) and emits `scheduled_rank` |
| `codebook.py` | 428 | ✅ | Stage 4b-codebook (Phase 4 Sprint 9.2). Standalone 3GPP TS 38.214 §5.2.2.2.1 Type-I single-panel codebook used by the precoder-mismatch model |
| `precoder.py` | 233 | ✅ | Stage 4b-mismatch (Phase 4 Sprint 9.2). `compute_precoder_mismatch_db` computes the per-layer SINR penalty when the reported PMI differs from the channel-preferred PMI |
| `hard_guard.py` | 360 | ✅ | `HardGuardLinkAdapter` (Sprint 7.5) — the §IV.5.1 verifier-gated quarantine controller: on `z_t ≥ θ_trust`, clamp to the most conservative MCS/rank; nominal passthrough otherwise. Entered Phase 8 as the ablation floor and exited as a **first-class rung of the hybrid ladder** — the non-dominated defended controller in 36 of 78 stratified cells, including every frequency-selective fading × dynamic-attack stratum (worst-cell BLER 0.256). Realizes `BASELINE_REGISTRY` slot 2. Tests: `tests/unit/test_hard_guard.py` |

## The `LinkAdapter` Protocol

The harness's swap-friendly control loop rests on this contract. Every adapter implements:

```python
def select_mcs(
    self,
    *,
    num_allocated_re: int | torch.Tensor,
    sinr_eff_db_reported: float | torch.Tensor | None,
    harq_feedback: int | torch.Tensor,
    mcs_table_index: int = 1,
    mcs_category: int = 0,
    rank: int = 1,
) -> torch.Tensor:  # int32 MCS index
    ...
```

* `sinr_eff_db_reported` — effective SINR in **dB**. `None` means "re-use the last known value", which OLLA and SALAD support natively and which ILLA flags as an error (ILLA needs a fresh SINR every slot).
* `harq_feedback` — the Sionna sentinels above. The SALAD adapter inverts the `{NACK, ACK}` half at its boundary because SALAD's native `is_nack` flag flips the polarity; the missing-HARQ sentinel has no SALAD equivalent and is dropped at that boundary.
* `rank` — added in Sprint 3 for the multi-UE / multi-rank runner. Default `1` keeps the Phase 2 single-layer SISO contract bit-identical. Adapters that ignore rank still accept the kwarg for protocol uniformity.

The harness owns slot timing, attack injection, trace recording, and rank/PRB allocation. Adapters own MCS selection only. This separation is what lets Sprint 8's multi-UE runner reuse the single-UE adapters without modification — the multi-UE `step()` simply calls each UE's adapter with that UE's resolved `(num_allocated_re, sinr_eff_db_reported, harq_feedback)` tuple.

## Lazy heavy imports

This module does not import `torch`, Sionna, or SALAD at load time. The adapters perform those imports lazily inside `select_mcs(...)` and the SALAD lazy-injection happens through `ctl._third_party.import_salad()`. Result: `import link_adaptation` is cheap on CPU-only sandboxes that lack the heavy dependencies, and the tests in `tests/unit/test_link_adaptation.py` can run without a Sionna-RT-capable GPU.

## Registry IDs

The integer IDs that populate `WheatleyCSIRecord.baseline_id` are canonical at `src/harness/schema.py::BASELINE_REGISTRY`:

```
{0: olla, 1: salad, 2: hard_guard_olla, 3: ppo_zt_la,
 4: salad_cqi, 5: pf, 6: round_robin}
```

Slots 5 (PF) and 6 (RR) are nominal entries because the per-record `baseline_id` records the inner controller (OLLA / SALAD / SALAD-CQI), while a sibling `allocator_id` records PF / RR through `ALLOCATOR_REGISTRY = {0: none, 1: pf, 2: round_robin}`. Slots 2 (`hard_guard_olla`) and 3 (`ppo_zt_la`) are realized by the Phase-7 defensive controllers (`hard_guard.py` here; `src/ppo_zt_la/policy_runtime.py`).

## Empirical anchor

The Sprint 8 paired-bootstrap gate (b) in `scripts/infra/check_dataset.py` operationalizes the structural difference between OLLA, vanilla SALAD, and SALAD-CQI as a directional CSI signature: under `over_report` on every Tier-B channel, `Δ_OLLA − Δ_SALAD > 0` with strictly positive 95%-CI lower bound, where `Δ = rue_waste(over_report) − rue_waste(null)` for that baseline. This is the empirical demonstration that vanilla SALAD's MCS-immunity holds in practice and not just in the abstract — and the input to every downstream RQ1 figure. See `docs/figures/la_controller_split.svg` for the full three-way comparison.

Owners: Ryan Barker (`@rcbarke`) primary; Tolunay Seyfi (`@tseyfi`), Alireza Ebrahimi Dorcheh (`@alirezalab134`) secondary.
