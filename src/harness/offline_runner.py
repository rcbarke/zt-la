"""Offline link-adaptation harness (Phase 2 Sprint 5).

This module is the centerpiece of Phase 2. It implements the
:func:`run_offline` orchestration and the per-slot :func:`step`
function that drives the closed-loop simulation:

1. Channel-grounded SINR ``x_t`` from a pluggable :class:`SinrSource`.
2. Honest CSI report from the UE-side reporter
   (:class:`feedback.csi_report.HonestCSIReport`).
3. Attack injection through an :class:`attacks.AttackInjector`.
4. MCS selection by a :class:`link_adaptation.LinkAdapter`.
5. BLER outcome at the **true** SINR for the chosen MCS, via the
   SALAD sigmoid model (:func:`link_adaptation.bler_curves.salad_bler_db`).
6. HARQ outcome sampled from the BLER (Bernoulli).
7. RUE-relevant fields computed from a :class:`SchedulingConfig`.
8. URLLC packet presence / deadline outcome from a
   :class:`UrllcPacketSchedule`.
9. Trace recorder appends a :class:`harness.schema.WheatleyCSIRecord`
   for the slot.

State separation is enforced by passing the **honest** SINR to the
reporter and the **attacked** reconstructed SINR to the controller.
The runner never feeds the true SINR straight into the controller;
that would collapse ``x_t`` into ``x_hat_t``, which is the
SYS-meets-RT tutorial behavior the paper explicitly breaks (see
Sec. III.A).

Why a SinrSource abstraction
----------------------------
Sprint 1 produces channel frequency response (CFR) tensors via
Sionna PHY / Sionna RT. Sprint 5 does not yet wire the full PHY
abstraction (compute_effective_sinr) into the runner because (a)
that is a Sprint 5+ / Phase 3 concern that requires a working
Sionna SYS install, and (b) the smoke test deliberately uses
analytically tractable SINR profiles so the directional RUE
signatures are visible in a small slot count. The abstraction
isolates "what produces ``x_t``" from "what consumes ``x_t``", so
swapping in a CFR-driven source later does not require reshaping
the runner.

References
----------
* SYS-meets-RT tutorial (``tutorials/sys/SYS_Meets_RT.ipynb``) for
  the per-slot ``step()`` flow we adapt here.
* ``docs/architecture.md`` Sec. 3 -- the control loop diagram.
* ``DEVELOPMENT.md`` Sprint 5 -- the deliverables this module
  closes out.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from attacks.base import AttackContext
from harness.schema import (
    ATTACK_LABEL_REGISTRY,
    BASELINE_REGISTRY,
    CHANNEL_REGISTRY,
    WheatleyCSIRecord,
)

if TYPE_CHECKING:  # pragma: no cover
    from attacks.injector import AttackInjector
    from feedback.csi_report import HonestCSIReport
    from link_adaptation import LinkAdapter

__all__ = [
    "ConstantSinrSource",
    "OfflineRunResult",
    "PeriodicUrllcSchedule",
    "SchedulingConfig",
    "SinrSource",
    "StochasticSinrSource",
    "UrllcPacketSchedule",
    "run_offline",
    "step",
]


# ---------------------------------------------------------------------------
# SINR source -- replaces "compute_effective_sinr(h_freq)" in Sprint 5
# ---------------------------------------------------------------------------


@runtime_checkable
class SinrSource(Protocol):
    """Per-slot true effective SINR ``x_t``.

    Sprint 5 supplies analytic sources keyed by a channel name. A
    Sprint 6+ PHY-driven source can be slotted in by exposing the
    same single-method contract.
    """

    def sinr_db(self, t: int) -> float:
        """Return the true effective SINR (dB) at slot ``t``."""

    def reset(self, seed: int | None = None) -> None:
        """Re-pin the source's RNG to ``seed`` so paired-experiment
        legs share the same trajectory.
        """


@dataclass
class ConstantSinrSource:
    """Constant SINR profile -- the AWGN baseline.

    All slots return the same ``sinr_db_const``. ``reset`` is a
    no-op (no RNG to pin). Useful for the Boccuzzi RUE regression
    check and as the AWGN entry of the smoke test's channel sweep.
    """

    sinr_db_const: float = 12.0

    def sinr_db(self, t: int) -> float:
        del t
        return float(self.sinr_db_const)

    def reset(self, seed: int | None = None) -> None:
        del seed


@dataclass
class StochasticSinrSource:
    """Gaussian-fading SINR around a mean (dB).

    Sprint 5 surrogate for TDL-C, TDL-D, and CDL-A. The mean
    offsets encode the LoS/non-LoS distinction (TDL-D > TDL-C in
    mean SINR typically); the std encodes mobility-driven fading.
    Phase 3+ replaces this with Sionna PHY CFR ->
    compute_effective_sinr.

    Parameters
    ----------
    mean_db
        Long-term mean of the SINR trajectory (dB).
    std_db
        Per-slot Gaussian standard deviation (dB). ``0`` reduces to
        :class:`ConstantSinrSource`.
    seed
        RNG seed. ``None`` is non-deterministic and only useful for
        interactive debugging.
    """

    mean_db: float
    std_db: float = 1.0
    seed: int | None = None
    _rng: np.random.Generator = field(init=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._rng = (
            np.random.default_rng(self.seed) if self.seed is not None else np.random.default_rng()
        )

    def sinr_db(self, t: int) -> float:
        del t
        return float(self.mean_db + self.std_db * float(self._rng.standard_normal()))

    def reset(self, seed: int | None = None) -> None:
        # Rebind the RNG so paired legs share the same fading
        # realization. Falling back to the source's constructor
        # seed when no override is given keeps single-leg replays
        # deterministic.
        effective = seed if seed is not None else self.seed
        self._rng = (
            np.random.default_rng(effective) if effective is not None else np.random.default_rng()
        )


# ---------------------------------------------------------------------------
# Scheduling config -- the RUE Eq. 5 constants and TDD pattern
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchedulingConfig:
    """Per-cell scheduling and TDD constants.

    The runner stamps these into every record's
    ``num_prb`` / ``num_data_symbols`` / ``is_dl_slot`` fields so
    :mod:`metrics.rue` can compute Eq. 5 directly without
    consulting an external context.

    Attributes
    ----------
    num_prb
        Per-slot scheduled PRBs. The smoke test pins this at
        ``num_prb_max`` (full allocation) so the directional RUE
        signatures depend purely on MCS / decode outcomes.
    num_prb_max
        ``N_PRB^max`` -- the carrier's maximum PRB count.
    num_data_symbols
        ``N_data,t`` -- PDSCH data symbols per DL slot. ``11`` in
        Boccuzzi's example (2 DMRS + 1 PDCCH overhead -> 11/14).
    num_sym
        OFDM symbols per slot. Always ``14`` for normal CP.
    tdd_pattern
        Tuple of ``"D"`` / ``"U"`` / ``"S"`` (downlink, uplink,
        special) labels, one per slot in the period. The smoke
        test uses Boccuzzi's 28/40 DL configuration.
    eta_BW, eta_CP
        Carrier overhead constants. Logged into ``run_metadata``;
        forwarded to :class:`metrics.rue.RUEParams` by post-run
        analysis.
    mcs_table_index
        TS 38.214 MCS table identifier used by the controller.
        Forwarded to :func:`harness.mcs_tables.mcs_to_code_rate`.
    """

    num_prb: int = 273
    num_prb_max: int = 273
    num_data_symbols: int = 11
    num_sym: int = 14
    tdd_pattern: tuple[str, ...] = ("D",) * 28 + ("S",) + ("U",) * 11
    eta_BW: float = 0.982
    eta_CP: float = 0.933
    mcs_table_index: int = 1

    def is_dl_slot(self, t: int) -> bool:
        """Whether slot ``t`` is a downlink slot under the TDD
        pattern. Matches Boccuzzi's example when the default
        pattern is left in place.
        """
        if not self.tdd_pattern:
            return True
        period = len(self.tdd_pattern)
        return self.tdd_pattern[t % period] == "D"


# ---------------------------------------------------------------------------
# URLLC packet schedule
# ---------------------------------------------------------------------------


@runtime_checkable
class UrllcPacketSchedule(Protocol):
    """Per-slot URLLC packet presence indicator.

    Sprint 5 ships :class:`PeriodicUrllcSchedule` (fires every
    ``period`` slots starting at offset ``0``). Phase 3+ swaps in
    Poisson / on-off models without changing the runner.
    """

    def packet_present(self, t: int) -> bool:
        """Return ``True`` iff a URLLC deadline-bound packet is
        scheduled at slot ``t``.
        """


@dataclass(frozen=True)
class PeriodicUrllcSchedule:
    """URLLC packet present every ``period`` slots.

    Models the low-rate UDP URLLC profile that ``srk_notes.md`` Sec.
    4.3 says is the only viable online URLLC traffic shape. With
    ``period=1`` every DL slot carries a URLLC packet; with
    ``period=10`` only one slot in ten does.
    """

    period: int = 5
    offset: int = 0

    def packet_present(self, t: int) -> bool:
        if int(self.period) < 1:
            return False
        return ((int(t) - int(self.offset)) % int(self.period)) == 0


# ---------------------------------------------------------------------------
# Run result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OfflineRunResult:
    """Output of :func:`run_offline` -- the per-slot trace plus
    light run-level metadata.

    The trace is the source of truth for every metric; the
    metadata block is a debugging aid (it lets callers reconstruct
    the run config from the output without re-reading their own
    YAML).
    """

    records: list[WheatleyCSIRecord]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# step() -- the per-slot kernel
# ---------------------------------------------------------------------------


@dataclass
class _SlotState:
    """Mutable per-run state threaded through every :func:`step`.

    Lives inside the runner; not part of the public API. Captures
    everything that has to persist across slots: the prior
    ``harq_feedback``, the running last-seen MCS for the trace
    recorder, etc.

    Phase 3 Sprint 1 extends the carryover with
    ``last_harq_tampered``, the ground-truth label for whether the
    feedback the controller is about to consume in this slot was
    perturbed by :class:`attacks.harq_tamper.HARQTamperAttack` in
    the previous slot's apply_harq call.
    """

    last_harq_feedback: int = -1
    last_mcs: int = 0
    last_harq_tampered: bool = False


def step(
    *,
    t: int,
    sinr_source: SinrSource,
    injector: AttackInjector,
    controller: LinkAdapter,
    sched_cfg: SchedulingConfig,
    urllc_schedule: UrllcPacketSchedule,
    state: _SlotState,
    harq_rng: np.random.Generator,
    sigmoid_params: Any,
    seed: int,
    channel_id: int,
    baseline_id: int,
    attack_label_id: int,
) -> WheatleyCSIRecord:
    """One per-slot iteration of the Closing the Loop control flow.

    The function is intentionally chunky in its argument list so
    every input is explicit and unit-testable. The runner builds
    up the keyword bundle once and passes it through; tests can
    construct a single-slot scenario directly.

    Returns
    -------
    WheatleyCSIRecord
        The slot's row, ready for the trace recorder. The runner
        also mutates ``state.last_harq_feedback`` and
        ``state.last_mcs`` so the next call sees the correct
        carryover.
    """
    # Local imports keep this module loadable on hosts without the
    # Sionna/SALAD/torch stack -- the importorskip-guarded callers
    # provide the heavy objects.
    from harness.mcs_tables import mcs_to_code_rate
    from link_adaptation.bler_curves import salad_bler_db

    # ---- Stage 1: channel-grounded SINR x_t -------------------------
    sinr_true_db = float(sinr_source.sinr_db(int(t)))

    # ---- Stages 2-3: honest report + (possibly attacked) report -----
    # InjectionResult holds both legs of the report so the trace
    # recorder can pin the residual the verifier learns to detect.
    injection = injector(sinr_eff_db=sinr_true_db, t=int(t))
    honest = injection.honest
    attacked = injection.attacked

    # ---- Stage 4: controller selects MCS from the attacked SINR -----
    is_dl = sched_cfg.is_dl_slot(int(t))
    num_re = int(sched_cfg.num_prb) * int(sched_cfg.num_data_symbols) if is_dl else 0

    mcs_tensor = controller.select_mcs(
        num_allocated_re=num_re,
        sinr_eff_db_reported=attacked.sinr_reconstructed_db,
        harq_feedback=state.last_harq_feedback,
        mcs_table_index=int(sched_cfg.mcs_table_index),
        mcs_category=0,
    )

    # The Sionna OLLA / SALAD adapters return a tensor; we want a
    # plain Python int here for the schema. ``hasattr()`` avoids an
    # explicit torch import.
    if hasattr(mcs_tensor, "item"):
        # Single-UE tensor (zero- or one-dimensional).
        try:
            mcs_int = int(mcs_tensor.item())
        except Exception:
            # Multi-element tensor (Sprint 5 should not hit this).
            mcs_int = int(np.asarray(mcs_tensor).flatten()[0])
    else:
        mcs_int = int(mcs_tensor)

    # ---- Stage 5: BLER outcome at TRUE SINR for chosen MCS ----------
    # SALAD's sigmoid table is indexed in a row-relative way; clip
    # MCS to the table's [mcs_min, mcs_max] before lookup. Reserved
    # MCS values (28-31) are also clipped here.
    mcs_clipped = max(
        int(sigmoid_params.mcs_min),
        min(int(sigmoid_params.mcs_max), int(mcs_int)),
    )
    bler_predicted = float(np.asarray(salad_bler_db(sinr_true_db, sigmoid_params, mcs=mcs_clipped)))

    # ---- Stage 6: HARQ outcome (Bernoulli on BLER) ------------------
    # Only scheduled DL slots produce a meaningful HARQ outcome. On
    # non-DL or unscheduled slots we mark decoded=True (the slot
    # was vacuously not in error) and carry MISSING_HARQ forward.
    if is_dl and num_re > 0:
        decoded = bool(float(harq_rng.random()) >= bler_predicted)
        next_harq_pre_tamper = 1 if decoded else 0
    else:
        decoded = True
        next_harq_pre_tamper = -1

    # ---- Stage 6b: HARQ tampering (Phase 3 Sprint 1) ----------------
    # The attack operator's apply_harq() perturbs the post-decode
    # feedback BEFORE the controller sees it next slot. CSI-only
    # operators inherit the pass-through default, so this call is a
    # zero-cost no-op for them. Only :class:`HARQTamperAttack` (and
    # the :class:`CompositeAttack` chains that wrap it) actually
    # flip. The is_tampered flag is the ground-truth label that the
    # verifier in Phase 5 supervises against.
    harq_tamper_result = injector.attack.apply_harq(
        decoded=decoded,
        harq_feedback=int(next_harq_pre_tamper),
        context=AttackContext(t=int(t)),
    )
    next_harq = int(harq_tamper_result.harq_feedback)
    next_harq_tampered = bool(harq_tamper_result.is_tampered)

    # ---- Stage 7: RUE-relevant fields --------------------------------
    code_rate = mcs_to_code_rate(
        mcs_clipped,
        mcs_table_index=int(sched_cfg.mcs_table_index),
    )

    # ---- Stage 8: URLLC packet + deadline outcome -------------------
    urllc_present = bool(urllc_schedule.packet_present(int(t)))
    # In Sprint 5 a packet meets its deadline iff the slot decoded
    # successfully on the first attempt (no HARQ retries modeled).
    urllc_met = bool(decoded) if urllc_present else False

    # ---- Stage 9: OLLA / SALAD telemetry for the trace --------------
    olla_offset_db = _safe_olla_offset(controller)
    salad_sinr_db = _safe_salad_estimate(controller)

    record = WheatleyCSIRecord(
        slot_idx=int(t),
        seed=int(seed),
        channel_id=int(channel_id),
        baseline_id=int(baseline_id),
        attack_label_id=int(attack_label_id),
        is_attacked=bool(injection.is_attacked),
        sinr_true_db=float(sinr_true_db),
        sinr_measured_db_honest=float(honest.sinr_measured_db),
        cqi_honest=int(honest.cqi),
        sinr_reconstructed_db_honest=float(honest.sinr_reconstructed_db),
        spectral_efficiency_honest=float(honest.spectral_efficiency),
        cqi_attacked=int(attacked.cqi),
        sinr_reconstructed_db_attacked=float(attacked.sinr_reconstructed_db),
        spectral_efficiency_attacked=float(attacked.spectral_efficiency),
        harq_feedback=int(state.last_harq_feedback),
        bler_predicted=float(bler_predicted),
        decoded=bool(decoded),
        mcs=int(mcs_int),
        rank=1,
        num_allocated_re=int(num_re),
        num_prb=int(sched_cfg.num_prb if is_dl else 0),
        num_data_symbols=int(sched_cfg.num_data_symbols if is_dl else 0),
        code_rate=float(code_rate if is_dl else 0.0),
        is_dl_slot=bool(is_dl),
        olla_offset_db=float(olla_offset_db),
        salad_sinr_estimate_db=float(salad_sinr_db),
        urllc_packet_present=bool(urllc_present),
        urllc_deadline_met=bool(urllc_met),
        # Phase 3 Sprint 1 schema extensions ---------------------
        # ri / pmi columns: honest-vs-attacked split as produced by
        # the Sprint 1 RI / PMI tampering operators. CSI-only Phase 2
        # operators (over_report, under_report, oscillatory,
        # targeted_tail) leave these field-equal to the honest
        # values via :func:`attacks.base.shift_report_by_db` which
        # explicitly preserves ri / pmi.
        ri_honest=int(honest.ri),
        ri_attacked=int(attacked.ri),
        pmi_honest=int(honest.pmi),
        pmi_attacked=int(attacked.pmi),
        # harq_tampered: reflects the tamper outcome on the feedback
        # the controller consumed THIS slot, i.e. the prior slot's
        # apply_harq result that propagated through state. CSI-only
        # operators inherit the pass-through default and leave this
        # False every slot.
        harq_tampered=bool(state.last_harq_tampered),
        # is_dl_layer_count: actual rank used for transmission. In
        # the Sprint 1 single-rank harness this collapses to 1 on a
        # scheduled DL slot and 0 otherwise. Sprint 3's multi-rank
        # runner will lift this to the controller-selected rank.
        is_dl_layer_count=1 if (is_dl and num_re > 0) else 0,
    )

    # Carry forward state for the next slot. Phase 3 Sprint 1 also
    # carries the harq-tampered flag so the next slot's record
    # accurately labels what was done to the feedback the next
    # controller call will consume.
    state.last_harq_feedback = int(next_harq)
    state.last_harq_tampered = bool(next_harq_tampered)
    state.last_mcs = int(mcs_int)

    return record


# ---------------------------------------------------------------------------
# run_offline -- the public entry point
# ---------------------------------------------------------------------------


def run_offline(
    *,
    n_slots: int,
    sinr_source: SinrSource,
    reporter: HonestCSIReport,
    attack: Any,  # attacks.AttackOperator -- typed loosely to avoid import
    controller: LinkAdapter,
    sigmoid_params: Any,
    sched_cfg: SchedulingConfig,
    urllc_schedule: UrllcPacketSchedule,
    seed: int,
    channel_id: int,
    baseline_id: int,
    attack_label_id: int,
    extra_metadata: dict[str, Any] | None = None,
) -> OfflineRunResult:
    """Run the offline harness for ``n_slots`` and return a trace.

    Parameters
    ----------
    n_slots
        Number of slots to simulate. Must be >= 1.
    sinr_source
        Channel-grounded SINR producer. Pre-pinned to ``seed`` by
        :func:`run_offline` (so paired legs replay identically).
    reporter
        UE-side honest reporter. Reset to ``seed`` here.
    attack
        :class:`attacks.AttackOperator`. ``NullAttack()`` for the
        control leg of a paired experiment.
    controller
        Link-adaptation controller. Reset where applicable.
    sigmoid_params
        SALAD sigmoid params used as the BLER outcome model.
    sched_cfg
        :class:`SchedulingConfig`.
    urllc_schedule
        :class:`UrllcPacketSchedule`.
    seed
        Run seed -- threaded through every RNG (SINR source,
        reporter, HARQ Bernoulli draws). Same seed in two paired
        legs guarantees the only divergence is the attack.
    channel_id, baseline_id, attack_label_id
        Integer IDs from :data:`harness.schema.CHANNEL_REGISTRY` /
        :data:`BASELINE_REGISTRY` / :data:`ATTACK_LABEL_REGISTRY`.
    extra_metadata
        Free-form dict added to ``OfflineRunResult.metadata``.

    Returns
    -------
    OfflineRunResult
        The per-slot trace plus light run-level metadata.
    """
    # Local imports keep top-level light.
    from attacks.injector import AttackInjector

    if int(n_slots) < 1:
        raise ValueError(f"n_slots must be >= 1, got {n_slots}")

    # Pin every RNG to the run seed so paired legs replay identically.
    sinr_source.reset(int(seed))
    reporter.reset_rng(int(seed))
    if hasattr(controller, "reset"):
        # OLLA exposes reset(); SALAD does not (it is reset by
        # constructing a fresh adapter). The runner is permissive:
        # some adapters' reset() requires args we do not have here,
        # so we silently skip those.
        with contextlib.suppress(TypeError):
            controller.reset()
    harq_rng = np.random.default_rng(int(seed))

    injector = AttackInjector(reporter, attack)
    state = _SlotState()
    records: list[WheatleyCSIRecord] = []

    for t in range(int(n_slots)):
        record = step(
            t=t,
            sinr_source=sinr_source,
            injector=injector,
            controller=controller,
            sched_cfg=sched_cfg,
            urllc_schedule=urllc_schedule,
            state=state,
            harq_rng=harq_rng,
            sigmoid_params=sigmoid_params,
            seed=int(seed),
            channel_id=int(channel_id),
            baseline_id=int(baseline_id),
            attack_label_id=int(attack_label_id),
        )
        records.append(record)

    metadata: dict[str, Any] = {
        "n_slots": int(n_slots),
        "seed": int(seed),
        "channel_id": int(channel_id),
        "channel_name": CHANNEL_REGISTRY.get(int(channel_id), "unknown"),
        "baseline_id": int(baseline_id),
        "baseline_name": BASELINE_REGISTRY.get(int(baseline_id), "unknown"),
        "attack_label_id": int(attack_label_id),
        "attack_label_name": ATTACK_LABEL_REGISTRY.get(int(attack_label_id), "unknown"),
        "attack_label_string": str(getattr(attack, "attack_label", "unknown")),
        "sched_cfg": {
            "num_prb": int(sched_cfg.num_prb),
            "num_prb_max": int(sched_cfg.num_prb_max),
            "num_data_symbols": int(sched_cfg.num_data_symbols),
            "num_sym": int(sched_cfg.num_sym),
            "eta_BW": float(sched_cfg.eta_BW),
            "eta_CP": float(sched_cfg.eta_CP),
            "mcs_table_index": int(sched_cfg.mcs_table_index),
            "tdd_pattern_period": len(sched_cfg.tdd_pattern),
        },
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return OfflineRunResult(records=records, metadata=metadata)


# ---------------------------------------------------------------------------
# Internal helpers -- defensive controller-state probes
# ---------------------------------------------------------------------------


def _safe_olla_offset(controller: object) -> float:
    """Read ``controller.offset`` if present, else 0.0.

    OLLA exposes ``offset`` as a torch tensor; SALAD does not have
    this attribute. The runner pins NaN-equivalent ``0.0`` on
    non-OLLA baselines per the schema field doc.
    """
    if not hasattr(controller, "offset"):
        return 0.0
    val = controller.offset
    if hasattr(val, "item"):
        try:
            return float(val.item())
        except Exception:
            return float(np.asarray(val).flatten()[0])
    return float(val)


def _safe_salad_estimate(controller: object) -> float:
    """Read ``controller.sinr_estimate_db`` if present, else 0.0.

    SALAD exposes the student SINR estimate; OLLA does not. ``0.0``
    is the schema-defined sentinel for "this baseline does not
    maintain this state".
    """
    if not hasattr(controller, "sinr_estimate_db"):
        return 0.0
    val = controller.sinr_estimate_db
    if hasattr(val, "item"):
        try:
            return float(val.item())
        except Exception:
            return float(np.asarray(val).flatten()[0])
    return float(val)
