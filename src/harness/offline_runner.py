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
    FCH_FIELDS,
    FCH_SENTINELS,
    RANK_SELECTION_POLICY_REGISTRY,
    WheatleyCSIRecord,
)
from link_adaptation.rank_selector import (
    select_transmission_rank,
)

if TYPE_CHECKING:  # pragma: no cover
    from attacks.injector import AttackInjector
    from feedback.csi_report import HonestCSIReport
    from link_adaptation import LinkAdapter

__all__ = [
    "Channel",
    "ConstantSinrSource",
    "OfflineRunResult",
    "PRBAllocator",
    "PeriodicUrllcSchedule",
    "ProportionalFairPRBAllocator",
    "RoundRobinPRBAllocator",
    "SchedulingConfig",
    "SharedCIRChannel",
    "SinrSource",
    "StochasticSinrSource",
    "UEContext",
    "UrllcPacketSchedule",
    "run_offline",
    "run_offline_multiue",
    "step",
]


# ---------------------------------------------------------------------------
# SINR source -- replaces "compute_effective_sinr(h_freq)" in Sprint 5
# ---------------------------------------------------------------------------


#: Sprint R0.2 -- the flat-channel/analytic sentinel f_ch block in
#: ``FCH_FIELDS`` order, built once from the schema-owned sentinel
#: catalog so the runner and the schema cannot drift. Analytic
#: surrogate sources have no CFR tensor to compute a real block from;
#: they return a copy of this vector so every ``source_family`` --
#: including ``analytic`` -- satisfies the extended
#: :class:`SinrSource` protocol with a well-defined block.
_FCH_SENTINEL_BLOCK: np.ndarray = np.asarray(
    [float(FCH_SENTINELS[name]) for name in FCH_FIELDS], dtype=np.float64
)


def _fch_sentinel_vector() -> np.ndarray:
    """Return a fresh copy of the sentinel f_ch block."""
    return _FCH_SENTINEL_BLOCK.copy()


#: Sprint R0.3 -- the single Block 10 field that the schema stores as
#: an integer count; every other f_ch field is a float column. Keyed
#: here (next to the sentinel block) so the record-stamping helper
#: below and the schema's FCH_SENTINELS int entry cannot drift apart.
_FCH_INT_FIELDS: frozenset[str] = frozenset({"n_deep_fade_subcarriers"})


def _fch_record_kwargs(fch_block: np.ndarray) -> dict[str, float | int]:
    """Map a validated f_ch block to ``WheatleyCSIRecord`` kwargs.

    Sprint R0.3 stamping helper. ``fch_block`` is the
    ``(len(FCH_FIELDS),)`` float64 vector returned by a source's
    ``fch_vector(t)`` accessor, in :data:`harness.schema.FCH_FIELDS`
    order. Keys the kwargs by field NAME so a future schema reorder
    changes the zip here rather than silently cross-wiring columns;
    integer-typed fields (:data:`_FCH_INT_FIELDS`) are rounded to
    the schema's int dtype, all others stamped as floats.
    """
    kwargs: dict[str, float | int] = {}
    for name, value in zip(FCH_FIELDS, fch_block, strict=True):
        if name in _FCH_INT_FIELDS:
            kwargs[name] = round(float(value))
        else:
            kwargs[name] = float(value)
    return kwargs


@runtime_checkable
class SinrSource(Protocol):
    """Per-slot true effective SINR ``x_t``.

    Sprint 5 supplies analytic sources keyed by a channel name. A
    Sprint 6+ PHY-driven source can be slotted in by exposing the
    same single-method contract.

    Sprint R0.2 extends the protocol with the **sibling**
    :meth:`fch_vector` accessor (the ``sinr_db(t)`` scalar contract
    is unchanged): every concrete source returns the six-scalar
    ``f_ch`` channel-geometry block for slot ``t``, in
    ``harness.schema.FCH_FIELDS`` order. Sources computed from a
    real CFR tensor (``SionnaPHYDrivenSinrSource``,
    ``SionnaRTSinrSource``) return the measured block; analytic
    surrogates return the flat-channel sentinel block.
    """

    def sinr_db(self, t: int) -> float:
        """Return the true effective SINR (dB) at slot ``t``."""

    def reset(self, seed: int | None = None) -> None:
        """Re-pin the source's RNG to ``seed`` so paired-experiment
        legs share the same trajectory.
        """

    def fch_vector(self, t: int) -> np.ndarray:
        """Return the f_ch block at slot ``t``.

        Shape ``(len(FCH_FIELDS),)`` float64 in
        ``harness.schema.FCH_FIELDS`` order, indexed per-UE exactly
        like :meth:`sinr_db` on multi-UE sources.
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

    def fch_vector(self, t: int) -> np.ndarray:
        """Sprint R0.2: flat-channel sentinel block.

        The analytic surrogate has no CFR tensor; a constant SINR is
        by definition frequency-flat and time-static, so the
        sentinel block (zero selectivity, perfect coherence) is the
        semantically correct value, not merely a placeholder.
        """
        del t
        return _fch_sentinel_vector()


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

    def fch_vector(self, t: int) -> np.ndarray:
        """Sprint R0.2: flat-channel sentinel block.

        The Gaussian surrogate models scalar fading only -- it
        carries no per-subcarrier structure to measure -- so the
        analytic ``source_family`` returns the sentinel block. The
        R0.4 coverage gate keys non-sentinel coverage on the PHY/RT
        families, never on this surrogate.
        """
        del t
        return _fch_sentinel_vector()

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
# Channel abstraction -- per-UE SINR slices from a shared CIR (Sprint 3)
# ---------------------------------------------------------------------------
#
# Why a separate ``Channel`` Protocol on top of ``SinrSource``?
# The SRK CUDA channel emulator applies one CIR uniformly to all UEs
# attached to the same O-DU cell (see ``docs/srk_notes.md`` Sec. 6).
# That property is a constraint we want to **exercise** offline, not
# avoid: the verifier in Phase 5 must learn from data where multiple
# UEs experience the same fading trajectory but different mean SINRs
# (path loss, position, equalizer state). Modeling that in the offline
# pipeline now lets the dataset acceptance gates check the verifier's
# rank-plausibility head against the same shared-CIR property the SRK
# online runs will produce in Phase 9.
#
# The Protocol keeps a shape-compatible single-method contract with
# :class:`SinrSource` so the per-UE slice returned by
# :meth:`Channel.slice_for_ue` plugs directly into any code path that
# already consumes ``SinrSource`` -- including the per-UE step() call
# inside the Sprint 3 multi-UE runner.


@runtime_checkable
class Channel(Protocol):
    """Per-cell channel that produces per-UE SINR (dB) at slot ``t``.

    The Sprint 3 ``run_offline_multiue`` runner pulls a per-UE
    :class:`SinrSource` view from a single ``Channel`` instance via
    :meth:`slice_for_ue`. Implementations that share state across UEs
    (e.g. a single fading RNG draw reused across UEs) are responsible
    for keeping the shared trajectory consistent across slot order;
    this is what makes the SRK shared-CIR property faithful in the
    offline pipeline.
    """

    def sinr_db(self, t: int, ue_id: int) -> float:
        """Effective SINR (dB) at slot ``t`` for UE ``ue_id``."""

    def fch_vector(self, t: int, ue_id: int) -> np.ndarray:
        """f_ch block at slot ``t`` for UE ``ue_id`` (Sprint R0.2).

        Shape ``(len(FCH_FIELDS),)`` float64 in
        ``harness.schema.FCH_FIELDS`` order -- the per-UE sibling of
        :meth:`sinr_db`, forwarded by the per-UE
        :class:`SinrSource` slice.
        """

    def reset(self, seed: int | None = None) -> None:
        """Re-pin every shared RNG so paired legs replay identically."""

    def slice_for_ue(self, ue_id: int) -> SinrSource:
        """Return a per-UE :class:`SinrSource` view bound to ``ue_id``.

        The returned object's :meth:`SinrSource.sinr_db` forwards to
        ``self.sinr_db(t, ue_id)``; its :meth:`SinrSource.reset` is a
        no-op because the runner resets the parent ``Channel`` once
        (calling ``reset`` per-UE would double-reset shared RNG state).
        """


@dataclass
class SharedCIRChannel:
    """One shared fading trajectory plus per-UE SINR offsets and
    optional per-UE independent fading.

    Models the SRK constraint "all UEs on a cell share one CIR" while
    still creating per-UE diversity for the PRB allocator to exploit.
    Each slot's *cell-shared* fading sample is drawn once from a
    single RNG and cached by slot index; calls from different UEs at
    the same slot return the same shared sample plus that UE's mean
    offset and (optionally) a per-UE independent fading sample:

        sinr_db(t, ue) = cell_mean_db + per_ue_offset_db[ue]
                       + std_db * shared_fading[t]
                       + per_ue_independent_std_db * indep_fading[t, ue]

    The shared term is the SRK invariant -- every UE sees the same
    realization at first order. The per-UE independent term models
    the deployment-level reality that UEs at different physical
    positions experience uncorrelated small-scale variation on top
    of the cell-wide CIR (different multipath profiles, different
    scatterers, different equalizer states). Setting
    ``per_ue_independent_std_db = 0.0`` (the default) collapses to a
    strict shared-CIR model; non-zero values give a proportional-fair
    allocator the temporal diversity it needs to outperform a
    channel-blind round-robin allocator on Jain's fairness index
    over delivered throughput. This is the regime the Sprint 3 multi-
    UE smoke test exercises and matches the interpretation of
    Globecom 2026 MARL Sec. III-C, where PF's fairness advantage
    relies on per-UE channel diversity.

    Parameters
    ----------
    cell_mean_db
        Cell-wide mean SINR (dB) before per-UE offsets. Sets the
        TDL / CDL operating point; e.g. ``10.0`` mirrors the Phase 2
        TDL-C smoke fixture.
    per_ue_offset_db
        Per-UE additive mean (dB). Length is the UE count for this
        cell. ``[0, +2, -2, +1]`` is a sensible 4-UE profile that
        gives the PF allocator something to exploit while keeping
        every UE in the CQI table's interior.
    std_db
        Standard deviation of the shared fading sample (dB). ``0.0``
        collapses to a deterministic per-UE constant (useful for
        debugging); ``1.5`` is in line with the Phase 2 stochastic
        TDL-C surrogate.
    per_ue_independent_std_db
        Standard deviation of the per-UE *independent* fading
        component (dB). Default ``0.0`` enforces strict shared-CIR
        semantics. Values up to ``2.0`` are physically reasonable
        for UEs at different positions in the same cell on a TDL
        channel and are what the smoke test uses to give PF a
        non-degenerate scheduling problem.
    seed
        RNG seed for the shared and per-UE independent fading
        trajectories. Per-leg reproducibility comes from
        :meth:`reset`, not from constructing fresh instances.
    """

    cell_mean_db: float
    per_ue_offset_db: tuple[float, ...]
    std_db: float = 1.5
    per_ue_independent_std_db: float = 0.0
    seed: int | None = None
    _rng: np.random.Generator = field(init=False, default=None)  # type: ignore[assignment]
    _indep_rng: np.random.Generator = field(init=False, default=None)  # type: ignore[assignment]
    _sample_cache: dict[int, float] = field(init=False, default_factory=dict)
    _indep_cache: dict[tuple[int, int], float] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        # Cast to tuple so the per-UE offset list is hashable / immutable
        # even if the caller hands us a numpy array or a list.
        object.__setattr__(self, "per_ue_offset_db", tuple(float(x) for x in self.per_ue_offset_db))
        # Two independent RNG streams keep the shared and per-UE
        # independent samples decoupled, so a caller can sweep
        # ``per_ue_independent_std_db`` from 0.0 upward without
        # changing the shared trajectory. Offset by a large prime so
        # the streams cannot collide on identical Mersenne states.
        if self.seed is not None:
            self._rng = np.random.default_rng(int(self.seed))
            self._indep_rng = np.random.default_rng(int(self.seed) + 7919)
        else:
            self._rng = np.random.default_rng()
            self._indep_rng = np.random.default_rng()
        self._sample_cache = {}
        self._indep_cache = {}

    @property
    def num_ues(self) -> int:
        """Number of UEs this channel was configured for."""
        return len(self.per_ue_offset_db)

    def sinr_db(self, t: int, ue_id: int) -> float:
        """Per-UE SINR (dB).

        The shared fading sample is drawn once per slot and reused
        across UEs (this is the SRK shared-CIR invariant). The
        per-UE independent fading sample is drawn once per
        (slot, UE) and is uncorrelated across UEs.
        """
        if int(ue_id) < 0 or int(ue_id) >= self.num_ues:
            raise IndexError(
                f"SharedCIRChannel.sinr_db: ue_id={ue_id} out of range [0, {self.num_ues})"
            )
        slot_key = int(t)
        if slot_key not in self._sample_cache:
            # First UE asking at slot t triggers the shared draw.
            # std_db == 0.0 short-circuits the standard_normal call so
            # the cache stays fully deterministic in the constant case.
            sample = 0.0 if self.std_db == 0.0 else float(self._rng.standard_normal())
            self._sample_cache[slot_key] = sample
        shared_sample = self._sample_cache[slot_key]

        # Per-UE independent component. Cached on (slot, UE) so two
        # calls for the same UE at the same slot return the same
        # value (mainly a defensive property -- in practice the runner
        # calls sinr_db at most once per (slot, UE) pair).
        if self.per_ue_independent_std_db != 0.0:
            indep_key = (slot_key, int(ue_id))
            if indep_key not in self._indep_cache:
                self._indep_cache[indep_key] = float(self._indep_rng.standard_normal())
            indep_sample = self._indep_cache[indep_key]
        else:
            indep_sample = 0.0

        return float(
            self.cell_mean_db
            + self.per_ue_offset_db[int(ue_id)]
            + self.std_db * shared_sample
            + self.per_ue_independent_std_db * indep_sample
        )

    def fch_vector(self, t: int, ue_id: int) -> np.ndarray:
        """Sprint R0.2: flat-channel sentinel block, per UE.

        The shared-CIR analytic surrogate models scalar per-UE SINR
        trajectories only; there is no per-subcarrier structure to
        measure, so every UE returns the sentinel block. Bounds
        checking mirrors :meth:`sinr_db` so a bad ``ue_id`` fails
        loud on either accessor.
        """
        del t
        if int(ue_id) < 0 or int(ue_id) >= self.num_ues:
            raise IndexError(
                f"SharedCIRChannel.fch_vector: ue_id={ue_id} out of range [0, {self.num_ues})"
            )
        return _fch_sentinel_vector()

    def reset(self, seed: int | None = None) -> None:
        """Re-pin both fading RNGs and clear the per-slot caches.

        The runner calls this once per leg before slot 0. Calling it
        per-UE would discard mid-run cached samples and break the
        shared-CIR invariant.
        """
        effective = seed if seed is not None else self.seed
        if effective is not None:
            self._rng = np.random.default_rng(int(effective))
            self._indep_rng = np.random.default_rng(int(effective) + 7919)
        else:
            self._rng = np.random.default_rng()
            self._indep_rng = np.random.default_rng()
        self._sample_cache = {}
        self._indep_cache = {}

    def slice_for_ue(self, ue_id: int) -> SinrSource:
        """Return a per-UE :class:`SinrSource` bound to ``ue_id``."""
        if int(ue_id) < 0 or int(ue_id) >= self.num_ues:
            raise IndexError(
                f"SharedCIRChannel.slice_for_ue: ue_id={ue_id} out of range [0, {self.num_ues})"
            )
        return _PerUEChannelSlice(channel=self, ue_id=int(ue_id))


@dataclass
class _PerUEChannelSlice:
    """Per-UE :class:`SinrSource` view of a :class:`Channel`.

    Internal helper. The runner pulls one of these per UE so the
    existing single-UE :func:`step` code path can keep its
    ``SinrSource`` parameter unchanged.
    """

    channel: Channel
    ue_id: int

    def sinr_db(self, t: int) -> float:
        return float(self.channel.sinr_db(int(t), int(self.ue_id)))

    def fch_vector(self, t: int) -> np.ndarray:
        """Sprint R0.2: forward the per-UE f_ch block from the parent
        channel, mirroring :meth:`sinr_db` exactly."""
        return self.channel.fch_vector(int(t), int(self.ue_id))

    def reset(self, seed: int | None = None) -> None:
        # Intentional no-op: the multi-UE runner owns channel-wide
        # reset. Forwarding here would re-seed the shared RNG once
        # per UE per leg, breaking the shared-CIR invariant.
        del seed


# ---------------------------------------------------------------------------
# PRB allocator -- pluggable cross-UE scheduling decision (Sprint 3)
# ---------------------------------------------------------------------------
#
# The allocator decides how many PRBs each UE gets at slot t, subject
# to ``sum(prbs) <= sched_cfg.num_prb_max``. The two implementations
# wired here are the minimum needed by Sprint 3's smoke test:
#
# * :class:`RoundRobinPRBAllocator` -- give every PRB to UE ``t % U``.
#   Channel-blind. Used as the fairness floor in the smoke test.
# * :class:`ProportionalFairPRBAllocator` -- pick the UE that maximizes
#   ``SE(sinr_u(t)) / (T_u(t-1) + epsilon)``, give all PRBs to that UE.
#   This is the rank-1 single-cell PF rule used by the Globecom 2026
#   MARL paper as the equal-power baseline; it's the right floor
#   against which the Phase 7 PPO-ZT-LA controller will be measured.
#
# Both honor the same Protocol so the runner can take any allocator
# without branching.


@runtime_checkable
class PRBAllocator(Protocol):
    """Per-slot per-UE PRB allocator for the multi-UE runner.

    Implementations decide how many PRBs each UE receives at slot
    ``t``. The runner enforces the cell-wide cap and then stamps the
    per-UE PRB count into each UE's :class:`WheatleyCSIRecord`.
    """

    def allocate(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        sched_cfg: SchedulingConfig,
    ) -> list[int]:
        """Return per-UE PRB counts for slot ``t``.

        The list length must equal ``len(ue_contexts)``. Each entry is
        a non-negative integer; the sum must not exceed
        ``sched_cfg.num_prb_max``. On non-DL slots the runner zeroes
        the result before stamping it into the record, so allocator
        implementations may ignore the TDD pattern.
        """

    def update(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        delivered_bits: list[float],
    ) -> None:
        """Update allocator-internal state from this slot's outcome.

        Called by the runner after the per-UE :func:`step` for slot
        ``t`` returns. ``delivered_bits[u]`` is the goodput delivered
        to UE ``u`` at slot ``t`` (zero on undecoded or unscheduled
        slots). Stateless allocators (e.g. round robin) may no-op.
        """

    def reset(self) -> None:
        """Reset allocator-internal state for a fresh leg."""


@dataclass
class RoundRobinPRBAllocator:
    """Cycle through UEs in declaration order; full PRB pool per turn.

    Channel-blind. The smoke test uses it as the fairness floor: UEs
    with different mean SINRs will see different goodput under round
    robin even though every UE gets the same number of slots. PF, by
    contrast, takes channel quality into account and equalizes
    long-run goodput, so its Jain index over smoothed throughput is
    expected to dominate this allocator's.
    """

    def allocate(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        sched_cfg: SchedulingConfig,
    ) -> list[int]:
        n_ues = len(ue_contexts)
        if n_ues == 0:
            return []
        prbs = [0] * n_ues
        winner = int(t) % n_ues
        prbs[winner] = int(sched_cfg.num_prb_max)
        return prbs

    def update(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        delivered_bits: list[float],
    ) -> None:
        # Stateless. Touching args so static analyzers see them
        # consumed for symmetry with the PF implementation.
        del t, ue_contexts, delivered_bits

    def reset(self) -> None:
        # Nothing to reset.
        pass


@dataclass
class ProportionalFairPRBAllocator:
    """Single-cell rank-1 proportional-fair allocator.

    Per slot, picks the UE that maximizes ``SE_u / (T_u + epsilon)``
    where ``SE_u`` is a spectral-efficiency proxy from the UE's
    last-known reported SINR (the controller's
    ``last_reported_sinr_db`` if available, else the channel-grounded
    SINR pulled directly from the UE's :class:`SinrSource`). The
    winner gets the full PRB pool; all other UEs receive zero. This
    matches the PF-equal-power baseline in the Globecom 2026 MARL
    paper (Sec. V-C) used to anchor the Sprint 7 fairness gate.

    Smoothed throughput updates per the standard EWMA::

        T_u(t) = (1 - beta) * T_u(t - 1) + beta * delivered_bits_u(t).

    Parameters
    ----------
    beta
        EWMA smoothing factor for per-UE throughput. ``0.05`` matches
        the value used in the MARL paper's Sec. III-C; smaller beta
        means longer memory and tighter long-run fairness.
    epsilon
        Small constant in the PF score denominator to avoid
        division-by-zero on the first slot. ``1.0`` keeps the score
        on the order of the spectral-efficiency numerator.
    """

    beta: float = 0.05
    epsilon: float = 1.0
    _smoothed_throughput: list[float] = field(init=False, default_factory=list)

    def reset(self) -> None:
        self._smoothed_throughput = []

    def _ensure_state(self, n_ues: int) -> None:
        if len(self._smoothed_throughput) != n_ues:
            self._smoothed_throughput = [0.0] * int(n_ues)

    @staticmethod
    def _spectral_efficiency_proxy(sinr_db: float) -> float:
        """Shannon-bound proxy for spectral efficiency.

        ``log2(1 + 10^(sinr_db/10))``. We use a soft proxy rather
        than reading the controller's SE estimate because the
        allocator is supposed to run *before* the controller selects
        an MCS for the slot. The Shannon proxy is monotonic in SINR,
        which is the only property the PF tie-break needs.
        """
        sinr_lin = 10.0 ** (float(sinr_db) / 10.0)
        return float(np.log2(1.0 + sinr_lin))

    def _channel_quality_db(self, t: int, ue: UEContext) -> float:
        """Per-UE channel-quality estimate (dB) for the PF score.

        Pulls the channel-grounded SINR directly from
        ``ue.sinr_source`` so the allocator is decoupled from any
        controller-internal state and works identically across all
        baseline link adapters.
        """
        return float(ue.sinr_source.sinr_db(int(t)))

    def allocate(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        sched_cfg: SchedulingConfig,
    ) -> list[int]:
        n_ues = len(ue_contexts)
        if n_ues == 0:
            return []
        self._ensure_state(n_ues)

        scores = np.empty(n_ues, dtype=np.float64)
        for i, ue in enumerate(ue_contexts):
            sinr_db = self._channel_quality_db(int(t), ue)
            se = self._spectral_efficiency_proxy(sinr_db)
            t_u = float(self._smoothed_throughput[i])
            scores[i] = se / (t_u + float(self.epsilon))

        winner = int(np.argmax(scores))
        prbs = [0] * n_ues
        prbs[winner] = int(sched_cfg.num_prb_max)
        return prbs

    def update(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        delivered_bits: list[float],
    ) -> None:
        del t  # Throughput EWMA is time-homogeneous in beta.
        n_ues = len(ue_contexts)
        self._ensure_state(n_ues)
        if len(delivered_bits) != n_ues:
            raise ValueError(
                f"ProportionalFairPRBAllocator.update: delivered_bits has length "
                f"{len(delivered_bits)}, expected {n_ues}."
            )
        beta = float(self.beta)
        for i in range(n_ues):
            prev = float(self._smoothed_throughput[i])
            self._smoothed_throughput[i] = (1.0 - beta) * prev + beta * float(delivered_bits[i])

    def smoothed_throughput(self) -> list[float]:
        """Return a defensive copy of the per-UE EWMA state.

        Used by the smoke test to compute Jain's fairness index over
        the smoothed-throughput vector at end of run.
        """
        return list(self._smoothed_throughput)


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


# ---------------------------------------------------------------------------
# UE context -- per-UE bundle for the multi-UE runner (Sprint 3)
# ---------------------------------------------------------------------------


@dataclass
class UEContext:
    """Per-UE simulation bundle for :func:`run_offline_multiue`.

    Each UE carries its own:

    * ``sinr_source`` -- channel-grounded SINR producer. Typically
      a per-UE slice of a shared :class:`Channel` so all UEs in the
      same cell observe the same fading trajectory (the SRK shared-
      CIR property) but different per-UE means.
    * ``reporter``    -- honest CSI reporter with its own
      measurement-noise RNG.
    * ``attack``      -- attack operator. Independent per-UE so the
      smoke test can mix attacked and benign UEs in the same run.
      The runner wraps the (reporter, attack) pair in an
      :class:`AttackInjector` once at run start.
    * ``controller``  -- link-adaptation controller. Independent
      per-UE because OLLA's offset and SALAD's student-SINR are
      per-UE state and the runner must not share them across UEs.
    * ``rank``        -- transmission rank for this UE. Forwarded to
      ``controller.select_mcs(rank=...)`` and recorded into the per-
      slot trace's ``rank`` / ``is_dl_layer_count`` columns. Sprint 3
      single-rank harness: the controller accepts but does not
      consume the value (see Sprint 3 design notes).
    * ``ue_id``       -- per-cell UE identifier stamped into every
      record produced for this UE. The smoke test groups records
      by ``ue_id`` to compute per-UE goodput / Jain index.

    Mutable runner-internal state (``state``, ``harq_rng``) is
    initialized lazily by :func:`run_offline_multiue`. Callers are
    expected to leave those fields at their defaults.
    """

    sinr_source: SinrSource
    reporter: HonestCSIReport
    attack: Any  # attacks.AttackOperator -- typed loosely to avoid import
    controller: LinkAdapter
    rank: int = 1
    ue_id: int = 0
    # -- Phase 4 Sprint 9.2: four-stage scheduler config --------------
    # These five fields drive the Stage 4a/4b/4c block in step().
    # Defaults preserve the v1.1 SISO byte-equality contract: the
    # default policy is "ignore_report" (reproduces v1.1 behavior),
    # the codebook is "siso" (1x1 identity), and the preferred-PMI
    # map is a single trivial entry. The runner orchestrator
    # (scripts/01_generate_wheatley_csi.py) overrides these from the
    # channel YAML / sweep YAML for Sprint 9.3+ shards.
    rank_selection_policy: str = "ignore_report"
    """One of :data:`link_adaptation.rank_selector.VALID_POLICIES`.
    ``"ignore_report"`` (the default) reproduces v1.1 byte-equality;
    Sprint 9.3+ regen sets this to ``"trust"``."""

    num_bs_ant: int = 1
    """BS antenna count. Resolves to the codebook size. ``1`` is
    the SISO default and matches AWGN / TDL channels."""

    codebook_name: str = "siso"
    """One of :data:`link_adaptation.codebook.CODEBOOK_NAMES`.
    Default ``"siso"`` keeps v1.1 SISO byte-equality."""

    preferred_pmi_per_ri: dict[int, int] = field(default_factory=lambda: {1: 0})
    """Channel-preferred PMI per RI from the channel's sidecar.
    Default ``{1: 0}`` is the SISO trivial entry."""

    singular_values_db: np.ndarray | None = None
    """Optional per-eigenmode singular value vector (dB). ``None``
    is the AWGN/SISO default; CDL-A multi-rank channels supply this
    from the channel covariance decomposition."""
    # -- Runner-managed fields. Tests should NOT set these directly.
    state: _SlotState = field(default_factory=_SlotState)
    harq_rng: np.random.Generator | None = field(default=None)
    # The runner builds the injector once at run start and stashes
    # it here so the per-slot kernel does not have to re-construct
    # it. Type-loosened to avoid an attacks->harness import cycle.
    injector: Any = field(default=None)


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
    rank: int = 1,
    ue_id: int = 0,
    num_prb_override: int | None = None,
    allocator_id: int = 0,
    # -- Phase 4 Sprint 9.2: four-stage scheduler config ----------
    rank_selection_policy: str = "ignore_report",
    num_bs_ant: int = 1,
    codebook_name: str = "siso",
    preferred_pmi_per_ri: dict[int, int] | None = None,
    singular_values_db: np.ndarray | None = None,
) -> WheatleyCSIRecord:
    """One per-slot iteration of the Closing the Loop control flow.

    The function is intentionally chunky in its argument list so
    every input is explicit and unit-testable. The runner builds
    up the keyword bundle once and passes it through; tests can
    construct a single-slot scenario directly.

    Sprint 3 adds three multi-UE / multi-rank parameters with
    backward-compatible defaults:

    * ``rank`` -- transmission rank for this UE this slot. Forwarded
      to ``controller.select_mcs(rank=...)`` and recorded into the
      ``rank`` / ``is_dl_layer_count`` columns. Default ``1`` matches
      the Phase 2 SISO contract.
    * ``ue_id`` -- per-cell UE identifier. Stamped into the record's
      ``ue_id`` column. Default ``0`` matches the single-UE contract.
    * ``num_prb_override`` -- per-UE PRB count for this slot, set by
      the multi-UE runner from the :class:`PRBAllocator`'s output.
      ``None`` (the default) falls back to ``sched_cfg.num_prb``,
      preserving the single-UE behavior.

    Sprint 8 adds:

    * ``allocator_id`` -- :data:`harness.schema.ALLOCATOR_REGISTRY`
      index for the PRB-allocation policy that produced this slot's
      ``num_prb_override``. Default ``0`` (the ``"none"`` sentinel)
      matches the single-UE legacy path; the multi-UE runner stamps
      ``1`` for PF or ``2`` for round-robin.

    Sprint 9.2 adds the four-stage scheduler block (Stage 4a/4b/4c):

    * ``rank_selection_policy`` -- one of
      :data:`link_adaptation.rank_selector.VALID_POLICIES`. Default
      ``"ignore_report"`` reproduces v1.1 byte-equality (the
      regression contract for Sprint 9.2 G7 sub-assertion 5).
    * ``num_bs_ant``, ``codebook_name``, ``preferred_pmi_per_ri``,
      ``singular_values_db`` -- channel-side configuration that
      drives the precoder-mismatch helper. Defaults match SISO
      (no spatial structure, trivial codebook, single PMI entry,
      no eigenvalue spread) so legacy single-UE SISO callers see
      bit-equivalent behavior.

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
    from link_adaptation.bler_curves import compute_per_layer_sinr_db, salad_bler_db
    from link_adaptation.precoder import compute_precoder_mismatch_db

    # ---- Stage 1: channel-grounded SINR x_t -------------------------
    sinr_true_db = float(sinr_source.sinr_db(int(t)))

    # ---- Stage 1b (Sprint R0.3): f_ch channel-geometry block --------
    # Pull the six-scalar Block 10 telemetry through the Sprint R0.2
    # protocol accessor. The runner is deliberately source-family-
    # agnostic here: it consumes the ``SinrSource`` protocol only and
    # never branches on PHY vs RT vs analytic -- PHY/RT sources return
    # the measured block, analytic surrogates return the flat-channel
    # sentinel block, and both are stamped identically. Like ``x_t``,
    # the block is channel-grounded state: it is read BEFORE the
    # injector runs, so no report or attack input can reach it.
    fch_block = np.asarray(sinr_source.fch_vector(int(t)), dtype=np.float64)
    if fch_block.shape != (len(FCH_FIELDS),):
        raise ValueError(
            f"step: sinr_source.fch_vector(t={int(t)}) returned shape "
            f"{fch_block.shape}; expected ({len(FCH_FIELDS)},) in "
            "harness.schema.FCH_FIELDS order. Every SinrSource must "
            "satisfy the Sprint R0.2 extended protocol."
        )
    if not np.all(np.isfinite(fch_block)):
        raise ValueError(
            f"step: sinr_source.fch_vector(t={int(t)}) returned non-finite "
            f"values {fch_block.tolist()}; the f_ch block must be finite "
            "(fail-loud: a NaN/inf here indicates a broken CFR reduction "
            "upstream, not a recordable measurement)."
        )

    # ---- Stages 2-3: honest report + (possibly attacked) report -----
    # InjectionResult holds both legs of the report so the trace
    # recorder can pin the residual the verifier learns to detect.
    # Phase 3 Sprint 8.3: forward the per-UE rank so the honest
    # leg's CSIReport.ri matches the channel YAML's ue_rank rather
    # than defaulting to the rank-1 SISO sentinel.
    injection = injector(sinr_eff_db=sinr_true_db, t=int(t), rank=int(rank))
    honest = injection.honest
    attacked = injection.attacked

    is_dl = sched_cfg.is_dl_slot(int(t))
    effective_num_prb = (
        int(sched_cfg.num_prb) if num_prb_override is None else int(num_prb_override)
    )
    num_re = effective_num_prb * int(sched_cfg.num_data_symbols) if is_dl else 0

    # ---- Stage 4a: scheduled rank from policy + reported RI --------
    # The runner now decouples the rank the scheduler applies from the
    # channel ground-truth rank. v1.1 byte-equality contract is
    # preserved by the default policy "ignore_report".
    max_rank = max(int(num_bs_ant), 1)
    scheduled_rank = select_transmission_rank(
        reported_ri=int(attacked.ri),
        true_rank=int(rank),
        max_rank=int(max_rank),
        policy=str(rank_selection_policy),
    )

    # ---- Stage 4b: precoder mismatch per layer ---------------------
    pmi_per_ri = preferred_pmi_per_ri if preferred_pmi_per_ri is not None else {1: 0}
    per_layer_mismatch_db = compute_precoder_mismatch_db(
        reported_pmi=int(attacked.pmi),
        preferred_pmi_per_ri=pmi_per_ri,
        scheduled_rank=int(scheduled_rank),
        true_rank=int(rank),
        num_bs_ant=int(num_bs_ant),
        codebook_name=str(codebook_name),
        singular_values_db=singular_values_db,
    )

    # ---- Stage 4c: per-layer SINR distribution ---------------------
    per_layer_sinr_db, n_useful_layers = compute_per_layer_sinr_db(
        total_sinr_db=float(sinr_true_db),
        scheduled_rank=int(scheduled_rank),
        true_rank=int(rank),
        per_layer_mismatch_db=per_layer_mismatch_db,
        singular_values_db=singular_values_db,
    )

    # ---- Stage 4d: controller selects MCS from per-layer mean of the report ----
    # The link-adaptation controller's contract is to consume the scalar
    # per-layer-effective reported SINR. From the controller's perspective
    # the attacker-perturbed report IS the truth, so its per-layer view
    # is derived from ``attacked.sinr_reconstructed_db`` (the gNB-side
    # inverse of the tampered CQI) split across ``scheduled_rank`` layers
    # with NO rank-overflow penalty and NO codebook-mismatch penalty:
    #
    #   * No rank overflow: the controller assumes ``scheduled_rank`` is
    #     the channel's true rank (because the report claims so).
    #   * No codebook mismatch: the controller assumes the gNB's chosen
    #     PMI matches the channel (because the report claims so).
    #
    # The truth-derived per-layer vector ``per_layer_sinr_db`` (Stage 4c,
    # above) IS used for Stage 5 BLER outcome -- it models the actual
    # decode physics with the rank-overflow penalty (when the attacker
    # inflated RI past true_rank) and the codebook-mismatch penalty (when
    # the attacker substituted a non-preferred PMI). Decoupling the
    # controller-view per-layer SINR from the decode-view per-layer SINR
    # is what lets CSI-bias attacks (over_report, under_report,
    # oscillatory, targeted_tail) propagate to the controller while RI/PMI
    # spatial attacks continue to express themselves at decode time.
    #
    # Two byte-equality properties this preserves:
    #   1. SISO (scheduled_rank=1): ``per_layer_split(s, 1, 1, [0])`` = ``[s]``,
    #      mean = ``s``, so ``sinr_for_controller == attacked.sinr_reconstructed_db``.
    #      The v1.1 + ignore_report path is unchanged byte-for-byte.
    #   2. Multi-rank null leg (no CSI bias): ``attacked.sinr_reconstructed_db``
    #      collapses to the honest reconstructed SINR, which after the
    #      per-layer split matches what the pre-fix Sprint 9.2 code was
    #      computing from ``sinr_true_db``. The G7(3) milcom-fig7-case9
    #      calibration is therefore unchanged on the null leg.
    #
    # Regression coverage:
    #   * tests/unit/test_stage_4d_controller_sinr.py
    #     (spy-controller property: paired-leg sinr_eff_db_reported deltas
    #     track attacked.sinr_reconstructed_db deltas)
    #   * tests/integration/test_csi_bias_reaches_controller_multirank.py
    #     (end-to-end: over_report changes MCS on rank-2 channels)
    #   * tests/integration/test_sprint_9_2_g7.py
    #     (G7 conjunction: RI/PMI propagation + null-leg BLER calibration)
    if int(scheduled_rank) > 0:
        _zero_mismatch_for_reported_view = np.zeros(int(scheduled_rank), dtype=np.float64)
        per_layer_sinr_db_reported, _ = compute_per_layer_sinr_db(
            total_sinr_db=float(attacked.sinr_reconstructed_db),
            scheduled_rank=int(scheduled_rank),
            # The controller's view: scheduled_rank IS the true rank (no overflow).
            true_rank=int(scheduled_rank),
            # The controller's view: no codebook mismatch.
            per_layer_mismatch_db=_zero_mismatch_for_reported_view,
            singular_values_db=None,
        )
        sinr_for_controller = float(np.mean(per_layer_sinr_db_reported))
    else:
        # Degenerate fallback (no scheduled layers this slot): the MCS
        # is unused downstream because num_re == 0 makes the controller
        # return mcs_min, but we still pass a well-defined scalar.
        sinr_for_controller = float(attacked.sinr_reconstructed_db)

    mcs_tensor = controller.select_mcs(
        num_allocated_re=num_re,
        sinr_eff_db_reported=sinr_for_controller,
        harq_feedback=state.last_harq_feedback,
        mcs_table_index=int(sched_cfg.mcs_table_index),
        mcs_category=0,
        rank=int(scheduled_rank),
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

    # ---- Stage 5: BLER outcome at TRUE per-layer SINR ----------------
    # SALAD's sigmoid table is indexed in a row-relative way; clip
    # MCS to the table's [mcs_min, mcs_max] before lookup. Reserved
    # MCS values (28-31) are also clipped here.
    mcs_clipped = max(
        int(sigmoid_params.mcs_min),
        min(int(sigmoid_params.mcs_max), int(mcs_int)),
    )

    # Sprint 9.2: aggregate per-layer BLER via the per-layer-
    # independence approximation, 1 - prod(1 - bler_per_layer).
    # SISO byte-equality: per_layer_sinr_db == [sinr_true_db] in
    # the SISO ignore_report path, so bler_per_layer collapses to
    # the scalar salad_bler_db(sinr_true_db, ...) the v1.1 runner
    # computed.
    if str(rank_selection_policy) == "ignore_report" and str(codebook_name) == "siso":
        # Strict v1.1 byte-equality path.
        bler_predicted = float(
            np.asarray(salad_bler_db(sinr_true_db, sigmoid_params, mcs=mcs_clipped))
        )
    else:
        bler_per_layer = np.asarray(
            [
                float(salad_bler_db(float(s), sigmoid_params, mcs=mcs_clipped))
                for s in per_layer_sinr_db[: int(scheduled_rank)]
            ],
            dtype=np.float64,
        )
        # Independence approximation across layers.
        bler_predicted = float(1.0 - np.prod(1.0 - bler_per_layer))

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

    # Sprint 3: scheduled rank for the trace. On non-DL or
    # unscheduled slots is_dl_layer_count collapses to 0 regardless
    # of the controller's reported rank.
    scheduled_layers = int(scheduled_rank) if (is_dl and num_re > 0) else 0

    # ---- Stage 10 (Sprint 9.2): trace fields for the four-stage block ---
    # Serialize per-layer SINR as comma-separated dB values so the
    # HDF5 column can be a single variable-length string.
    per_layer_sinr_db_str = ",".join(
        f"{float(s):.6f}" for s in per_layer_sinr_db[: int(scheduled_rank)]
    )
    if not per_layer_sinr_db_str:
        per_layer_sinr_db_str = "0.0"
    # Map the policy string to its registry ID for compact on-disk
    # encoding; the registry is round-tripped through HDF5 root attrs.
    policy_id_map = {v: k for k, v in RANK_SELECTION_POLICY_REGISTRY.items()}
    policy_id = int(policy_id_map.get(str(rank_selection_policy), 0))
    # Mean precoder-mismatch (dB) for the per-slot summary column.
    if int(scheduled_rank) > 0 and per_layer_mismatch_db.size > 0:
        precoder_mismatch_mean_db = float(np.mean(per_layer_mismatch_db))
    else:
        precoder_mismatch_mean_db = 0.0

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
        rank=int(rank),
        num_allocated_re=int(num_re),
        num_prb=int(effective_num_prb if is_dl else 0),
        num_data_symbols=int(sched_cfg.num_data_symbols if is_dl else 0),
        code_rate=float(code_rate if is_dl else 0.0),
        is_dl_slot=bool(is_dl),
        olla_offset_db=float(olla_offset_db),
        salad_sinr_estimate_db=float(salad_sinr_db),
        urllc_packet_present=bool(urllc_present),
        urllc_deadline_met=bool(urllc_met),
        # Phase 3 Sprint 1 schema extensions ---------------------
        ri_honest=int(honest.ri),
        ri_attacked=int(attacked.ri),
        pmi_honest=int(honest.pmi),
        pmi_attacked=int(attacked.pmi),
        harq_tampered=bool(state.last_harq_tampered),
        is_dl_layer_count=int(scheduled_layers),
        # Sprint 3 schema extension: per-cell UE identifier.
        ue_id=int(ue_id),
        # Sprint 8 schema extension: PRB-allocator identifier.
        allocator_id=int(allocator_id),
        # Phase 4 Sprint 9.2 schema extensions: the four-stage block ---
        scheduled_rank=int(scheduled_rank),
        precoder_mismatch_db=float(precoder_mismatch_mean_db),
        per_layer_sinr_db_str=str(per_layer_sinr_db_str),
        n_useful_layers=int(n_useful_layers),
        rank_selection_policy_id=int(policy_id),
        # Revision Sprint R0.3 Block 10 stamping: the six f_ch
        # columns, per (slot, ue), keyed by FCH_FIELDS name (never
        # positional) so a schema field reorder cannot silently
        # cross-wire columns. On analytic sources this reproduces
        # the dataclass sentinel defaults exactly (FCH_SENTINELS),
        # so legacy analytic/AWGN traces are byte-identical to the
        # pre-R0.3 writer. The count column travels as a float
        # inside the block (see compute_fch_block) and is stored
        # as the schema's int.
        **_fch_record_kwargs(fch_block),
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
    rank: int = 1,
    # -- Phase 4 Sprint 9.2: four-stage scheduler config ----------
    rank_selection_policy: str = "ignore_report",
    num_bs_ant: int = 1,
    codebook_name: str = "siso",
    preferred_pmi_per_ri: dict[int, int] | None = None,
    singular_values_db: np.ndarray | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> OfflineRunResult:
    """Run the offline harness for ``n_slots`` and return a trace.

    This is the single-UE convenience entry point. Internally it
    constructs a one-element :class:`UEContext` list and delegates
    to :func:`run_offline_multiue` so the multi-UE path is a strict
    generalization (the Sprint 3 design constraint).

    Sprint 9.2 adds five four-stage-scheduler keyword args with
    backward-compatible defaults; the SISO ``"ignore_report"`` /
    ``"siso"`` defaults preserve v1.1 byte-equality on existing
    single-UE legacy callers.

    Parameters
    ----------
    n_slots, sinr_source, reporter, attack, controller, sigmoid_params, \
sched_cfg, urllc_schedule, seed, channel_id, baseline_id, \
attack_label_id, rank, extra_metadata
        See the v1.1 docstring (Phase 3 Sprint 8.3); these arguments
        are unchanged.
    rank_selection_policy
        One of :data:`link_adaptation.rank_selector.VALID_POLICIES`.
        Default ``"ignore_report"`` reproduces v1.1 byte-equality.
    num_bs_ant
        BS antenna count. Default 1 = SISO.
    codebook_name
        Codebook name. Default ``"siso"`` = trivial codebook.
    preferred_pmi_per_ri
        Mapping ``ri -> preferred_pmi`` from the channel's sidecar.
        Default ``None`` -> ``{1: 0}`` (SISO trivial entry).
    singular_values_db
        Optional channel singular values (dB). Default ``None``.

    Returns
    -------
    OfflineRunResult
        The per-slot trace plus light run-level metadata.
    """
    ue = UEContext(
        sinr_source=sinr_source,
        reporter=reporter,
        attack=attack,
        controller=controller,
        rank=int(rank),  # Sprint 8.3: was hardcoded 1
        ue_id=0,
        rank_selection_policy=str(rank_selection_policy),
        num_bs_ant=int(num_bs_ant),
        codebook_name=str(codebook_name),
        preferred_pmi_per_ri=dict(preferred_pmi_per_ri) if preferred_pmi_per_ri else {1: 0},
        singular_values_db=singular_values_db,
    )
    # The single-UE legacy path uses the cell-wide PRB allocation
    # straight from sched_cfg. ``_FullCellPRBAllocator`` issues the
    # full ``sched_cfg.num_prb`` to the lone UE on every slot, so the
    # delegation to run_offline_multiue is byte-equivalent to the
    # pre-Sprint-3 single-UE step() path.
    allocator = _FullCellPRBAllocator()
    return run_offline_multiue(
        n_slots=int(n_slots),
        ue_contexts=[ue],
        sigmoid_params=sigmoid_params,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc_schedule,
        prb_allocator=allocator,
        seed=int(seed),
        channel_id=int(channel_id),
        baseline_id=int(baseline_id),
        attack_label_id=int(attack_label_id),
        extra_metadata=extra_metadata,
    )


def run_offline_multiue(
    *,
    n_slots: int,
    ue_contexts: list[UEContext],
    sigmoid_params: Any,
    sched_cfg: SchedulingConfig,
    urllc_schedule: UrllcPacketSchedule,
    prb_allocator: PRBAllocator,
    seed: int,
    channel_id: int,
    baseline_id: int,
    attack_label_id: int,
    allocator_id: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> OfflineRunResult:
    """Run the multi-UE offline harness and return a trace.

    Iterates over ``n_slots`` then over each UE in declaration
    order, producing one :class:`WheatleyCSIRecord` per
    ``(slot, UE)`` pair. The returned ``records`` list is flat;
    callers that want per-UE trajectories should group by
    ``record.ue_id``.

    Parameters
    ----------
    n_slots
        Number of slots to simulate. Must be >= 1.
    ue_contexts
        Per-UE bundles. Length is the cell's UE count. Each
        UEContext owns its own SINR source, reporter, attack
        operator, controller, and rank. Mutable runner-internal
        fields (``state``, ``harq_rng``, ``injector``) are
        initialized here; callers must not pre-populate them.
    sigmoid_params
        SALAD sigmoid params used as the BLER outcome model.
        Shared across UEs because BLER curves are scheduling-
        configuration-level, not per-UE.
    sched_cfg
        Cell-wide scheduling config. ``sched_cfg.num_prb_max`` is
        the cap the allocator must respect.
    urllc_schedule
        URLLC packet schedule. Shared across UEs because URLLC
        deadlines are application-level; per-UE deadline tracking
        falls out of the per-UE record's ``urllc_packet_present`` /
        ``urllc_deadline_met`` columns.
    prb_allocator
        :class:`PRBAllocator` instance. Reset at run start so a
        stateful allocator (e.g. PF) starts from a clean throughput
        EWMA.
    seed
        Run seed. Per-UE HARQ RNGs are seeded as
        ``seed + ue_id * 1_000_003`` so UE 0 reproduces the legacy
        single-UE Bernoulli stream exactly (a byte-equivalence
        property the single-UE delegation path relies on) while
        each additional UE gets an independent stream that paired
        legs can still replay identically.
    channel_id, baseline_id, attack_label_id
        Integer registry IDs. Stamped into every record.
    allocator_id
        :data:`harness.schema.ALLOCATOR_REGISTRY` index recorded
        into every record's ``allocator_id`` column (Sprint 8).
        Default ``0`` (``"none"``) is the single-UE delegation
        path's value; the named multi-UE allocators are ``1``
        (PF) and ``2`` (round-robin). Determined by the caller
        from the resolved allocator class so the runner does not
        have to import the registry.
    extra_metadata
        Free-form dict added to ``OfflineRunResult.metadata``.

    Returns
    -------
    OfflineRunResult
        Flat per-(slot, UE) trace plus run-level metadata. The
        metadata dict carries ``num_ues`` and the resolved
        allocator class name so downstream analysis can stratify
        by allocator without scanning the records.
    """
    # Local imports keep top-level light.
    from attacks.injector import AttackInjector
    from harness.mcs_tables import mcs_to_code_rate

    if int(n_slots) < 1:
        raise ValueError(f"n_slots must be >= 1, got {n_slots}")
    if not ue_contexts:
        raise ValueError("run_offline_multiue requires at least one UEContext")

    # Reset every UE's per-UE state so paired legs replay identically.
    # The per-UE HARQ RNG seed is offset so ue_id=0 reproduces the
    # legacy single-UE seed (``default_rng(seed)``) byte-for-byte
    # while ue_id>0 gets a distinct, deterministic stream. This is
    # what makes the single-UE :func:`run_offline` delegation path
    # bit-equivalent to the pre-Sprint-3 implementation.
    for ue in ue_contexts:
        ue.sinr_source.reset(int(seed))
        ue.reporter.reset_rng(int(seed))
        if hasattr(ue.controller, "reset"):
            # OLLA exposes reset(); SALAD does not (it is reset by
            # constructing a fresh adapter). The runner is permissive:
            # some adapters' reset() requires args we do not have here,
            # so we silently skip those.
            with contextlib.suppress(TypeError):
                ue.controller.reset()
        ue.harq_rng = np.random.default_rng(int(seed) + int(ue.ue_id) * 1_000_003)
        ue.injector = AttackInjector(ue.reporter, ue.attack)
        # Reset the per-slot state so a UEContext can be reused
        # across runs without leaking carryover from a prior leg.
        ue.state = _SlotState()

    # Reset allocator so a stateful PF allocator starts from a
    # clean throughput EWMA. RoundRobin.reset() is a no-op.
    prb_allocator.reset()

    n_ues = len(ue_contexts)
    n_prb_max = int(sched_cfg.num_prb_max)
    records: list[WheatleyCSIRecord] = []

    for t in range(int(n_slots)):
        is_dl = sched_cfg.is_dl_slot(int(t))

        # Per-UE PRB allocation. The allocator may consult any
        # per-UE state it likes (e.g. PF reads channel-grounded
        # SINR off ue.sinr_source). Non-DL slots zero out the per-UE
        # allocation here so the allocator does not have to know
        # about the TDD pattern.
        if is_dl:
            per_ue_prbs = list(
                prb_allocator.allocate(t=int(t), ue_contexts=ue_contexts, sched_cfg=sched_cfg)
            )
            if len(per_ue_prbs) != n_ues:
                raise ValueError(
                    f"prb_allocator.allocate returned {len(per_ue_prbs)} entries; expected {n_ues}"
                )
            total_prbs = int(sum(per_ue_prbs))
            if total_prbs > n_prb_max:
                raise ValueError(
                    f"prb_allocator.allocate at slot {t} returned total PRBs={total_prbs} "
                    f"exceeding sched_cfg.num_prb_max={n_prb_max}"
                )
        else:
            per_ue_prbs = [0] * n_ues

        # Per-UE step. Order matches ue_contexts so the trace's
        # interleaving is deterministic and the smoke test can
        # group by ue_id without re-sorting.
        delivered_bits_this_slot: list[float] = [0.0] * n_ues
        for i, ue in enumerate(ue_contexts):
            assert ue.harq_rng is not None  # set in reset loop above
            assert ue.injector is not None  # set in reset loop above
            record = step(
                t=int(t),
                sinr_source=ue.sinr_source,
                injector=ue.injector,
                controller=ue.controller,
                sched_cfg=sched_cfg,
                urllc_schedule=urllc_schedule,
                state=ue.state,
                harq_rng=ue.harq_rng,
                sigmoid_params=sigmoid_params,
                seed=int(seed),
                channel_id=int(channel_id),
                baseline_id=int(baseline_id),
                attack_label_id=int(attack_label_id),
                rank=int(ue.rank),
                ue_id=int(ue.ue_id),
                num_prb_override=int(per_ue_prbs[i]),
                allocator_id=int(allocator_id),
                # Sprint 9.2 four-stage scheduler config.
                rank_selection_policy=str(ue.rank_selection_policy),
                num_bs_ant=int(ue.num_bs_ant),
                codebook_name=str(ue.codebook_name),
                preferred_pmi_per_ri=dict(ue.preferred_pmi_per_ri),
                singular_values_db=ue.singular_values_db,
            )
            records.append(record)

            # Throughput proxy fed to the allocator's update():
            # bits = num_allocated_re * code_rate * Qm where Qm is
            # encoded in the SE numerator (we keep the simpler
            # ``num_allocated_re * code_rate`` proxy because the
            # PF score only needs a monotonic-in-throughput signal).
            # Undecoded slots contribute zero per the goodput-RUE
            # convention in docs/metrics.md Sec. 4.2.
            if record.decoded and record.num_allocated_re > 0:
                # Exact bit count would also weight by modulation order;
                # for PF's monotonic score the code-rate weighting alone
                # is sufficient and matches the Globecom 2026 MARL
                # paper's Eq. (8) normalization.
                code_rate = float(
                    mcs_to_code_rate(
                        max(
                            int(sigmoid_params.mcs_min),
                            min(int(sigmoid_params.mcs_max), int(record.mcs)),
                        ),
                        mcs_table_index=int(sched_cfg.mcs_table_index),
                    )
                )
                delivered_bits_this_slot[i] = float(record.num_allocated_re) * code_rate
            else:
                delivered_bits_this_slot[i] = 0.0

        # Allocator state update happens once per slot (not per UE)
        # so the PF EWMA sees the per-slot delivered-bits vector.
        prb_allocator.update(
            t=int(t),
            ue_contexts=ue_contexts,
            delivered_bits=delivered_bits_this_slot,
        )

    # Build run metadata. The first UE's attack label is recorded as
    # the canonical run label for backwards compatibility with the
    # single-UE path; per-UE attack labels are recoverable from each
    # record's attack_label_id column when callers configure them
    # heterogeneously (which the smoke test does not, but Phase 4
    # heterogeneous-attack sweeps will).
    canonical_attack = ue_contexts[0].attack
    # Local import to avoid a top-level circular dependency between
    # the runner module and the schema's allocator registry.
    from harness.schema import ALLOCATOR_REGISTRY

    metadata: dict[str, Any] = {
        "n_slots": int(n_slots),
        "num_ues": int(n_ues),
        "seed": int(seed),
        "channel_id": int(channel_id),
        "channel_name": CHANNEL_REGISTRY.get(int(channel_id), "unknown"),
        "baseline_id": int(baseline_id),
        "baseline_name": BASELINE_REGISTRY.get(int(baseline_id), "unknown"),
        "attack_label_id": int(attack_label_id),
        "attack_label_name": ATTACK_LABEL_REGISTRY.get(int(attack_label_id), "unknown"),
        "attack_label_string": str(getattr(canonical_attack, "attack_label", "unknown")),
        "prb_allocator_class": type(prb_allocator).__name__,
        "allocator_id": int(allocator_id),
        "allocator_name": ALLOCATOR_REGISTRY.get(int(allocator_id), "unknown"),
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
        "ue_ranks": [int(ue.rank) for ue in ue_contexts],
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return OfflineRunResult(records=records, metadata=metadata)


@dataclass
class _FullCellPRBAllocator:
    """Internal allocator used by the single-UE :func:`run_offline`.

    Issues ``sched_cfg.num_prb`` to UE 0 every slot. This preserves
    the pre-Sprint-3 single-UE behavior (where ``num_prb`` is the
    per-slot scheduled count regardless of allocator semantics) so
    the single-UE legacy tests are bit-identical under the new
    multi-UE delegation path.
    """

    def allocate(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        sched_cfg: SchedulingConfig,
    ) -> list[int]:
        del t
        if len(ue_contexts) != 1:
            raise ValueError(
                "_FullCellPRBAllocator only supports the single-UE legacy path; "
                f"got {len(ue_contexts)} UEs"
            )
        return [int(sched_cfg.num_prb)]

    def update(
        self,
        *,
        t: int,
        ue_contexts: list[UEContext],
        delivered_bits: list[float],
    ) -> None:
        del t, ue_contexts, delivered_bits

    def reset(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Internal helpers -- defensive controller-state probes
# ---------------------------------------------------------------------------


def _safe_olla_offset(controller: object) -> float:
    """Read ``controller.offset`` if present, else 0.0.

    OLLA exposes ``offset`` as a torch tensor; SALAD does not have
    this attribute. The runner pins NaN-equivalent ``0.0`` on
    non-OLLA baselines per the schema field doc.

    Sign convention note
    --------------------
    The stored ``olla_offset_db`` column follows Sionna SYS
    ``OuterLoopLinkAdaptation``'s convention:
    ``Delta_{t+1} = Delta_t + Delta_up on NACK``,
    ``Delta_{t+1} = Delta_t - Delta_down on ACK``.
    This is the *negation* of paper Eq. 2's polarity. Under a
    sustained over-report attack the column grows positive (the
    18 dB over-report trace reaches +15.54 dB on seed 0) rather
    than negative. Same physical control loop, opposite sign
    attached to the variable definition. No paper claim is
    affected -- BLER, MCS, decode rate, and RUE are sign-agnostic
    -- but any downstream predicate that thresholds against a
    signed offset value must use the empirical sign, not Eq. 2's.
    See ``src/link_adaptation/olla.py:10-13`` for the wrapper's
    docstring statement of the convention.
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
