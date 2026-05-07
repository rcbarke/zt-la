"""Honest CSI report construction (Phase 2 Sprint 3).

This module implements the UE-side honest reporter that converts
channel-grounded effective SINR (the paper's ``x_t``) into a
benign reported CSI (the paper's honest ``x_hat_t``). The four-step
pipeline mirrors the standard 5G NR UE behavior:

1. Take the per-UE effective SINR. The harness obtains this via
   Sionna SYS's :class:`~sionna.sys.PHYAbstraction.compute_effective_sinr`
   from a per-RE post-equalization SINR tensor, or via the simpler
   linear-mean fallback in :func:`effective_sinr_average_db`.
2. Add Gaussian measurement noise with a configurable per-channel
   ``sigma_meas_db``. This models the imperfect CSI estimation that
   real UEs produce; the resulting "measured SINR" is the value the
   UE quantizer sees.
3. Quantize to a 4-bit CQI per the chosen 3GPP TS 38.214 CQI table.
   Default is Table 5.2.2.1-2 (256-QAM extended) -- see
   :mod:`feedback.sinr_estimator`.
4. Re-expand the CQI back to a continuous SINR via the gNB-side
   inverse mapping. This is what the scheduler / OLLA / SALAD
   actually consume in the Sprint 5 harness.

Why this pipeline produces ``x_hat_t != x_t`` even before any attack
-------------------------------------------------------------------
The two lossy steps -- additive measurement noise and CQI
quantization -- are deliberately preserved. Sprint 3's gate is
exactly that the harness is **honest but imperfect**: even with a
truthful UE, the gNB's view of the channel is a quantized,
noisy approximation of the channel-grounded state. Sprint 4's
adversarial operators perturb on top of this honest baseline,
which means the verifier in Phase 5 must learn to distinguish
benign quantization+noise from adversarial perturbations of
similar magnitude. That is the central learning problem.

Output schema
-------------
Each ``HonestCSIReport.report(...)`` call returns a frozen
:class:`CSIReport` dataclass with:

* ``sinr_true_db``         -- the ``x_t`` input
* ``sinr_measured_db``     -- ``x_t`` plus measurement noise
* ``cqi``                  -- the quantized CQI integer (``0..15``)
* ``sinr_reconstructed_db`` -- ``hat{x}_t``, what OLLA / SALAD see
* ``spectral_efficiency``  -- bits/RE associated with the CQI
* ``cqi_table``            -- e.g. ``"5.2.2.1-2"`` for provenance
* ``table_index``          -- pass-through MCS-table index

The dataclass is the natural unit consumed by the Sprint 4 attack
injectors. Attacks can construct a perturbed ``CSIReport`` with a
different ``cqi`` (UE-side tampering) or a different
``sinr_reconstructed_db`` (abstract perturbation) and hand it to
the Sprint 2 adapters as their ``sinr_eff_db_reported`` argument.

References
----------
* 3GPP TS 38.214 v18.4.0 Section 5.2.2.1 -- CQI definitions.
* Closing the Loop Sec. III.A: ``hat{x}_t`` is the scheduler-input
  surface that adversaries perturb.
* SYS-meets-RT tutorial step() function for the harness flow that
  this reporter slots into.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from feedback.sinr_estimator import (
    DEFAULT_CQI_TABLE,
    cqi_to_spectral_efficiency,
    sinr_db_thresholds_for_table,
)

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

__all__ = [
    "CQI_OUT_OF_RANGE",
    "CSIReport",
    "HonestCSIReport",
    "HonestCSIReportConfig",
    "effective_sinr_average_db",
    "quantize_sinr_db_to_cqi",
]

#: Sentinel CQI value meaning "channel cannot support any of the
#: listed (modulation, rate) combinations at the BLER target."
#: Matches the standard's ``CQI = 0`` semantics. Exposed as a constant
#: so call sites use the named symbol rather than a magic ``0``.
CQI_OUT_OF_RANGE: int = 0


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CSIReport:
    """One slot's worth of honest CSI report (single UE).

    All SINR fields are in dB. The class is deliberately frozen so
    Sprint 4 attack operators must construct *new* reports rather
    than mutate honest ones in place -- this preserves the paired-
    experiment invariant that an honest run and an attacked run
    differ only in the report objects produced at the injection
    seam, not in any leftover mutation state.

    Notes
    -----
    The ``cqi`` and ``sinr_reconstructed_db`` fields are always
    consistent under the *honest* reporter: if you have one, you
    can derive the other via
    :func:`feedback.sinr_estimator.cqi_to_sinr_db`. Sprint 4
    adversarial reports may break this consistency on purpose
    (e.g. an over-reporting attack that bumps ``cqi`` while
    leaving ``sinr_true_db`` and ``sinr_measured_db`` intact).
    The verifier in Phase 5 then has the residual to detect.
    """

    sinr_true_db: float
    """Channel-grounded effective SINR (``x_t``). Set verbatim from
    the ``sinr_eff_db`` argument to :meth:`HonestCSIReport.report`.
    """

    sinr_measured_db: float
    """``x_t`` plus the additive Gaussian measurement noise sample.
    Equal to ``sinr_true_db`` when ``sigma_meas_db == 0``.
    """

    cqi: int
    """Quantized CQI index in ``0..15``. ``0`` means
    :data:`CQI_OUT_OF_RANGE`."""

    sinr_reconstructed_db: float
    """``hat{x}_t`` -- the continuous SINR estimate the gNB scheduler
    consumes. Equal to the lower-edge SINR threshold of the chosen
    CQI bucket (Shannon-bound inverse of spectral efficiency)."""

    spectral_efficiency: float
    """Bits per RE associated with ``cqi`` per the chosen CQI table.
    Useful for offline RUE telemetry and for ablations that compare
    reported vs. actually-achieved spectral efficiency."""

    cqi_table: str
    """Spec-table identifier (e.g. ``"5.2.2.1-2"``) for provenance.
    Logged into the trace recorder so Phase 4+ analyses can verify
    every report came from the same table."""

    table_index: int
    """Pass-through MCS table index. Forwarded verbatim to OLLA /
    SALAD so the link-adaptation layer addresses the matching
    BLER curves."""

    # -- Phase 3 Sprint 1 extensions: RI / PMI fields ------------------
    # Added as keyword fields with defaults so every Phase 2 call site
    # that constructs a CSIReport without passing these continues to
    # work. The defaults match the Phase 2 SISO single-layer
    # assumption: rank 1 with codebook entry 0. Phase 3 Sprint 3 will
    # wire the multi-rank reporter that populates them from the
    # per-UE channel matrix; Sprint 1's RI/PMI attack operators
    # perturb them via :func:`attacks.base.replace_ri` and
    # :func:`attacks.base.replace_pmi`.
    ri: int = 1
    """Rank Indicator (1..ri_max). Default ``1`` matches the Phase 2
    SISO single-layer assumption. Phase 3 multi-rank reporters set
    this from the channel matrix's effective rank; the
    :class:`attacks.ri_inflate.RIInflateAttack` and
    :class:`attacks.ri_deflate.RIDeflateAttack` operators perturb
    it with bounds clipping."""

    pmi: int = 0
    """Precoding Matrix Indicator (codebook index). Default ``0`` is
    the trivial codebook entry for SISO. Phase 3 multi-rank reporters
    return the type-1 single-panel codebook index conditioned on the
    current RI; :class:`attacks.pmi_randomize.PMIRandomizeAttack`
    perturbs it with a uniform draw from the codebook."""


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HonestCSIReportConfig:
    """Per-reporter configuration.

    Frozen so an attack-injection seam in Sprint 4 cannot accidentally
    flip the underlying UE's measurement noise; configuration changes
    require constructing a new reporter, which a paired experiment
    can do without ambiguity.
    """

    cqi_table: str = DEFAULT_CQI_TABLE
    """Which 3GPP CQI table to quantize against. Defaults to Table
    5.2.2.1-2 (256-QAM extended) per the paper's downlink target."""

    bler_target: float = 0.1
    """Long-term BLER target. Currently informational only -- the
    Shannon-based inverse mapping in
    :func:`feedback.sinr_estimator.cqi_to_sinr_db` does not depend
    on the target. Surfaced so Phase 4+ ablations that swap to a
    BLER-curve-based inverse have a place to read it from."""

    sigma_meas_db: float = 0.0
    """Standard deviation of the additive Gaussian measurement noise
    in dB. The Closing the Loop dataset spec configures this per
    channel model:

    * ``0.0``      -- ideal "no measurement error" baseline. Useful
      for the Sprint 3 acceptance gate (a) and for Phase 4
      attack-only ablations.
    * ``0.5..1.0`` -- typical sub-6 GHz stationary UE. The standard
      Phase 3 sweep value.
    * ``1.0..3.0`` -- mobile UE under TDL/CDL fading. Used by the
      Phase 3 mobility-spread ablation.
    """

    seed: int | None = None
    """Optional integer seed for the measurement-noise RNG. ``None``
    means "use a fresh non-reproducible numpy default RNG", which is
    only useful for interactive debugging; production runs and
    paired-experiment runs must pin a seed so the honest leg and the
    attacked leg observe the same noise sequence."""

    table_index: int = 1
    """MCS table index passed through to the link-adaptation layer.
    Default ``1`` matches Sionna SYS and the Sprint 2 adapters."""

    cqi_zero_sinr_floor_db: float = -30.0
    """Reconstructed SINR (dB) emitted when the quantizer returns
    :data:`CQI_OUT_OF_RANGE`. Default ``-30 dB`` is a "channel
    unusable" floor that keeps the dataclass numeric (no NaN/-inf
    that would break OLLA's "non-positive linear SINR is missing"
    sentinel)."""


# ---------------------------------------------------------------------------
# Top-level helpers
# ---------------------------------------------------------------------------


def effective_sinr_average_db(
    sinr_per_re_lin: torch.Tensor | np.ndarray,
    *,
    eps_db: float = -60.0,
) -> float:
    """Linear-mean reduction of per-RE SINR -> per-UE effective SINR (dB).

    This is the simple fallback for when the harness does *not* have a
    Sionna :class:`PHYAbstraction` wired up (e.g. unit tests, or
    debugging). The Sprint 5 harness should prefer Sionna's
    :class:`EESM` for the real per-MCS effective SINR mapping.

    Parameters
    ----------
    sinr_per_re_lin
        Per-RE post-equalization SINR in linear scale, any shape.
        Zero entries are treated as "not utilized" (same convention
        as Sionna's EESM block).
    eps_db
        Lower clamp for the dB conversion when the linear average
        underflows to zero. Default ``-60 dB``.

    Returns
    -------
    float
        Effective SINR in dB.
    """
    arr = np.asarray(sinr_per_re_lin)
    nonzero = arr[arr > 0]
    if nonzero.size == 0:
        return float(eps_db)
    mean_lin = float(nonzero.mean())
    if mean_lin <= 0:
        return float(eps_db)
    return 10.0 * float(np.log10(mean_lin))


def quantize_sinr_db_to_cqi(
    sinr_db: float,
    *,
    cqi_table: str = DEFAULT_CQI_TABLE,
    cqi_zero_sinr_floor_db: float = -30.0,
) -> int:
    """Quantize a continuous SINR (dB) to a CQI integer.

    Convention: ``CQI = max{k : threshold(k) <= sinr_db}`` where
    ``threshold(k)`` is the Shannon SINR for CQI ``k``'s spectral
    efficiency. If ``sinr_db`` is below ``threshold(1)`` the
    function returns :data:`CQI_OUT_OF_RANGE` (=0).

    Parameters
    ----------
    sinr_db
        Effective SINR in dB.
    cqi_table
        Spec-table identifier. Defaults to
        :data:`~feedback.sinr_estimator.DEFAULT_CQI_TABLE`.
    cqi_zero_sinr_floor_db
        Floor used when CQI=0's threshold is computed (the
        ``spectral_efficiency = 0`` row would otherwise yield
        ``-inf`` in dB). Default ``-30 dB``.

    Returns
    -------
    int
        CQI index in ``0..15``.
    """
    thresholds = sinr_db_thresholds_for_table(
        cqi_table, cqi_zero_sinr_floor_db=cqi_zero_sinr_floor_db
    )
    # thresholds[0] is the floor; CQI=0 means "below CQI=1 threshold"
    cqi = CQI_OUT_OF_RANGE
    for k in range(1, len(thresholds)):
        if sinr_db >= thresholds[k]:
            cqi = k
        else:
            break
    return cqi


# ---------------------------------------------------------------------------
# Reporter class
# ---------------------------------------------------------------------------


@dataclass
class HonestCSIReport:
    """UE-side honest reporter: ``x_t`` -> ``CSIReport``.

    Stateful because it owns the measurement-noise RNG. Each call to
    :meth:`report` advances the RNG by one Gaussian sample (per UE).
    For paired experiments, construct two reporters with the same
    ``seed`` so the honest leg and the attacked leg observe the same
    noise sequence -- the only difference between them should be the
    Sprint 4 attack injection downstream.

    Parameters
    ----------
    config
        :class:`HonestCSIReportConfig`. If ``None``, defaults are used.

    Examples
    --------
    >>> reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0))
    >>> rpt = reporter.report(sinr_eff_db=15.0)
    >>> rpt.cqi  # doctest: +SKIP
    9
    >>> rpt.sinr_reconstructed_db  # doctest: +SKIP
    14.83  # threshold of the chosen CQI bucket
    """

    config: HonestCSIReportConfig = field(default_factory=HonestCSIReportConfig)

    def __post_init__(self) -> None:
        # Cache the SINR thresholds tuple once -- avoids re-deriving
        # them on every report() call. The tuple is small (16 floats)
        # but the deriving math runs through a pow() per entry, and
        # in dataset generation we'll call report() millions of times.
        self._thresholds_db: tuple[float, ...] = sinr_db_thresholds_for_table(
            self.config.cqi_table,
            cqi_zero_sinr_floor_db=self.config.cqi_zero_sinr_floor_db,
        )
        # Pin the noise RNG. We use numpy's modern Generator rather
        # than the legacy global np.random because:
        # 1. Generator is reproducible without polluting other modules'
        #    use of np.random (the SALAD adapter still needs the legacy
        #    global RNG for its probing decisions; see salad.py).
        # 2. Per-reporter seeding makes the paired-experiment property
        #    explicit: two reporters with the same seed yield the same
        #    noise sequence regardless of how many other things in the
        #    process consume randomness in between.
        self._rng: np.random.Generator = (
            np.random.default_rng(self.config.seed)
            if self.config.seed is not None
            else np.random.default_rng()
        )

    # ------------------------------------------------------------------
    # Read-only state surface (used by tests and trace recorder)
    # ------------------------------------------------------------------

    @property
    def thresholds_db(self) -> tuple[float, ...]:
        """SINR thresholds in dB, indexed by CQI ``0..15``.

        Cached at construction. ``thresholds_db[0]`` is the
        ``cqi_zero_sinr_floor_db`` value; ``thresholds_db[1..15]``
        are the Shannon-bound inverses of each CQI's spectral
        efficiency.
        """
        return self._thresholds_db

    @property
    def cqi_table(self) -> str:
        """Spec-table identifier this reporter was built with."""
        return self.config.cqi_table

    @property
    def sigma_meas_db(self) -> float:
        """Configured measurement-noise standard deviation (dB)."""
        return self.config.sigma_meas_db

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report(
        self,
        *,
        sinr_eff_db: float | torch.Tensor,
        rank: int = 1,
    ) -> CSIReport:
        """Run the four-step honest CSI pipeline for one UE.

        Parameters
        ----------
        sinr_eff_db
            True effective SINR in dB. Scalar (Python ``float``) or
            single-element tensor. Sprint 3 is single-UE; Sprint 5+
            wraps this in a per-UE loop or vectorizes it.
        rank
            Phase 3 Sprint 8.3 multi-rank wiring. Per-UE Rank
            Indicator stamped on the returned :class:`CSIReport`'s
            ``ri`` field. Default ``1`` matches the Phase 2 SISO
            single-layer assumption, so legacy callers (Tier-B SISO
            scenarios, every unit test that does not pass a rank)
            continue to receive a rank-1 honest report and are
            byte-equivalent to Sprint 7. Phase 3 Sprint 8.3
            multi-rank channels (CDL-A) pass
            ``rank=int(channel_cfg.ue_rank)`` through the harness so
            ``honest.ri`` is the configured per-UE rank rather than
            the rank-1 SISO default. The
            :class:`attacks.ri_inflate.RIInflateAttack` and
            :class:`attacks.ri_deflate.RIDeflateAttack` operators
            clip against ``ri_max`` from their config; this method
            does not enforce the upper bound because the antenna
            geometry is the channel's responsibility, not the
            reporter's.

        Returns
        -------
        CSIReport
            Frozen dataclass with the four pipeline stages plus
            provenance fields. Always honest: under
            ``sigma_meas_db == 0`` and any quantization-friendly
            input, the report is a deterministic function of
            ``sinr_eff_db`` and the seeded RNG. ``ri`` carries the
            value of the ``rank`` argument; ``pmi`` defaults to
            ``0`` (Sprint 1 PMI attack operators perturb it).

        Notes
        -----
        The Gaussian noise sample is drawn even when
        ``sigma_meas_db == 0`` (it is then scaled to zero) so the
        RNG advances by exactly one sample per ``report()`` call
        regardless of the noise configuration. This keeps the
        paired-experiment invariant intact: changing the noise
        magnitude (or the rank) between paired runs does not
        desynchronize their downstream RNG consumers.
        """
        sinr_true_db = self._scalarize_sinr_db(sinr_eff_db)

        # Step 2: additive Gaussian measurement noise (in dB).
        noise_sample = float(self._rng.standard_normal())
        sinr_measured_db = sinr_true_db + self.config.sigma_meas_db * noise_sample

        # Step 3: quantize to CQI.
        cqi = self._quantize_using_cached_thresholds(sinr_measured_db)

        # Step 4: re-expand to a continuous SINR via the gNB-side
        # inverse. We use the *cached threshold* directly rather than
        # going through cqi_to_sinr_db() so the round trip is
        # bit-exact under sigma=0 + at-threshold input.
        sinr_reconstructed_db = float(self._thresholds_db[cqi])

        spectral_efficiency = cqi_to_spectral_efficiency(cqi, cqi_table=self.config.cqi_table)

        return CSIReport(
            sinr_true_db=float(sinr_true_db),
            sinr_measured_db=float(sinr_measured_db),
            cqi=int(cqi),
            sinr_reconstructed_db=sinr_reconstructed_db,
            spectral_efficiency=float(spectral_efficiency),
            cqi_table=self.config.cqi_table,
            table_index=int(self.config.table_index),
            # Phase 3 Sprint 8.3: multi-rank wiring. Default rank=1
            # keeps Tier-B SISO and every legacy test path
            # byte-equivalent to Sprint 7. Tier-A multi-rank channels
            # (CDL-A) pass rank > 1 via the harness's UEContext.rank
            # -> injector(rank=...) -> reporter.report(rank=...) chain.
            ri=int(rank),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _quantize_using_cached_thresholds(self, sinr_db: float) -> int:
        """Same logic as :func:`quantize_sinr_db_to_cqi` but using
        the cached ``self._thresholds_db`` so we do not re-derive
        the Shannon inverses on every call.
        """
        cqi = CQI_OUT_OF_RANGE
        for k in range(1, len(self._thresholds_db)):
            if sinr_db >= self._thresholds_db[k]:
                cqi = k
            else:
                break
        return cqi

    @staticmethod
    def _scalarize_sinr_db(sinr_eff_db: float | torch.Tensor) -> float:
        """Coerce a scalar-or-1-element-tensor input to a Python float.

        The harness produces ``torch.Tensor`` outputs from
        ``phy_abs.compute_effective_sinr(...)`` even in the single-UE
        case, so we cannot just type-hint ``float``. We do not
        ``import torch`` at module scope because the feedback module
        is intentionally torch-optional (a pure-numpy harness or an
        ablation script can run without torch installed).
        """
        # Probe for the torch.Tensor type via duck typing rather than
        # an explicit import. Anything that has ``.item()``,
        # ``.numel()``, and a numeric value is acceptable.
        if hasattr(sinr_eff_db, "numel") and hasattr(sinr_eff_db, "item"):
            if int(sinr_eff_db.numel()) != 1:
                raise ValueError(
                    "HonestCSIReport.report is single-UE in Sprint 3; "
                    "got tensor with numel="
                    f"{int(sinr_eff_db.numel())}. Loop over UEs at "
                    "the harness layer or vectorize in Sprint 5+."
                )
            return float(sinr_eff_db.item())
        return float(sinr_eff_db)

    def reset_rng(self, seed: int | None = None) -> None:
        """Re-pin the measurement-noise RNG.

        Used by the paired-experiment runner to start the attacked
        leg from the same RNG state as the honest leg, so the only
        difference between the two traces is the attack injection.

        Parameters
        ----------
        seed
            New seed. ``None`` falls back to a fresh non-reproducible
            generator (only useful for interactive debugging).
        """
        self._rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
