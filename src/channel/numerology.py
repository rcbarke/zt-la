"""Phase ASR Analysis Sprint A -- numerology consolidation.

Single source of truth for the OFDM resource-grid constants and
5G NR numerology derivation the offline harness uses. Promoted
verbatim from ``scripts/01_generate_wheatley_csi.py:1535-1539`` so
every shard in the v1 release inherits identical OFDM numerology
by construction (paper Section V.A modeling-scope claim, now
machine-attested by ASR-G1).

What this module owns
---------------------
* The five ``DEFAULT_RG_*`` constants the resource-grid factory
  passes to :class:`sionna.phy.ofdm.ResourceGrid`. Values are
  unchanged from the generator's pre-Sprint-A definitions; the
  byte-equality regression on the frozen v1 manifest continues
  to hold (the generator script imports these as one-liners).
* :func:`numerology_mu` -- closed-form ``log2(scs / 15 kHz)``
  derivation per 3GPP TS 38.211 Sec. 4.3.2, with bounds checking
  against the ``{15, 30, 60, 120, 240, 480, 960} kHz`` subcarrier
  spacing ladder.
* :func:`slot_duration_s` -- closed-form ``T_subframe / 2^mu``
  derivation. Default cyclic prefix is ``"normal"``; the only
  ``"extended"`` slot duration the spec admits is at
  ``scs == 60 kHz`` (TS 38.211 Sec. 4.3.2 Table 4.3.2-1), so
  ``extended`` at any other SCS raises ``ValueError``.
* :func:`build_default_resource_grid` -- factory moved verbatim
  from the generator. Lazy-imports Sionna so a host without the
  DSP stack can still import this module for the closed-form
  helpers.
* :class:`NumerologyContext` / :class:`SchedulingAbstractionContext`
  -- frozen dataclasses the vignette emitter (Sprint B) stamps
  into every JSON artifact's ``numerology`` and
  ``scheduling_abstraction`` blocks so paper Section V.A interpretive
  claims are anchored to a machine-readable field.

What this module does NOT do
----------------------------
* No ``sionna.phy.nr`` import. Per paper Section V.A and Phase
  ASR Analysis house rules, the codebase's OFDM-layer-only
  posture is preserved; 5G NR numerology derivation is
  closed-form Python from TS 38.211 Sec. 4.3.2.
* No wall-clock execution-time claim. The ``slot_duration_s``
  value is a numerology interpretation under TS 38.211 Sec.
  4.3.2, not an instrumented execution time. Per paper Section
  IX limitation (ii), the harness has no slot-clocked PHY.

References
----------
* 3GPP TS 38.211 v18.1.0 Sec. 4.3.2 -- frame structure and
  physical resources; subcarrier spacing ladder and slot
  duration formula.
* Paper Section V.A -- modeling scope (uniform OFDM grid;
  two-carrier accounting; what the harness simulates and does
  not simulate).
* Paper Section IX limitation (ii) -- no wall-clock slot
  semantics.
* PEER_REVIEW.md Sprint A -- numerology consolidation deliverable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_CYCLIC_PREFIX",
    "DEFAULT_FFT_SIZE",
    "DEFAULT_NUM_OFDM_SYMBOLS",
    "DEFAULT_NUM_STREAMS_PER_TX",
    "DEFAULT_NUM_TX",
    "DEFAULT_SUBCARRIER_SPACING_HZ",
    "NUMEROLOGY_SUBCARRIER_SPACINGS_HZ",
    "NumerologyContext",
    "SchedulingAbstractionContext",
    "build_default_resource_grid",
    "numerology_mu",
    "slot_duration_s",
]


# ---------------------------------------------------------------------------
# Resource-grid constants (moved verbatim from generator)
# ---------------------------------------------------------------------------


DEFAULT_NUM_OFDM_SYMBOLS: int = 14
"""Number of OFDM symbols per slot (normal cyclic prefix)."""

DEFAULT_FFT_SIZE: int = 64
"""FFT size of the channel-generation resource grid. Together with
``DEFAULT_SUBCARRIER_SPACING_HZ`` this fixes the channel-generation
carrier at 1.92 MHz; the RUE accounting carrier is configured
separately on :class:`harness.offline_runner.SchedulingConfig`.
See paper Section V.A two-carrier modeling choice."""

DEFAULT_SUBCARRIER_SPACING_HZ: float = 30e3
"""Subcarrier spacing in Hz. Corresponds uniquely to numerology
mu=1 with normal cyclic prefix per 3GPP TS 38.211 Sec. 4.3.2."""

DEFAULT_NUM_TX: int = 1
"""Number of transmit antennas at the channel-generation grid."""

DEFAULT_NUM_STREAMS_PER_TX: int = 1
"""Number of streams per transmitter."""

DEFAULT_CYCLIC_PREFIX: str = "normal"
"""Cyclic prefix mode of the default resource grid."""


# ---------------------------------------------------------------------------
# 3GPP TS 38.211 Sec. 4.3.2 subcarrier-spacing ladder
# ---------------------------------------------------------------------------


NUMEROLOGY_SUBCARRIER_SPACINGS_HZ: tuple[float, ...] = (
    15e3,
    30e3,
    60e3,
    120e3,
    240e3,
    480e3,
    960e3,
)
"""The valid 5G NR subcarrier-spacing ladder per TS 38.211 Sec.
4.3.2. ``numerology_mu`` and :func:`slot_duration_s` reject
values outside this set with a directed error."""


_SUBFRAME_DURATION_S: float = 1.0e-3
"""One subframe is 1 ms by definition (TS 38.211 Sec. 4.3.1).
Slot duration is ``T_subframe / 2^mu``."""


_FLOAT_TOL_HZ: float = 1.0
"""Absolute tolerance (Hz) for the subcarrier-spacing membership
check. Defends against ``yaml.safe_load`` parsing
``3.0e4`` to a value 1e-9 off from ``30000.0``."""


# ---------------------------------------------------------------------------
# Closed-form numerology helpers
# ---------------------------------------------------------------------------


def _check_scs_on_ladder(subcarrier_spacing_hz: float) -> float:
    """Validate that the SCS lies on the TS 38.211 Sec. 4.3.2 ladder.

    Returns the canonical ladder value (so downstream arithmetic
    avoids the yaml-quantization-induced float drift). Raises
    ``ValueError`` with the candidate value and the canonical
    ladder in the error message.
    """
    scs = float(subcarrier_spacing_hz)
    if not math.isfinite(scs) or scs <= 0.0:
        raise ValueError(f"subcarrier_spacing_hz must be a positive finite float, got {scs!r}")
    for canonical in NUMEROLOGY_SUBCARRIER_SPACINGS_HZ:
        if abs(scs - canonical) <= _FLOAT_TOL_HZ:
            return canonical
    raise ValueError(
        f"subcarrier_spacing_hz={scs!r} is not on the 3GPP TS 38.211 "
        f"Sec. 4.3.2 ladder {NUMEROLOGY_SUBCARRIER_SPACINGS_HZ!r}"
    )


def numerology_mu(subcarrier_spacing_hz: float) -> int:
    """Return the 5G NR numerology index mu for the supplied SCS.

    Implements ``mu = log2(scs / 15 kHz)`` per TS 38.211 Sec. 4.3.2.
    Raises ``ValueError`` when the SCS is not on the canonical
    ladder.

    Reference table::

        scs       mu  slot_duration (normal CP)
        15  kHz    0  1.0     ms
        30  kHz    1  0.5     ms
        60  kHz    2  0.25    ms
        120 kHz    3  0.125   ms
        240 kHz    4  0.0625  ms
        480 kHz    5  0.03125 ms
        960 kHz    6  0.015625 ms
    """
    scs = _check_scs_on_ladder(subcarrier_spacing_hz)
    ratio = scs / 15e3
    mu_float = math.log2(ratio)
    mu_int = round(mu_float)
    # Defense in depth: the ladder check above already rules out
    # off-ladder SCS values, but we cross-check the rounded mu
    # against the float result to fail loudly if the ladder is
    # ever extended with a non-power-of-two-times-15kHz entry.
    if abs(mu_float - mu_int) > 1.0e-9:
        raise ValueError(
            f"subcarrier_spacing_hz={scs!r} does not produce an integer "
            f"mu (got mu_float={mu_float!r}); the canonical ladder must "
            f"contain only power-of-two multiples of 15 kHz"
        )
    return mu_int


def slot_duration_s(
    subcarrier_spacing_hz: float,
    cyclic_prefix: str = "normal",
) -> float:
    """Return the slot duration in seconds for the supplied SCS.

    Implements ``T_slot = T_subframe / 2^mu`` per TS 38.211 Sec.
    4.3.2. The ``cyclic_prefix`` argument is accepted for forward
    compatibility; only ``"normal"`` is valid at every SCS in the
    ladder, and ``"extended"`` is valid only at ``scs == 60 kHz``
    (TS 38.211 Sec. 4.3.2 Table 4.3.2-1). Extended CP at any other
    SCS raises ``ValueError``.

    Returns a Python ``float`` (float64); ``mu * T_slot * n_slots``
    arithmetic remains within float64 epsilon up to ``n_slots``
    well past the v1 release's 200-slot horizon.
    """
    cp = str(cyclic_prefix).lower()
    if cp not in ("normal", "extended"):
        raise ValueError(f"cyclic_prefix must be 'normal' or 'extended', got {cyclic_prefix!r}")
    scs = _check_scs_on_ladder(subcarrier_spacing_hz)
    if cp == "extended" and abs(scs - 60e3) > _FLOAT_TOL_HZ:
        raise ValueError(
            f"extended cyclic prefix is defined only at scs=60 kHz per TS 38.211 "
            f"Sec. 4.3.2 Table 4.3.2-1; got scs={scs!r}"
        )
    mu = numerology_mu(scs)
    return _SUBFRAME_DURATION_S / float(2**mu)


# ---------------------------------------------------------------------------
# Resource-grid factory (moved verbatim from generator)
# ---------------------------------------------------------------------------


def build_default_resource_grid() -> Any:
    """Build the default OFDM resource grid for PHY / RT SINR sources.

    Lazy-imports Sionna so a host without the DSP stack can still
    use the closed-form helpers in this module. Values are
    unchanged from the pre-Sprint-A generator factory at
    ``scripts/01_generate_wheatley_csi.py:1542``; this function
    is the new single source of truth.

    The generator's pre-Sprint-A ``_build_default_resource_grid``
    becomes a one-line import wrapping this factory; the byte-
    equality regression on the frozen v1 manifest continues to
    hold (ASR-G5 attests this).
    """
    from sionna.phy.ofdm import ResourceGrid  # local to avoid eager torch import

    return ResourceGrid(
        num_ofdm_symbols=DEFAULT_NUM_OFDM_SYMBOLS,
        fft_size=DEFAULT_FFT_SIZE,
        subcarrier_spacing=DEFAULT_SUBCARRIER_SPACING_HZ,
        num_tx=DEFAULT_NUM_TX,
        num_streams_per_tx=DEFAULT_NUM_STREAMS_PER_TX,
    )


# ---------------------------------------------------------------------------
# Frozen contexts -- stamped into every vignette JSON
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumerologyContext:
    """The numerology block the vignette emitter stamps into every
    artifact's ``numerology`` JSON block.

    Carries the derivation chain from constants -> 3GPP rule ->
    sweep -> paper interpretation in one machine-readable record.
    ASR-G2 asserts that
    ``n_slots * slot_duration_s == urllc_deadline_window_interpretation_s``
    within float64 epsilon, attesting the *interpretation* is
    internally consistent (per paper Section IX limitation (ii),
    this is not a wall-clock execution claim).

    Construction
    ------------
    The default constructor :func:`NumerologyContext.from_defaults`
    builds the context from the module-level
    ``DEFAULT_SUBCARRIER_SPACING_HZ`` / ``DEFAULT_NUM_OFDM_SYMBOLS``
    / ``DEFAULT_CYCLIC_PREFIX`` constants and the supplied
    ``n_slots``. The vignette loader (Sprint A) and emitter (Sprint
    B) call this with ``n_slots`` read from the v1 release shard
    so a future non-v1 numerology can populate the same context
    without code changes.

    Attributes
    ----------
    subcarrier_spacing_hz, num_ofdm_symbols, cyclic_prefix
        OFDM-grid configuration. Carried verbatim from the
        module-level constants.
    numerology_mu, slot_duration_s
        Derived from ``subcarrier_spacing_hz`` via
        :func:`numerology_mu` and :func:`slot_duration_s`.
    n_slots
        Trace length the shard was generated against. Sourced
        from ``configs/sweep/v1.yaml:n_slots`` at generation time
        and stamped into the manifest as ``slot_count``; the loader
        reads it back from the manifest entry.
    n_slots_times_slot_duration_s
        ``n_slots * slot_duration_s``. The closing equality in the
        numerology interpretation chain.
    urllc_deadline_window_interpretation_s
        The paper's Section III URLLC deadline-window
        *interpretation* (= ``0.1``). Defined in
        :mod:`metrics.deadline` as
        :data:`metrics.deadline.PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S`
        and stamped here so a reviewer can verify the paper claim
        and the artifact's numerology side-by-side. Per paper
        Section IX limitation (ii), this is the paper's
        interpretation under mu=1, not a wall-clock execution
        time.
    """

    subcarrier_spacing_hz: float
    num_ofdm_symbols: int
    cyclic_prefix: str
    numerology_mu: int
    slot_duration_s: float
    n_slots: int
    n_slots_times_slot_duration_s: float
    urllc_deadline_window_interpretation_s: float

    @classmethod
    def from_defaults(
        cls,
        n_slots: int,
        *,
        urllc_deadline_window_interpretation_s: float,
    ) -> NumerologyContext:
        """Build a context from the module-level defaults.

        Both arguments are required because they are not pinned
        in this module -- ``n_slots`` lives in
        ``configs/sweep/v1.yaml`` and
        ``urllc_deadline_window_interpretation_s`` lives in
        :mod:`metrics.deadline`. The loader / emitter resolves
        them at call time so this module remains pure.
        """
        if int(n_slots) < 1:
            raise ValueError(f"n_slots must be >= 1, got {n_slots!r}")
        scs = float(DEFAULT_SUBCARRIER_SPACING_HZ)
        mu = numerology_mu(scs)
        t_slot = slot_duration_s(scs, cyclic_prefix=DEFAULT_CYCLIC_PREFIX)
        return cls(
            subcarrier_spacing_hz=scs,
            num_ofdm_symbols=int(DEFAULT_NUM_OFDM_SYMBOLS),
            cyclic_prefix=str(DEFAULT_CYCLIC_PREFIX),
            numerology_mu=int(mu),
            slot_duration_s=float(t_slot),
            n_slots=int(n_slots),
            n_slots_times_slot_duration_s=float(int(n_slots) * t_slot),
            urllc_deadline_window_interpretation_s=float(urllc_deadline_window_interpretation_s),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable representation."""
        return {
            "subcarrier_spacing_hz": float(self.subcarrier_spacing_hz),
            "num_ofdm_symbols": int(self.num_ofdm_symbols),
            "cyclic_prefix": str(self.cyclic_prefix),
            "numerology_mu": int(self.numerology_mu),
            "slot_duration_s": float(self.slot_duration_s),
            "n_slots": int(self.n_slots),
            "n_slots_times_slot_duration_s": float(self.n_slots_times_slot_duration_s),
            "urllc_deadline_window_interpretation_s": float(
                self.urllc_deadline_window_interpretation_s
            ),
        }


@dataclass(frozen=True)
class SchedulingAbstractionContext:
    """The scheduling-abstraction block the vignette emitter stamps
    into every artifact's ``scheduling_abstraction`` JSON block.

    Anchors every interpretive paper claim in Section V.A to a
    machine-readable field so a reviewer reading just the v1
    artifact can verify the harness's modeling-scope posture
    without code-tracing.

    Attributes
    ----------
    tdd_pattern
        The actual D/U/S string from the
        :class:`harness.offline_runner.SchedulingConfig` the shard
        was generated against. Stored as a single concatenated
        string (e.g. ``"DDDDDDDDDDDDDDDDDDDDDDDDDDDDS UUUUUUUUUUU"``
        with no space) so the JSON form is compact.
    tdd_role
        Literal ``"rue_accounting_mask_only"``. Anchors paper
        Section V.A's "TDD pattern as RUE-accounting mask, not a
        time-domain DL/UL alternation" claim to a machine-readable
        field.
    re_allocation_model
        Literal ``"scalar_prb_count_per_ue"``. Anchors paper
        Section V.A's "Resource-element-level scheduling is
        abstracted to a scalar PRB count per UE per slot" claim.
    symbol_overhead
        ``{"data_symbols": 11, "total_symbols": 14}`` -- the
        scalar 11/14 data-symbol multiplier captured as a
        structured field rather than a derived ratio.
    power_model
        Literal ``"implicit_in_per_re_sinr"``. Anchors paper
        Section V.A's "Transmit power is implicit in the per-RE
        SINR from the channel model; there is no explicit per-UE
        per-RE power tensor" claim.
    channel_carrier_bandwidth_hz, accounting_carrier_bandwidth_hz
        The two-carrier modeling choice (paper Section V.A). The
        channel-generation grid is 1.92 MHz
        (``DEFAULT_FFT_SIZE`` x ``DEFAULT_SUBCARRIER_SPACING_HZ``);
        the RUE accounting carrier is 100 MHz (``num_prb_max``
        x ``12`` x ``DEFAULT_SUBCARRIER_SPACING_HZ``). Both are
        stamped so a reviewer can cross-check the (5) RUE arithmetic.
    paper_section_reference
        Literal ``"V.A"``. The paper section the interpretive
        claims above anchor against.
    """

    tdd_pattern: str
    tdd_role: str
    re_allocation_model: str
    symbol_overhead: dict[str, int]
    power_model: str
    channel_carrier_bandwidth_hz: float
    accounting_carrier_bandwidth_hz: float
    paper_section_reference: str

    @classmethod
    def from_scheduling_config(
        cls,
        *,
        tdd_pattern: tuple[str, ...],
        num_data_symbols: int,
        num_sym: int,
        num_prb_max: int,
    ) -> SchedulingAbstractionContext:
        """Build a context from a
        :class:`harness.offline_runner.SchedulingConfig`'s fields.

        The emitter resolves the four arguments from the actual
        ``SchedulingConfig`` used by the v1 generator; ASR-G1
        attests every v1 scenario sees the same values.
        """
        return cls(
            tdd_pattern="".join(str(s) for s in tdd_pattern),
            tdd_role="rue_accounting_mask_only",
            re_allocation_model="scalar_prb_count_per_ue",
            symbol_overhead={
                "data_symbols": int(num_data_symbols),
                "total_symbols": int(num_sym),
            },
            power_model="implicit_in_per_re_sinr",
            channel_carrier_bandwidth_hz=float(DEFAULT_FFT_SIZE * DEFAULT_SUBCARRIER_SPACING_HZ),
            # 5G NR PRB == 12 subcarriers; the accounting carrier
            # spans num_prb_max PRBs (273 in the v1 default).
            accounting_carrier_bandwidth_hz=float(
                int(num_prb_max) * 12 * DEFAULT_SUBCARRIER_SPACING_HZ
            ),
            paper_section_reference="V.A",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable representation."""
        return {
            "tdd_pattern": str(self.tdd_pattern),
            "tdd_role": str(self.tdd_role),
            "re_allocation_model": str(self.re_allocation_model),
            "symbol_overhead": {
                "data_symbols": int(self.symbol_overhead["data_symbols"]),
                "total_symbols": int(self.symbol_overhead["total_symbols"]),
            },
            "power_model": str(self.power_model),
            "channel_carrier_bandwidth_hz": float(self.channel_carrier_bandwidth_hz),
            "accounting_carrier_bandwidth_hz": float(self.accounting_carrier_bandwidth_hz),
            "paper_section_reference": str(self.paper_section_reference),
        }
