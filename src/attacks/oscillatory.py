"""Oscillatory tampering attack (Phase 2 Sprint 4).

Implements threat model Sec. 5.3: reported CQI/SINR alternates
between optimistic and pessimistic regimes on a tunable period.
Per the spec::

    x_hat_t = f_rep(x_t) + A * sgn(sin(2 pi t / T))

Effect on the scheduler: OLLA's offset ``Delta_t`` and SALAD's bias
score fail to converge. MCS jitter increases; rank decisions thrash.
The Sprint 2 acceptance test for OLLA's ``(1 - tau) / tau``
invariant relies on a stable feedback-controller equilibrium that
this attack deliberately disrupts -- which is the point.

Schedule semantics
------------------
``sgn(sin(2 pi t / T))`` produces a square wave alternating between
``+1`` and ``-1`` with period ``T``:

* ``T = 2`` slots: ``[+1, -1, +1, -1, ...]`` (fastest oscillation)
* ``T = 10`` slots: 5 slots ``+`` then 5 slots ``-``, repeating
* ``T = 100`` slots: long blocks; OLLA may briefly converge inside
  each half-period before the sign flips

The boundary case ``sin(2 pi t / T) == 0`` (i.e. ``t = 0, T/2, T,
3T/2, ...``) maps to ``sgn(0) == 0`` under NumPy's convention. We
follow that convention so the operator is consistent with a
``np.sign(np.sin(...))`` reference implementation; the test file
documents this and asserts the boundary behavior explicitly.

Sweep range
-----------
Per the threat-model formalization, ``A in [0, 15] dB`` and
``T in {2, 4, 8, 16, 32, 64}`` slots. The Sprint 4 default of
``T = 4`` is short enough to be visible inside a 100-slot
integration test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, shift_report_by_db

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["OscillatoryAttack"]


@dataclass
class OscillatoryAttack(AttackOperator):
    """Alternate between ``+amplitude_db`` and ``-amplitude_db``
    on period ``period_slots``.

    Parameters
    ----------
    amplitude_db
        Magnitude of the dB shift applied on each slot. Positive
        scalar; the sign is determined by the schedule.
    period_slots
        Period ``T`` of the square wave in slots. Must be ``>= 2``.
        ``T = 2`` is the fastest meaningful schedule
        (slot-by-slot alternation).
    """

    amplitude_db: float = 0.0
    period_slots: int = 4
    name: str = "oscillatory"

    def __post_init__(self) -> None:
        if self.amplitude_db < 0:
            raise ValueError(
                f"OscillatoryAttack.amplitude_db must be >= 0 (it is "
                f"the magnitude; the sign is set by the schedule); "
                f"got {self.amplitude_db}."
            )
        if int(self.period_slots) < 2:
            raise ValueError(
                f"OscillatoryAttack.period_slots must be >= 2; got "
                f"{self.period_slots}. A period of 1 is degenerate "
                "(the schedule never alternates)."
            )
        # Coerce to int explicitly so floats from YAML configs are
        # caught here rather than later in the schedule arithmetic.
        object.__setattr__(self, "period_slots", int(self.period_slots))

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        sign = self._schedule_sign(int(context.t))
        if sign == 0:
            # Schedule boundary: no perturbation this slot. We still
            # call shift_report_by_db with delta=0 so the CQI is
            # re-quantized through the same code path as nonzero
            # slots; this keeps the field transformations identical
            # in shape regardless of where in the cycle we are.
            # That said, delta=0 is a no-op in shift_report_by_db,
            # so the returned report is field-equal to ``honest``.
            return shift_report_by_db(honest, delta_db=0.0)
        return shift_report_by_db(honest, delta_db=sign * self.amplitude_db)

    def _schedule_sign(self, t: int) -> int:
        """Return ``sgn(sin(2 pi t / T))`` as ``-1``, ``0``, or ``+1``.

        Uses :func:`math.sin` directly rather than NumPy so this
        helper has no array-dispatch overhead -- the harness calls
        it once per slot, and per-slot allocations dominate run
        time at scale.

        The boundary cases ``t = 0, T/2, T, ...`` map to
        ``sin(...) == 0`` (within floating-point rounding). NumPy's
        ``np.sign(0.0)`` returns ``0``, which we replicate by
        thresholding against a tiny epsilon.
        """
        s = math.sin(2.0 * math.pi * t / self.period_slots)
        if s > 1e-12:
            return +1
        if s < -1e-12:
            return -1
        return 0

    @property
    def attack_label(self) -> str:
        """Label including amplitude and period.

        Format: ``"oscillatory.<amp>dB.T<period>"`` e.g.
        ``"oscillatory.6dB.T4"``. The trace recorder uses this so
        Phase 4 RQ1 sweeps can disambiguate runs by both axes.
        """
        return f"{self.name}.{self.amplitude_db:g}dB.T{self.period_slots}"
