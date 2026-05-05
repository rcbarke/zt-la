"""Under-reporting attack (Phase 2 Sprint 4).

Implements threat model Sec. 5.2: the adversary systematically
deflates reported CQI/SINR. Per the spec::

    x_hat_t = f_rep(x_t) + (-delta_under)

Effect on the scheduler: an unnecessarily conservative MCS or rank,
leading to throughput collapse and resource waste. Other deadline-
bound traffic on the cell may be starved of resources.

This is the symmetric counterpart of
:class:`attacks.over_report.OverReportAttack`. The two share their
implementation through :func:`attacks.base.shift_report_by_db`;
they differ only in the sign of the dB delta they apply.

Sweep range
-----------
Per ``configs/attacks/under_report.yaml`` (Phase 3), the strength
sweep covers ``0.0..15.0 dB`` in 1 dB increments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, shift_report_by_db

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["UnderReportAttack"]


@dataclass
class UnderReportAttack(AttackOperator):
    """Under-report by ``-strength_db`` on every slot.

    Parameters
    ----------
    strength_db
        Positive dB magnitude applied as a negative shift to the
        honest ``sinr_reconstructed_db`` on every call. Stored as a
        positive scalar so a sweep can drive both
        :class:`OverReportAttack` and :class:`UnderReportAttack`
        with the same ``strength_db`` axis.
    """

    strength_db: float = 0.0
    name: str = "under_report"

    def __post_init__(self) -> None:
        if self.strength_db < 0:
            raise ValueError(
                f"UnderReportAttack.strength_db must be >= 0 (it is "
                f"the magnitude; the sign is applied internally); "
                f"got {self.strength_db}."
            )

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        del context
        return shift_report_by_db(honest, delta_db=-self.strength_db)

    @property
    def attack_label(self) -> str:
        """Strength-suffixed label, e.g. ``"under_report.6dB"``."""
        return f"{self.name}.{self.strength_db:g}dB"
