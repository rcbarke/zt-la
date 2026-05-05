"""Over-reporting attack (Phase 2 Sprint 4).

Implements threat model Sec. 5.1: the adversary systematically
inflates reported CQI/SINR. Per the spec::

    x_hat_t = f_rep(x_t) + (+delta_over)

Effect on the scheduler: an aggressive MCS or rank that the channel
cannot support, leading to BLER spikes and HARQ retransmissions.

The dB shift is applied via :func:`attacks.base.shift_report_by_db`,
which both shifts ``sinr_reconstructed_db`` by exactly
``+strength_db`` and re-derives the CQI from the perturbed SINR.
The new ``cqi`` is *not* generally consistent with the perturbed
``sinr_reconstructed_db`` (it snaps to the bucket lower edge of the
inflated SINR), and that intentional residual is what the verifier
in Phase 5 detects.

Sweep range
-----------
Per ``configs/attacks/over_report.yaml`` (Phase 3), the strength
sweep covers ``0.0..15.0 dB`` in 1 dB increments. ``0.0 dB`` is
useful as a sanity check (the operator is then a no-op delta) but
:class:`attacks.null.NullAttack` is the canonical zero-strength
baseline because it is also RNG-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, shift_report_by_db

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["OverReportAttack"]


@dataclass
class OverReportAttack(AttackOperator):
    """Over-report by ``+strength_db`` on every slot.

    Parameters
    ----------
    strength_db
        Positive dB shift applied to the honest
        ``sinr_reconstructed_db`` on every call. Sweep range per
        threat model Sec. 5.1 is ``0..15 dB``.

    Notes
    -----
    The dataclass is *not* frozen because Hydra instantiation
    occasionally rebinds fields after construction (e.g., to apply
    a sweep override). The operator's behavior depends only on
    ``strength_db`` so this is safe; we just rely on convention
    that the harness does not mutate the field mid-run.
    """

    strength_db: float = 0.0
    name: str = "over_report"

    def __post_init__(self) -> None:
        if self.strength_db < 0:
            raise ValueError(
                f"OverReportAttack.strength_db must be >= 0; got "
                f"{self.strength_db}. For the symmetric attack use "
                "UnderReportAttack."
            )

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        # Over-reporting is stateless across slots; ``context`` is
        # accepted for protocol uniformity but unused.
        del context
        return shift_report_by_db(honest, delta_db=+self.strength_db)

    @property
    def attack_label(self) -> str:
        """Strength-suffixed label, e.g. ``"over_report.6dB"``."""
        return f"{self.name}.{self.strength_db:g}dB"
