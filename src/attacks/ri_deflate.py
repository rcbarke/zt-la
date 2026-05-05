"""Rank-deflation attack (Phase 3 Sprint 1).

Implements the RI-shift variant of threat model Sec. 5.2: the
adversary deflates the reported Rank Indicator while leaving CQI /
SINR untouched. Per the spec::

    RI_hat_t = max(1, RI_t - Delta_r)

Effect on the scheduler: the gNB believes the channel cannot
support spatial multiplexing layers it actually can, and selects
an unnecessarily conservative rank. Even when the CQI / SINR report
remains plausible, the post-attack scheduling is throughput-limited
by the false rank floor. RI-deflation is the operator under which
``RUE_sched`` drops sharpest while ``RUE_good`` may stay near
baseline (the resource-waste signature in ``docs/metrics.md``
Sec. 4.2.5): per-layer goodput is unaffected on the layers that do
schedule, but the missing layers are simply absent.

This is the symmetric counterpart of
:class:`attacks.ri_inflate.RIInflateAttack`. The two share their
implementation through :func:`attacks.base.replace_ri`; they differ
only in the sign and in whether they clip against the upper or
lower bound of the rank range.

Composability with CSI attacks
------------------------------
:class:`RIDeflateAttack` is composable with
:class:`attacks.under_report.UnderReportAttack` via
:class:`attacks.composite.CompositeAttack`. The joint operator
realizes the full formalization in ``docs/threat_model.md`` Sec. 5.2:
both ``sinr_reconstructed_db`` and ``ri`` are shifted downward in
the same slot.

Bounds
------
The operator clips at ``max(ri_min, ri - strength)``. ``ri_min``
defaults to ``1`` because rank 0 is not a valid 5G NR transmission
(it would imply no scheduled transmission, which the harness models
via ``num_allocated_re == 0`` rather than a zero-rank report).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, replace_ri

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["RIDeflateAttack"]


@dataclass
class RIDeflateAttack(AttackOperator):
    """Deflate the reported RI by ``-strength`` on every slot.

    Parameters
    ----------
    strength
        Non-negative integer rank delta. The post-attack RI is
        ``max(ri_min, honest.ri - strength)``. ``strength=0`` is
        permitted and produces an unconditional no-op.
    ri_min
        Lower bound for the post-attack RI. Defaults to ``1``
        because RI must be a valid 5G NR rank for the controller
        to consume.

    Notes
    -----
    Stateless: like :class:`attacks.under_report.UnderReportAttack`,
    this operator's behavior depends only on its construction
    arguments, so two paired runs sharing a config produce
    bit-identical results.
    """

    strength: int = 1
    ri_min: int = 1
    name: str = "ri_deflate"

    def __post_init__(self) -> None:
        if int(self.strength) < 0:
            raise ValueError(
                f"RIDeflateAttack.strength must be >= 0 (it is the "
                f"magnitude; the sign is applied internally); got "
                f"{self.strength}."
            )
        if int(self.ri_min) < 1:
            raise ValueError(
                f"RIDeflateAttack.ri_min must be >= 1; got "
                f"{self.ri_min}. RI = 0 is not a valid 5G NR rank."
            )
        object.__setattr__(self, "strength", int(self.strength))
        object.__setattr__(self, "ri_min", int(self.ri_min))

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        del context
        new_ri = max(int(self.ri_min), int(honest.ri) - int(self.strength))
        if new_ri == int(honest.ri):
            # No-op slot: already at or below the floor.
            return honest
        return replace_ri(honest, ri=new_ri)

    @property
    def attack_label(self) -> str:
        """Strength-suffixed label, e.g. ``"ri_deflate.dr1"``."""
        return f"{self.name}.dr{self.strength}"
