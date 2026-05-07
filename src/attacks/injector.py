"""Attack injection seam for the harness loop (Phase 2 Sprint 4).

This module provides :class:`AttackInjector`, a thin wrapper that
combines a :class:`feedback.csi_report.HonestCSIReport` and an
:class:`attacks.base.AttackOperator` into the single per-slot call
the Sprint 5 harness will use.

Why a separate injector class?
------------------------------
The harness's ``step()`` reads
``sinr_eff_feedback = injector(sinr_eff_db, t)`` and gets back a
``(CSIReport, attack_label)`` tuple. The trace recorder consumes
the label so each slot's attack-class assignment is materialized
in the Wheatley-CSI dataset without the harness loop branching on
the attack type.

The injector also owns the per-slot label emission so attacks do
not need to know about the trace recorder, and the trace recorder
does not need to know about attacks. Each side has a single thin
contract with the injector in the middle.

Sprint 4 vs. Sprint 5 scope
---------------------------
Sprint 4 ships :class:`AttackInjector` plus a per-slot
``InjectionResult`` named-tuple. Sprint 5 will:

* Hook the injector into the offline runner's per-slot step.
* Widen :class:`~attacks.base.AttackContext` with URLLC queue and
  deadline state so :mod:`attacks.targeted_tail` predicates can
  fire on operationally meaningful events.
* Add MAC-side injection points for the SRK online runner
  (Phase 9), where the same operator + injector pair plug into
  OAI's MAC scheduler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

    from attacks.base import AttackOperator
    from feedback.csi_report import CSIReport, HonestCSIReport

__all__ = ["AttackInjector", "InjectionResult"]


@dataclass(frozen=True)
class InjectionResult:
    """One slot's worth of attack-injection output.

    Attributes
    ----------
    honest
        The honest :class:`CSIReport` produced by the UE-side
        reporter, unmutated. The trace recorder logs both
        ``honest`` and ``attacked`` so paired analyses can
        examine the per-slot delta.
    attacked
        The :class:`CSIReport` after the attack operator's
        :meth:`apply` returned. Equal to ``honest`` (or even the
        same object) under :class:`attacks.null.NullAttack` and
        on slots where a stateful operator chose not to fire.
    attack_label
        Trace-recorder label string, e.g. ``"null"``,
        ``"over_report.6dB"``, ``"oscillatory.6dB.T4"``,
        ``"targeted_tail.6dB.fire_every_5_slots"``.
    is_attacked
        ``True`` iff ``attacked is not honest`` *or* the field
        contents diverge. Encoded as a separate flag so the
        verifier in Phase 5 has a ground-truth label without
        having to re-derive it from the dataclass diff.
    """

    honest: CSIReport
    attacked: CSIReport
    attack_label: str
    is_attacked: bool


class AttackInjector:
    """Combine a :class:`HonestCSIReport` and an :class:`AttackOperator`.

    Parameters
    ----------
    reporter
        UE-side honest CSI reporter. Owns the measurement-noise RNG.
    attack
        Attack operator. May be :class:`attacks.null.NullAttack` for
        the control leg of a paired experiment.
    """

    def __init__(
        self,
        reporter: HonestCSIReport,
        attack: AttackOperator,
    ) -> None:
        self._reporter = reporter
        self._attack = attack

    @property
    def reporter(self) -> HonestCSIReport:
        """The configured honest reporter (read-only)."""
        return self._reporter

    @property
    def attack(self) -> AttackOperator:
        """The configured attack operator (read-only)."""
        return self._attack

    def __call__(
        self,
        *,
        sinr_eff_db: float | torch.Tensor,
        t: int,
        rank: int = 1,
    ) -> InjectionResult:
        """Run the (reporter -> attack) pipeline for one slot.

        Parameters
        ----------
        sinr_eff_db
            True effective SINR ``x_t`` (dB). Forwarded verbatim to
            :meth:`HonestCSIReport.report`.
        t
            Slot index. Forwarded to the attack operator via
            :class:`AttackContext`.
        rank
            Phase 3 Sprint 8.3 multi-rank wiring. Per-UE rank to
            stamp on the honest report. Default ``1`` preserves the
            Sprint 7 SISO byte-equivalence on Tier-B and every
            legacy single-UE call site. Sprint 8.3 multi-rank Tier-A
            channels (CDL-A, ue_rank=2) pass the rank through from
            :class:`harness.UEContext.rank` so ``honest.ri`` equals
            the configured per-UE rank rather than the rank-1 SISO
            default. The attack operator (e.g. RIInflateAttack) sees
            the multi-rank honest report and clips its perturbation
            against its own ``ri_max``; this injector does not
            interpose any rank policy of its own.

        Returns
        -------
        InjectionResult
            Frozen dataclass with the honest report, the attacked
            report, the label, and the ``is_attacked`` flag.
        """
        honest = self._reporter.report(sinr_eff_db=sinr_eff_db, rank=int(rank))
        attacked = self._attack.apply(honest, context=AttackContext(t=int(t)))
        is_attacked = attacked is not honest and attacked != honest
        return InjectionResult(
            honest=honest,
            attacked=attacked,
            attack_label=self._attack.attack_label,
            is_attacked=bool(is_attacked),
        )
