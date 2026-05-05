"""Common base for adversarial CSI feedback operators (Phase 2 Sprint 4).

This module defines the contract every attack operator in
``src/attacks/`` implements. The contract is intentionally minimal so
the four threat-model classes (over-reporting, under-reporting,
oscillatory, targeted-tail) plus :class:`~attacks.null.NullAttack`
can be substituted at the harness's attack-injection seam without
the harness reasoning about which class it is using.

Where this fits in the pipeline
-------------------------------
The Sprint 5 harness ``step()`` will read::

    honest = reporter.report(sinr_eff_db=sinr_true_db)
    attacked = attack_op.apply(honest, context=ctx)
    mcs = controller.select_mcs(
        sinr_eff_db_reported=attacked.sinr_reconstructed_db,
        ...
    )

The attack operators perturb in the **dB-SINR domain**. The
:attr:`feedback.csi_report.CSIReport.sinr_reconstructed_db` field is
shifted by ``+delta_db`` (or ``-delta_db``); the ``cqi`` field is
re-derived from the perturbed SINR and **the (cqi,
sinr_reconstructed_db) consistency that the honest reporter
maintains is intentionally broken**. The verifier in Phase 5 uses
exactly that residual to detect tampering. The honest fields
``sinr_true_db`` and ``sinr_measured_db`` are left untouched: the
adversary lies about what the UE *reports*, not about what the
channel actually is.

Statelessness vs. stateful operators
------------------------------------
Most operators are stateless across slots (over-reporting,
under-reporting, null). Two are stateful:

* Oscillatory tampering carries a phase counter so the
  ``sgn(sin(2 pi t / T))`` schedule can be advanced from harness-
  side ``t`` rather than relying on a hidden side-channel.
* Targeted-tail uses a predicate that may itself be stateful (e.g.
  "fire only on the first deadline-aligned slot of each frame").

For paired-experiment soundness, all per-operator state is owned
by the operator instance. Two paired runs that share an attack
configuration must construct two separate operator instances with
the same constructor arguments; the harness's paired-experiment
runner does this naturally by re-instantiating attacks at the start
of each leg.

References
----------
* ``docs/threat_model.md`` Sec. 5: formal definitions of the four
  attack classes that subclass :class:`AttackOperator`.
* Closing the Loop Sec. III.B and Table I.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from feedback.csi_report import quantize_sinr_db_to_cqi
from feedback.sinr_estimator import cqi_to_spectral_efficiency

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = [
    "AttackContext",
    "AttackOperator",
    "shift_report_by_db",
]


@dataclass(frozen=True)
class AttackContext:
    """Per-slot context passed to :meth:`AttackOperator.apply`.

    Sprint 4 uses only ``t`` (slot index). Sprint 5+ widens this with
    queue-state and deadline-context fields so URLLC-aware predicates
    in :mod:`attacks.targeted_tail` can fire conditional on
    deadline-bound traffic. The frozen-dataclass shape keeps the
    contract stable: adding fields is forward-compatible because
    the existing operators only read what they consult.

    Attributes
    ----------
    t
        Slot index. Starts at ``0`` and increments once per harness
        step. Used by :class:`attacks.oscillatory.OscillatoryAttack`
        for its phase schedule and by
        :class:`attacks.targeted_tail.TargetedTailAttack`'s default
        slot-indexed predicates.
    """

    t: int = 0


def shift_report_by_db(
    honest: CSIReport,
    *,
    delta_db: float,
) -> CSIReport:
    """Build an attacked :class:`CSIReport` from an honest one.

    This is the shared core of all four threat-model attacks (the
    only difference between them is *what* delta they pass and
    *when* they pass it). The function:

    1. Shifts ``sinr_reconstructed_db`` by exactly ``delta_db``.
       This guarantees bit-for-bit equality with the configured
       attack strength -- the Sprint 4 acceptance test (a)
       requirement.
    2. Re-quantizes the perturbed SINR to a new CQI using the same
       table the honest reporter used (so attacks are table-aware).
    3. Updates ``spectral_efficiency`` to match the new CQI.
    4. Leaves the **honest** fields ``sinr_true_db`` and
       ``sinr_measured_db`` untouched. The adversary is lying about
       the report, not rewriting the channel.

    Note that step (2) intentionally produces an "inconsistent" CQI
    relative to ``sinr_reconstructed_db`` -- the threshold of the
    new CQI bucket is *not* equal to the perturbed SINR in general.
    The honest reporter maintains that consistency; attacks break it
    on purpose so the verifier has a residual to detect.

    Parameters
    ----------
    honest
        The benign :class:`CSIReport` to perturb. Not mutated.
    delta_db
        Signed dB shift applied to ``sinr_reconstructed_db``.
        ``+`` for over-reporting, ``-`` for under-reporting,
        ``+/-`` alternating for oscillatory, ``+`` (typically) gated
        by an event predicate for targeted-tail.

    Returns
    -------
    CSIReport
        A new frozen :class:`CSIReport` with the four fields above
        updated and the rest copied verbatim.
    """
    new_sinr_db = honest.sinr_reconstructed_db + float(delta_db)
    new_cqi = quantize_sinr_db_to_cqi(new_sinr_db, cqi_table=honest.cqi_table)
    new_se = cqi_to_spectral_efficiency(new_cqi, cqi_table=honest.cqi_table)
    return replace(
        honest,
        cqi=int(new_cqi),
        sinr_reconstructed_db=float(new_sinr_db),
        spectral_efficiency=float(new_se),
    )


class AttackOperator(ABC):
    """Common contract for adversarial-feedback operators.

    Every concrete attack class implements :meth:`apply` and exposes
    a class-level :attr:`name` used by the harness's trace recorder
    to label each attacked slot. The class label matches the spec
    table identifiers in ``docs/threat_model.md`` Sec. 6:

    * ``"null"``           -- :class:`attacks.null.NullAttack`
    * ``"over_report"``    -- :class:`attacks.over_report.OverReportAttack`
    * ``"under_report"``   -- :class:`attacks.under_report.UnderReportAttack`
    * ``"oscillatory"``    -- :class:`attacks.oscillatory.OscillatoryAttack`
    * ``"targeted_tail"``  -- :class:`attacks.targeted_tail.TargetedTailAttack`

    Subclasses should keep their constructor arguments serializable
    as plain Python types (Hydra-friendly) so the Phase 3 sweep can
    drive them from YAML.
    """

    #: Class-level short name used by the trace recorder. Must be
    #: unique across all concrete operators.
    name: str = "abstract"

    @abstractmethod
    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        """Return the (possibly perturbed) report for this slot.

        Parameters
        ----------
        honest
            Honest :class:`CSIReport` from the UE-side reporter.
            Must not be mutated; subclasses construct a new report
            via :func:`dataclasses.replace` or
            :func:`shift_report_by_db`.
        context
            Per-slot :class:`AttackContext`. Stateful operators read
            ``context.t`` to advance their schedule.

        Returns
        -------
        CSIReport
            Either ``honest`` itself (if the operator chose not to
            fire on this slot) or a new perturbed report.
        """

    @property
    def attack_label(self) -> str:
        """Short string used by the trace recorder for this slot.

        Concrete operators may override if they want a strength-
        suffixed label (e.g. ``"over_report.6dB"``); the default
        returns the class-level :attr:`name` verbatim.
        """
        return self.name
