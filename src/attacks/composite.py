"""Composite attack -- chain multiple operators in declaration order (Phase 3 Sprint 1).

Implements the :class:`CompositeAttack` operator that takes a list
of :class:`attacks.base.AttackOperator` instances and applies them
in declaration order, threading both the CSI-side
(:meth:`AttackOperator.apply`) and the HARQ-side
(:meth:`AttackOperator.apply_harq`) results through each stage.

Why this exists
---------------
The Phase 3 Sprint 0 threat-model expansion enumerates the RI-shift
variant of over-/under-reporting (Sec. 5.1 / 5.2). The full
formalization there inflates *both* CQI/SINR and rank in the same
slot::

    x_hat_t = f_rep(x_t) + (+delta_over)
    RI_hat_t = min(RI_max, RI_t + Delta_r)

Phase 3 Sprint 1 ships those as separate operators
(:class:`attacks.over_report.OverReportAttack` and
:class:`attacks.ri_inflate.RIInflateAttack`) so they can be tested
independently. :class:`CompositeAttack` is the wrapper that re-
joins them into a single attack-from-the-harness's-perspective::

    composite = CompositeAttack(
        operators=[
            OverReportAttack(strength_db=6.0),
            RIInflateAttack(strength=1, ri_max=4),
        ],
    )

The harness loop calls ``composite.apply(honest, context=ctx)``
once and gets a report with both perturbations applied. The trace
recorder logs ``attack_label_id = ATTACK_LABEL_REGISTRY['composite']``
(Phase 3 Sprint 0 schema) regardless of which operators are inside.

Composition with HARQ tampering
-------------------------------
:class:`CompositeAttack` also chains :meth:`apply_harq`. This
allows compositions like ``[over_report, harq_tamper]`` where the
adversary perturbs both the CSI report (over-reporting CQI) and
the post-decode feedback (flipping ACK/NACK). The ``is_tampered``
flag from any HARQ-side operator in the chain propagates: if any
stage flipped, the final result is flagged ``is_tampered=True``.

Apply order semantics
---------------------
Operators are applied left-to-right. For pure-CSI compositions
this is meaningful only when one operator depends on a field
another operator has perturbed (e.g. a hypothetical
``rank_aware_over_report`` that reads ``ri`` to scale its dB
shift). The Sprint 1 operators are field-disjoint
(``over_report`` touches CQI/SINR/SE, ``ri_inflate`` touches RI,
``pmi_randomize`` touches PMI, ``harq_tamper`` is a CSI no-op), so
order does not affect the result for the standard compositions.

Identity and null-equivalence
-----------------------------
Composing with :class:`attacks.null.NullAttack` is the identity:
``CompositeAttack([NullAttack(), op])`` and
``CompositeAttack([op, NullAttack()])`` and ``op`` are field-equal
on every slot for every operator ``op``. This is the property the
Sprint 1 acceptance test (c) exercises.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, HarqTamperResult

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["CompositeAttack"]


@dataclass
class CompositeAttack(AttackOperator):
    """Chain multiple :class:`AttackOperator` instances in order.

    Parameters
    ----------
    operators
        Sequence of :class:`AttackOperator` instances to apply in
        order. Must be non-empty. The same operator instance can
        appear more than once (e.g. for "double over-report" with
        two stacked :class:`OverReportAttack` instances), though
        the more idiomatic configuration in that case is a single
        operator with twice the strength.

    Notes
    -----
    The composite's :attr:`attack_label` is a ``+``-joined
    concatenation of the inner operators' labels, prefixed with
    ``"composite["`` and suffixed with ``"]"``. For example,
    ``CompositeAttack([OverReportAttack(6.0), RIInflateAttack(1)])``
    produces the label ``"composite[over_report.6dB+ri_inflate.dr1]"``.
    The trace recorder's integer ID for this attack remains the
    canonical ``ATTACK_LABEL_REGISTRY['composite']`` regardless of
    the inner operators -- the inner labels live in run metadata
    rather than in the per-slot integer column.
    """

    operators: Sequence[AttackOperator] = field(default_factory=list)
    name: str = "composite"

    def __post_init__(self) -> None:
        if not self.operators:
            raise ValueError(
                "CompositeAttack.operators must be a non-empty "
                "sequence of AttackOperator instances. For an "
                "identity attack use NullAttack() directly."
            )
        for op in self.operators:
            if not isinstance(op, AttackOperator):
                raise TypeError(
                    "CompositeAttack.operators entries must be "
                    f"AttackOperator instances; got {type(op).__name__}."
                )
        # Freeze the sequence into a tuple so callers cannot mutate
        # the chain after construction (which would break paired-run
        # reproducibility). dataclass.replace would copy the inner
        # mutable; this avoids that footgun.
        object.__setattr__(self, "operators", tuple(self.operators))

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        report = honest
        for op in self.operators:
            report = op.apply(report, context=context)
        return report

    def apply_harq(
        self,
        *,
        decoded: bool,
        harq_feedback: int,
        context: AttackContext,
    ) -> HarqTamperResult:
        h = int(harq_feedback)
        any_tampered = False
        for op in self.operators:
            result = op.apply_harq(
                decoded=decoded,
                harq_feedback=h,
                context=context,
            )
            h = int(result.harq_feedback)
            any_tampered = any_tampered or bool(result.is_tampered)
        return HarqTamperResult(harq_feedback=h, is_tampered=any_tampered)

    @property
    def attack_label(self) -> str:
        """Bracketed concatenation, e.g. ``"composite[over_report.6dB+ri_inflate.dr1]"``."""
        inner = "+".join(op.attack_label for op in self.operators)
        return f"{self.name}[{inner}]"
