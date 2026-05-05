"""Null (identity) attack operator (Phase 2 Sprint 4).

This module exposes :class:`NullAttack`, the identity operator that
returns its input unchanged. It exists for two reasons:

1. **Paired-experiment soundness.** The paired-experiment runner in
   Sprint 5 runs each configuration twice -- once with the
   configured attack and once with :class:`NullAttack` -- on the
   same channel and HARQ seeds. Any difference in trace metrics
   between the two legs is then attributable solely to the attack;
   if :class:`NullAttack` perturbed anything (e.g., advanced an
   RNG, snapped a CSI report through quantization), the
   "attack-only" diff would be polluted and Phase 4's RQ1 analysis
   would lose its causal isolation.
2. **Sweep uniformity.** Hydra-driven attack sweeps include
   ``attack=null`` as the canonical control leg. Treating it as a
   first-class operator (rather than a special-cased ``None``)
   keeps the harness loop branchless: every slot calls
   ``attack.apply(...)``, full stop.

Implementation notes
--------------------
* The class has **no internal state** and **no RNG**. Two
  ``NullAttack`` instances behave identically; one instance can be
  shared across paired runs without re-instantiation.
* ``apply`` returns the *same* :class:`CSIReport` object it
  received. This is safe because :class:`CSIReport` is frozen
  (``@dataclass(frozen=True)``) -- downstream consumers cannot
  accidentally mutate it. Returning the same object also makes the
  identity property bit-exact for ``is`` comparisons, which the
  Sprint 4 acceptance test asserts as a stronger guarantee than
  field-wise equality.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["NullAttack"]


class NullAttack(AttackOperator):
    """Identity operator. ``apply(honest, ...)`` returns ``honest``.

    Examples
    --------
    >>> null = NullAttack()
    >>> null.apply(report, context=AttackContext(t=42)) is report
    True

    See module docstring for the paired-experiment rationale.
    """

    name: str = "null"

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        # Touch ``context`` so static analyzers see it consumed.
        # NullAttack is intentionally context-agnostic; the harness
        # passes the context for protocol uniformity.
        del context
        return honest
