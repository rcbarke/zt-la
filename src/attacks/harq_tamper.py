"""HARQ tampering attack (Phase 3 Sprint 1).

Implements threat model Sec. 5.5: the adversary intercepts the
post-decode HARQ ACK/NACK on the gNB-internal feedback path and
probabilistically flips it before it reaches the controller. Per
the spec::

    harq_t = decoded_t XOR b_t,    b_t ~ Bernoulli(p_flip)

This is the *displaced threat surface* the SALAD-immunity finding
from Phase 2 surfaces. Vanilla CQI-agnostic SALAD does not consume
the CSI report, so the four CSI-tampering classes (Secs. 5.1-5.4)
are structurally inert against it at the MCS layer. SALAD does,
however, consume HARQ feedback as its only input -- so HARQ
tampering is the operator under which SALAD's MCS column actually
diverges from the paired null leg, providing the empirical anchor
for the Sprint 7 acceptance gate.

CSI-side behavior
-----------------
The HARQ surface is structurally distinct from the CSI report
surface: it is a gNB-internal signal, not a UE report. This
operator therefore implements the Phase 3 Sprint 1 two-method
contract: :meth:`apply` is a CSI-side no-op (the honest report is
returned unchanged), and :meth:`apply_harq` does the actual flip
work.

Sentinel handling
-----------------
The Sionna convention used by the harness encodes HARQ feedback as
an integer in ``{-1, 0, 1}``:

* ``-1`` -- no HARQ outcome available (non-DL slot, unscheduled UE,
  or the controller's first-call carryover).
* ``0``  -- NACK.
* ``1``  -- ACK.

The flip is applied only on slots where the input is ``0`` or
``1``. ``-1`` (missing) is passed through unchanged because there
is nothing to flip; flipping a missing sentinel into a valid
ACK / NACK would be a more aggressive *fabrication* attack rather
than a *flip* attack, and the threat-model formalization is the
flip variant. The trace recorder still flags ``is_tampered=False``
on these slots so the per-slot ground-truth label remains accurate.

Optional decode-conditional bias
--------------------------------
The standard formalization is symmetric: ``p_flip`` is the same
probability for ACK->NACK and NACK->ACK. A future extension may
add an asymmetric variant (``p_ack_to_nack`` and
``p_nack_to_ack`` separately) so the operator can model "lie only
about good decodes" or "lie only about bad decodes". Sprint 1
ships the symmetric variant only; the asymmetric variant is
tracked as future work in the same module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from attacks.base import AttackContext, AttackOperator, HarqTamperResult

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["HARQTamperAttack"]


@dataclass
class HARQTamperAttack(AttackOperator):
    """Probabilistically flip HARQ ACK<->NACK before the controller reads it.

    Parameters
    ----------
    p_flip
        Probability of flipping the HARQ feedback on any given
        slot, in ``[0.0, 0.5]``. ``0.0`` is a no-op (useful as a
        sanity check); ``0.5`` is the maximum useful strength
        (above 0.5 the attacker is just consistently inverting,
        which is observable as a sign-flipped reward signal and
        easier for the verifier to detect; the threat-model
        formalization caps at 0.5).
    seed
        Optional integer seed for the per-operator NumPy
        ``Generator``. ``None`` means "fresh non-reproducible
        seed".

    Notes
    -----
    Stateful: owns a ``np.random.default_rng``. Each
    :meth:`apply_harq` call advances the RNG, and a paired-run
    null leg (which constructs a fresh
    :class:`attacks.null.NullAttack`, *not* a fresh
    :class:`HARQTamperAttack` with ``p_flip=0``) does not advance
    this RNG. For paired-run reproducibility, the operator's
    initial state is fixed by ``seed``; the ``p_flip=0`` variant
    of the operator still advances its RNG once per slot, so a
    same-seed run with ``p_flip=0`` matches a same-seed run with
    ``p_flip > 0`` slot-for-slot until a Bernoulli draw differs.
    """

    p_flip: float = 0.0
    seed: int | None = None
    name: str = "harq_tamper"

    def __post_init__(self) -> None:
        p = float(self.p_flip)
        if not (0.0 <= p <= 0.5):
            raise ValueError(
                f"HARQTamperAttack.p_flip must be in [0.0, 0.5]; "
                f"got {self.p_flip}. Strengths above 0.5 amount to a "
                "consistent inversion and are out of scope for the "
                "threat-model formalization (Sec. 5.5)."
            )
        object.__setattr__(self, "p_flip", p)
        # Per-operator RNG, isolated from any global numpy state.
        rng = np.random.default_rng(self.seed)
        object.__setattr__(self, "_rng", rng)

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        # CSI-side no-op: HARQ tampering operates on the gNB-internal
        # feedback path, not the UE-side report. Returning the same
        # object (rather than a field-equal copy) preserves the
        # injector's ``is_attacked is not honest`` invariant on the
        # CSI side -- :class:`attacks.composite.CompositeAttack`
        # still wires the slot's ``harq_tampered`` flag from
        # :meth:`apply_harq` regardless of CSI-side behavior.
        del context
        return honest

    def apply_harq(
        self,
        *,
        decoded: bool,
        harq_feedback: int,
        context: AttackContext,
    ) -> HarqTamperResult:
        del context, decoded
        h_int = int(harq_feedback)
        # Always advance the RNG, even on missing-feedback slots,
        # so paired runs share a slot-aligned RNG trajectory. Without
        # this, a null leg and an attacked leg that differ only in
        # which slots produce missing-HARQ would diverge in their
        # RNG state and the acceptance test's bit-for-bit checks
        # would become flaky.
        draw = float(self._rng.random())
        if h_int not in (0, 1):
            # Missing-feedback sentinel: pass through. See module
            # docstring for the rationale.
            return HarqTamperResult(harq_feedback=h_int, is_tampered=False)
        if draw < self.p_flip:
            flipped = 1 - h_int  # ACK <-> NACK; -1 already handled above
            return HarqTamperResult(harq_feedback=int(flipped), is_tampered=True)
        return HarqTamperResult(harq_feedback=h_int, is_tampered=False)

    @property
    def attack_label(self) -> str:
        """Probability-suffixed label, e.g. ``"harq_tamper.p0.2"``."""
        return f"{self.name}.p{self.p_flip:g}"
