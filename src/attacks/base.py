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

Phase 3 Sprint 1: RI / PMI / HARQ extensions
--------------------------------------------
Sprint 1 adds three perturbation surfaces beyond the dB-SINR field:

* **RI** (Rank Indicator) -- perturbed by
  :class:`attacks.ri_inflate.RIInflateAttack` and
  :class:`attacks.ri_deflate.RIDeflateAttack`. The replacement
  helper is :func:`replace_ri`.
* **PMI** (Precoding Matrix Indicator) -- perturbed by
  :class:`attacks.pmi_randomize.PMIRandomizeAttack`. The replacement
  helper is :func:`replace_pmi`.
* **HARQ feedback** -- perturbed by
  :class:`attacks.harq_tamper.HARQTamperAttack`. This sits on a
  different signal entirely (gNB-internal post-decode ACK/NACK
  rather than the UE-side CSI report), so :class:`AttackOperator`
  exposes :meth:`apply_harq` with a default pass-through
  implementation. Only HARQ-side operators override it.

Statelessness vs. stateful operators
------------------------------------
Most operators are stateless across slots (over-reporting,
under-reporting, null, ri_inflate, ri_deflate). Several are stateful:

* Oscillatory tampering carries a phase counter so the
  ``sgn(sin(2 pi t / T))`` schedule can be advanced from harness-
  side ``t`` rather than relying on a hidden side-channel.
* Targeted-tail uses a predicate that may itself be stateful (e.g.
  "fire only on the first deadline-aligned slot of each frame").
* PMI-randomize and HARQ-tamper own internal NumPy ``Generator``
  instances seeded at construction; their per-slot draws are
  reproducible under a fixed seed.

For paired-experiment soundness, all per-operator state is owned
by the operator instance. Two paired runs that share an attack
configuration must construct two separate operator instances with
the same constructor arguments; the harness's paired-experiment
runner does this naturally by re-instantiating attacks at the start
of each leg.

References
----------
* ``docs/threat_model.md`` Sec. 5: formal definitions of the four
  CSI attack classes and the fifth (HARQ tampering, Sec. 5.5)
  that subclass :class:`AttackOperator`.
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
    "HarqTamperResult",
    "replace_pmi",
    "replace_ri",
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

    This is the shared core of the four CSI threat-model attacks (the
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
    5. Leaves the Phase 3 RI / PMI fields untouched. The
       :func:`replace_ri` and :func:`replace_pmi` helpers below
       perturb those independently so a composite attack can target
       both the dB and integer-field surfaces.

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


def replace_ri(
    honest: CSIReport,
    *,
    ri: int,
) -> CSIReport:
    """Build an attacked :class:`CSIReport` with a new Rank Indicator.

    Phase 3 Sprint 1 helper for the RI-tampering operators
    (:class:`attacks.ri_inflate.RIInflateAttack` and
    :class:`attacks.ri_deflate.RIDeflateAttack`). Mirrors the design
    of :func:`shift_report_by_db`: the operator does the bounds
    arithmetic, this helper does the ``dataclasses.replace`` with the
    integer RI.

    Unlike :func:`shift_report_by_db`, this helper does **not** touch
    the CQI / SINR / spectral-efficiency fields. RI tampering is a
    pure spatial-multiplexing perturbation; the scalar CQI / SINR
    consistency is preserved on purpose so the verifier in Phase 5
    can learn to distinguish "lied about rank" from "lied about
    SINR" as separate residuals.

    Parameters
    ----------
    honest
        The benign :class:`CSIReport` to perturb. Not mutated.
    ri
        New Rank Indicator value. The caller is responsible for
        bounds clipping (``min(ri_max, ri + delta_r)`` for inflate;
        ``max(1, ri - delta_r)`` for deflate). This helper does
        not enforce ``ri >= 1`` so callers can also use it to model
        protocol-violating reports if needed for a verifier
        ablation; the standard attack operators clip first.

    Returns
    -------
    CSIReport
        A new frozen :class:`CSIReport` with ``ri`` set to the new
        value and every other field (including ``pmi``) preserved.
    """
    return replace(honest, ri=int(ri))


def replace_pmi(
    honest: CSIReport,
    *,
    pmi: int,
) -> CSIReport:
    """Build an attacked :class:`CSIReport` with a new PMI codebook index.

    Phase 3 Sprint 1 helper for
    :class:`attacks.pmi_randomize.PMIRandomizeAttack`. Same shape as
    :func:`replace_ri`: the operator chooses the codebook index
    (typically a uniform draw conditioned on the current RI), this
    helper installs it. CQI / SINR / RI fields are preserved.

    Parameters
    ----------
    honest
        The benign :class:`CSIReport` to perturb. Not mutated.
    pmi
        New Precoding Matrix Indicator value (codebook index). The
        caller is responsible for ensuring this is a valid index
        for the current ``honest.ri`` per the chosen codebook
        configuration.

    Returns
    -------
    CSIReport
        A new frozen :class:`CSIReport` with ``pmi`` set to the new
        value and every other field preserved.
    """
    return replace(honest, pmi=int(pmi))


# ---------------------------------------------------------------------------
# HARQ-side perturbation result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HarqTamperResult:
    """Output of :meth:`AttackOperator.apply_harq`.

    The HARQ-tampering surface is structurally distinct from the CSI-
    report surface (different signal, different injection point in
    the harness loop), so we return a small structured result rather
    than reusing the :class:`feedback.csi_report.CSIReport` shape.

    Attributes
    ----------
    harq_feedback
        The (possibly tampered) HARQ feedback value the controller
        should consume this slot. Sionna convention: ``-1`` missing,
        ``0`` NACK, ``1`` ACK. The pass-through default returns the
        input value unchanged.
    is_tampered
        ``True`` iff this slot's HARQ feedback was perturbed (i.e.
        ``harq_feedback != input_harq_feedback`` after the operator
        ran). Encoded as a separate flag so the verifier in Phase 5
        has a ground-truth label for the
        :attr:`harness.schema.WheatleyCSIRecord.harq_tampered`
        column without having to re-derive it from the
        ``decoded`` / ``harq_feedback`` pair.
    """

    harq_feedback: int
    is_tampered: bool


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

    Phase 3 Sprint 1 adds five more concrete classes:

    * ``"ri_inflate"``     -- :class:`attacks.ri_inflate.RIInflateAttack`
    * ``"ri_deflate"``     -- :class:`attacks.ri_deflate.RIDeflateAttack`
    * ``"pmi_randomize"``  -- :class:`attacks.pmi_randomize.PMIRandomizeAttack`
    * ``"harq_tamper"``    -- :class:`attacks.harq_tamper.HARQTamperAttack`
    * ``"composite"``      -- :class:`attacks.composite.CompositeAttack`

    Subclasses should keep their constructor arguments serializable
    as plain Python types (Hydra-friendly) so the Phase 3 sweep can
    drive them from YAML.

    The two-method contract
    -----------------------
    Phase 2 used a single-method contract: every operator implements
    :meth:`apply` (CSI report in, CSI report out). Phase 3 Sprint 1
    adds :meth:`apply_harq` to support HARQ-side tampering, which is
    a structurally different perturbation surface (gNB-internal
    post-decode ACK/NACK rather than the UE-side report). The
    default implementation is a pass-through, so existing CSI-only
    operators do not need to override it. The
    :class:`attacks.harq_tamper.HARQTamperAttack` operator overrides
    :meth:`apply_harq` and inherits the pass-through :meth:`apply`
    via a CSI-side no-op (it returns the honest report unchanged).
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
            via :func:`dataclasses.replace`,
            :func:`shift_report_by_db`, :func:`replace_ri`, or
            :func:`replace_pmi`.
        context
            Per-slot :class:`AttackContext`. Stateful operators read
            ``context.t`` to advance their schedule.

        Returns
        -------
        CSIReport
            Either ``honest`` itself (if the operator chose not to
            fire on this slot) or a new perturbed report.
        """

    def apply_harq(
        self,
        *,
        decoded: bool,
        harq_feedback: int,
        context: AttackContext,
    ) -> HarqTamperResult:
        """Return the (possibly tampered) HARQ feedback for this slot.

        Default implementation is a pass-through: the input
        ``harq_feedback`` is returned unmodified with
        ``is_tampered=False``. Phase 2 CSI-only operators inherit
        this default. Only :class:`attacks.harq_tamper.HARQTamperAttack`
        and the :class:`attacks.composite.CompositeAttack` chaining
        wrapper override it.

        Parameters
        ----------
        decoded
            PHY-truth decode outcome at this slot. Provided so HARQ
            operators can implement decode-conditional flips (e.g.
            "only flip ACKs to NACKs", which biases OLLA into rapid
            ramp-down even on a healthy channel) in addition to the
            symmetric ACK<->NACK Bernoulli flip.
        harq_feedback
            The HARQ feedback value the controller would consume in
            the absence of tampering. Sionna convention: ``-1``
            missing, ``0`` NACK, ``1`` ACK.
        context
            Per-slot :class:`AttackContext`. Forwarded for protocol
            uniformity even though the default does not consult it.

        Returns
        -------
        HarqTamperResult
            ``(harq_feedback=harq_feedback, is_tampered=False)`` for
            the pass-through default; HARQ-tampering operators
            override.
        """
        del decoded, context  # unused in the pass-through default
        return HarqTamperResult(harq_feedback=int(harq_feedback), is_tampered=False)

    @property
    def attack_label(self) -> str:
        """Short string used by the trace recorder for this slot.

        Concrete operators may override if they want a strength-
        suffixed label (e.g. ``"over_report.6dB"``); the default
        returns the class-level :attr:`name` verbatim.
        """
        return self.name
