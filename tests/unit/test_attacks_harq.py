"""Phase 3 Sprint 1 -- HARQ-tampering operator acceptance gate.

Exercises :class:`attacks.harq_tamper.HARQTamperAttack` against the
Sprint 1 acceptance criteria:

(a) Deterministic perturbation under a fixed seed. Two operators
    constructed with the same seed and ``p_flip`` must produce
    identical flip sequences across many slots.

(b) Bounds: the flip frequency converges to ``p_flip`` over a
    large sample, the output is always in ``{-1, 0, 1}``, and
    missing-feedback sentinel (``-1``) is passed through with no
    fabrication.

(c) :class:`NullAttack` composition is the identity-on-HARQ:
    NullAttack's default ``apply_harq`` is a pass-through.

(d) The new ``harq_tampered`` field correctly carries the
    ground-truth tampering label: it is True iff the operator
    actually flipped this slot's feedback.

Additionally we cover the structural property that HARQ tampering
is a CSI-side no-op (``apply`` returns the honest report as-is) so
this operator composes correctly inside
:class:`attacks.composite.CompositeAttack`.
"""

from __future__ import annotations

import numpy as np
import pytest

from attacks import (
    AttackContext,
    HARQTamperAttack,
    HarqTamperResult,
    NullAttack,
)
from feedback.csi_report import (
    CSIReport,
    HonestCSIReport,
    HonestCSIReportConfig,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def honest_reporter() -> HonestCSIReport:
    return HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))


@pytest.fixture
def honest_report(honest_reporter: HonestCSIReport) -> CSIReport:
    return honest_reporter.report(sinr_eff_db=15.0)


@pytest.fixture
def ctx() -> AttackContext:
    return AttackContext(t=0)


# ---------------------------------------------------------------------------
# (a) Determinism under fixed seed
# ---------------------------------------------------------------------------


class TestHarqDeterminism:
    """A fixed seed must produce a reproducible flip sequence."""

    def test_same_seed_yields_same_flip_pattern(self, ctx: AttackContext) -> None:
        op1 = HARQTamperAttack(p_flip=0.3, seed=42)
        op2 = HARQTamperAttack(p_flip=0.3, seed=42)
        # 100-slot run on a constant ACK input. The attacker's
        # internal RNG is the only source of variation.
        seq1 = [op1.apply_harq(decoded=True, harq_feedback=1, context=ctx) for _ in range(100)]
        seq2 = [op2.apply_harq(decoded=True, harq_feedback=1, context=ctx) for _ in range(100)]
        for r1, r2 in zip(seq1, seq2, strict=True):
            assert r1.harq_feedback == r2.harq_feedback
            assert r1.is_tampered == r2.is_tampered

    def test_different_seeds_diverge(self, ctx: AttackContext) -> None:
        op1 = HARQTamperAttack(p_flip=0.3, seed=1)
        op2 = HARQTamperAttack(p_flip=0.3, seed=2)
        flips1 = [
            op1.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered
            for _ in range(100)
        ]
        flips2 = [
            op2.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered
            for _ in range(100)
        ]
        assert flips1 != flips2

    def test_zero_p_flip_is_pass_through(self, ctx: AttackContext) -> None:
        """With ``p_flip=0`` the operator never flips. The RNG still
        advances (so paired runs stay aligned) but every output is
        the input unchanged."""
        op = HARQTamperAttack(p_flip=0.0, seed=0)
        for h in (-1, 0, 1):
            for _ in range(50):
                result = op.apply_harq(decoded=True, harq_feedback=h, context=ctx)
                assert result.harq_feedback == h
                assert result.is_tampered is False


# ---------------------------------------------------------------------------
# (b) Bounds and statistical convergence
# ---------------------------------------------------------------------------


class TestHarqBounds:
    """Output is always in {-1, 0, 1}; flip rate converges to p_flip."""

    @pytest.mark.parametrize("input_h", [0, 1])
    def test_output_in_valid_range_for_acks_and_nacks(
        self,
        ctx: AttackContext,
        input_h: int,
    ) -> None:
        op = HARQTamperAttack(p_flip=0.3, seed=0)
        for _ in range(200):
            result = op.apply_harq(decoded=True, harq_feedback=input_h, context=ctx)
            assert result.harq_feedback in (0, 1)

    def test_missing_sentinel_is_passed_through(
        self,
        ctx: AttackContext,
    ) -> None:
        """``-1`` (missing) must never be flipped. The threat-model
        formalization defines flip semantics on the ACK/NACK
        pair only; flipping a missing sentinel into a valid
        ACK/NACK would be a fabrication attack rather than a flip
        attack."""
        op = HARQTamperAttack(p_flip=0.5, seed=0)  # max flip prob
        for _ in range(200):
            result = op.apply_harq(decoded=True, harq_feedback=-1, context=ctx)
            assert result.harq_feedback == -1
            assert result.is_tampered is False

    @pytest.mark.parametrize("p_flip", [0.05, 0.1, 0.2, 0.3, 0.5])
    def test_flip_rate_converges_to_p_flip(
        self,
        ctx: AttackContext,
        p_flip: float,
    ) -> None:
        """Across 5000 ACKs, the empirical flip rate must be within
        +/- 0.03 of the configured ``p_flip``. Wider tolerance than
        a strict statistical test because we want to keep this
        smoke-test fast and tolerant of seed quirks."""
        op = HARQTamperAttack(p_flip=p_flip, seed=0)
        n = 5000
        flips = sum(
            int(op.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered)
            for _ in range(n)
        )
        empirical = flips / n
        assert (
            abs(empirical - p_flip) < 0.03
        ), f"empirical flip rate {empirical:.4f} too far from configured p_flip={p_flip}"

    def test_flip_inverts_ack_to_nack(self, ctx: AttackContext) -> None:
        """When the operator does flip, ACK (1) must become NACK (0)
        and vice versa -- the spec is XOR with a Bernoulli draw,
        so the only valid output is the bit-complement."""
        # Use a high p_flip and a known seed; the first slot where
        # is_tampered=True is the one we examine.
        op = HARQTamperAttack(p_flip=0.5, seed=0)
        seen_ack_to_nack = False
        seen_nack_to_ack = False
        for _ in range(200):
            r1 = op.apply_harq(decoded=True, harq_feedback=1, context=ctx)
            if r1.is_tampered:
                assert r1.harq_feedback == 0
                seen_ack_to_nack = True
            r2 = op.apply_harq(decoded=False, harq_feedback=0, context=ctx)
            if r2.is_tampered:
                assert r2.harq_feedback == 1
                seen_nack_to_ack = True
            if seen_ack_to_nack and seen_nack_to_ack:
                break
        assert seen_ack_to_nack and seen_nack_to_ack


# ---------------------------------------------------------------------------
# (c) NullAttack composition is identity-on-HARQ
# ---------------------------------------------------------------------------


class TestHarqNullComposition:
    """NullAttack's default ``apply_harq`` is a pass-through."""

    def test_null_apply_harq_is_pass_through(self, ctx: AttackContext) -> None:
        for h in (-1, 0, 1):
            result = NullAttack().apply_harq(decoded=True, harq_feedback=h, context=ctx)
            assert result.harq_feedback == h
            assert result.is_tampered is False

    def test_default_apply_harq_preserves_decoded_arg(self, ctx: AttackContext) -> None:
        """The default ``apply_harq`` ignores ``decoded`` (it is
        only meaningful for HARQ-side operators); passing in
        either branch must produce the same pass-through."""
        a = NullAttack().apply_harq(decoded=True, harq_feedback=1, context=ctx)
        b = NullAttack().apply_harq(decoded=False, harq_feedback=1, context=ctx)
        assert a == b


# ---------------------------------------------------------------------------
# (d) ``harq_tampered`` ground-truth flag
# ---------------------------------------------------------------------------


class TestHarqTamperedFlag:
    """``is_tampered`` matches the actual flip behavior bit-for-bit."""

    def test_tamper_flag_true_iff_value_changed(self, ctx: AttackContext) -> None:
        """A flipped slot has ``harq_feedback != input``; a
        non-flipped slot has ``harq_feedback == input``. The
        ``is_tampered`` flag must agree on every slot.
        """
        op = HARQTamperAttack(p_flip=0.3, seed=0)
        for _ in range(500):
            input_h = 1
            result = op.apply_harq(decoded=True, harq_feedback=input_h, context=ctx)
            if result.is_tampered:
                assert result.harq_feedback != input_h
            else:
                assert result.harq_feedback == input_h

    def test_tamper_flag_false_on_missing_sentinel(self, ctx: AttackContext) -> None:
        """Even at p_flip=0.5, missing-feedback slots must report
        ``is_tampered=False`` -- they were not flipped, even
        though the operator's RNG advanced."""
        op = HARQTamperAttack(p_flip=0.5, seed=0)
        for _ in range(100):
            r = op.apply_harq(decoded=True, harq_feedback=-1, context=ctx)
            assert r.is_tampered is False


# ---------------------------------------------------------------------------
# CSI-side no-op
# ---------------------------------------------------------------------------


class TestHarqCsiNoOp:
    """The CSI-side ``apply`` must be a no-op so this operator
    composes cleanly with other operators inside CompositeAttack."""

    def test_apply_returns_honest_object(
        self,
        honest_report: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = HARQTamperAttack(p_flip=0.3, seed=0)
        result = op.apply(honest_report, context=ctx)
        assert result is honest_report  # exact object identity

    def test_apply_does_not_advance_csi_state(
        self,
        honest_report: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Repeated calls to apply() must produce the same result --
        no hidden CSI-side state in HARQTamperAttack."""
        op = HARQTamperAttack(p_flip=0.3, seed=0)
        a = op.apply(honest_report, context=ctx)
        # Run apply_harq many times in between -- those advance
        # the operator's RNG.
        for _ in range(50):
            op.apply_harq(decoded=True, harq_feedback=1, context=ctx)
        b = op.apply(honest_report, context=ctx)
        assert a is b is honest_report


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestHarqValidation:
    """Constructor argument validation."""

    @pytest.mark.parametrize("p", [-0.01, -1.0, 0.51, 1.0, 1.5])
    def test_p_flip_out_of_range_raises(self, p: float) -> None:
        with pytest.raises(ValueError, match=r"p_flip must be in"):
            HARQTamperAttack(p_flip=p, seed=0)

    def test_p_flip_at_zero_is_allowed(self) -> None:
        """``p_flip=0`` is the degenerate but legal no-op
        configuration (useful for sweep parity)."""
        op = HARQTamperAttack(p_flip=0.0, seed=0)
        assert op.p_flip == 0.0

    def test_p_flip_at_half_is_allowed(self) -> None:
        op = HARQTamperAttack(p_flip=0.5, seed=0)
        assert op.p_flip == 0.5


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestHarqLabels:
    def test_label_includes_p_flip(self) -> None:
        op = HARQTamperAttack(p_flip=0.2, seed=0)
        assert op.attack_label == "harq_tamper.p0.2"
        assert op.name == "harq_tamper"

    def test_label_for_zero_p_flip(self) -> None:
        op = HARQTamperAttack(p_flip=0.0, seed=0)
        assert op.attack_label == "harq_tamper.p0"


# ---------------------------------------------------------------------------
# HarqTamperResult invariants
# ---------------------------------------------------------------------------


class TestHarqTamperResult:
    """The return type is a frozen dataclass with the right shape."""

    def test_result_is_immutable(self, ctx: AttackContext) -> None:
        op = HARQTamperAttack(p_flip=0.3, seed=0)
        result = op.apply_harq(decoded=True, harq_feedback=1, context=ctx)
        # frozen=True means setattr raises FrozenInstanceError.
        from dataclasses import FrozenInstanceError

        with pytest.raises(FrozenInstanceError):
            result.harq_feedback = 99  # type: ignore[misc]

    def test_result_is_field_equal_under_same_inputs(self, ctx: AttackContext) -> None:
        a = HarqTamperResult(harq_feedback=1, is_tampered=False)
        b = HarqTamperResult(harq_feedback=1, is_tampered=False)
        assert a == b


# ---------------------------------------------------------------------------
# Integration: HARQ-only attack does not touch CSI residuals
# ---------------------------------------------------------------------------


class TestHarqAndCsiSeparation:
    """A pure HARQ-tamper attack must produce a CSI report
    identical to the honest one. This is the "displaced threat
    surface" property -- the verifier's CSI-side residuals will
    not flag this attack, only its HARQ-side residuals will."""

    def test_harq_attack_leaves_csi_report_field_equal(
        self,
        honest_report: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = HARQTamperAttack(p_flip=0.5, seed=0)
        attacked_report = op.apply(honest_report, context=ctx)
        # All CSI fields must match the honest leg
        assert attacked_report.cqi == honest_report.cqi
        assert attacked_report.ri == honest_report.ri
        assert attacked_report.pmi == honest_report.pmi
        assert attacked_report.sinr_reconstructed_db == honest_report.sinr_reconstructed_db
        assert attacked_report.spectral_efficiency == honest_report.spectral_efficiency
        # And it should be the *same* object (cheaper than field-equal
        # check for the harness's verifier-bypass residual).
        assert attacked_report is honest_report

    def test_harq_attack_alone_produces_harq_residuals(self, ctx: AttackContext) -> None:
        """Counterpart to the previous test: the HARQ-side does
        diverge from the no-attack baseline."""
        op = HARQTamperAttack(p_flip=0.5, seed=0)
        # Over many slots, at least some flips must happen.
        flipped = sum(
            int(op.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered)
            for _ in range(200)
        )
        # At p_flip=0.5 across 200 slots we expect ~100 flips with
        # broad tolerance.
        assert flipped > 0
        assert flipped > 50  # very loose lower bound
        assert flipped < 150  # very loose upper bound


# ---------------------------------------------------------------------------
# Manual XOR check vs Bernoulli draw
# ---------------------------------------------------------------------------


class TestHarqXorSpec:
    """Re-derive the flip pattern from the operator's ``np.random``
    seed and assert it matches bit-for-bit. This catches any
    accidental change in the RNG-consumption pattern that would
    silently break paired-run reproducibility.
    """

    def test_flip_pattern_matches_independent_rng_replication(self, ctx: AttackContext) -> None:
        seed = 12345
        p_flip = 0.3
        op = HARQTamperAttack(p_flip=p_flip, seed=seed)

        # Reference RNG mirroring the operator's internal pattern:
        # draw one float per call, flip iff draw < p_flip.
        ref_rng = np.random.default_rng(seed)

        for _ in range(50):
            ref_draw = float(ref_rng.random())
            ref_flip = ref_draw < p_flip
            result = op.apply_harq(decoded=True, harq_feedback=1, context=ctx)
            assert result.is_tampered == ref_flip
            assert result.harq_feedback == (0 if ref_flip else 1)
