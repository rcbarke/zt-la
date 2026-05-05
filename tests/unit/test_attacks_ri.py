"""Phase 3 Sprint 1 -- RI-tampering operators acceptance gate.

Exercises :class:`attacks.ri_inflate.RIInflateAttack` and
:class:`attacks.ri_deflate.RIDeflateAttack` against the Sprint 1
acceptance criteria:

(a) Deterministic perturbation under a fixed seed. RI operators
    are stateless, so the seed argument is moot, but we still
    assert the same honest report yields the same attacked report
    across repeated calls (no hidden state).

(b) Bounds: RI never exceeds ``ri_max`` after inflation, never
    falls below ``ri_min`` after deflation. Tested at the
    boundaries (honest RI already at the cap; honest RI already
    at the floor) and across the full sweep range.

(c) :class:`NullAttack` composition with an RI operator is the
    identity-on-RI: the resulting RI matches whichever operator
    was wrapped, with the null leg adding no perturbation.

(d) The new RI fields in :class:`feedback.csi_report.CSIReport`
    correctly carry the honest-vs-attacked split: the honest report
    is unchanged, the attacked report has the new RI, and every
    other field (CQI, SINR, PMI) is preserved.

These tests are pure-numpy + the Sprint 3 reporter; they do not
require torch or sionna and run in well under a second.
"""

from __future__ import annotations

import pytest

from attacks import (
    AttackContext,
    NullAttack,
    OverReportAttack,
    RIDeflateAttack,
    RIInflateAttack,
    UnderReportAttack,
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
    """A noiseless reporter -- bit-for-bit assertions need it."""
    return HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))


@pytest.fixture
def honest_at_15db_ri2(honest_reporter: HonestCSIReport) -> CSIReport:
    """Honest report at 15 dB true SINR with ``ri=2`` (mid-range).

    15 dB lands mid-table for CQI Table 5.2.2.1-2; ri=2 is
    interior to a typical 4-port type-1 codebook so the inflate
    test can climb to ri_max=4 and the deflate test can fall to
    ri_min=1 without immediately saturating.
    """
    base = honest_reporter.report(sinr_eff_db=15.0)
    # Reporter currently hard-codes ri=1, pmi=0 (Phase 2 SISO
    # default); we manually replace ri=2 here so the boundary
    # cases below are non-degenerate. dataclasses.replace honors
    # frozen=True.
    from dataclasses import replace as _replace

    return _replace(base, ri=2, pmi=1)


@pytest.fixture
def honest_at_15db_ri4(honest_reporter: HonestCSIReport) -> CSIReport:
    """Honest report at the rank ceiling (ri=4)."""
    base = honest_reporter.report(sinr_eff_db=15.0)
    from dataclasses import replace as _replace

    return _replace(base, ri=4, pmi=2)


@pytest.fixture
def honest_at_15db_ri1(honest_reporter: HonestCSIReport) -> CSIReport:
    """Honest report at the rank floor (ri=1)."""
    return honest_reporter.report(sinr_eff_db=15.0)  # default ri=1


@pytest.fixture
def ctx() -> AttackContext:
    return AttackContext(t=0)


# ---------------------------------------------------------------------------
# (a) Determinism
# ---------------------------------------------------------------------------


class TestRIDeterminism:
    """Stateless operators must yield identical results on repeated calls."""

    def test_ri_inflate_deterministic_across_calls(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIInflateAttack(strength=1, ri_max=4)
        a1 = op.apply(honest_at_15db_ri2, context=ctx)
        a2 = op.apply(honest_at_15db_ri2, context=ctx)
        a3 = op.apply(honest_at_15db_ri2, context=ctx)
        assert a1 == a2 == a3

    def test_ri_deflate_deterministic_across_calls(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIDeflateAttack(strength=1, ri_min=1)
        a1 = op.apply(honest_at_15db_ri2, context=ctx)
        a2 = op.apply(honest_at_15db_ri2, context=ctx)
        assert a1 == a2

    def test_ri_inflate_deterministic_across_instances(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Two operator instances with the same construction args
        must produce the same attacked report."""
        op1 = RIInflateAttack(strength=2, ri_max=4)
        op2 = RIInflateAttack(strength=2, ri_max=4)
        assert op1.apply(honest_at_15db_ri2, context=ctx) == op2.apply(
            honest_at_15db_ri2, context=ctx
        )


# ---------------------------------------------------------------------------
# (b) Bounds
# ---------------------------------------------------------------------------


class TestRIBounds:
    """RI must stay in the configured ``[ri_min, ri_max]`` range."""

    @pytest.mark.parametrize("strength", [0, 1, 2, 3, 5, 10])
    def test_inflate_never_exceeds_ri_max(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
        strength: int,
    ) -> None:
        op = RIInflateAttack(strength=strength, ri_max=4)
        attacked = op.apply(honest_at_15db_ri2, context=ctx)
        assert 1 <= attacked.ri <= 4
        assert attacked.ri >= honest_at_15db_ri2.ri  # monotonic non-decrease

    @pytest.mark.parametrize("strength", [0, 1, 2, 3, 5, 10])
    def test_deflate_never_falls_below_ri_min(
        self,
        honest_at_15db_ri4: CSIReport,
        ctx: AttackContext,
        strength: int,
    ) -> None:
        op = RIDeflateAttack(strength=strength, ri_min=1)
        attacked = op.apply(honest_at_15db_ri4, context=ctx)
        assert 1 <= attacked.ri <= 4
        assert attacked.ri <= honest_at_15db_ri4.ri  # monotonic non-increase

    def test_inflate_at_ceiling_is_no_op(
        self,
        honest_at_15db_ri4: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Honest RI already at ri_max: inflation cannot move it.

        The operator must still return a valid CSIReport (not raise);
        its ``ri`` must equal the honest ``ri``."""
        op = RIInflateAttack(strength=2, ri_max=4)
        attacked = op.apply(honest_at_15db_ri4, context=ctx)
        assert attacked.ri == honest_at_15db_ri4.ri == 4
        # Spec: when a no-op slot is observed, the operator returns
        # the honest object directly so the injector's
        # ``is_attacked is not honest`` check is accurate.
        assert attacked is honest_at_15db_ri4

    def test_deflate_at_floor_is_no_op(
        self,
        honest_at_15db_ri1: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Honest RI already at ri_min: deflation cannot move it."""
        op = RIDeflateAttack(strength=2, ri_min=1)
        attacked = op.apply(honest_at_15db_ri1, context=ctx)
        assert attacked.ri == honest_at_15db_ri1.ri == 1
        assert attacked is honest_at_15db_ri1

    def test_inflate_strength_zero_is_no_op_for_any_input(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIInflateAttack(strength=0, ri_max=4)
        attacked = op.apply(honest_at_15db_ri2, context=ctx)
        assert attacked is honest_at_15db_ri2

    def test_deflate_strength_zero_is_no_op_for_any_input(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIDeflateAttack(strength=0, ri_min=1)
        attacked = op.apply(honest_at_15db_ri2, context=ctx)
        assert attacked is honest_at_15db_ri2


# ---------------------------------------------------------------------------
# (b') Exact arithmetic
# ---------------------------------------------------------------------------


class TestRIArithmetic:
    """The post-attack RI must equal the spec formula exactly."""

    @pytest.mark.parametrize(
        ("honest_ri", "strength", "ri_max", "expected"),
        [
            (1, 1, 4, 2),
            (1, 3, 4, 4),
            (2, 1, 4, 3),
            (2, 5, 4, 4),  # clipped
            (3, 1, 4, 4),
            (4, 1, 4, 4),  # already at cap
            (1, 0, 4, 1),  # zero-strength no-op
        ],
    )
    def test_inflate_clipping_formula(
        self,
        honest_reporter: HonestCSIReport,
        ctx: AttackContext,
        honest_ri: int,
        strength: int,
        ri_max: int,
        expected: int,
    ) -> None:
        from dataclasses import replace as _replace

        base = honest_reporter.report(sinr_eff_db=15.0)
        honest = _replace(base, ri=honest_ri)
        op = RIInflateAttack(strength=strength, ri_max=ri_max)
        attacked = op.apply(honest, context=ctx)
        assert attacked.ri == expected

    @pytest.mark.parametrize(
        ("honest_ri", "strength", "ri_min", "expected"),
        [
            (4, 1, 1, 3),
            (4, 3, 1, 1),
            (3, 1, 1, 2),
            (2, 5, 1, 1),  # clipped
            (1, 1, 1, 1),  # already at floor
            (2, 0, 1, 2),  # zero-strength no-op
        ],
    )
    def test_deflate_clipping_formula(
        self,
        honest_reporter: HonestCSIReport,
        ctx: AttackContext,
        honest_ri: int,
        strength: int,
        ri_min: int,
        expected: int,
    ) -> None:
        from dataclasses import replace as _replace

        base = honest_reporter.report(sinr_eff_db=15.0)
        honest = _replace(base, ri=honest_ri)
        op = RIDeflateAttack(strength=strength, ri_min=ri_min)
        attacked = op.apply(honest, context=ctx)
        assert attacked.ri == expected


# ---------------------------------------------------------------------------
# (c) NullAttack composition is the identity-on-RI
# ---------------------------------------------------------------------------


class TestRINullComposition:
    """NullAttack must not perturb anything when paired with an RI op."""

    def test_null_alone_does_not_move_ri(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Sanity gate: NullAttack on the new ri/pmi-bearing report
        is still the identity (no field-level mutation)."""
        attacked = NullAttack().apply(honest_at_15db_ri2, context=ctx)
        assert attacked is honest_at_15db_ri2
        assert attacked.ri == honest_at_15db_ri2.ri
        assert attacked.pmi == honest_at_15db_ri2.pmi

    def test_inflate_then_null_equals_inflate(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Sequential application: ri_inflate then NullAttack
        yields the same RI as ri_inflate alone."""
        inflate = RIInflateAttack(strength=1, ri_max=4)
        null = NullAttack()
        once = inflate.apply(honest_at_15db_ri2, context=ctx)
        twice = null.apply(once, context=ctx)
        assert twice.ri == once.ri
        assert twice == once  # field-level too

    def test_null_then_deflate_equals_deflate(
        self,
        honest_at_15db_ri4: CSIReport,
        ctx: AttackContext,
    ) -> None:
        deflate = RIDeflateAttack(strength=2, ri_min=1)
        null = NullAttack()
        once = null.apply(honest_at_15db_ri4, context=ctx)
        twice = deflate.apply(once, context=ctx)
        # Composing with NullAttack first should not change the
        # eventual RI: the deflate result is the same whether
        # NullAttack ran or not.
        deflate_alone = deflate.apply(honest_at_15db_ri4, context=ctx)
        assert twice.ri == deflate_alone.ri == 2


# ---------------------------------------------------------------------------
# (d) Honest-vs-attacked field split
# ---------------------------------------------------------------------------


class TestRIFieldSplit:
    """Only the RI field changes; CQI/SINR/PMI/SE are preserved."""

    def test_inflate_preserves_cqi_sinr_pmi_se(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIInflateAttack(strength=1, ri_max=4)
        attacked = op.apply(honest_at_15db_ri2, context=ctx)
        # RI changed
        assert attacked.ri != honest_at_15db_ri2.ri
        # Everything else preserved
        assert attacked.cqi == honest_at_15db_ri2.cqi
        assert attacked.sinr_true_db == honest_at_15db_ri2.sinr_true_db
        assert attacked.sinr_measured_db == honest_at_15db_ri2.sinr_measured_db
        assert attacked.sinr_reconstructed_db == honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.spectral_efficiency == honest_at_15db_ri2.spectral_efficiency
        assert attacked.pmi == honest_at_15db_ri2.pmi
        assert attacked.cqi_table == honest_at_15db_ri2.cqi_table
        assert attacked.table_index == honest_at_15db_ri2.table_index

    def test_deflate_preserves_cqi_sinr_pmi_se(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = RIDeflateAttack(strength=1, ri_min=1)
        attacked = op.apply(honest_at_15db_ri2, context=ctx)
        assert attacked.ri != honest_at_15db_ri2.ri
        assert attacked.cqi == honest_at_15db_ri2.cqi
        assert attacked.sinr_reconstructed_db == honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.spectral_efficiency == honest_at_15db_ri2.spectral_efficiency
        assert attacked.pmi == honest_at_15db_ri2.pmi

    def test_honest_report_unmutated_after_inflate(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Frozen-dataclass invariant: the honest report passed in
        must be byte-equal to itself after the attack runs."""
        before = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.cqi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        _ = RIInflateAttack(strength=1, ri_max=4).apply(honest_at_15db_ri2, context=ctx)
        after = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.cqi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        assert before == after


# ---------------------------------------------------------------------------
# Composability with CSI attacks (compose with OverReport / UnderReport
# directly, without CompositeAttack -- that is exercised in
# test_attacks_composite.py).
# ---------------------------------------------------------------------------


class TestRIComposability:
    """RI operators must compose with CSI operators field-disjointly.

    Sequential application of a CSI operator and an RI operator
    must produce a report where both perturbations are visible:
    SINR/CQI shifted by the CSI operator's strength, RI shifted by
    the RI operator's strength. The two operators commute on
    field-disjoint data, so order should not matter.
    """

    def test_over_report_then_ri_inflate_perturbs_both(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        over = OverReportAttack(strength_db=6.0)
        inflate = RIInflateAttack(strength=1, ri_max=4)
        a1 = over.apply(honest_at_15db_ri2, context=ctx)
        a2 = inflate.apply(a1, context=ctx)
        # SINR shifted upward
        assert a2.sinr_reconstructed_db > honest_at_15db_ri2.sinr_reconstructed_db
        # RI shifted upward
        assert a2.ri == honest_at_15db_ri2.ri + 1

    def test_inflate_then_over_report_yields_same_result(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Field-disjoint operators must commute: same final report
        regardless of application order."""
        over = OverReportAttack(strength_db=6.0)
        inflate = RIInflateAttack(strength=1, ri_max=4)
        forward = over.apply(inflate.apply(honest_at_15db_ri2, context=ctx), context=ctx)
        reverse = inflate.apply(over.apply(honest_at_15db_ri2, context=ctx), context=ctx)
        assert forward == reverse

    def test_under_report_then_ri_deflate_perturbs_both(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        under = UnderReportAttack(strength_db=6.0)
        deflate = RIDeflateAttack(strength=1, ri_min=1)
        a1 = under.apply(honest_at_15db_ri2, context=ctx)
        a2 = deflate.apply(a1, context=ctx)
        assert a2.sinr_reconstructed_db < honest_at_15db_ri2.sinr_reconstructed_db
        assert a2.ri == honest_at_15db_ri2.ri - 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestRIValidation:
    """Constructor argument validation."""

    def test_inflate_negative_strength_raises(self) -> None:
        with pytest.raises(ValueError, match="strength must be"):
            RIInflateAttack(strength=-1, ri_max=4)

    def test_deflate_negative_strength_raises(self) -> None:
        with pytest.raises(ValueError, match="strength must be"):
            RIDeflateAttack(strength=-1, ri_min=1)

    def test_inflate_zero_ri_max_raises(self) -> None:
        with pytest.raises(ValueError, match="ri_max must be"):
            RIInflateAttack(strength=1, ri_max=0)

    def test_deflate_zero_ri_min_raises(self) -> None:
        with pytest.raises(ValueError, match="ri_min must be"):
            RIDeflateAttack(strength=1, ri_min=0)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestRILabels:
    """Trace recorder reads ``attack_label`` -- assert the format."""

    def test_inflate_label_includes_strength(self) -> None:
        op = RIInflateAttack(strength=2, ri_max=4)
        assert op.attack_label == "ri_inflate.dr2"
        assert op.name == "ri_inflate"

    def test_deflate_label_includes_strength(self) -> None:
        op = RIDeflateAttack(strength=1, ri_min=1)
        assert op.attack_label == "ri_deflate.dr1"
        assert op.name == "ri_deflate"

    def test_inflate_label_zero_strength(self) -> None:
        """Zero-strength labels are still well-formed (degenerate
        but legal)."""
        op = RIInflateAttack(strength=0, ri_max=4)
        assert op.attack_label == "ri_inflate.dr0"


# ---------------------------------------------------------------------------
# HARQ pass-through (sanity gate)
# ---------------------------------------------------------------------------


class TestRIHarqPassThrough:
    """RI operators must not touch HARQ feedback (default pass-through)."""

    def test_inflate_apply_harq_is_pass_through(self, ctx: AttackContext) -> None:
        result = RIInflateAttack(strength=1, ri_max=4).apply_harq(
            decoded=True, harq_feedback=1, context=ctx
        )
        assert result.harq_feedback == 1
        assert result.is_tampered is False

    def test_deflate_apply_harq_is_pass_through(self, ctx: AttackContext) -> None:
        result = RIDeflateAttack(strength=1, ri_min=1).apply_harq(
            decoded=False, harq_feedback=0, context=ctx
        )
        assert result.harq_feedback == 0
        assert result.is_tampered is False

    def test_inflate_apply_harq_preserves_missing_sentinel(self, ctx: AttackContext) -> None:
        result = RIInflateAttack(strength=1, ri_max=4).apply_harq(
            decoded=True, harq_feedback=-1, context=ctx
        )
        assert result.harq_feedback == -1
        assert result.is_tampered is False
