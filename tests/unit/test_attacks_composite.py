"""Phase 3 Sprint 1 -- CompositeAttack chaining acceptance gate.

Exercises :class:`attacks.composite.CompositeAttack` against the
Sprint 1 acceptance criteria:

(a) Deterministic perturbation under a fixed seed. Composing
    stateful operators (PMIRandomize, HARQTamper) with shared
    seeds must produce reproducible output sequences across
    matched constructions.

(b) Bounds: a composite of two operators respects each inner
    operator's bounds. RI stays in ``[ri_min, ri_max]``; PMI is a
    valid codebook index; HARQ stays in ``{-1, 0, 1}``; the
    ``is_tampered`` flag OR-aggregates across the chain.

(c) :class:`NullAttack` composition is the identity:
    ``CompositeAttack([Null, op])`` and
    ``CompositeAttack([op, Null])`` produce field-equal output to
    ``op`` alone on every slot for every operator ``op``.

(d) Field split for combined attacks: a composite of
    ``[OverReport, RIInflate]`` perturbs *both* SINR and RI in the
    same slot, matching the joint formalization in
    ``docs/threat_model.md`` Sec. 5.1. A composite of
    ``[OverReport, HARQTamper]`` perturbs the CSI report (via
    ``apply()``) AND HARQ feedback (via ``apply_harq()``).

Additional coverage:
* Validation: empty operator list raises; non-AttackOperator
  entries raise.
* Label format: ``"composite[over_report.6dB+ri_inflate.dr1]"``.
* HARQ-side OR-aggregation: any inner operator that flips any
  slot raises the composite's ``is_tampered`` flag.
"""

from __future__ import annotations

from dataclasses import replace as _replace

import pytest

from attacks import (
    AttackContext,
    CompositeAttack,
    HARQTamperAttack,
    NullAttack,
    OverReportAttack,
    PMIRandomizeAttack,
    RIDeflateAttack,
    RIInflateAttack,
    UnderReportAttack,
    default_codebook_sizes,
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
def honest_at_15db_ri2(honest_reporter: HonestCSIReport) -> CSIReport:
    """Honest report at ri=2 -- room to inflate or deflate."""
    base = honest_reporter.report(sinr_eff_db=15.0)
    return _replace(base, ri=2, pmi=0)


@pytest.fixture
def honest_at_15db_ri1(honest_reporter: HonestCSIReport) -> CSIReport:
    """Default ri=1 honest report."""
    return honest_reporter.report(sinr_eff_db=15.0)


@pytest.fixture
def ctx() -> AttackContext:
    return AttackContext(t=0)


# ---------------------------------------------------------------------------
# (a) Deterministic perturbation under fixed seeds
# ---------------------------------------------------------------------------


class TestCompositeDeterminism:
    """Composites of stateful operators must be reproducible under
    matched seeds."""

    def test_pure_csi_composite_is_deterministic(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Two CompositeAttack instances built from stateless inner
        operators must produce identical output."""
        c1 = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
            ]
        )
        c2 = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
            ]
        )
        assert c1.apply(honest_at_15db_ri2, context=ctx) == c2.apply(
            honest_at_15db_ri2, context=ctx
        )

    def test_stateful_composite_is_deterministic_under_matched_seeds(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        """A composite that includes a PMIRandomizeAttack must
        produce identical PMI sequences when both legs are
        constructed with the same inner-operator seeds."""
        c1 = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=3.0),
                PMIRandomizeAttack(
                    codebook_sizes=default_codebook_sizes("type1_4port"),
                    seed=42,
                ),
            ]
        )
        c2 = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=3.0),
                PMIRandomizeAttack(
                    codebook_sizes=default_codebook_sizes("type1_4port"),
                    seed=42,
                ),
            ]
        )
        seq1 = [c1.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(50)]
        seq2 = [c2.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(50)]
        assert seq1 == seq2

    def test_harq_side_composite_is_deterministic_under_matched_seeds(
        self,
        ctx: AttackContext,
    ) -> None:
        """Stateful HARQTamper composite must produce identical
        flip sequences when seeds match."""
        c1 = CompositeAttack(
            operators=[HARQTamperAttack(p_flip=0.3, seed=99)],
        )
        c2 = CompositeAttack(
            operators=[HARQTamperAttack(p_flip=0.3, seed=99)],
        )
        seq1 = [
            c1.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered
            for _ in range(100)
        ]
        seq2 = [
            c2.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered
            for _ in range(100)
        ]
        assert seq1 == seq2


# ---------------------------------------------------------------------------
# (b) Bounds: composite respects each inner operator's bounds
# ---------------------------------------------------------------------------


class TestCompositeBounds:
    """The composite's output must respect each inner op's bounds."""

    def test_ri_bounds_respected_in_composite(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Composite of OverReport + RIInflate must keep RI in
        ``[1, ri_max]`` even at high inflation strength."""
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=10, ri_max=4),  # large strength
            ]
        )
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        assert 1 <= attacked.ri <= 4

    def test_ri_floor_respected_in_composite(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Composite of UnderReport + RIDeflate must keep RI >= 1
        even at high deflation strength."""
        c = CompositeAttack(
            operators=[
                UnderReportAttack(strength_db=6.0),
                RIDeflateAttack(strength=10, ri_min=1),
            ]
        )
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        assert attacked.ri == 1

    def test_pmi_in_codebook_in_composite(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        """Composite that includes PMIRandomize must produce a valid
        codebook index for the rank present after any RI op runs."""
        cb = default_codebook_sizes("type1_4port")
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=3.0),
                PMIRandomizeAttack(codebook_sizes=cb, seed=0),
            ]
        )
        for t in range(100):
            attacked = c.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            # Rank is unchanged by OverReport, so honest RI is what
            # PMIRandomize sees. cb_size for ri=2 is 4.
            assert 0 <= attacked.pmi < cb[honest_at_15db_ri2.ri]

    def test_harq_output_in_valid_range_in_composite(self, ctx: AttackContext) -> None:
        """Composite that includes HARQTamper must produce HARQ
        feedback in {-1, 0, 1}."""
        c = CompositeAttack(
            operators=[HARQTamperAttack(p_flip=0.5, seed=0)],
        )
        for input_h in (-1, 0, 1):
            for _ in range(50):
                result = c.apply_harq(decoded=True, harq_feedback=input_h, context=ctx)
                assert result.harq_feedback in (-1, 0, 1)


# ---------------------------------------------------------------------------
# (c) NullAttack composition is the identity
# ---------------------------------------------------------------------------


class TestCompositeNullIdentity:
    """[Null, op] and [op, Null] must equal op alone on the CSI side."""

    def test_null_then_over_report_equals_over_report(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = OverReportAttack(strength_db=6.0)
        c = CompositeAttack(operators=[NullAttack(), op])
        assert c.apply(honest_at_15db_ri2, context=ctx) == op.apply(honest_at_15db_ri2, context=ctx)

    def test_over_report_then_null_equals_over_report(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = OverReportAttack(strength_db=6.0)
        c = CompositeAttack(operators=[op, NullAttack()])
        assert c.apply(honest_at_15db_ri2, context=ctx) == op.apply(honest_at_15db_ri2, context=ctx)

    def test_null_at_both_ends_equals_inner(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """[Null, op, Null] must also equal op."""
        op = RIInflateAttack(strength=1, ri_max=4)
        c = CompositeAttack(
            operators=[NullAttack(), op, NullAttack()],
        )
        assert c.apply(honest_at_15db_ri2, context=ctx) == op.apply(honest_at_15db_ri2, context=ctx)

    def test_only_null_produces_honest_object(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """A composite of just NullAttacks is the identity all the
        way down -- the honest object is returned unchanged."""
        c = CompositeAttack(operators=[NullAttack(), NullAttack()])
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        # NullAttack returns the same object; chaining preserves
        # that identity.
        assert attacked is honest_at_15db_ri2

    def test_null_in_harq_chain_preserves_inner_flip(self, ctx: AttackContext) -> None:
        """[Null, HARQTamper] must produce the same HARQ output as
        HARQTamper alone."""
        op = HARQTamperAttack(p_flip=0.5, seed=7)
        c = CompositeAttack(operators=[NullAttack(), HARQTamperAttack(p_flip=0.5, seed=7)])
        seq_op = [op.apply_harq(decoded=True, harq_feedback=1, context=ctx) for _ in range(50)]
        seq_c = [c.apply_harq(decoded=True, harq_feedback=1, context=ctx) for _ in range(50)]
        for r_op, r_c in zip(seq_op, seq_c, strict=True):
            assert r_op.harq_feedback == r_c.harq_feedback
            assert r_op.is_tampered == r_c.is_tampered


# ---------------------------------------------------------------------------
# (d) Field split: combined attacks perturb both surfaces
# ---------------------------------------------------------------------------


class TestCompositeFieldSplit:
    """Composite operators must perturb each surface their inner
    operators target."""

    def test_over_report_plus_ri_inflate_perturbs_both(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """The flagship [over_report, ri_inflate] composite must
        produce a report with BOTH SINR shifted upward AND RI
        shifted upward, matching the joint formalization in
        threat_model.md Sec. 5.1."""
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
            ]
        )
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        # CSI surface
        assert attacked.sinr_reconstructed_db > honest_at_15db_ri2.sinr_reconstructed_db
        # RI surface
        assert attacked.ri == honest_at_15db_ri2.ri + 1
        # PMI surface untouched
        assert attacked.pmi == honest_at_15db_ri2.pmi

    def test_under_report_plus_ri_deflate_perturbs_both(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        c = CompositeAttack(
            operators=[
                UnderReportAttack(strength_db=6.0),
                RIDeflateAttack(strength=1, ri_min=1),
            ]
        )
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        assert attacked.sinr_reconstructed_db < honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.ri == honest_at_15db_ri2.ri - 1

    def test_over_report_plus_harq_tamper_perturbs_csi_and_harq(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Mixed CSI-plus-HARQ composite: CSI-side apply() shifts
        SINR via OverReport (HARQTamper is CSI no-op); HARQ-side
        apply_harq() flips via HARQTamper (OverReport is HARQ no-op
        via inherited default)."""
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                HARQTamperAttack(p_flip=0.5, seed=0),
            ]
        )
        # CSI side: SINR moves
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        assert attacked.sinr_reconstructed_db > honest_at_15db_ri2.sinr_reconstructed_db
        # HARQ side: at least some flips happen across many slots
        flips = sum(
            int(c.apply_harq(decoded=True, harq_feedback=1, context=ctx).is_tampered)
            for _ in range(200)
        )
        assert flips > 0

    def test_three_surface_composite_perturbs_all(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Triple composite: CSI shift + RI shift + PMI randomize.
        All three integer fields plus the SINR field must move."""
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
                PMIRandomizeAttack(
                    codebook_sizes=default_codebook_sizes("type1_4port"),
                    seed=999,
                ),
            ]
        )
        # Iterate until we get a slot where the PMI draw differs.
        attacked = c.apply(honest_at_15db_ri2, context=ctx)
        for t in range(20):
            attacked = c.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            if attacked.pmi != honest_at_15db_ri2.pmi:
                break
        assert attacked.sinr_reconstructed_db > honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.ri == honest_at_15db_ri2.ri + 1
        assert attacked.pmi != honest_at_15db_ri2.pmi


# ---------------------------------------------------------------------------
# HARQ-side OR-aggregation
# ---------------------------------------------------------------------------


class TestCompositeHarqAggregation:
    """is_tampered OR-aggregates: any inner operator that flips
    raises the composite's flag."""

    def test_only_one_inner_op_flipping_raises_composite_flag(self, ctx: AttackContext) -> None:
        """[OverReport, HARQTamper] -- only HARQTamper flips. The
        composite's HARQ result must still report is_tampered=True
        when HARQTamper flips."""
        # p_flip=0.5 with a known seed where the first draw < 0.5.
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=3.0),  # HARQ no-op (default)
                HARQTamperAttack(p_flip=0.5, seed=0),  # actually flips
            ]
        )
        # At p_flip=0.5 across 100 slots we will see flips.
        flipped_slots = [
            c.apply_harq(decoded=True, harq_feedback=1, context=ctx) for _ in range(100)
        ]
        flipped_count = sum(int(r.is_tampered) for r in flipped_slots)
        assert flipped_count > 0
        # Each flipped slot must have harq_feedback=0 (the input was 1)
        for r in flipped_slots:
            if r.is_tampered:
                assert r.harq_feedback == 0

    def test_no_inner_op_flipping_leaves_flag_false(self, ctx: AttackContext) -> None:
        """A composite of only CSI-side operators must inherit the
        default pass-through HARQ behavior on every slot."""
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
            ]
        )
        for _ in range(50):
            r = c.apply_harq(decoded=True, harq_feedback=1, context=ctx)
            assert r.is_tampered is False
            assert r.harq_feedback == 1

    def test_two_harq_ops_chain_correctly(self, ctx: AttackContext) -> None:
        """Two HARQTampers in series: a single slot can be flipped
        twice (back to the original) -- but ``is_tampered`` is
        aggregated as OR of the per-stage flags. The final
        ``harq_feedback`` is whatever fell out of the second op.
        """
        # Use p_flip=0.5 and matched seeds so the flips happen often
        # enough to see double-flip behavior in 200 slots.
        c = CompositeAttack(
            operators=[
                HARQTamperAttack(p_flip=0.5, seed=11),
                HARQTamperAttack(p_flip=0.5, seed=22),
            ]
        )
        any_tampered_obs = False
        for _ in range(200):
            r = c.apply_harq(decoded=True, harq_feedback=1, context=ctx)
            # If is_tampered=True, at least one stage must have flipped.
            # We can't easily assert XOR-of-two-flips here without
            # re-running the inner RNGs, but we can assert OR
            # aggregation and that harq_feedback is in {0, 1}.
            assert r.harq_feedback in (0, 1)
            if r.is_tampered:
                any_tampered_obs = True
        assert any_tampered_obs


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestCompositeValidation:
    """Constructor argument validation."""

    def test_empty_operators_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            CompositeAttack(operators=[])

    def test_non_attack_operator_entry_raises(self) -> None:
        with pytest.raises(TypeError, match="AttackOperator"):
            CompositeAttack(operators=[OverReportAttack(strength_db=6.0), "not an op"])

    def test_operators_frozen_to_tuple(self) -> None:
        """After construction, the operators field is an immutable
        tuple. Callers cannot extend the chain post hoc and break
        paired-run reproducibility."""
        ops = [OverReportAttack(strength_db=3.0), RIInflateAttack(strength=1, ri_max=4)]
        c = CompositeAttack(operators=ops)
        assert isinstance(c.operators, tuple)
        # Extending the original list does not alter the composite.
        ops.append(UnderReportAttack(strength_db=2.0))
        assert len(c.operators) == 2


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestCompositeLabels:
    """Label format: composite[op1.label+op2.label+...]"""

    def test_label_concatenates_inner_labels(self) -> None:
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
            ]
        )
        assert c.attack_label == "composite[over_report.6dB+ri_inflate.dr1]"
        assert c.name == "composite"

    def test_label_preserves_inner_format_for_stateful_ops(self) -> None:
        c = CompositeAttack(
            operators=[
                HARQTamperAttack(p_flip=0.2, seed=0),
                PMIRandomizeAttack(
                    codebook_sizes=default_codebook_sizes("type1_4port"),
                    seed=0,
                ),
            ]
        )
        assert c.attack_label == "composite[harq_tamper.p0.2+pmi_randomize.cb4]"

    def test_label_for_single_inner_op(self) -> None:
        """A composite of one operator is legal (degenerate but
        useful for sweep-config uniformity)."""
        c = CompositeAttack(operators=[OverReportAttack(strength_db=3.0)])
        assert c.attack_label == "composite[over_report.3dB]"


# ---------------------------------------------------------------------------
# Honest report unmutated
# ---------------------------------------------------------------------------


class TestCompositeHonestPreservation:
    """The honest report passed in must not be mutated by any
    composite -- frozen-dataclass invariant is preserved through
    the chain."""

    def test_honest_unmutated_after_composite(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        before_snapshot = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.cqi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        c = CompositeAttack(
            operators=[
                OverReportAttack(strength_db=6.0),
                RIInflateAttack(strength=1, ri_max=4),
                PMIRandomizeAttack(
                    codebook_sizes=default_codebook_sizes("type1_4port"),
                    seed=0,
                ),
            ]
        )
        _ = c.apply(honest_at_15db_ri2, context=ctx)
        after_snapshot = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.cqi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        assert before_snapshot == after_snapshot
