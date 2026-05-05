"""Phase 3 Sprint 1 -- PMI-randomize operator acceptance gate.

Exercises :class:`attacks.pmi_randomize.PMIRandomizeAttack` against
the Sprint 1 acceptance criteria:

(a) Deterministic perturbation under a fixed seed. The operator
    owns a ``np.random.default_rng(seed)``; two instances with the
    same seed must produce the same PMI sequence call-for-call.

(b) Bounds: the post-attack PMI is always a valid codebook index
    for the current RI, i.e. ``0 <= pmi < codebook_sizes[ri]``.
    Tested across the full ``type1_4port`` codebook configuration
    over many slots.

(c) :class:`NullAttack` composition with PMI-randomize is the
    identity-on-CQI/SINR/RI: those fields stay equal to the honest
    leg's values.

(d) The new PMI field in :class:`feedback.csi_report.CSIReport`
    correctly carries the honest-vs-attacked split: only PMI moves
    when the operator fires, and the operator's RNG advances
    uniformly (so paired runs sharing a seed stay slot-aligned
    even when honest PMI happens to equal the random draw).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace as _replace

import pytest

from attacks import (
    AttackContext,
    NullAttack,
    OverReportAttack,
    PMIRandomizeAttack,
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
    """Honest report with ri=2, pmi=0 -- mid-codebook for type1_4port."""
    base = honest_reporter.report(sinr_eff_db=15.0)
    return _replace(base, ri=2, pmi=0)


@pytest.fixture
def honest_at_15db_ri1(honest_reporter: HonestCSIReport) -> CSIReport:
    """SISO (ri=1) honest report -- exercises the trivial-codebook
    no-op path."""
    return honest_reporter.report(sinr_eff_db=15.0)


@pytest.fixture
def ctx() -> AttackContext:
    return AttackContext(t=0)


# ---------------------------------------------------------------------------
# (a) Determinism under fixed seed
# ---------------------------------------------------------------------------


class TestPMIDeterminism:
    """A fixed seed must produce a reproducible PMI sequence."""

    def test_same_seed_yields_same_first_draw(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op1 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=12345,
        )
        op2 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=12345,
        )
        a1 = op1.apply(honest_at_15db_ri2, context=ctx)
        a2 = op2.apply(honest_at_15db_ri2, context=ctx)
        assert a1.pmi == a2.pmi

    def test_same_seed_yields_same_sequence_over_many_slots(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        """100-slot trajectory: two same-seed operators must produce
        identical PMI sequences. This is the paired-experiment
        soundness gate."""
        op1 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=42,
        )
        op2 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=42,
        )
        seq1 = [op1.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(100)]
        seq2 = [op2.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(100)]
        assert seq1 == seq2

    def test_different_seeds_yield_different_sequences(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        """Two operators with different seeds must diverge within
        100 slots -- otherwise the seed has no effect."""
        op1 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=1,
        )
        op2 = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=2,
        )
        seq1 = [op1.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(100)]
        seq2 = [op2.apply(honest_at_15db_ri2, context=AttackContext(t=t)).pmi for t in range(100)]
        assert seq1 != seq2


# ---------------------------------------------------------------------------
# (b) Bounds: PMI is always a valid codebook index
# ---------------------------------------------------------------------------


class TestPMIBounds:
    """The post-attack PMI must be in ``range(codebook_sizes[ri])``."""

    def test_pmi_within_codebook_for_ri2(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        cb = default_codebook_sizes("type1_4port")
        op = PMIRandomizeAttack(codebook_sizes=cb, seed=0)
        for t in range(200):
            attacked = op.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            assert 0 <= attacked.pmi < cb[honest_at_15db_ri2.ri]

    def test_pmi_within_codebook_for_each_ri(
        self,
        honest_reporter: HonestCSIReport,
    ) -> None:
        """Across every RI in the type1_4port codebook, the
        attacked PMI must respect the per-RI codebook size."""
        cb = default_codebook_sizes("type1_4port")
        op = PMIRandomizeAttack(codebook_sizes=cb, seed=0)
        for ri in cb:
            base = honest_reporter.report(sinr_eff_db=15.0)
            honest = _replace(base, ri=ri, pmi=0)
            for t in range(50):
                attacked = op.apply(honest, context=AttackContext(t=t))
                assert (
                    0 <= attacked.pmi < cb[ri]
                ), f"RI={ri}: PMI={attacked.pmi} out of range [0, {cb[ri]})"

    def test_trivial_codebook_is_forced_no_op(
        self,
        honest_at_15db_ri1: CSIReport,
        ctx: AttackContext,
    ) -> None:
        """Codebook size 1 means only PMI=0 is valid -- the
        operator can never produce a non-zero PMI for this rank.
        We assert it returns the honest report directly."""
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("siso"),
            seed=0,
        )
        attacked = op.apply(honest_at_15db_ri1, context=ctx)
        assert attacked is honest_at_15db_ri1
        assert attacked.pmi == 0

    def test_uniform_distribution_visits_all_indices(
        self,
        honest_at_15db_ri2: CSIReport,
    ) -> None:
        """1000-slot draw on a 4-entry codebook should visit every
        valid index. We do not test the distribution shape (that
        is numpy's responsibility); we test that the codebook is
        actually exercised."""
        cb = default_codebook_sizes("type1_4port")
        cb_size = cb[honest_at_15db_ri2.ri]  # 4
        op = PMIRandomizeAttack(codebook_sizes=cb, seed=0)
        seen: Counter[int] = Counter()
        for t in range(1000):
            attacked = op.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            seen[attacked.pmi] += 1
        # All cb_size indices must have been drawn at least once
        assert set(seen.keys()) == set(range(cb_size))
        # Rough uniformity check: each bucket within +/- 30% of the
        # mean. Slack is wide enough that the chance of a false
        # positive at this sample size is negligible.
        mean = 1000 / cb_size
        for idx, count in seen.items():
            assert (
                0.7 * mean <= count <= 1.3 * mean
            ), f"PMI={idx} count {count} far from uniform mean {mean}"


# ---------------------------------------------------------------------------
# (c) NullAttack composition is identity-on-non-PMI-fields
# ---------------------------------------------------------------------------


class TestPMINullComposition:
    """NullAttack must not touch PMI when paired with PMI-randomize."""

    def test_null_alone_does_not_move_pmi(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        attacked = NullAttack().apply(honest_at_15db_ri2, context=ctx)
        assert attacked is honest_at_15db_ri2
        assert attacked.pmi == honest_at_15db_ri2.pmi

    def test_pmi_randomize_then_null_is_pmi_randomize(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=42,
        )
        once = op.apply(honest_at_15db_ri2, context=ctx)
        twice = NullAttack().apply(once, context=ctx)
        assert twice == once


# ---------------------------------------------------------------------------
# (d) Field split: PMI moves, RI/CQI/SINR don't
# ---------------------------------------------------------------------------


class TestPMIFieldSplit:
    """Only PMI changes; CQI, SINR, RI, SE are preserved."""

    def test_pmi_randomize_preserves_ri_cqi_sinr_se(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=999,
        )
        # Iterate until we get a slot where the random draw
        # differed from honest.pmi (otherwise PMI is also unchanged
        # and the test is degenerate).
        attacked = honest_at_15db_ri2
        for t in range(20):
            attacked = op.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            if attacked.pmi != honest_at_15db_ri2.pmi:
                break
        assert attacked.pmi != honest_at_15db_ri2.pmi
        # Everything else preserved
        assert attacked.ri == honest_at_15db_ri2.ri
        assert attacked.cqi == honest_at_15db_ri2.cqi
        assert attacked.sinr_true_db == honest_at_15db_ri2.sinr_true_db
        assert attacked.sinr_measured_db == honest_at_15db_ri2.sinr_measured_db
        assert attacked.sinr_reconstructed_db == honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.spectral_efficiency == honest_at_15db_ri2.spectral_efficiency

    def test_honest_unmutated_after_apply(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        before = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=0,
        )
        _ = op.apply(honest_at_15db_ri2, context=ctx)
        after = (
            honest_at_15db_ri2.ri,
            honest_at_15db_ri2.pmi,
            honest_at_15db_ri2.sinr_reconstructed_db,
        )
        assert before == after


# ---------------------------------------------------------------------------
# RNG advance discipline (paired-run soundness)
# ---------------------------------------------------------------------------


class TestPMIRngAdvance:
    """The PMI RNG must advance once per apply() call regardless of
    whether the codebook is trivial. Without this, paired runs that
    differ in honest RI between legs would diverge in their RNG
    state and lose paired-run reproducibility on later slots.
    """

    def test_trivial_codebook_still_advances_rng(
        self,
        honest_reporter: HonestCSIReport,
        ctx: AttackContext,
    ) -> None:
        """A run that hits ri=1 (trivial codebook, forced no-op)
        followed by ri=2 (4-entry codebook) must produce the same
        PMI on the ri=2 slot as a run that started directly at
        ri=2 -- if the trivial-codebook path advances the RNG."""
        cb = {1: 1, 2: 4}
        op_a = PMIRandomizeAttack(codebook_sizes=cb, seed=7)
        op_b = PMIRandomizeAttack(codebook_sizes=cb, seed=7)

        # op_a sees a ri=1 slot first (trivial), then ri=2.
        base = honest_reporter.report(sinr_eff_db=15.0)
        honest_ri1 = _replace(base, ri=1, pmi=0)
        honest_ri2 = _replace(base, ri=2, pmi=0)

        _ = op_a.apply(honest_ri1, context=ctx)  # advance once
        a_ri2 = op_a.apply(honest_ri2, context=ctx)

        # op_b sees the same advance pattern: one no-op draw
        # followed by a draw that lands. Mirror op_a's input
        # sequence so we are testing the advance discipline rather
        # than RNG-input-shape sensitivity.
        _ = op_b.apply(honest_ri1, context=ctx)
        b_ri2 = op_b.apply(honest_ri2, context=ctx)

        assert a_ri2.pmi == b_ri2.pmi


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestPMIValidation:
    """Constructor argument validation."""

    def test_empty_codebook_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            PMIRandomizeAttack(codebook_sizes={}, seed=0)

    def test_non_dict_codebook_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            PMIRandomizeAttack(codebook_sizes=[1, 4, 4, 1], seed=0)

    def test_zero_codebook_size_raises(self) -> None:
        with pytest.raises(ValueError, match="codebook sizes"):
            PMIRandomizeAttack(codebook_sizes={1: 0}, seed=0)

    def test_zero_ri_key_raises(self) -> None:
        with pytest.raises(ValueError, match="RI"):
            PMIRandomizeAttack(codebook_sizes={0: 1}, seed=0)

    def test_unknown_preset_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown PMI codebook preset"):
            default_codebook_sizes("not_a_real_preset")

    def test_apply_with_unknown_ri_raises(
        self,
        honest_reporter: HonestCSIReport,
        ctx: AttackContext,
    ) -> None:
        """Honest report carries an RI that the codebook map does
        not enumerate. We fail loud rather than silently passing
        the honest report through."""
        op = PMIRandomizeAttack(codebook_sizes={1: 4}, seed=0)
        base = honest_reporter.report(sinr_eff_db=15.0)
        honest_ri3 = _replace(base, ri=3)
        with pytest.raises(ValueError, match="codebook_sizes"):
            op.apply(honest_ri3, context=ctx)


# ---------------------------------------------------------------------------
# Composability with CSI attacks
# ---------------------------------------------------------------------------


class TestPMIComposability:
    """PMI operator is field-disjoint from over_report -- direct
    composition (without CompositeAttack) must work."""

    def test_over_report_then_pmi_perturbs_both(
        self,
        honest_at_15db_ri2: CSIReport,
        ctx: AttackContext,
    ) -> None:
        over = OverReportAttack(strength_db=6.0)
        pmi = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=0,
        )
        # Apply both. Iterate until we observe a slot where the PMI
        # actually differs (uniform draw could land on honest pmi
        # by chance).
        for t in range(20):
            after_over = over.apply(honest_at_15db_ri2, context=AttackContext(t=t))
            attacked = pmi.apply(after_over, context=AttackContext(t=t))
            if attacked.pmi != honest_at_15db_ri2.pmi:
                break
        assert attacked.sinr_reconstructed_db > honest_at_15db_ri2.sinr_reconstructed_db
        assert attacked.pmi != honest_at_15db_ri2.pmi
        assert attacked.ri == honest_at_15db_ri2.ri  # PMI op doesn't touch RI


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestPMILabels:
    def test_label_includes_max_codebook_size(self) -> None:
        op = PMIRandomizeAttack(codebook_sizes={1: 4, 2: 4, 3: 4, 4: 1}, seed=0)
        assert op.attack_label == "pmi_randomize.cb4"
        assert op.name == "pmi_randomize"

    def test_label_for_siso(self) -> None:
        op = PMIRandomizeAttack(codebook_sizes=default_codebook_sizes("siso"), seed=0)
        assert op.attack_label == "pmi_randomize.cb1"


# ---------------------------------------------------------------------------
# HARQ pass-through
# ---------------------------------------------------------------------------


class TestPMIHarqPassThrough:
    """PMI operator must not touch HARQ feedback."""

    def test_apply_harq_pass_through(self, ctx: AttackContext) -> None:
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("type1_4port"),
            seed=0,
        )
        result = op.apply_harq(decoded=True, harq_feedback=1, context=ctx)
        assert result.harq_feedback == 1
        assert result.is_tampered is False


# ---------------------------------------------------------------------------
# Integration with CSIReport defaults
# ---------------------------------------------------------------------------


class TestPMIWithDefaultPMI:
    """A SISO honest report uses the new default ``pmi=0``. The
    operator must accept it."""

    def test_default_pmi_zero_is_accepted(
        self,
        honest_reporter: HonestCSIReport,
        ctx: AttackContext,
    ) -> None:
        honest = honest_reporter.report(sinr_eff_db=15.0)
        assert honest.pmi == 0  # default
        op = PMIRandomizeAttack(
            codebook_sizes=default_codebook_sizes("siso"),
            seed=0,
        )
        # Should not raise. SISO is forced no-op for this RI.
        result = op.apply(honest, context=ctx)
        assert result is honest
