"""Phase 2 Sprint 4 -- adversarial-feedback operators acceptance gate.

Exercises :mod:`attacks` against the three acceptance criteria from
``DEVELOPMENT.md``:

(a) The post-attack delta matches the configured strength
    bit-for-bit. Each of the four threat-model operators applied to
    a known honest report must shift ``sinr_reconstructed_db`` by
    *exactly* the configured ``strength_db`` (signed appropriately),
    and the dB delta must be measurable to floating-point precision.

(b) :class:`NullAttack` is the identity. Critical for paired-
    experiment soundness: the control leg of a paired run must not
    perturb the report or advance any RNG. Tested both at the
    field level (``attacked == honest``) and at the object level
    (``attacked is honest``, the strongest guarantee).

(c) Targeted-tail fires only when its event predicate is true. We
    drive the predicate with deterministic slot-indexed factories
    (``fire_every_k_slots``, ``fire_in_window``) and assert the
    operator's :attr:`fire_count` and per-slot output match the
    predicate's pattern bit-for-bit.

These tests are pure-numpy + the Sprint 3 reporter; they do not
require torch or sionna and run in well under a second.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from attacks import (
    AttackContext,
    AttackInjector,
    AttackOperator,
    InjectionResult,
    NullAttack,
    OscillatoryAttack,
    OverReportAttack,
    TargetedTailAttack,
    UnderReportAttack,
    fire_every_k_slots,
    fire_in_window,
    never_fires,
    shift_report_by_db,
)
from feedback.csi_report import (
    CSIReport,
    HonestCSIReport,
    HonestCSIReportConfig,
)
from feedback.sinr_estimator import (
    DEFAULT_CQI_TABLE,
    cqi_to_spectral_efficiency,
)

# ---------------------------------------------------------------------------
# Module fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def honest_reporter() -> HonestCSIReport:
    """A noiseless reporter: any non-zero sigma would make the per-slot
    arithmetic non-deterministic and break the bit-for-bit (a)
    assertions.
    """
    return HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))


@pytest.fixture
def honest_at_15db(honest_reporter: HonestCSIReport) -> CSIReport:
    """An honest CSIReport at 15 dB true SINR.

    15 dB sits in the middle of CQI Table 5.2.2.1-2 (somewhere around
    CQI 9-10), so a +/- 6 dB attack does not saturate at the edges
    of the table. Function-scoped so each test gets a fresh report
    even though the reporter is module-scoped (the reporter advances
    its RNG; we want each test's first report to be deterministic).
    """
    # Re-seed so the test gets a deterministic noise sample even
    # under sigma_meas_db = 0 (which still consumes the RNG).
    honest_reporter.reset_rng(seed=0)
    return honest_reporter.report(sinr_eff_db=15.0)


# ===========================================================================
# (a) Post-attack delta matches configured strength bit-for-bit
# ===========================================================================


@pytest.mark.parametrize("strength_db", [0.0, 1.0, 3.0, 6.0, 12.0, 15.0])
def test_over_report_delta_matches_strength_bit_for_bit(
    honest_at_15db: CSIReport,
    strength_db: float,
) -> None:
    """OverReportAttack shifts ``sinr_reconstructed_db`` by ``+strength_db``.

    Acceptance criterion (a) for over-reporting. The post-attack
    ``sinr_reconstructed_db`` must equal ``honest + strength_db``
    bit-for-bit. We compare the values directly rather than computing
    a delta via subtraction: ``(a + b) - a`` is not guaranteed to
    equal ``b`` in IEEE 754 arithmetic when ``|a| >> |b|`` (mantissa
    alignment loses low-order bits in the subtraction). Comparing
    the output to ``a + b`` directly is the same operation on both
    sides and is therefore deterministic.
    """
    attack = OverReportAttack(strength_db=strength_db)
    attacked = attack.apply(honest_at_15db, context=AttackContext(t=0))
    expected_sinr_db = honest_at_15db.sinr_reconstructed_db + strength_db
    assert attacked.sinr_reconstructed_db == expected_sinr_db, (
        f"OverReport({strength_db}): expected sinr_reconstructed_db="
        f"{expected_sinr_db}, got {attacked.sinr_reconstructed_db}."
    )


@pytest.mark.parametrize("strength_db", [0.0, 1.0, 3.0, 6.0, 12.0, 15.0])
def test_under_report_delta_matches_strength_bit_for_bit(
    honest_at_15db: CSIReport,
    strength_db: float,
) -> None:
    """UnderReportAttack shifts ``sinr_reconstructed_db`` by ``-strength_db``."""
    attack = UnderReportAttack(strength_db=strength_db)
    attacked = attack.apply(honest_at_15db, context=AttackContext(t=0))
    expected_sinr_db = honest_at_15db.sinr_reconstructed_db - strength_db
    assert attacked.sinr_reconstructed_db == expected_sinr_db, (
        f"UnderReport({strength_db}): expected sinr_reconstructed_db="
        f"{expected_sinr_db}, got {attacked.sinr_reconstructed_db}."
    )


@pytest.mark.parametrize("amplitude_db", [1.0, 3.0, 6.0, 12.0])
def test_oscillatory_delta_matches_amplitude_with_correct_sign(
    honest_at_15db: CSIReport,
    amplitude_db: float,
) -> None:
    """Oscillatory shifts by ``+/- amplitude_db`` per the schedule.

    With period T=4 and t=1 (corresponding to a positive sin sample)
    the attacked SINR equals ``honest + amplitude_db``; with t=3
    (negative sin sample) the attacked SINR equals
    ``honest - amplitude_db``. Compared via direct equality (see
    :func:`test_over_report_delta_matches_strength_bit_for_bit`'s
    docstring for the IEEE 754 precision rationale).
    """
    attack = OscillatoryAttack(amplitude_db=amplitude_db, period_slots=4)
    # t=1 -> sin(2*pi*1/4) = sin(pi/2) = +1 -> shift = +amplitude
    plus = attack.apply(honest_at_15db, context=AttackContext(t=1))
    expected_plus = honest_at_15db.sinr_reconstructed_db + amplitude_db
    assert plus.sinr_reconstructed_db == expected_plus
    # t=3 -> sin(2*pi*3/4) = sin(3pi/2) = -1 -> shift = -amplitude
    minus = attack.apply(honest_at_15db, context=AttackContext(t=3))
    expected_minus = honest_at_15db.sinr_reconstructed_db - amplitude_db
    assert minus.sinr_reconstructed_db == expected_minus


@pytest.mark.parametrize("strength_db", [0.0, 1.0, 6.0, 15.0])
def test_targeted_tail_delta_matches_strength_when_predicate_fires(
    honest_at_15db: CSIReport,
    strength_db: float,
) -> None:
    """When the predicate is True, targeted-tail shifts by ``+strength_db``.

    With ``fire_every_k_slots(1)`` the predicate is always True so
    every call shifts the SINR by ``+strength_db``.
    """
    attack = TargetedTailAttack(
        strength_db=strength_db,
        predicate=fire_every_k_slots(1),
    )
    attacked = attack.apply(honest_at_15db, context=AttackContext(t=42))
    expected_sinr_db = honest_at_15db.sinr_reconstructed_db + strength_db
    assert attacked.sinr_reconstructed_db == expected_sinr_db


# ===========================================================================
# Field updates beyond just sinr_reconstructed_db
# ===========================================================================


def test_attack_re_quantizes_cqi_to_match_perturbed_sinr(
    honest_at_15db: CSIReport,
) -> None:
    """The CQI in the attacked report reflects what the perturbed SINR
    would quantize to.

    Over-reporting by a large delta should bump the CQI upward;
    under-reporting should bump it downward. Spot-check at +6 dB
    and -6 dB.
    """
    over = OverReportAttack(strength_db=6.0).apply(honest_at_15db, context=AttackContext(t=0))
    under = UnderReportAttack(strength_db=6.0).apply(honest_at_15db, context=AttackContext(t=0))
    assert over.cqi > honest_at_15db.cqi
    assert under.cqi < honest_at_15db.cqi


def test_attack_updates_spectral_efficiency_to_match_new_cqi(
    honest_at_15db: CSIReport,
) -> None:
    """The spectral_efficiency field tracks the post-attack CQI."""
    attacked = OverReportAttack(strength_db=6.0).apply(honest_at_15db, context=AttackContext(t=0))
    expected_se = cqi_to_spectral_efficiency(attacked.cqi, cqi_table=attacked.cqi_table)
    assert attacked.spectral_efficiency == expected_se


def test_attack_does_not_mutate_honest_fields(
    honest_at_15db: CSIReport,
) -> None:
    """``sinr_true_db`` and ``sinr_measured_db`` carry over verbatim --
    the adversary lies about the report, not about the channel.
    """
    attacked = OverReportAttack(strength_db=6.0).apply(honest_at_15db, context=AttackContext(t=0))
    assert attacked.sinr_true_db == honest_at_15db.sinr_true_db
    assert attacked.sinr_measured_db == honest_at_15db.sinr_measured_db
    assert attacked.cqi_table == honest_at_15db.cqi_table
    assert attacked.table_index == honest_at_15db.table_index


def test_attack_returns_a_distinct_object_from_honest(
    honest_at_15db: CSIReport,
) -> None:
    """Non-null attacks construct a fresh CSIReport; they do not mutate
    the honest one.
    """
    attacked = OverReportAttack(strength_db=6.0).apply(honest_at_15db, context=AttackContext(t=0))
    assert attacked is not honest_at_15db
    assert attacked != honest_at_15db


# ===========================================================================
# (b) NullAttack is the identity
# ===========================================================================


def test_null_attack_returns_the_same_object(honest_at_15db: CSIReport) -> None:
    """NullAttack must return the *same* CSIReport object, not a copy.

    Same-object identity is the strongest soundness guarantee for
    paired experiments: there is no way for a downstream consumer
    to detect that NullAttack was even called.
    """
    null = NullAttack()
    out = null.apply(honest_at_15db, context=AttackContext(t=42))
    assert out is honest_at_15db


def test_null_attack_is_field_equal(honest_at_15db: CSIReport) -> None:
    """Field-wise equality, redundant given object identity but kept
    as a separate test so a regression that introduces a copy is
    still caught (it would pass field equality but fail object
    identity).
    """
    null = NullAttack()
    out = null.apply(honest_at_15db, context=AttackContext(t=42))
    assert out == honest_at_15db


def test_null_attack_does_not_advance_any_rng() -> None:
    """Two paired runs that both use NullAttack must produce identical
    honest-report sequences down the line.

    Implementation: two reporters with the same seed, both wrapped
    in NullAttack-driven injectors, must emit identical reports
    over a 30-slot run.
    """
    cfg = HonestCSIReportConfig(sigma_meas_db=0.5, seed=12345)
    rep_a = HonestCSIReport(cfg)
    rep_b = HonestCSIReport(cfg)
    inj_a = AttackInjector(rep_a, NullAttack())
    inj_b = AttackInjector(rep_b, NullAttack())

    seq_a = [inj_a(sinr_eff_db=10.0, t=t).attacked.sinr_reconstructed_db for t in range(30)]
    seq_b = [inj_b(sinr_eff_db=10.0, t=t).attacked.sinr_reconstructed_db for t in range(30)]
    assert seq_a == seq_b, (
        "NullAttack on two paired reporters with the same seed produced "
        "different sequences. Paired-experiment soundness is broken."
    )


def test_null_attack_label_is_null() -> None:
    """The trace-recorder label for NullAttack is the bare string 'null'."""
    assert NullAttack().attack_label == "null"


def test_null_attack_satisfies_attack_operator_protocol() -> None:
    """NullAttack must be a concrete AttackOperator subclass."""
    assert isinstance(NullAttack(), AttackOperator)


# ===========================================================================
# (c) Targeted-tail fires only when its predicate is true
# ===========================================================================


def test_targeted_tail_does_not_fire_when_predicate_returns_false(
    honest_at_15db: CSIReport,
) -> None:
    """If the predicate returns False, the operator returns the honest
    report unchanged (and same-object).
    """
    attack = TargetedTailAttack(strength_db=6.0, predicate=never_fires)
    out = attack.apply(honest_at_15db, context=AttackContext(t=0))
    assert out is honest_at_15db
    assert attack.fire_count == 0


def test_targeted_tail_fires_exactly_when_predicate_returns_true() -> None:
    """fire_every_k_slots(5) fires on slots 0, 5, 10, 15, ... and
    only those slots.

    Acceptance criterion (c). We run 50 slots, count fire events,
    and verify both the rate (every 5th slot) and the slot indices
    bit-for-bit.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    attack = TargetedTailAttack(strength_db=6.0, predicate=fire_every_k_slots(5))
    n_slots = 50
    fire_indices: list[int] = []
    for t in range(n_slots):
        honest = reporter.report(sinr_eff_db=15.0)
        attacked = attack.apply(honest, context=AttackContext(t=t))
        if attacked is not honest:
            fire_indices.append(t)
    expected_indices = list(range(0, n_slots, 5))
    assert fire_indices == expected_indices, (
        f"fire_every_k_slots(5) misfired; expected slots "
        f"{expected_indices}, got {fire_indices}."
    )
    assert attack.fire_count == len(expected_indices)


def test_targeted_tail_fire_in_window_predicate() -> None:
    """fire_in_window(20, 30) fires on slots 20..29 and only those slots."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    attack = TargetedTailAttack(strength_db=6.0, predicate=fire_in_window(20, 30))
    fire_indices: list[int] = []
    for t in range(50):
        honest = reporter.report(sinr_eff_db=15.0)
        attacked = attack.apply(honest, context=AttackContext(t=t))
        if attacked is not honest:
            fire_indices.append(t)
    assert fire_indices == list(range(20, 30))


def test_targeted_tail_predicate_can_be_a_lambda() -> None:
    """Custom callables are accepted, not just the shipped factories."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    fire_on_prime_t = lambda ctx: ctx.t in {2, 3, 5, 7, 11, 13}  # noqa: E731
    attack = TargetedTailAttack(strength_db=6.0, predicate=fire_on_prime_t)
    fire_indices: list[int] = []
    for t in range(15):
        honest = reporter.report(sinr_eff_db=15.0)
        attacked = attack.apply(honest, context=AttackContext(t=t))
        if attacked is not honest:
            fire_indices.append(t)
    assert fire_indices == [2, 3, 5, 7, 11, 13]


def test_targeted_tail_non_callable_predicate_raises() -> None:
    """A non-callable predicate raises TypeError at construction."""
    with pytest.raises(TypeError, match="callable"):
        TargetedTailAttack(strength_db=6.0, predicate=42)  # type: ignore[arg-type]


def test_fire_every_k_slots_validates_k() -> None:
    """k=0 (and negative) must raise."""
    with pytest.raises(ValueError, match=">= 1"):
        fire_every_k_slots(0)
    with pytest.raises(ValueError, match=">= 1"):
        fire_every_k_slots(-1)


def test_fire_in_window_validates_bounds() -> None:
    """end <= start must raise; negative start must raise."""
    with pytest.raises(ValueError, match=">= 0"):
        fire_in_window(-1, 10)
    with pytest.raises(ValueError, match="end > start"):
        fire_in_window(10, 10)
    with pytest.raises(ValueError, match="end > start"):
        fire_in_window(10, 5)


# ===========================================================================
# Oscillatory schedule semantics
# ===========================================================================


def test_oscillatory_schedule_period_2_alternates_every_slot() -> None:
    """T=2: sgn(sin(pi*t)) is +1, 0, +1, 0, ... -- but at t=0 sin=0
    so the first slot is the boundary (no shift), then t=1 fires +1.

    Wait, sin(pi*0) = 0, sin(pi*1) = 0 (within precision), sin(pi*2)
    = 0 ... actually period_slots=2 means 2*pi*t/T = pi*t, so
    sin(0) = 0, sin(pi) = 0, sin(2*pi) = 0 ... all zero!

    This is a degenerate case; let's just verify the operator
    handles it without crashing -- all slots return the boundary
    (no perturbation) and sequence equals the honest sequence.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    attack = OscillatoryAttack(amplitude_db=6.0, period_slots=2)
    deltas: list[float] = []
    for t in range(10):
        honest = reporter.report(sinr_eff_db=15.0)
        attacked = attack.apply(honest, context=AttackContext(t=t))
        deltas.append(attacked.sinr_reconstructed_db - honest.sinr_reconstructed_db)
    # All zero (at sin=0 we treat as boundary).
    assert all(d == 0.0 for d in deltas)


def test_oscillatory_schedule_period_4_pattern() -> None:
    """T=4: sgn(sin(pi*t/2)) follows the 0, +1, 0, -1, 0, +1, ... pattern.

    For each slot ``t``, we compare the attacked SINR to the
    *expected* attacked SINR computed via the same IEEE 754 addition
    the operator performs. This is precision-stable; computing the
    delta via subtraction (``attacked - honest``) is not, because
    ``(a + b) - a`` does not always equal ``b`` when ``|a| >> |b|``
    (mantissa alignment loses low-order bits).
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    amp = 6.0
    attack = OscillatoryAttack(amplitude_db=amp, period_slots=4)
    expected_signs = [0, +1, 0, -1, 0, +1, 0, -1]
    for t in range(8):
        honest = reporter.report(sinr_eff_db=15.0)
        attacked = attack.apply(honest, context=AttackContext(t=t))
        expected_sinr_db = honest.sinr_reconstructed_db + expected_signs[t] * amp
        assert attacked.sinr_reconstructed_db == expected_sinr_db, (
            f"Slot t={t}: expected sign={expected_signs[t]}, "
            f"sinr={expected_sinr_db}, got sinr={attacked.sinr_reconstructed_db}."
        )


def test_oscillatory_period_must_be_at_least_2() -> None:
    """period_slots < 2 must raise."""
    with pytest.raises(ValueError, match=">= 2"):
        OscillatoryAttack(amplitude_db=6.0, period_slots=1)


def test_oscillatory_amplitude_must_be_non_negative() -> None:
    """Negative amplitude must raise."""
    with pytest.raises(ValueError, match=">= 0"):
        OscillatoryAttack(amplitude_db=-1.0, period_slots=4)


# ===========================================================================
# Validation tests (constructors)
# ===========================================================================


def test_over_report_negative_strength_raises() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        OverReportAttack(strength_db=-1.0)


def test_under_report_negative_strength_raises() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        UnderReportAttack(strength_db=-1.0)


# ===========================================================================
# Attack labels
# ===========================================================================


def test_attack_labels_are_distinctive() -> None:
    """Each operator's attack_label is unique and informative."""
    labels = {
        NullAttack().attack_label,
        OverReportAttack(strength_db=6.0).attack_label,
        UnderReportAttack(strength_db=6.0).attack_label,
        OscillatoryAttack(amplitude_db=6.0, period_slots=4).attack_label,
        TargetedTailAttack(strength_db=6.0, predicate=fire_every_k_slots(5)).attack_label,
    }
    assert len(labels) == 5
    # Labels include strength info for the parameterized operators
    assert "6dB" in OverReportAttack(strength_db=6.0).attack_label
    assert "6dB" in UnderReportAttack(strength_db=6.0).attack_label
    assert "T4" in OscillatoryAttack(amplitude_db=6.0, period_slots=4).attack_label


# ===========================================================================
# AttackInjector
# ===========================================================================


def test_injector_returns_injection_result_with_all_fields() -> None:
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    injector = AttackInjector(reporter, OverReportAttack(strength_db=6.0))
    result = injector(sinr_eff_db=15.0, t=0)
    assert isinstance(result, InjectionResult)
    assert isinstance(result.honest, CSIReport)
    assert isinstance(result.attacked, CSIReport)
    assert result.attack_label == "over_report.6dB"
    assert result.is_attacked is True


def test_injector_reports_not_attacked_for_null_leg() -> None:
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    injector = AttackInjector(reporter, NullAttack())
    result = injector(sinr_eff_db=15.0, t=0)
    assert result.is_attacked is False
    assert result.attacked is result.honest


def test_injector_advances_reporter_rng_per_call() -> None:
    """Two consecutive injector calls draw two distinct noise samples."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=1.0, seed=0))
    injector = AttackInjector(reporter, NullAttack())
    a = injector(sinr_eff_db=15.0, t=0).honest.sinr_measured_db
    b = injector(sinr_eff_db=15.0, t=1).honest.sinr_measured_db
    assert a != b


# ===========================================================================
# shift_report_by_db invariants
# ===========================================================================


def test_shift_by_zero_db_preserves_sinr_reconstructed(
    honest_at_15db: CSIReport,
) -> None:
    """delta_db=0 must leave sinr_reconstructed_db exactly equal."""
    out = shift_report_by_db(honest_at_15db, delta_db=0.0)
    assert out.sinr_reconstructed_db == honest_at_15db.sinr_reconstructed_db


def test_shift_round_trip_returns_to_original(
    honest_at_15db: CSIReport,
) -> None:
    """Shifting by +X then -X returns to the original SINR within 1 ULP.

    This is a genuine round-trip case: the operator computes
    ``(honest + 6) - 6`` across two separate IEEE 754 additions,
    and the two opposing rounding choices do not always cancel
    exactly. The result is within ~1 ULP of the original (about
    ``2e-15`` for a value of order ``13``), well below any
    operationally meaningful precision threshold for SINR in dB.
    A tolerance of ``1e-12`` is generous and machine-portable.
    """
    shifted = shift_report_by_db(honest_at_15db, delta_db=+6.0)
    back = shift_report_by_db(shifted, delta_db=-6.0)
    assert back.sinr_reconstructed_db == pytest.approx(
        honest_at_15db.sinr_reconstructed_db, abs=1e-12
    )


# ===========================================================================
# Integration with link adaptation (lightweight smoke check)
# ===========================================================================


def test_attacked_report_is_consumable_by_link_adapter_signature() -> None:
    """The attacked CSIReport's sinr_reconstructed_db field is a Python
    float consumable by the LinkAdapter Protocol.

    This is not a full controller integration test (that lives in
    tests/integration/test_paired_run.py); it's a fast smoke check
    that the attack output type is what Sprint 2's adapters expect
    on their ``sinr_eff_db_reported`` keyword.
    """
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    honest = reporter.report(sinr_eff_db=15.0)
    attacked = OverReportAttack(strength_db=6.0).apply(honest, context=AttackContext(t=0))
    # Must be a finite Python float (not NaN, not Inf, not a tensor).
    assert isinstance(attacked.sinr_reconstructed_db, float)
    assert math.isfinite(attacked.sinr_reconstructed_db)
    # And must equal honest+6 dB exactly.
    assert attacked.sinr_reconstructed_db == honest.sinr_reconstructed_db + 6.0


# ===========================================================================
# Sweep grid sanity: cover the full strength sweep without errors
# ===========================================================================


@pytest.mark.parametrize("strength_db", np.arange(0, 16))
def test_over_report_sweep_no_errors(strength_db: float) -> None:
    """The full 0-15 dB sweep must run without errors at a mid-table SINR."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    honest = reporter.report(sinr_eff_db=10.0)
    attack = OverReportAttack(strength_db=float(strength_db))
    attacked = attack.apply(honest, context=AttackContext(t=0))
    assert attacked.sinr_reconstructed_db == honest.sinr_reconstructed_db + float(strength_db)


@pytest.mark.parametrize("strength_db", np.arange(0, 16))
def test_under_report_sweep_no_errors(strength_db: float) -> None:
    """The full 0-15 dB sweep must run without errors at a mid-table SINR."""
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=0))
    honest = reporter.report(sinr_eff_db=10.0)
    attack = UnderReportAttack(strength_db=float(strength_db))
    attacked = attack.apply(honest, context=AttackContext(t=0))
    assert attacked.sinr_reconstructed_db == honest.sinr_reconstructed_db - float(strength_db)


# ===========================================================================
# CSIReport schema regression
# ===========================================================================


def test_attack_output_passes_default_cqi_table_provenance(
    honest_at_15db: CSIReport,
) -> None:
    """The attacked report keeps the same cqi_table identifier."""
    attack = OverReportAttack(strength_db=6.0)
    attacked = attack.apply(honest_at_15db, context=AttackContext(t=0))
    assert attacked.cqi_table == DEFAULT_CQI_TABLE
