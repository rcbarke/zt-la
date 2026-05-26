"""Phase ASR Analysis Sprint B -- mechanism-predicate unit tests.

Exercises each entry in :data:`attacks.impact.vignette_emit.
MECHANISM_PREDICATES` on a hand-built synthetic fixture, covering
both the passing and the failing decision path. The Phase 4
Sprint 3 ``rue_emitter`` lesson applies: every fixture must reach
the predicate's real decision path, not bypass it via
first-write-wins setdefault tricks.

Coverage matrix
---------------
For every predicate there is at least one passing fixture and one
failing fixture::

    olla_bler_cliff_within_window              pass + fail
    olla_absorbing_barrier_within_window       pass + fail
    olla_phase_transition_within_window        pass + fail
    salad_cqi_gradient_settles_within_window   pass + fail
    vanilla_salad_mcs_byte_equal_to_null       pass + fail
    oscillatory_offset_chase                   pass + fail
    targeted_tail_event_alignment              pass + fail
    harq_tamper_displaces_salad_surface        pass + fail
    ri_inflate_stage_4a_propagation            pass + fail
    pmi_randomize_stage_4b_propagation         pass + fail

Each fixture builds a minimal pair of leg dicts -- the same shape
the Sprint B emitter produces from ``_extract_columns`` -- and
calls the predicate directly through the dispatch table so the
production call path is exercised, not a bypassed copy.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint B -- acceptance gate spec.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# -- Repo-relative imports -------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.vignette_emit import (  # noqa: E402
    MECHANISM_PREDICATES,
    MechanismVerdict,
    _PredicateContext,
)
from attacks.impact.vignette_registry import VignetteSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_spec(
    *,
    vignette_id: str = "synth_predicate_fixture",
    attack: str = "over_report",
    baseline: str = "olla",
    mechanism_predicate: str = "olla_bler_cliff_within_window",
    predicate_params: dict | None = None,
) -> VignetteSpec:
    """Build a minimal VignetteSpec for unit-test use."""
    return VignetteSpec(
        vignette_id=vignette_id,
        paper_claim_id="synth.predicate.test",
        paper_figure_ref=None,
        channel="awgn",
        attack=attack,
        strength_field="strength_db",
        strength_value=9.0,
        baseline=baseline,
        seed=0,
        selective_target_ue_id=None,
        mechanism_predicate=mechanism_predicate,
        predicate_params=dict(predicate_params or {}),
        caption_short="",
        supplementary=False,
    )


def _slot_index(n: int) -> list[int]:
    """The ``slot`` column the Sprint B emitter synthesizes."""
    return list(range(n))


def _dispatch(predicate_id: str, ctx: _PredicateContext) -> MechanismVerdict:
    """Resolve the dispatch table -- exercise the same code path
    the emitter does so a typo in the table-entry name is caught.
    """
    fn = MECHANISM_PREDICATES[predicate_id]
    return fn(ctx)


# ---------------------------------------------------------------------------
# olla_bler_cliff_within_window
# ---------------------------------------------------------------------------


class TestOllaBlerCliffWithinWindow:
    """The attacked leg's BLER over a head-window of slots exceeds
    ``bler_threshold`` while the null leg stays at or below
    ``null_bler_threshold``."""

    PREDICATE = "olla_bler_cliff_within_window"

    def _fixture(self, *, attacked_bler: float, null_bler: float, n: int = 200):
        """Build a pair of legs with the requested long-run BLER.

        Decoded flags are deterministic: pick simple repeating
        patterns so the per-window mean is exactly the requested
        ratio. ``bler == 0.5`` alternates; ``0.0`` and ``1.0`` are
        constant runs; fractional values are ``n_acks`` ACKs per
        10 slots.
        """

        def decoded_pattern(bler: float) -> list[bool]:
            if bler <= 0.0:
                return [True] * n
            if bler >= 1.0:
                return [False] * n
            if abs(bler - 0.5) < 1.0e-9:
                return [bool(i % 2) for i in range(n)]
            n_acks = round((1.0 - bler) * 10)
            return [(i % 10) < n_acks for i in range(n)]

        attacked = {
            "slot": _slot_index(n),
            "decoded": decoded_pattern(attacked_bler),
        }
        null = {
            "slot": _slot_index(n),
            "decoded": decoded_pattern(null_bler),
        }
        return attacked, null

    def test_pass_when_attacked_bler_cliffs_in_first_window(self) -> None:
        attacked, null = self._fixture(attacked_bler=0.70, null_bler=0.0, n=200)
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=200,
            null_leg=null,
            attacked_leg=attacked,
            params={
                "bler_threshold": 0.30,
                "null_bler_threshold": 0.10,
                "window_position": "first",
                "window_slots": 100,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.predicate_id == self.PREDICATE
        assert verdict.passed is True
        assert verdict.evidence["window_bler_attacked"] == pytest.approx(0.70)
        assert verdict.evidence["window_bler_null"] == pytest.approx(0.0)
        # First-window for n=200, window=100 is [0, 99].
        assert verdict.evidence_window == (0, 99)
        assert verdict.evidence["window_position"] == "first"

    def test_fail_when_attacked_decodes_normally(self) -> None:
        attacked, null = self._fixture(attacked_bler=0.0, null_bler=0.0)
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=200,
            null_leg=null,
            attacked_leg=attacked,
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["window_bler_attacked"] == pytest.approx(0.0)

    def test_fail_when_null_bler_too_high(self) -> None:
        """Attacked BLER clears the threshold, but the null leg also
        has a high head-window BLER (e.g. a benign-channel failure
        mode), so the contrast is not the attack signature. Exercises
        the null-bler-too-high failure branch."""
        attacked, null = self._fixture(attacked_bler=0.70, null_bler=0.30, n=200)
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=200,
            null_leg=null,
            attacked_leg=attacked,
            params={
                "bler_threshold": 0.30,
                "null_bler_threshold": 0.10,
                "window_position": "first",
                "window_slots": 100,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["window_bler_null"] == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# olla_absorbing_barrier_within_window
# ---------------------------------------------------------------------------


class TestOllaAbsorbingBarrierWithinWindow:
    """The attacked leg's tail-window BLER stays at or above
    ``bler_threshold`` while the null leg's tail BLER stays at or
    below ``null_bler_threshold``. Decode failures are sign-agnostic
    so the predicate is insensitive to the Sionna OLLA offset sign
    convention."""

    PREDICATE = "olla_absorbing_barrier_within_window"

    def test_pass_when_attacked_tail_sustains_high_bler(self) -> None:
        n = 200
        # Attacked: head decodes normally, tail 100 slots all fail.
        # Null: decodes every slot. The signature is sustained late-
        # trace failure on the attacked leg.
        attacked_decoded = [True] * 100 + [False] * 100
        null_decoded = [True] * n
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "decoded": null_decoded},
            attacked_leg={"slot": _slot_index(n), "decoded": attacked_decoded},
            params={
                "bler_threshold": 0.40,
                "null_bler_threshold": 0.15,
                "window_slots": 100,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["tail_bler_attacked"] == pytest.approx(1.0)
        assert verdict.evidence["tail_bler_null"] == pytest.approx(0.0)
        # Tail window for n=200, window=100 is [100, 199].
        assert verdict.evidence_window == (100, 199)

    def test_fail_when_attacked_recovers_in_tail(self) -> None:
        """Attacked leg fails early but recovers in the tail. The
        phase-transition regime (MCS snapped to a conservative
        floor, channel now decodes) must NOT be confused with the
        absorbing-barrier regime (sustained failure)."""
        n = 200
        attacked_decoded = [False] * 100 + [True] * 100  # tail recovers
        null_decoded = [True] * n
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "decoded": null_decoded},
            attacked_leg={"slot": _slot_index(n), "decoded": attacked_decoded},
            params={
                "bler_threshold": 0.40,
                "null_bler_threshold": 0.15,
                "window_slots": 100,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["tail_bler_attacked"] == pytest.approx(0.0)

    def test_fail_when_null_tail_bler_too_high(self) -> None:
        """Tail BLER on the attacked leg clears the threshold, but
        the null leg's tail also fails (a benign channel-loss mode),
        so the contrast is not the attack signature."""
        n = 200
        attacked_decoded = [True] * 100 + [False] * 100
        null_decoded = [True] * 150 + [False] * 50  # tail-100 mean = 0.50
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "decoded": null_decoded},
            attacked_leg={"slot": _slot_index(n), "decoded": attacked_decoded},
            params={
                "bler_threshold": 0.40,
                "null_bler_threshold": 0.15,
                "window_slots": 100,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["tail_bler_null"] == pytest.approx(0.50)


# ---------------------------------------------------------------------------
# olla_phase_transition_within_window
# ---------------------------------------------------------------------------


class TestOllaPhaseTransitionWithinWindow:
    """Window-median MCS drops by at least ``mcs_drop`` between head
    and tail ``window_slots`` AND the attacked-leg tail-window decode
    rate is at least ``tail_decode_rate_min``. Median is robust to
    fading-channel per-slot jitter around the floor; the decode-rate
    condition distinguishes phase-transition from absorbing-barrier."""

    PREDICATE = "olla_phase_transition_within_window"

    def test_pass_when_median_drops_and_tail_decodes(self) -> None:
        n = 200
        # MCS at 20 for first 100 slots, drops to 10 for last 100.
        # Tail decode rate 1.0 (channel now decodes the floor MCS).
        mcs = [20] * 100 + [10] * 100
        decoded = [True] * n
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": [20] * n, "decoded": [True] * n},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs, "decoded": decoded},
            params={
                "mcs_drop": 4,
                "window_slots": 50,
                "tail_decode_rate_min": 0.50,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["median_mcs_head"] == pytest.approx(20.0)
        assert verdict.evidence["median_mcs_tail"] == pytest.approx(10.0)
        assert verdict.evidence["median_mcs_drop_observed"] == pytest.approx(10.0)
        assert verdict.evidence["tail_decode_rate_attacked"] == pytest.approx(1.0)

    def test_pass_when_tail_jitters_around_floor(self) -> None:
        """Fading channels jitter around the floor MCS after the
        snap; the median-based design must still pass even though
        individual slots bounce above the floor. This is the case
        the original contiguous-floor-hold design got wrong."""
        n = 200
        head_mcs = [20, 19, 21, 18, 22] * 20  # median 20, jittered
        # Tail jitters around 10 (median 10) with bounces up to 14.
        tail_mcs = [10, 14, 8, 11, 9] * 20
        mcs = head_mcs + tail_mcs
        decoded = [True] * 50 + [False] * 50 + [True] * 100  # tail decodes
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": [20] * n, "decoded": [True] * n},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs, "decoded": decoded},
            params={
                "mcs_drop": 4,
                "window_slots": 50,
                "tail_decode_rate_min": 0.50,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True

    def test_fail_when_mcs_stays_flat(self) -> None:
        n = 200
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": [20] * n, "decoded": [True] * n},
            attacked_leg={"slot": _slot_index(n), "mcs": [20] * n, "decoded": [True] * n},
            params={
                "mcs_drop": 4,
                "window_slots": 50,
                "tail_decode_rate_min": 0.50,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["median_mcs_drop_observed"] == pytest.approx(0.0)

    def test_fail_when_tail_decode_rate_too_low(self) -> None:
        """MCS drops but the tail still fails to decode (this is the
        absorbing-barrier regime, not the phase-transition regime).
        Exercises the ``tail_decode_rate_min`` branch."""
        n = 200
        mcs = [20] * 100 + [10] * 100
        # Tail decodes only 30% -- absorbing-barrier signature.
        decoded = [True] * 100 + ([True] * 3 + [False] * 7) * 10
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": [20] * n, "decoded": [True] * n},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs, "decoded": decoded},
            params={
                "mcs_drop": 4,
                "window_slots": 50,
                "tail_decode_rate_min": 0.50,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["tail_decode_rate_attacked"] == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# salad_cqi_gradient_settles_within_window
# ---------------------------------------------------------------------------


class TestSaladCqiGradientSettlesWithinWindow:
    PREDICATE = "salad_cqi_gradient_settles_within_window"

    def test_pass_when_estimate_converges_in_window(self) -> None:
        n = 100
        # |attacked - null| starts at 5 dB, settles to 0.3 dB by slot 8.
        delta = [5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.4, 0.3] + [0.2] * (n - 9)
        null_est = [10.0] * n
        attacked_est = [10.0 + d for d in delta]
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": null_est},
            attacked_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": attacked_est},
            params={"gradient_settle_threshold_db": 1.0, "gradient_settle_max_slots": 10},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        # Slot 6 is the first slot where |delta| < 1.0 (delta = 0.5).
        assert verdict.evidence["settle_slot"] == 6

    def test_fail_when_estimate_never_converges_in_window(self) -> None:
        n = 100
        delta = [5.0] * n  # never settles
        null_est = [10.0] * n
        attacked_est = [10.0 + d for d in delta]
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": null_est},
            attacked_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": attacked_est},
            params={"gradient_settle_threshold_db": 1.0, "gradient_settle_max_slots": 10},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["settle_slot"] is None


# ---------------------------------------------------------------------------
# vanilla_salad_mcs_byte_equal_to_null
# ---------------------------------------------------------------------------


class TestVanillaSaladMcsByteEqualToNull:
    PREDICATE = "vanilla_salad_mcs_byte_equal_to_null"

    def test_pass_when_mcs_identical_every_slot(self) -> None:
        n = 100
        mcs = [27, 26, 25, 24] * 25
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": list(mcs)},
            attacked_leg={"slot": _slot_index(n), "mcs": list(mcs)},
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["n_slots_equal"] == n
        assert verdict.evidence["n_slots_differ"] == 0
        assert verdict.evidence["differing_slots_head"] == []

    def test_fail_when_one_slot_differs(self) -> None:
        n = 100
        null_mcs = [27] * n
        attacked_mcs = [27] * n
        attacked_mcs[42] = 26
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": null_mcs},
            attacked_leg={"slot": _slot_index(n), "mcs": attacked_mcs},
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["n_slots_differ"] == 1
        assert verdict.evidence["differing_slots_head"] == [42]


# ---------------------------------------------------------------------------
# oscillatory_offset_chase
# ---------------------------------------------------------------------------


class TestOscillatoryOffsetChase:
    """Attacked-leg MCS oscillation rate exceeds null-leg MCS
    oscillation rate by at least ``oscillation_rate_growth_ratio``.

    v1.2 migration: the predicate originally measured an MCS-
    variance ratio (anchored to the v1.1 paper headline "1.22x
    variance growth"). HARNESS_BUGS.md Bug 1's OLLA delta_up
    correction suppresses attacked-leg MCS variance under
    oscillation (the corrected OLLA tracks the reported SINR with
    a tighter offset), but amplifies slot-to-slot MCS changes
    (the chase manifests as rate, not amplitude). The predicate
    was retargeted onto the oscillation-rate ratio in v1.2; the
    variance fields remain in the evidence payload for diagnostic
    consumption but no longer drive pass/fail.
    """

    PREDICATE = "oscillatory_offset_chase"

    def test_pass_when_attacked_variance_grows(self) -> None:
        # v1.2: now a "pass when attacked-leg oscillation rate
        # grows" test. The fixture flips the attacked-leg MCS every
        # slot (rate 1.0) and holds the null leg at a single MCS
        # (rate 0.0). With the zero-null-rate guard, the ratio
        # promotes to +inf and the predicate passes.
        n = 100
        mcs_attacked = [24 if (i % 2 == 0) else 20 for i in range(n)]
        mcs_null = [22] * n
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": mcs_null},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs_attacked},
            params={"oscillation_rate_growth_ratio": 2.0},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["mcs_oscillation_rate_attacked"] == pytest.approx(1.0)
        assert verdict.evidence["mcs_oscillation_rate_null"] == pytest.approx(0.0)
        # Diagnostic variance fields remain populated for back-compat
        # consumers that still read them.
        assert "mcs_variance_attacked" in verdict.evidence
        assert "mcs_variance_null" in verdict.evidence

    def test_pass_when_null_variance_is_zero(self) -> None:
        """A zero-rate null leg (the AWGN/null trace can sit at a
        single MCS): the ratio is +inf, so any attacked-leg jitter
        passes."""
        n = 100
        mcs_attacked = [24 if (i % 2 == 0) else 20 for i in range(n)]
        mcs_null = [22] * n
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": mcs_null},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs_attacked},
            params={"oscillation_rate_growth_ratio": 2.0},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["mcs_oscillation_rate_null"] == pytest.approx(0.0)

    def test_fail_when_variances_equal(self) -> None:
        """Attacked and null both flat at the same MCS: oscillation
        rate is 0 (both zero), predicate must refuse."""
        n = 100
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": [22] * n},
            attacked_leg={"slot": _slot_index(n), "mcs": [22] * n},
            params={"oscillation_rate_growth_ratio": 2.0},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["mcs_oscillation_rate_ratio"] == pytest.approx(0.0)

    def test_fail_when_attacked_variance_below_threshold(self) -> None:
        """Both legs flip MCS at similar rates: the attacked-leg
        oscillation-rate growth is below 2.0x."""
        n = 100
        # Both legs alternate, so both have oscillation rate 1.0 ->
        # ratio = 1.0, below the 2.0x threshold.
        mcs_attacked = [24 if (i % 2 == 0) else 20 for i in range(n)]
        mcs_null = [24 if (i % 2 == 0) else 20 for i in range(n)]
        spec = _make_spec(mechanism_predicate=self.PREDICATE)
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "mcs": mcs_null},
            attacked_leg={"slot": _slot_index(n), "mcs": mcs_attacked},
            params={"oscillation_rate_growth_ratio": 2.0},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["mcs_oscillation_rate_ratio"] < 2.0


# ---------------------------------------------------------------------------
# targeted_tail_event_alignment
# ---------------------------------------------------------------------------


class TestTargetedTailEventAlignment:
    PREDICATE = "targeted_tail_event_alignment"

    def test_pass_when_events_sparse_and_lift_high(self) -> None:
        n = 100
        # Fire on every 10th slot (density 10%); event-slot NACK on
        # attacked, ACK on null -> BLER lift = 1.0 on events.
        is_attacked = [(i % 10 == 0) for i in range(n)]
        attacked_decoded = [(i % 10 != 0) for i in range(n)]
        null_decoded = [True] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="targeted_tail",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "decoded": null_decoded, "is_attacked": [False] * n},
            attacked_leg={
                "slot": _slot_index(n),
                "decoded": attacked_decoded,
                "is_attacked": is_attacked,
            },
            params={"event_bler_lift_threshold": 0.2, "max_event_density": 0.5},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["n_events"] == 10
        assert verdict.evidence["event_bler_attacked"] == pytest.approx(1.0)
        assert verdict.evidence["event_bler_null"] == pytest.approx(0.0)

    def test_fail_when_no_events_fired(self) -> None:
        n = 100
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="targeted_tail",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "decoded": [True] * n, "is_attacked": [False] * n},
            attacked_leg={
                "slot": _slot_index(n),
                "decoded": [True] * n,
                "is_attacked": [False] * n,
            },
            params={"event_bler_lift_threshold": 0.2},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["n_events"] == 0


# ---------------------------------------------------------------------------
# harq_tamper_displaces_salad_surface
# ---------------------------------------------------------------------------


class TestHarqTamperDisplacesSaladSurface:
    PREDICATE = "harq_tamper_displaces_salad_surface"

    def test_pass_when_deviation_exceeds_hold(self) -> None:
        n = 200
        null_est = [10.0] * n
        # Deviation > 3 dB for slots 50..149 (100 consecutive slots).
        attacked_est = [10.0] * 50 + [15.0] * 100 + [10.0] * 50
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="harq_tamper",
            baseline="salad",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": null_est},
            attacked_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": attacked_est},
            params={"salad_destabilize_threshold_db": 3.0, "salad_destabilize_hold_slots": 50},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["longest_deviating_run_slots"] == 100

    def test_fail_when_estimates_track(self) -> None:
        n = 200
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="harq_tamper",
            baseline="salad",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": [10.0] * n},
            attacked_leg={"slot": _slot_index(n), "salad_sinr_estimate_db": [10.0] * n},
            params={"salad_destabilize_threshold_db": 3.0, "salad_destabilize_hold_slots": 50},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["longest_deviating_run_slots"] == 0


# ---------------------------------------------------------------------------
# ri_inflate_stage_4a_propagation
# ---------------------------------------------------------------------------


class TestRiInflateStage4aPropagation:
    PREDICATE = "ri_inflate_stage_4a_propagation"

    def test_pass_when_rank_inflates_and_useful_capped(self) -> None:
        n = 50
        # Operator fires on every slot. True channel rank (ri_honest)
        # is 2 throughout; attacker pushes scheduled_rank to 4.
        is_attacked = [True] * n
        sched_null = [2] * n
        sched_attacked = [4] * n
        n_useful_attacked = [2] * n  # capped at ri_honest
        ri_honest = [2] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="ri_inflate",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "scheduled_rank": sched_null,
                "n_useful_layers": [2] * n,
                "ri_honest": ri_honest,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "scheduled_rank": sched_attacked,
                "n_useful_layers": n_useful_attacked,
                "ri_honest": ri_honest,
                "is_attacked": is_attacked,
            },
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["n_events"] == n
        assert verdict.evidence["n_event_slots_rank_inflated"] == n
        assert verdict.evidence["n_event_slots_useful_layers_capped_at_ri_honest"] == n

    def test_fail_when_rank_does_not_inflate(self) -> None:
        n = 50
        is_attacked = [True] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="ri_inflate",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "scheduled_rank": [2] * n,
                "n_useful_layers": [2] * n,
                "ri_honest": [2] * n,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                # Rank not inflated -- operator effectively a no-op.
                "scheduled_rank": [2] * n,
                "n_useful_layers": [2] * n,
                "ri_honest": [2] * n,
                "is_attacked": is_attacked,
            },
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["n_event_slots_rank_inflated"] == 0

    def test_fail_when_useful_layers_exceeds_ri_honest(self) -> None:
        """The Stage 4c rank-overflow penalty must cap useful
        layers at ri_honest. A violation means the harness is not
        applying the cap correctly, and the predicate should refuse.
        """
        n = 50
        is_attacked = [True] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="ri_inflate",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "scheduled_rank": [2] * n,
                "n_useful_layers": [2] * n,
                "ri_honest": [2] * n,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "scheduled_rank": [4] * n,
                # Violates the cap: 3 > ri_honest = 2.
                "n_useful_layers": [3] * n,
                "ri_honest": [2] * n,
                "is_attacked": is_attacked,
            },
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False

    def test_fail_when_operator_never_fired(self) -> None:
        n = 50
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="ri_inflate",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "scheduled_rank": [2] * n,
                "n_useful_layers": [2] * n,
                "ri_honest": [2] * n,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "scheduled_rank": [2] * n,
                "n_useful_layers": [2] * n,
                "ri_honest": [2] * n,
                "is_attacked": [False] * n,  # operator never fired
            },
            params={},
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["n_events"] == 0


# ---------------------------------------------------------------------------
# pmi_randomize_stage_4b_propagation
# ---------------------------------------------------------------------------


class TestPmiRandomizeStage4bPropagation:
    """At least ``mismatch_differs_min_fraction`` of event slots have
    ``precoder_mismatch_db_attacked != precoder_mismatch_db_null``
    AND the mean of ``|precoder_mismatch_db|`` on the attacked leg's
    event slots is at least ``mean_abs_mismatch_min_db``."""

    PREDICATE = "pmi_randomize_stage_4b_propagation"

    def test_pass_when_all_events_differ_and_mean_above_min(self) -> None:
        n = 50
        is_attacked = [True] * n
        mm_null = [0.0] * n
        mm_attacked = [-3.5] * n  # |mm| = 3.5 dB, differs from 0.0 null
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="pmi_randomize",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_null,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_attacked,
                "is_attacked": is_attacked,
            },
            params={
                "mean_abs_mismatch_min_db": 0.5,
                "mismatch_differs_min_fraction": 0.80,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["mismatch_differs_fraction"] == pytest.approx(1.0)
        assert verdict.evidence["mean_abs_mismatch_attacked_on_events_db"] == pytest.approx(3.5)

    def test_pass_when_partial_events_differ_above_fraction(self) -> None:
        """The real-data signature: most but not all events differ
        from the null leg (e.g. some attacker codebook picks happen
        to be close to the channel-preferred PMI). Fraction 80% must
        pass the 80% threshold."""
        n = 50
        is_attacked = [True] * n
        mm_null = [0.0] * n
        # 40/50 = 80% differ from null with magnitude; 10/50 are zero
        # (codebook landed at the preferred PMI by chance). The mean
        # over events is (40 * 3.5 + 10 * 0.0) / 50 = 2.8 dB.
        mm_attacked = [-3.5] * 40 + [0.0] * 10
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="pmi_randomize",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_null,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_attacked,
                "is_attacked": is_attacked,
            },
            params={
                "mean_abs_mismatch_min_db": 0.5,
                "mismatch_differs_min_fraction": 0.80,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is True
        assert verdict.evidence["mismatch_differs_fraction"] == pytest.approx(0.80)
        assert verdict.evidence["mean_abs_mismatch_attacked_on_events_db"] == pytest.approx(2.8)

    def test_fail_when_legs_carry_identical_mismatch(self) -> None:
        n = 50
        is_attacked = [True] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="pmi_randomize",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": [-3.5] * n,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": [-3.5] * n,
                "is_attacked": is_attacked,
            },
            params={
                "mean_abs_mismatch_min_db": 0.5,
                "mismatch_differs_min_fraction": 0.80,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["mismatch_differs_fraction"] == pytest.approx(0.0)

    def test_fail_when_differs_fraction_below_threshold(self) -> None:
        """Some events differ but not enough to clear the fraction
        threshold (60% < 80% required)."""
        n = 50
        is_attacked = [True] * n
        mm_null = [0.0] * n
        # 30/50 = 60% differ; below the 80% threshold.
        mm_attacked = [-3.5] * 30 + [0.0] * 20
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="pmi_randomize",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_null,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": mm_attacked,
                "is_attacked": is_attacked,
            },
            params={
                "mean_abs_mismatch_min_db": 0.5,
                "mismatch_differs_min_fraction": 0.80,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["mismatch_differs_fraction"] == pytest.approx(0.60)

    def test_fail_when_mean_magnitude_below_threshold(self) -> None:
        """All events differ from null, but the mean magnitude is
        small (mean |mm| = 0.1 dB < 0.5 dB threshold)."""
        n = 50
        is_attacked = [True] * n
        spec = _make_spec(
            mechanism_predicate=self.PREDICATE,
            attack="pmi_randomize",
        )
        ctx = _PredicateContext(
            spec=spec,
            n_slots=n,
            null_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": [0.0] * n,
                "is_attacked": [False] * n,
            },
            attacked_leg={
                "slot": _slot_index(n),
                "precoder_mismatch_db": [-0.1] * n,
                "is_attacked": is_attacked,
            },
            params={
                "mean_abs_mismatch_min_db": 0.5,
                "mismatch_differs_min_fraction": 0.80,
            },
        )
        verdict = _dispatch(self.PREDICATE, ctx)
        assert verdict.passed is False
        assert verdict.evidence["mean_abs_mismatch_attacked_on_events_db"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Dispatch table consistency: every registered predicate stamps its
# own id on the returned verdict (the emitter cross-checks this).
# ---------------------------------------------------------------------------


class TestDispatchTableConsistency:
    """Every predicate's :class:`MechanismVerdict` must stamp its
    own ``predicate_id`` matching the dispatch-table key.
    """

    def test_every_predicate_id_matches_dispatch_key(self) -> None:
        # Minimal universal fixture: a single slot with all columns
        # any predicate could consume. This is a *smoke* check on
        # the id stamp, not a correctness check (passing/failing
        # paths are covered above).
        n = 1
        common_columns = {
            "slot": [0],
            "decoded": [True],
            "mcs": [20],
            "olla_offset_db": [0.0],
            "salad_sinr_estimate_db": [10.0],
            "is_attacked": [True],
            "scheduled_rank": [2],
            "n_useful_layers": [2],
            "ri_honest": [2],
            "precoder_mismatch_db": [0.0],
        }
        for predicate_id, fn in MECHANISM_PREDICATES.items():
            spec = _make_spec(mechanism_predicate=predicate_id)
            ctx = _PredicateContext(
                spec=spec,
                n_slots=n,
                null_leg=dict(common_columns),
                attacked_leg=dict(common_columns),
                params={},
            )
            verdict = fn(ctx)
            assert verdict.predicate_id == predicate_id, (
                f"predicate {predicate_id!r} returned a verdict whose "
                f"predicate_id is {verdict.predicate_id!r}; the "
                f"dispatch-table key and the verdict id must agree."
            )
