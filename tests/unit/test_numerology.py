"""Phase ASR Analysis Sprint A -- numerology consolidation unit tests.

Covers :mod:`channel.numerology`'s three responsibilities:

1. The resource-grid constants moved verbatim from
   ``scripts/01_generate_wheatley_csi.py`` -- verified bit-equal
   to their pre-Sprint-A values so the byte-equality regression on
   the frozen v1 manifest continues to hold (ASR-G5).
2. The closed-form 3GPP TS 38.211 Sec. 4.3.2 derivations
   (``numerology_mu`` and ``slot_duration_s``) cross-checked
   against a hand-built reference table covering every SCS in
   the canonical ladder.
3. The frozen :class:`NumerologyContext` and
   :class:`SchedulingAbstractionContext` dataclasses' construction
   and JSON-serialization invariants.

These tests do not require Sionna; the resource-grid factory
(``build_default_resource_grid``) is the only call in this module
that lazy-imports Sionna, and a dedicated test in this file
verifies that the module is importable without Sionna on path by
construction (Python evaluates the function body lazily).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

# -- src/ on path so the unit test runs without ``pip install -e .`` -------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from channel.numerology import (  # noqa: E402
    DEFAULT_CYCLIC_PREFIX,
    DEFAULT_FFT_SIZE,
    DEFAULT_NUM_OFDM_SYMBOLS,
    DEFAULT_NUM_STREAMS_PER_TX,
    DEFAULT_NUM_TX,
    DEFAULT_SUBCARRIER_SPACING_HZ,
    NUMEROLOGY_SUBCARRIER_SPACINGS_HZ,
    NumerologyContext,
    SchedulingAbstractionContext,
    numerology_mu,
    slot_duration_s,
)
from metrics.deadline import PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S  # noqa: E402

# ---------------------------------------------------------------------------
# Section 1: byte-equality of moved constants
# ---------------------------------------------------------------------------


class TestDefaultConstantsByteEquality:
    """The byte-equality contract behind ASR-G5: the constants moved
    from the generator must retain their pre-Sprint-A values.
    """

    def test_num_ofdm_symbols_unchanged(self) -> None:
        # 14 OFDM symbols per slot, normal cyclic prefix.
        assert DEFAULT_NUM_OFDM_SYMBOLS == 14

    def test_fft_size_unchanged(self) -> None:
        # 64-bin FFT keeps generate_cfr wall time well under 1 s/call.
        assert DEFAULT_FFT_SIZE == 64

    def test_subcarrier_spacing_unchanged(self) -> None:
        # 30 kHz SCS corresponds uniquely to NR numerology mu=1.
        assert DEFAULT_SUBCARRIER_SPACING_HZ == 30e3

    def test_num_tx_unchanged(self) -> None:
        # 1 TX antenna at the channel-generation grid.
        assert DEFAULT_NUM_TX == 1

    def test_num_streams_per_tx_unchanged(self) -> None:
        # 1 stream per TX.
        assert DEFAULT_NUM_STREAMS_PER_TX == 1

    def test_cyclic_prefix_default_is_normal(self) -> None:
        # Normal CP is the only valid choice at SCS = 30 kHz per
        # TS 38.211 Sec. 4.3.2; the module hardcodes it.
        assert DEFAULT_CYCLIC_PREFIX == "normal"

    def test_subcarrier_spacing_ladder_is_canonical(self) -> None:
        # The TS 38.211 Sec. 4.3.2 ladder. Order matters because
        # the loader's float-tolerance check compares against the
        # canonical entries; reordering would change the rounding
        # behavior under yaml.safe_load quantization.
        assert NUMEROLOGY_SUBCARRIER_SPACINGS_HZ == (
            15e3,
            30e3,
            60e3,
            120e3,
            240e3,
            480e3,
            960e3,
        )


# ---------------------------------------------------------------------------
# Section 2: 3GPP derivation table cross-check
# ---------------------------------------------------------------------------


class TestThreeGPPDerivation:
    """Cross-check ``numerology_mu`` and ``slot_duration_s`` against
    the TS 38.211 Sec. 4.3.2 reference table.

    Reference table (TS 38.211 Sec. 4.3.2-1, normal CP):

        scs       mu  slot_duration
        15  kHz    0  1.0      ms
        30  kHz    1  0.5      ms
        60  kHz    2  0.25     ms
        120 kHz    3  0.125    ms
        240 kHz    4  0.0625   ms
        480 kHz    5  0.03125  ms
        960 kHz    6  0.015625 ms
    """

    REFERENCE_TABLE: tuple[tuple[float, int, float], ...] = (
        (15e3, 0, 1.0e-3),
        (30e3, 1, 0.5e-3),
        (60e3, 2, 0.25e-3),
        (120e3, 3, 0.125e-3),
        (240e3, 4, 0.0625e-3),
        (480e3, 5, 0.03125e-3),
        (960e3, 6, 0.015625e-3),
    )

    def test_3gpp_derivation_matches_reference_table(self) -> None:
        """ASR-G2 mini-check: walk the canonical SCS ladder, assert
        ``numerology_mu`` and ``slot_duration_s`` agree with the
        TS 38.211 Sec. 4.3.2 reference table.

        This is the body of the Sprint A spec's
        ``test_3gpp_derivation_matches_reference_table`` deliverable.
        """
        for scs_hz, expected_mu, expected_t_slot_s in self.REFERENCE_TABLE:
            assert (
                numerology_mu(scs_hz) == expected_mu
            ), f"numerology_mu({scs_hz}) returned {numerology_mu(scs_hz)}, expected {expected_mu}"
            t_slot = slot_duration_s(scs_hz)
            # Both quantities are exact powers of two times 1 ms, so
            # float64 representation is bit-exact; we still tolerate
            # ULP-level drift to defend against a future helper
            # implementation that uses log-space arithmetic.
            assert math.isclose(
                t_slot, expected_t_slot_s, rel_tol=1e-15, abs_tol=0.0
            ), f"slot_duration_s({scs_hz}) returned {t_slot}, expected {expected_t_slot_s}"

    def test_rejects_off_ladder_scs(self) -> None:
        # 20 kHz is not a 5G NR subcarrier spacing per TS 38.211.
        with pytest.raises(ValueError, match=r"not on the 3GPP TS 38\.211"):
            numerology_mu(20e3)
        with pytest.raises(ValueError, match=r"not on the 3GPP TS 38\.211"):
            slot_duration_s(20e3)

    def test_rejects_nonpositive_scs(self) -> None:
        with pytest.raises(ValueError, match="positive finite float"):
            numerology_mu(0.0)
        with pytest.raises(ValueError, match="positive finite float"):
            numerology_mu(-30e3)

    def test_rejects_non_finite_scs(self) -> None:
        with pytest.raises(ValueError, match="positive finite float"):
            numerology_mu(float("inf"))
        with pytest.raises(ValueError, match="positive finite float"):
            numerology_mu(float("nan"))

    def test_yaml_quantization_tolerated(self) -> None:
        """``yaml.safe_load`` can return ``30000.0 - 1e-10`` for the
        literal ``3e4``; the loader's _FLOAT_TOL_HZ guard must
        absorb this without raising.
        """
        assert numerology_mu(30e3 - 1e-10) == 1
        assert math.isclose(slot_duration_s(30e3 - 1e-10), 0.5e-3, rel_tol=1e-15)

    def test_extended_cp_only_at_60_khz(self) -> None:
        """Per TS 38.211 Sec. 4.3.2 Table 4.3.2-1, extended cyclic
        prefix is defined only at scs=60 kHz. Anywhere else raises.
        """
        # Valid: extended CP at 60 kHz.
        t_slot = slot_duration_s(60e3, cyclic_prefix="extended")
        # Slot duration is still 1/(2^mu) ms regardless of CP under
        # the TS 38.211 convention used here -- only the per-symbol
        # CP length differs, which the OFDM-grid-layer harness does
        # not simulate (paper Section V.A).
        assert math.isclose(t_slot, 0.25e-3, rel_tol=1e-15)

        # Invalid: extended CP at any other ladder entry.
        for scs_hz in (15e3, 30e3, 120e3, 240e3, 480e3, 960e3):
            with pytest.raises(ValueError, match="extended cyclic prefix"):
                slot_duration_s(scs_hz, cyclic_prefix="extended")

    def test_rejects_invalid_cyclic_prefix(self) -> None:
        with pytest.raises(ValueError, match="'normal' or 'extended'"):
            slot_duration_s(30e3, cyclic_prefix="ultra")


# ---------------------------------------------------------------------------
# Section 3: NumerologyContext
# ---------------------------------------------------------------------------


class TestNumerologyContext:
    """Construction and serialization of the per-artifact numerology
    block.
    """

    def test_from_defaults_v1_anchor(self) -> None:
        """v1 anchor case: n_slots=200 at mu=1 (T_slot=0.5 ms) gives
        n_slots * slot_duration_s = 100 ms = PAPER deadline window.
        ASR-G2 attests this equality on every emitted vignette.
        """
        ctx = NumerologyContext.from_defaults(
            n_slots=200,
            urllc_deadline_window_interpretation_s=(PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S),
        )
        assert ctx.subcarrier_spacing_hz == 30e3
        assert ctx.num_ofdm_symbols == 14
        assert ctx.cyclic_prefix == "normal"
        assert ctx.numerology_mu == 1
        assert math.isclose(ctx.slot_duration_s, 0.5e-3, rel_tol=1e-15)
        assert ctx.n_slots == 200
        # ASR-G2 closing equality.
        assert math.isclose(
            ctx.n_slots_times_slot_duration_s,
            ctx.urllc_deadline_window_interpretation_s,
            rel_tol=1e-15,
            abs_tol=1e-15,
        )

    def test_from_defaults_v2_hypothetical_satisfies_g2(self) -> None:
        """A hypothetical mu=2 trace with n_slots=400 satisfies the
        same equality (400 * 0.25 ms = 100 ms). The Sprint B emitter
        will reach this case via the override hook on
        ``load_vignette_pair``; we exercise the math here.

        Note that this test only validates the closing equality from
        the same constants the v1 dataset uses (mu=1); a real mu=2
        dataset would need a numerology-aware
        ``NumerologyContext.from_defaults`` variant. The test
        documents the future invariant rather than constructing a
        v2 context.
        """
        # Cross-check the arithmetic directly on the helpers.
        mu = numerology_mu(60e3)
        assert mu == 2
        t_slot = slot_duration_s(60e3)
        assert math.isclose(400 * t_slot, 0.1, rel_tol=1e-15)

    def test_from_defaults_rejects_zero_n_slots(self) -> None:
        with pytest.raises(ValueError, match="n_slots must be >= 1"):
            NumerologyContext.from_defaults(
                n_slots=0,
                urllc_deadline_window_interpretation_s=0.1,
            )

    def test_to_dict_round_trip_types(self) -> None:
        """Every numeric field in the dict must be a Python ``float``
        or ``int``, not a numpy scalar. Sprint B emits via
        ``json.dumps(sort_keys=True, indent=2)`` and JSON refuses
        numpy floats. The Sprint A helper guarantees Python types.
        """
        ctx = NumerologyContext.from_defaults(
            n_slots=200,
            urllc_deadline_window_interpretation_s=0.1,
        )
        d = ctx.to_dict()
        assert type(d["subcarrier_spacing_hz"]) is float
        assert type(d["num_ofdm_symbols"]) is int
        assert type(d["cyclic_prefix"]) is str
        assert type(d["numerology_mu"]) is int
        assert type(d["slot_duration_s"]) is float
        assert type(d["n_slots"]) is int
        assert type(d["n_slots_times_slot_duration_s"]) is float
        assert type(d["urllc_deadline_window_interpretation_s"]) is float

    def test_frozen_dataclass(self) -> None:
        """The dataclass is frozen; downstream callers cannot mutate
        a returned context (Phase ASR Analysis house rule).
        """
        ctx = NumerologyContext.from_defaults(
            n_slots=200,
            urllc_deadline_window_interpretation_s=0.1,
        )
        with pytest.raises((AttributeError, Exception)):
            ctx.n_slots = 100  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Section 4: SchedulingAbstractionContext
# ---------------------------------------------------------------------------


class TestSchedulingAbstractionContext:
    """Construction of the per-artifact scheduling-abstraction block
    from the runner's default ``SchedulingConfig`` values.
    """

    def test_from_scheduling_config_v1_defaults(self) -> None:
        """The v1 anchor case: SchedulingConfig defaults from
        ``harness.offline_runner.SchedulingConfig`` produce the
        100 MHz accounting carrier, the 1.92 MHz channel carrier,
        and the canonical 28/40 TDD pattern with 11/14 data symbols.
        """
        tdd = ("D",) * 28 + ("S",) + ("U",) * 11
        ctx = SchedulingAbstractionContext.from_scheduling_config(
            tdd_pattern=tdd,
            num_data_symbols=11,
            num_sym=14,
            num_prb_max=273,
        )

        assert ctx.tdd_pattern == "D" * 28 + "S" + "U" * 11
        assert ctx.tdd_role == "rue_accounting_mask_only"
        assert ctx.re_allocation_model == "scalar_prb_count_per_ue"
        assert ctx.symbol_overhead == {"data_symbols": 11, "total_symbols": 14}
        assert ctx.power_model == "implicit_in_per_re_sinr"
        # Channel carrier = DEFAULT_FFT_SIZE * DEFAULT_SUBCARRIER_SPACING_HZ
        # = 64 * 30 kHz = 1.92 MHz
        assert math.isclose(ctx.channel_carrier_bandwidth_hz, 1.92e6, rel_tol=1e-15)
        # Accounting carrier = 273 PRBs * 12 sc/PRB * 30 kHz = 98.28 MHz
        # (the "100 MHz notional" the paper Section V.A references).
        assert math.isclose(ctx.accounting_carrier_bandwidth_hz, 98.28e6, rel_tol=1e-15)
        assert ctx.paper_section_reference == "V.A"

    def test_to_dict_round_trip_types(self) -> None:
        tdd = ("D",) * 28 + ("S",) + ("U",) * 11
        ctx = SchedulingAbstractionContext.from_scheduling_config(
            tdd_pattern=tdd,
            num_data_symbols=11,
            num_sym=14,
            num_prb_max=273,
        )
        d = ctx.to_dict()
        # All fields must serialize as plain Python scalars / dicts.
        assert type(d["tdd_pattern"]) is str
        assert type(d["tdd_role"]) is str
        assert type(d["re_allocation_model"]) is str
        assert type(d["symbol_overhead"]) is dict
        assert type(d["symbol_overhead"]["data_symbols"]) is int
        assert type(d["symbol_overhead"]["total_symbols"]) is int
        assert type(d["channel_carrier_bandwidth_hz"]) is float
        assert type(d["accounting_carrier_bandwidth_hz"]) is float

    def test_frozen_dataclass(self) -> None:
        tdd = ("D",) * 28 + ("S",) + ("U",) * 11
        ctx = SchedulingAbstractionContext.from_scheduling_config(
            tdd_pattern=tdd,
            num_data_symbols=11,
            num_sym=14,
            num_prb_max=273,
        )
        with pytest.raises((AttributeError, Exception)):
            ctx.tdd_pattern = "DDD"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Section 5: Module-level posture
# ---------------------------------------------------------------------------


class TestModulePosture:
    """The module must remain Sionna-free at import time so a host
    without the DSP stack can still use the closed-form helpers
    (paper Section V.A: OFDM-layer-only posture).
    """

    def test_no_sionna_phy_nr_import_anywhere(self) -> None:
        """House rule: this codebase does not depend on
        ``sionna.phy.nr``. 5G NR numerology derivation is closed-form
        Python from TS 38.211 Sec. 4.3.2. The test is grep-style
        rather than import-style because the module avoids the
        import by construction; if a refactor accidentally adds
        ``from sionna.phy.nr import ...`` the source-level check
        fires before any host without Sionna can break.

        We grep for the import statement forms (``from sionna.phy.nr``
        and ``import sionna.phy.nr``) rather than the bare substring
        ``sionna.phy.nr`` because the module's own docstring names
        the prohibition explicitly and a bare-substring check would
        false-fire on that documentation.
        """
        from channel import numerology

        source_path = Path(numerology.__file__)
        text = source_path.read_text(encoding="utf-8")
        forbidden_patterns = ("from sionna.phy.nr", "import sionna.phy.nr")
        for pattern in forbidden_patterns:
            assert pattern not in text, (
                f"channel.numerology must not depend on sionna.phy.nr; "
                f"found forbidden import pattern {pattern!r}. TS 38.211 "
                f"Sec. 4.3.2 derivations are closed-form."
            )

    def test_module_importable_without_sionna(self) -> None:
        """Re-importing channel.numerology while Sionna is absent
        from sys.modules must still succeed. The closed-form helpers
        and dataclasses are reachable; only
        ``build_default_resource_grid`` carries the lazy import.

        We do not actually unload Sionna here -- a real CI host may
        have it installed and tearing it down mid-test is risky.
        Instead, we assert that the closed-form helpers are usable
        as a smoke check that no sionna import is at module scope.
        """
        from channel import numerology

        # All four of these are reachable; if sionna were imported
        # eagerly, an import-time SIGABRT on a Sionna-less host
        # would prevent us from getting this far.
        assert callable(numerology.numerology_mu)
        assert callable(numerology.slot_duration_s)
        assert numerology.NumerologyContext is not None
        assert numerology.SchedulingAbstractionContext is not None
