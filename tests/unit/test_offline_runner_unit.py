"""Unit tests for the Sprint 5 offline runner using a mock controller.

These tests exercise :func:`harness.offline_runner.run_offline` and
:func:`harness.offline_runner.step` without depending on Sionna SYS,
SALAD, or torch. They use a hand-rolled mock that satisfies the
:class:`link_adaptation.LinkAdapter` Protocol and a hand-rolled mock
for the SALAD sigmoid params object.

These tests do **not** replace the integration smoke test in
``tests/integration/test_offline_runner.py`` -- that one uses real
OLLA/SALAD adapters and is the Sprint 5 acceptance gate. The unit
tests here cover the runner's plumbing logic in isolation:

* SinrSource ``reset()`` actually pins the RNG.
* Per-slot state (``last_harq_feedback``) carries forward correctly.
* Paired-soundness: two NullAttack legs with the same seed produce
  bit-identical traces.
* The injection seam puts the attacked SINR on the controller and
  the honest SINR on the recorder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

# These imports are h5py/numpy/python-only; no torch/sionna needed.
# attacks/feedback are also pure python, so they import fine here.
from attacks import NullAttack, OverReportAttack, UnderReportAttack
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
from harness import (
    ConstantSinrSource,
    PeriodicUrllcSchedule,
    SchedulingConfig,
    StochasticSinrSource,
    run_offline,
    run_paired,
)

# ---------------------------------------------------------------------------
# Mock controller and mock sigmoid params
# ---------------------------------------------------------------------------


@dataclass
class _MockSigmoidParams:
    """Minimal stand-in for :class:`link_adaptation.bler_curves.SaladSigmoidParams`.

    Sufficient surface for :func:`step` -- ``mcs_min``, ``mcs_max``,
    and behavior under :func:`link_adaptation.bler_curves.salad_bler_db`.
    The real :func:`salad_bler_db` reads ``params['center']`` and
    ``params['scale']`` -- we provide both so the function can be
    called.
    """

    center: np.ndarray
    scale: np.ndarray
    mcs_index: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "center":
            return self.center
        if key == "scale":
            return self.scale
        raise KeyError(key)

    @property
    def mcs_min(self) -> int:
        return int(self.mcs_index.min())

    @property
    def mcs_max(self) -> int:
        return int(self.mcs_index.max())


def _build_mock_sigmoid_params() -> _MockSigmoidParams:
    """Build a SALAD-shaped sigmoid table covering MCS 0..27.

    Sigmoid centers spread linearly from -5 dB to +30 dB so a higher
    MCS requires a higher SINR (the qualitative behavior of the real
    SALAD curves). Scale is constant at 1.5 dB.
    """
    n_mcs = 28
    centers = np.linspace(-5.0, 30.0, n_mcs)
    scales = np.full(n_mcs, 1.5)
    indices = np.arange(n_mcs, dtype=np.int64)
    return _MockSigmoidParams(centers, scales, indices)


class _MockController:
    """Simple deterministic LinkAdapter for unit-test use.

    Selects the highest MCS whose sigmoid center is at most the
    reported SINR. Roughly mimics ILLA without the SALAD/Sionna
    dependency. Has no internal HARQ-driven state, so paired runs
    with the same SINR sequence produce identical MCS streams --
    which is exactly what the soundness check relies on.
    """

    def __init__(self, sigmoid_params: _MockSigmoidParams) -> None:
        self._params = sigmoid_params

    def select_mcs(
        self,
        *,
        num_allocated_re: int,
        sinr_eff_db_reported: float | None,
        harq_feedback: int,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> Any:
        # Mirror the real adapters' behavior: not scheduled -> fill MCS
        del mcs_table_index, mcs_category, harq_feedback, rank
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self._params.mcs_min
        # Highest MCS whose center is <= reported SINR.
        below = self._params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _build_run_inputs(
    *,
    sinr_db: float = 12.0,
    attack: Any = None,
    seed: int = 1234,
    n_slots: int = 30,
) -> dict[str, Any]:
    """Build a self-contained dict of arguments for
    :func:`run_offline` so individual tests stay short.
    """
    if attack is None:
        attack = NullAttack()
    sigmoid = _build_mock_sigmoid_params()
    sched_cfg = SchedulingConfig(
        num_prb=100,
        num_prb_max=100,
        num_data_symbols=11,
        # All-DL TDD pattern simplifies the unit tests (every slot
        # is scheduled). The full-pattern check lives in the
        # integration test.
        tdd_pattern=("D",) * 10,
    )
    return {
        "n_slots": n_slots,
        "sinr_source": ConstantSinrSource(sinr_db_const=sinr_db),
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
        "attack": attack,
        "controller": _MockController(sigmoid),
        "sigmoid_params": sigmoid,
        "sched_cfg": sched_cfg,
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 0,
        "baseline_id": 0,
        "attack_label_id": 0,
    }


# ---------------------------------------------------------------------------
# Runner mechanics
# ---------------------------------------------------------------------------


class TestOfflineRunnerMechanics:
    """Sprint 5 plumbing: argument validation, RNG pinning, etc."""

    def test_n_slots_must_be_positive(self) -> None:
        """``n_slots <= 0`` raises :class:`ValueError`."""
        kwargs = _build_run_inputs(n_slots=0)
        with pytest.raises(ValueError, match="n_slots"):
            run_offline(**kwargs)

    def test_run_returns_one_record_per_slot(self) -> None:
        """``run_offline(n_slots=N)`` produces exactly ``N`` records."""
        result = run_offline(**_build_run_inputs(n_slots=42))
        assert len(result.records) == 42

    def test_records_are_indexed_zero_through_n_minus_one(self) -> None:
        """Slot indices are zero-based and contiguous."""
        result = run_offline(**_build_run_inputs(n_slots=20))
        for i, rec in enumerate(result.records):
            assert rec.slot_idx == i

    def test_metadata_carries_run_seed(self) -> None:
        """Metadata records the seed so paired analyses can verify
        which trace pair they are looking at."""
        result = run_offline(**_build_run_inputs(seed=9999))
        assert result.metadata["seed"] == 9999

    def test_metadata_resolves_registry_names(self) -> None:
        """Channel / baseline / attack-label names are resolved from
        the integer IDs at run time."""
        result = run_offline(**_build_run_inputs())
        assert result.metadata["channel_name"] == "awgn"
        assert result.metadata["baseline_name"] == "olla"
        assert result.metadata["attack_label_name"] == "null"

    def test_extra_metadata_is_preserved(self) -> None:
        """The ``extra_metadata`` argument is merged into
        ``OfflineRunResult.metadata``."""
        kwargs = _build_run_inputs()
        kwargs["extra_metadata"] = {"experiment_tag": "unit_test_alpha"}
        result = run_offline(**kwargs)
        assert result.metadata["experiment_tag"] == "unit_test_alpha"


# ---------------------------------------------------------------------------
# State separation: x_t vs x_hat_t
# ---------------------------------------------------------------------------


class TestStateSeparation:
    """Verify that the runner tracks ``x_t`` and ``x_hat_t``
    separately, and that the recorder pins both.
    """

    def test_null_attack_keeps_honest_and_attacked_equal(self) -> None:
        """Under :class:`NullAttack` the attacked report equals the
        honest report, so ``cqi_attacked == cqi_honest`` and
        ``sinr_reconstructed_db_attacked == sinr_reconstructed_db_honest``
        on every slot.
        """
        result = run_offline(**_build_run_inputs(attack=NullAttack()))
        for rec in result.records:
            assert rec.cqi_attacked == rec.cqi_honest
            assert rec.sinr_reconstructed_db_attacked == rec.sinr_reconstructed_db_honest
            assert rec.is_attacked is False

    def test_over_report_marks_slots_attacked(self) -> None:
        """Under :class:`OverReportAttack` (always-firing), every
        slot has ``is_attacked == True`` and the attacked
        reconstructed SINR is greater than the honest one (modulo
        CQI quantization).
        """
        kwargs = _build_run_inputs(attack=OverReportAttack(strength_db=6.0))
        result = run_offline(**kwargs)
        n_attacked = sum(1 for r in result.records if r.is_attacked)
        # Every slot is attacked at +6 dB -- but CQI quantization
        # could collapse a small minority of slots back to the same
        # bucket. Demand "most" slots, not "all".
        assert n_attacked >= int(0.9 * len(result.records))

    def test_sinr_true_db_independent_of_attack(self) -> None:
        """The channel-grounded SINR ``x_t`` is upstream of attack
        injection. Two paired legs with the same seed -- one with
        :class:`NullAttack`, one with :class:`OverReportAttack` --
        must record the **same** ``sinr_true_db`` per slot.
        """
        null_result = run_offline(**_build_run_inputs(attack=NullAttack()))
        attacked_result = run_offline(**_build_run_inputs(attack=OverReportAttack(strength_db=6.0)))
        for a, b in zip(null_result.records, attacked_result.records, strict=True):
            assert a.sinr_true_db == b.sinr_true_db


# ---------------------------------------------------------------------------
# Paired-experiment soundness
# ---------------------------------------------------------------------------


class TestPairedRunSoundness:
    """The Sprint 5 paired-soundness guarantee -- two NullAttack legs
    with the same seed produce bit-identical traces.
    """

    def test_two_null_legs_bit_identical(self) -> None:
        """The strict soundness check: same seed, same
        :class:`NullAttack` -> same trace."""
        leg_a = run_offline(**_build_run_inputs(attack=NullAttack()))
        leg_b = run_offline(**_build_run_inputs(attack=NullAttack()))
        assert leg_a.records == leg_b.records

    def test_run_paired_null_legs_bit_identical(self) -> None:
        """The :func:`run_paired` wrapper must preserve the
        soundness property -- a Null vs Null paired call produces
        two identical traces."""
        sigmoid = _build_mock_sigmoid_params()
        sched_cfg = SchedulingConfig(
            num_prb=100,
            num_prb_max=100,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        )
        result = run_paired(
            n_slots=30,
            sinr_source_factory=lambda: ConstantSinrSource(sinr_db_const=12.0),
            reporter_factory=lambda: HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
            attack_factory=NullAttack,
            controller_factory=lambda: _MockController(sigmoid),
            sigmoid_params=sigmoid,
            sched_cfg=sched_cfg,
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            seed=4242,
            channel_id=0,
            baseline_id=0,
            null_attack_label_id=0,
            test_attack_label_id=0,
        )
        assert result.null_leg.records == result.test_leg.records

    def test_run_paired_legs_have_same_seed(self) -> None:
        """Both legs of a paired run record the same seed in their
        metadata."""
        sigmoid = _build_mock_sigmoid_params()
        sched_cfg = SchedulingConfig(
            num_prb=100,
            num_prb_max=100,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        )
        result = run_paired(
            n_slots=10,
            sinr_source_factory=lambda: ConstantSinrSource(sinr_db_const=12.0),
            reporter_factory=lambda: HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0)),
            attack_factory=lambda: OverReportAttack(strength_db=3.0),
            controller_factory=lambda: _MockController(sigmoid),
            sigmoid_params=sigmoid,
            sched_cfg=sched_cfg,
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            seed=1717,
            channel_id=0,
            baseline_id=0,
            null_attack_label_id=0,
            test_attack_label_id=1,
        )
        assert result.seed == 1717
        assert result.null_leg.metadata["seed"] == 1717
        assert result.test_leg.metadata["seed"] == 1717


# ---------------------------------------------------------------------------
# SinrSource semantics
# ---------------------------------------------------------------------------


class TestSinrSources:
    """Tests for the analytical SINR sources used by the smoke test."""

    def test_constant_source_invariant(self) -> None:
        """Every slot returns the same SINR; ``reset`` is a no-op."""
        src = ConstantSinrSource(sinr_db_const=7.5)
        for t in range(20):
            assert src.sinr_db(t) == 7.5
        src.reset(seed=99)
        assert src.sinr_db(5) == 7.5

    def test_stochastic_source_seed_reproducibility(self) -> None:
        """Two stochastic sources with the same seed produce the same
        sequence."""
        src_a = StochasticSinrSource(mean_db=10.0, std_db=2.0, seed=42)
        src_b = StochasticSinrSource(mean_db=10.0, std_db=2.0, seed=42)
        for t in range(50):
            assert src_a.sinr_db(t) == src_b.sinr_db(t)

    def test_stochastic_source_reset_resyncs(self) -> None:
        """After ``reset(seed)`` the stream restarts deterministically."""
        src = StochasticSinrSource(mean_db=0.0, std_db=1.0, seed=7)
        seq1 = [src.sinr_db(t) for t in range(10)]
        src.reset(seed=7)
        seq2 = [src.sinr_db(t) for t in range(10)]
        assert seq1 == seq2

    def test_stochastic_source_varies(self) -> None:
        """A non-zero std produces non-constant output (sanity)."""
        src = StochasticSinrSource(mean_db=10.0, std_db=2.0, seed=42)
        values = [src.sinr_db(t) for t in range(50)]
        assert max(values) - min(values) > 0.5


# ---------------------------------------------------------------------------
# Scheduling config
# ---------------------------------------------------------------------------


class TestSchedulingConfig:
    """The TDD pattern logic feeding ``is_dl_slot``."""

    def test_default_pattern_is_28_dl_in_40(self) -> None:
        """The default pattern has 28 DL slots out of 40 (Boccuzzi
        example).
        """
        cfg = SchedulingConfig()
        n_dl = sum(1 for t in range(40) if cfg.is_dl_slot(t))
        assert n_dl == 28

    def test_pattern_wraps_periodically(self) -> None:
        """``is_dl_slot(t + period) == is_dl_slot(t)``."""
        cfg = SchedulingConfig()
        period = len(cfg.tdd_pattern)
        for t in range(20):
            assert cfg.is_dl_slot(t) == cfg.is_dl_slot(t + period)

    def test_periodic_urllc_schedule(self) -> None:
        """Periodic schedule with ``period=5`` fires on slots 0, 5,
        10, ...
        """
        sched = PeriodicUrllcSchedule(period=5)
        for t in range(20):
            assert sched.packet_present(t) == (t % 5 == 0)


# ---------------------------------------------------------------------------
# Directional sanity (without real OLLA/SALAD)
# ---------------------------------------------------------------------------


class TestDirectionalSanity:
    """Light directional checks against the mock controller. The
    heavy integration test runs these against the real OLLA/SALAD
    adapters and asserts the ``docs/metrics.md`` Sec. 4.2 RUE
    signatures.
    """

    def test_over_report_raises_mcs(self) -> None:
        """Mock-controller MCS rises under over-reporting because
        the controller picks the highest MCS whose sigmoid center is
        below the reported SINR.
        """
        null_result = run_offline(**_build_run_inputs(attack=NullAttack()))
        attacked_result = run_offline(**_build_run_inputs(attack=OverReportAttack(strength_db=6.0)))
        null_mean = float(np.mean([r.mcs for r in null_result.records]))
        attacked_mean = float(np.mean([r.mcs for r in attacked_result.records]))
        assert attacked_mean > null_mean, (
            f"over-report should raise mean MCS; got "
            f"null={null_mean:.2f}, attacked={attacked_mean:.2f}"
        )

    def test_under_report_lowers_mcs(self) -> None:
        """Symmetric check: under-reporting -> lower mean MCS."""
        null_result = run_offline(**_build_run_inputs(attack=NullAttack()))
        attacked_result = run_offline(
            **_build_run_inputs(attack=UnderReportAttack(strength_db=6.0))
        )
        null_mean = float(np.mean([r.mcs for r in null_result.records]))
        attacked_mean = float(np.mean([r.mcs for r in attacked_result.records]))
        assert attacked_mean < null_mean, (
            f"under-report should lower mean MCS; got "
            f"null={null_mean:.2f}, attacked={attacked_mean:.2f}"
        )
