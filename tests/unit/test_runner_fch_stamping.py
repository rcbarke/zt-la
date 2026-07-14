"""Revision Sprint R0.3 unit tests -- runner-side f_ch column stamping.

Sprint R0.3 wires the Sprint R0.2 ``fch_vector(t)`` protocol accessor
into the per-slot record: ``harness.offline_runner.step`` reads the
six-scalar Block 10 block at Stage 1b (before the injector, so the
block is channel-grounded state exactly like ``x_t``) and stamps it
into every :class:`WheatleyCSIRecord` keyed by ``FCH_FIELDS`` name.

Contract under test (all numpy-only; no torch / sionna / SALAD):

  1. Analytic sources stamp the exact ``FCH_SENTINELS`` block, so
     legacy analytic / AWGN traces are byte-identical to the
     pre-R0.3 writer (the dataclass defaults ARE the sentinels).
  2. A non-sentinel source's per-slot block lands field-for-field in
     that slot's record, with the count column stored as an int.
  3. The multi-UE runner stamps each UE's OWN block into that UE's
     record (per-UE stamping, never a shared row).
  4. The stamping is source-family-agnostic and fail-loud: a wrong-
     shape or non-finite block raises ``ValueError`` from ``step``.
  5. The block is read BEFORE the injector runs, so paired honest /
     attacked legs carry byte-equal f_ch columns (channel-only).
  6. Stamped columns round-trip through ``save_trace_hdf5`` /
     ``load_trace_hdf5`` together with the shard-level ``fch_source``
     run-metadata provenance.

The mock controller / sigmoid-params idiom is copied from
``tests/integration/test_v11_byte_equality_under_ignore_report.py``
so this module runs on any host with numpy + h5py alone.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from attacks import NullAttack, OverReportAttack  # noqa: E402
from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig  # noqa: E402
from harness.offline_runner import (  # noqa: E402
    ConstantSinrSource,
    PeriodicUrllcSchedule,
    RoundRobinPRBAllocator,
    SchedulingConfig,
    UEContext,
    _fch_record_kwargs,
    run_offline,
    run_offline_multiue,
)
from harness.schema import (  # noqa: E402
    FCH_FIELDS,
    FCH_SENTINELS,
    load_trace_hdf5,
    save_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Mock plumbing (the established v1.1 byte-equality test idiom)
# ---------------------------------------------------------------------------


@dataclass
class _MockSigmoidParams:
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


def _sigmoid_params() -> _MockSigmoidParams:
    return _MockSigmoidParams(
        center=np.linspace(-5.0, 30.0, 28),
        scale=np.full(28, 1.5),
        mcs_index=np.arange(28, dtype=np.int64),
    )


class _MockController:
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
        del mcs_table_index, mcs_category, harq_feedback, rank
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self._params.mcs_min
        below = self._params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


# ---------------------------------------------------------------------------
# Fake non-sentinel sources
# ---------------------------------------------------------------------------


def _expected_block(*, slot: int, ue_id: int) -> np.ndarray:
    """Deterministic non-sentinel block for slot / UE.

    Every field is distinct per (slot, ue) so a cross-wired column or
    a shared-row regression is caught by exact-value comparison. The
    count field (index 5) is an integral float so the runner's int
    cast is exact.
    """
    base = float(ue_id) * 100.0 + float(slot)
    return np.asarray(
        [
            1.5 + base,  # sinr_selectivity_std_db (> 0 -> non-sentinel)
            -3.25 + base,  # sinr_deep_fade_p10_db
            7.0 + base,  # sinr_freq_spread_db
            0.5,  # coherence_slot_corr (!= 1.0 sentinel)
            0.125 + base,  # sinr_time_delta_db
            float(3 + (slot % 4) + ue_id),  # n_deep_fade_subcarriers
        ],
        dtype=np.float64,
    )


@dataclass
class _FakeNonSentinelSource:
    """SinrSource with a deterministic per-slot non-sentinel block."""

    sinr_db_const: float = 12.0
    ue_id: int = 0

    def sinr_db(self, t: int) -> float:
        del t
        return float(self.sinr_db_const)

    def fch_vector(self, t: int) -> np.ndarray:
        return _expected_block(slot=int(t), ue_id=int(self.ue_id))

    def reset(self, seed: int | None = None) -> None:
        del seed


@dataclass
class _BrokenShapeSource:
    """SinrSource returning a wrong-shape block (fail-loud probe)."""

    def sinr_db(self, t: int) -> float:
        del t
        return 12.0

    def fch_vector(self, t: int) -> np.ndarray:
        del t
        return np.zeros(len(FCH_FIELDS) - 1, dtype=np.float64)

    def reset(self, seed: int | None = None) -> None:
        del seed


@dataclass
class _NonFiniteSource:
    """SinrSource returning a NaN-carrying block (fail-loud probe)."""

    _block: np.ndarray = field(
        default_factory=lambda: np.asarray([1.0, np.nan, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    )

    def sinr_db(self, t: int) -> float:
        del t
        return 12.0

    def fch_vector(self, t: int) -> np.ndarray:
        del t
        return self._block.copy()

    def reset(self, seed: int | None = None) -> None:
        del seed


def _run_inputs(*, sinr_source: Any, attack: Any, seed: int, n_slots: int = 20) -> dict[str, Any]:
    sigmoid = _sigmoid_params()
    return {
        "n_slots": n_slots,
        "sinr_source": sinr_source,
        "reporter": HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=seed)),
        "attack": attack,
        "controller": _MockController(sigmoid),
        "sigmoid_params": sigmoid,
        "sched_cfg": SchedulingConfig(
            num_prb=100,
            num_prb_max=100,
            num_data_symbols=11,
            tdd_pattern=("D",) * 10,
        ),
        "urllc_schedule": PeriodicUrllcSchedule(period=5),
        "seed": seed,
        "channel_id": 0,
        "baseline_id": 0,
        "attack_label_id": 0,
        "rank": 1,
    }


def _record_block(record: Any) -> np.ndarray:
    """Read the six stamped columns back out of a record, in order."""
    return np.asarray([float(getattr(record, name)) for name in FCH_FIELDS], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Sentinel preservation on analytic sources
# ---------------------------------------------------------------------------


class TestAnalyticSentinelPreservation:
    def test_constant_source_stamps_exact_sentinels(self) -> None:
        result = run_offline(
            **_run_inputs(
                sinr_source=ConstantSinrSource(sinr_db_const=12.0), attack=NullAttack(), seed=0
            )
        )
        sentinel = np.asarray([float(FCH_SENTINELS[name]) for name in FCH_FIELDS], dtype=np.float64)
        for r in result.records:
            np.testing.assert_array_equal(_record_block(r), sentinel)
            # The count column is the schema int, not a float.
            assert isinstance(r.n_deep_fade_subcarriers, int)
            assert r.n_deep_fade_subcarriers == 0


# ---------------------------------------------------------------------------
# 2. Non-sentinel per-slot stamping
# ---------------------------------------------------------------------------


class TestNonSentinelStamping:
    def test_per_slot_block_lands_field_for_field(self) -> None:
        result = run_offline(
            **_run_inputs(sinr_source=_FakeNonSentinelSource(), attack=NullAttack(), seed=0)
        )
        assert len(result.records) == 20
        for r in result.records:
            expected = _expected_block(slot=int(r.slot_idx), ue_id=0)
            np.testing.assert_allclose(_record_block(r), expected, rtol=0.0, atol=0.0)
            assert isinstance(r.n_deep_fade_subcarriers, int)
            assert r.n_deep_fade_subcarriers == int(expected[5])
            # Non-sentinel predicate the R0.4 coverage gate keys on.
            assert r.sinr_selectivity_std_db > 0.0

    def test_fch_record_kwargs_keys_by_field_name(self) -> None:
        block = _expected_block(slot=3, ue_id=1)
        kwargs = _fch_record_kwargs(block)
        assert set(kwargs.keys()) == set(FCH_FIELDS)
        for i, name in enumerate(FCH_FIELDS):
            if name == "n_deep_fade_subcarriers":
                assert isinstance(kwargs[name], int)
                assert kwargs[name] == round(float(block[i]))
            else:
                assert isinstance(kwargs[name], float)
                assert kwargs[name] == float(block[i])


# ---------------------------------------------------------------------------
# 3. Multi-UE per-UE stamping
# ---------------------------------------------------------------------------


class TestMultiUEPerUEStamping:
    def _make_ue(self, ue_id: int) -> UEContext:
        sigmoid = _sigmoid_params()
        return UEContext(
            sinr_source=_FakeNonSentinelSource(ue_id=ue_id),
            reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=ue_id)),
            attack=NullAttack(),
            controller=_MockController(sigmoid),
            rank=1,
            ue_id=ue_id,
        )

    def test_each_ue_record_carries_its_own_block(self) -> None:
        ue_contexts = [self._make_ue(i) for i in range(3)]
        result = run_offline_multiue(
            n_slots=8,
            ue_contexts=ue_contexts,
            sigmoid_params=_sigmoid_params(),
            sched_cfg=SchedulingConfig(
                num_prb=100,
                num_prb_max=100,
                num_data_symbols=11,
                tdd_pattern=("D",) * 10,
            ),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=RoundRobinPRBAllocator(),
            seed=0,
            channel_id=5,
            baseline_id=0,
            attack_label_id=0,
            allocator_id=2,
        )
        assert len(result.records) == 24  # 8 slots x 3 UEs
        for r in result.records:
            expected = _expected_block(slot=int(r.slot_idx), ue_id=int(r.ue_id))
            np.testing.assert_allclose(_record_block(r), expected, rtol=0.0, atol=0.0)
        # Cross-check: at a fixed slot the three UE rows are pairwise
        # distinct (a shared-row regression would collapse them).
        slot0 = [r for r in result.records if r.slot_idx == 0]
        assert len(slot0) == 3
        blocks = [tuple(_record_block(r).tolist()) for r in slot0]
        assert len(set(blocks)) == 3


# ---------------------------------------------------------------------------
# 4. Fail-loud validation
# ---------------------------------------------------------------------------


class TestFailLoudValidation:
    def test_wrong_shape_block_raises(self) -> None:
        with pytest.raises(ValueError, match="fch_vector"):
            run_offline(
                **_run_inputs(sinr_source=_BrokenShapeSource(), attack=NullAttack(), seed=0)
            )

    def test_non_finite_block_raises(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            run_offline(**_run_inputs(sinr_source=_NonFiniteSource(), attack=NullAttack(), seed=0))


# ---------------------------------------------------------------------------
# 5. Channel-only invariant: the block is read before the injector
# ---------------------------------------------------------------------------


class TestChannelOnlyInvariant:
    def test_paired_legs_carry_byte_equal_fch(self) -> None:
        null_result = run_offline(
            **_run_inputs(sinr_source=_FakeNonSentinelSource(), attack=NullAttack(), seed=7)
        )
        atk_result = run_offline(
            **_run_inputs(
                sinr_source=_FakeNonSentinelSource(),
                attack=OverReportAttack(strength_db=9.0),
                seed=7,
            )
        )
        for r_null, r_atk in zip(null_result.records, atk_result.records, strict=True):
            np.testing.assert_array_equal(_record_block(r_null), _record_block(r_atk))


# ---------------------------------------------------------------------------
# 6. HDF5 round-trip of stamped columns + fch_source provenance
# ---------------------------------------------------------------------------


class TestHdf5RoundTrip:
    def test_stamped_columns_and_provenance_roundtrip(self, tmp_path: Path) -> None:
        result = run_offline(
            **_run_inputs(sinr_source=_FakeNonSentinelSource(), attack=NullAttack(), seed=0)
        )
        shard = tmp_path / "fch_roundtrip.h5"
        save_trace_hdf5(
            shard,
            result.records,
            run_metadata={"fch_source": "sionna_truth"},
            compression=None,
        )
        loaded, meta = load_trace_hdf5(shard)
        assert meta["schema_version"] == "1.5"
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        assert len(loaded) == len(result.records)
        for r_out, r_in in zip(loaded, result.records, strict=True):
            np.testing.assert_array_equal(_record_block(r_out), _record_block(r_in))
            assert r_out.n_deep_fade_subcarriers == r_in.n_deep_fade_subcarriers
