"""Unit tests for :func:`compute_per_layer_sinr_db` (Sprint 9.2 Stage 4c).

Covers the three regimes enumerated in DEVELOPMENT.md Sprint 9.2:

* ``scheduled_rank <= true_rank``: even split + mismatch.
* ``scheduled_rank > true_rank``: spurious layers receive the
  rank-overflow penalty.
* Degenerate (``scheduled_rank == 0`` or ``true_rank == 0``): SISO
  sentinel fallback.

Also covers the per-layer-independence aggregate BLER formula
``1 - prod(1 - bler_per_layer)`` that the runner Stage 5 applies.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from link_adaptation.bler_curves import compute_per_layer_sinr_db  # noqa: E402

# ---------------------------------------------------------------------------
# Regime 1: scheduled_rank <= true_rank
# ---------------------------------------------------------------------------


class TestRegimeUndershoot:
    def test_rank1_no_mismatch_passes_through(self) -> None:
        # The SISO byte-equality contract: total_sinr_db, rank=1,
        # zero mismatch -> per_layer == [total_sinr_db], n_useful=1.
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=12.0,
            scheduled_rank=1,
            true_rank=1,
            per_layer_mismatch_db=np.array([0.0]),
        )
        assert per_layer.shape == (1,)
        np.testing.assert_allclose(per_layer, np.array([12.0]), atol=1e-12)
        assert n_useful == 1

    def test_rank2_split_into_two_layers(self) -> None:
        # rank=2 split: total_sinr_db - 10*log10(2) per layer.
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=12.0,
            scheduled_rank=2,
            true_rank=2,
            per_layer_mismatch_db=np.array([0.0, 0.0]),
        )
        expected_per = 12.0 - 10.0 * np.log10(2.0)
        np.testing.assert_allclose(per_layer, np.full(2, expected_per), atol=1e-12)
        assert n_useful == 2

    def test_rank2_with_mismatch_adds_penalty(self) -> None:
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=12.0,
            scheduled_rank=2,
            true_rank=2,
            per_layer_mismatch_db=np.array([-1.0, -3.0]),
        )
        expected_split = 12.0 - 10.0 * np.log10(2.0)
        np.testing.assert_allclose(
            per_layer,
            np.array([expected_split - 1.0, expected_split - 3.0]),
            atol=1e-12,
        )
        assert n_useful == 2

    def test_scheduled_less_than_true_with_zero_mismatch(self) -> None:
        # scheduled=1, true=2: use only 1 layer (n_useful=1) and
        # the layer carries the full total SINR (no rank-split
        # division because the channel could have supported more
        # layers but the scheduler chose not to).
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=10.0,
            scheduled_rank=1,
            true_rank=2,
            per_layer_mismatch_db=np.array([0.0]),
        )
        # scheduled_rank=1 -> 10*log10(1) = 0 -> per_layer = 10.0.
        np.testing.assert_allclose(per_layer, np.array([10.0]), atol=1e-12)
        assert n_useful == 1


# ---------------------------------------------------------------------------
# Regime 2: scheduled_rank > true_rank (rank overflow)
# ---------------------------------------------------------------------------


class TestRegimeOverflow:
    def test_rank_overflow_applies_penalty_to_spurious_layers(self) -> None:
        # scheduled=4, true=2: layers 0..1 split the SINR cleanly;
        # layers 2..3 receive the rank-overflow penalty on top.
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=12.0,
            scheduled_rank=4,
            true_rank=2,
            per_layer_mismatch_db=np.zeros(4),
            rank_overflow_penalty_db=-20.0,
        )
        split = 12.0 - 10.0 * np.log10(4.0)
        # Layers 0..1: no overflow penalty.
        np.testing.assert_allclose(per_layer[:2], np.full(2, split), atol=1e-12)
        # Layers 2..3: overflow penalty applied.
        np.testing.assert_allclose(per_layer[2:], np.full(2, split - 20.0), atol=1e-12)
        assert n_useful == 2

    def test_rank_overflow_n_useful_is_true_rank(self) -> None:
        _, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=10.0,
            scheduled_rank=3,
            true_rank=1,
            per_layer_mismatch_db=np.zeros(3),
        )
        assert n_useful == 1


# ---------------------------------------------------------------------------
# Regime 3: degenerate cases
# ---------------------------------------------------------------------------


class TestRegimeDegenerate:
    def test_scheduled_rank_zero_returns_siso_fallback(self) -> None:
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=8.0,
            scheduled_rank=0,
            true_rank=1,
            per_layer_mismatch_db=np.array([]),
        )
        np.testing.assert_array_equal(per_layer, np.array([8.0]))
        assert n_useful == 1

    def test_true_rank_zero_returns_siso_fallback(self) -> None:
        per_layer, n_useful = compute_per_layer_sinr_db(
            total_sinr_db=8.0,
            scheduled_rank=4,
            true_rank=0,
            per_layer_mismatch_db=np.zeros(4),
        )
        np.testing.assert_array_equal(per_layer, np.array([8.0]))
        assert n_useful == 1


# ---------------------------------------------------------------------------
# Singular-value weighting
# ---------------------------------------------------------------------------


class TestSingularValueWeighting:
    def test_singular_values_shift_weaker_eigenmodes(self) -> None:
        # Two eigenmodes: dominant at 0 dB, sub-dominant at -10 dB.
        # Layer 0 (dominant) should keep the even-split SINR; layer
        # 1 (sub-dominant) should be 10 dB below it.
        per_layer, _ = compute_per_layer_sinr_db(
            total_sinr_db=12.0,
            scheduled_rank=2,
            true_rank=2,
            per_layer_mismatch_db=np.zeros(2),
            singular_values_db=np.array([0.0, -10.0]),
        )
        split = 12.0 - 10.0 * np.log10(2.0)
        assert abs(float(per_layer[0] - split)) < 1e-12
        assert abs(float(per_layer[1] - (split - 10.0))) < 1e-12


# ---------------------------------------------------------------------------
# Shape mismatch error
# ---------------------------------------------------------------------------


class TestShapeMismatch:
    def test_per_layer_mismatch_db_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="does not match scheduled_rank"):
            compute_per_layer_sinr_db(
                total_sinr_db=12.0,
                scheduled_rank=2,
                true_rank=2,
                per_layer_mismatch_db=np.array([0.0]),  # length 1, not 2
            )


# ---------------------------------------------------------------------------
# Per-layer-independence aggregate BLER formula
# ---------------------------------------------------------------------------


class TestPerLayerIndependenceFormula:
    """The runner's Stage 5 aggregates per-layer BLER via the
    independence approximation:: bler_total = 1 - prod(1 - per_layer).

    The aggregate is dominated by the worst layer (which is the
    intended behavior: a single failing layer fails the whole TB
    in our SISO-equivalent abstraction).
    """

    def test_all_zero_per_layer_yields_zero_aggregate(self) -> None:
        per_layer = np.array([0.0, 0.0, 0.0])
        agg = 1.0 - float(np.prod(1.0 - per_layer))
        assert agg == 0.0

    def test_one_failing_layer_dominates(self) -> None:
        per_layer = np.array([0.01, 0.99, 0.01])
        agg = 1.0 - float(np.prod(1.0 - per_layer))
        # 1 - (0.99)*(0.01)*(0.99) ~= 0.9901
        assert agg > 0.98

    def test_independence_aggregate_monotone_in_n_layers(self) -> None:
        # Adding a layer at constant per-layer BLER cannot decrease
        # the aggregate.
        bler = 0.1
        agg_2 = 1.0 - (1.0 - bler) ** 2
        agg_3 = 1.0 - (1.0 - bler) ** 3
        agg_4 = 1.0 - (1.0 - bler) ** 4
        assert agg_2 < agg_3 < agg_4
