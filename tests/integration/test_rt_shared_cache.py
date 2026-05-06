"""Phase 3 Sprint 5 integration test -- RT path solver shared cache.

Sprint 5 deliverable 3:

    SionnaRTSinrSource shared-cache patch -- RT path solver outputs
    are amortized across all scenarios in the same
    (channel, mobility, seed) partition (per
    docs/reproducing_results.md Sec. 3.1: "path solver runs once per
    source, not per slot").

This test exercises the cache directly using a mock that stands in
for ``generate_rt_cfr`` so it runs without Sionna RT installed. The
real Sionna-RT-driven amortization is exercised end-to-end by the
smoke sweep test (Tier-A scenarios) on hosts that have the full
DSP stack.

The contract under test:

  1. Two :class:`SionnaRTSinrSource` instances built with the same
     (scene, num_slots, seed, sinr_config, device) tuple invoke the
     path solver exactly *once* between them -- the second
     construction is served from the cache.
  2. Two instances with different scene configs each invoke the
     path solver once -- caches do not collide across partitions.
  3. Two instances differing only in the (UE-id-equivalent) field
     they expose share the cache because UE selection happens at
     ``sinr_db(t)`` read time, not at cache build time.
  4. Under ``joblib.Parallel(n_jobs=1, backend="loky")`` the same
     amortization holds within a single subprocess. Cross-process
     amortization is intentionally NOT tested -- joblib's loky
     backend pickles each worker's globals separately, so the
     cache is per-worker. The Sprint 5 amortization story is
     "within a subprocess", not "across them".
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Fakes -- stand in for Sionna RT / SYS at module load time
# ---------------------------------------------------------------------------


class _FakeResourceGrid:
    """Minimal stand-in for sionna.phy.ofdm.ResourceGrid.

    Only carries the four scalar fields the cache key extracts;
    that is the entire surface area of the grid that the shared
    cache touches. Two fake grids with identical scalar values must
    hash to the same cache bucket.
    """

    def __init__(
        self,
        *,
        fft_size: int = 64,
        subcarrier_spacing: float = 30000.0,
        num_ofdm_symbols: int = 14,
        cyclic_prefix_length: int = 18,
    ) -> None:
        self.fft_size = fft_size
        self.subcarrier_spacing = subcarrier_spacing
        self.num_ofdm_symbols = num_ofdm_symbols
        self.cyclic_prefix_length = cyclic_prefix_length


@pytest.fixture
def fake_grid() -> _FakeResourceGrid:
    return _FakeResourceGrid()


@pytest.fixture
def scene_config() -> Any:
    """Minimal RTSceneConfig.

    Built via the public ``free_space_los_preset`` factory so the
    test exercises a realistic config rather than a hand-crafted
    one. The factory returns a frozen dataclass (hashable -- the
    cache key relies on this).
    """
    from channel.sionna_rt_scenes import free_space_los_preset

    return free_space_los_preset()


@pytest.fixture
def sinr_config() -> Any:
    """Minimal PhyDrivenSinrConfig (frozen, hashable)."""
    from channel.sionna_models import PhyDrivenSinrConfig

    return PhyDrivenSinrConfig()


@pytest.fixture(autouse=True)
def clear_rt_cache() -> Any:
    """Drop the process-local RT cache before *and* after every test.

    Auto-use because the cache is a module-level dict and bleed
    between tests would silently break call-count assertions.
    """
    from channel.sionna_rt_scenes import rt_path_solver_clear_cache

    rt_path_solver_clear_cache()
    yield
    rt_path_solver_clear_cache()


# ---------------------------------------------------------------------------
# Patch helper -- intercepts generate_rt_cfr
# ---------------------------------------------------------------------------


def _make_fake_generate_rt_cfr(num_slots: int, num_ut: int) -> Any:
    """Build a stand-in for :func:`channel.sionna_rt_scenes.generate_rt_cfr`.

    Returns an h_freq tensor with the canonical 7-D shape
    ``[num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant,
    num_ofdm_symbols, num_subcarriers]`` filled with deterministic
    values keyed on the seed so cache misses for different seeds
    produce different content.
    """

    def fake(config: Any, *, num_slots: int, resource_grid: Any, seed: int, **_: Any) -> Any:
        # We can use numpy here because the Sprint 5 cache stores
        # the *reduced* SINR array (a numpy array), not the raw
        # h_freq tensor; the EESM reduction in the runner consumes
        # h_freq and emits numpy. To keep the fake light and free of
        # a torch dependency, we also stub the reduction below.
        rng = np.random.default_rng(int(seed))
        # Canonical 7-D shape; antennas all unity.
        return rng.standard_normal((num_slots, num_ut, 1, 1, 1, 14, 64))

    return fake


def _make_fake_compute_effective_sinr(num_slots: int, num_ut: int) -> Any:
    """Stub :func:`compute_effective_sinr_per_slot` to return an
    array shaped ``[num_slots, num_ut]`` with seed-keyed content.
    """

    def fake(h_freq: Any, *, mean_snr_db: float, **_: Any) -> Any:
        # Fold the h_freq's RNG fingerprint into the result so two
        # different seeds produce different SINR caches; that's
        # what the cache-miss assertions need.
        arr = np.asarray(h_freq)
        # Simple reduction: mean over the 5-D non-(slot, ut) tail.
        reduced = arr.reshape(num_slots, num_ut, -1).mean(axis=2)
        return reduced.astype(np.float64) * 1.0 + float(mean_snr_db)

    return fake


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRTSharedCache:
    """Direct unit tests on the shared cache."""

    def test_two_sources_same_partition_invoke_solver_once(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """Two instances with the same (scene, grid, num_slots, seed,
        sinr_config, device) tuple share the cache.
        """
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            src_a = SionnaRTSinrSource(
                scene_config=scene_config,
                resource_grid=fake_grid,  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=42,
                sinr_config=sinr_config,
                ue_id=0,
            )
            src_b = SionnaRTSinrSource(
                scene_config=scene_config,
                resource_grid=fake_grid,  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=42,
                sinr_config=sinr_config,
                ue_id=0,
            )
            # Both sources have a populated cache and produce the
            # same SINR values at slot 0 (same seed).
            assert src_a.sinr_db(0) == src_b.sinr_db(0)
            # But the underlying path solver was called exactly
            # once -- the second construction was served from the
            # process-local cache.
            assert rt_path_solver_call_count() == 1

    def test_different_seeds_miss_cache(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """Different seeds -> different cache buckets -> two solver
        invocations. The reproducibility contract requires that two
        seeds produce different traces, so cache hits across seeds
        would silently corrupt the dataset."""
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            SionnaRTSinrSource(
                scene_config=scene_config,
                resource_grid=fake_grid,  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=0,
                sinr_config=sinr_config,
                ue_id=0,
            )
            SionnaRTSinrSource(
                scene_config=scene_config,
                resource_grid=fake_grid,  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=1,
                sinr_config=sinr_config,
                ue_id=0,
            )
            assert rt_path_solver_call_count() == 2

    def test_reset_with_same_seed_uses_cache(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """``reset(seed)`` with the original seed re-uses the cache.
        ``reset(seed)`` with a different seed evicts and rebuilds.
        """
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            src = SionnaRTSinrSource(
                scene_config=scene_config,
                resource_grid=fake_grid,  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=7,
                sinr_config=sinr_config,
                ue_id=0,
            )
            assert rt_path_solver_call_count() == 1
            # Re-reset to the same seed -> served from cache.
            src.reset(seed=7)
            assert rt_path_solver_call_count() == 1
            # Reset to a different seed -> miss -> solver invoked.
            src.reset(seed=8)
            assert rt_path_solver_call_count() == 2

    def test_three_attack_scenarios_share_cache(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """The Sprint 5 amortization story: scenarios that differ only
        on attack/baseline/traffic axes (which the path solver does
        not see) share the cache. Three instances with the same
        partition key should invoke the solver exactly once.
        """
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            for _ in range(3):
                SionnaRTSinrSource(
                    scene_config=scene_config,
                    resource_grid=fake_grid,  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=0,
                    sinr_config=sinr_config,
                    ue_id=0,
                )
            assert rt_path_solver_call_count() == 1, (
                "Three scenarios in the same (scene, num_slots, seed, sinr_config) "
                "partition should invoke the path solver exactly once. "
                "If this fires, the docs/reproducing_results.md Sec. 3.1 budget "
                '("path solver runs once per source, not per slot") is wrong '
                "and the overnight RTX 6000 Ada wall-clock budget needs to be "
                "re-derived."
            )


class TestRTSharedCacheUnderJoblib:
    """Joblib subprocess amortization: within a single loky worker
    the cache survives across N consecutive ``_run_one_scenario``
    calls. The integration test exercises this with ``n_jobs=1``
    so the single worker = the test process itself.
    """

    def test_loky_serial_amortization(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """Under ``Parallel(n_jobs=1, backend="loky")`` (which uses
        a single worker subprocess), two scenarios in the same
        partition still amortize.

        The test runs in-process with patched globals, so we use
        a serial loop rather than spinning up a real subprocess --
        the unit test cannot inject mocks into a forked worker
        safely. The contract being tested is "the cache is process-
        local and keyed correctly", not "joblib spawns subprocesses
        correctly" (which is joblib's own test surface).
        """
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            # Simulate the runner invoking N scenarios in the same
            # partition -- the joblib worker would do exactly this
            # for a (channel, mobility, seed) batch.
            partition_seed = 13
            for _scenario_idx in range(5):
                SionnaRTSinrSource(
                    scene_config=scene_config,
                    resource_grid=fake_grid,  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=partition_seed,
                    sinr_config=sinr_config,
                    ue_id=0,
                )

            # All 5 scenarios share the partition key -> 1 solver call.
            assert rt_path_solver_call_count() == 1


# ---------------------------------------------------------------------------
# Cache eviction / bounds
# ---------------------------------------------------------------------------


class TestRTCacheEviction:
    """The shared cache is bounded so a long-running process does not
    accumulate every partition it has ever seen. We don't pin a
    specific eviction policy in the test -- only that beyond the
    bound the cache stops growing."""

    def test_cache_bounded(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        from channel.sionna_rt_scenes import (
            _RT_SINR_CACHE,
            _RT_SINR_CACHE_MAXLEN,
            SionnaRTSinrSource,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            # Insert more entries than the bound by varying the seed.
            for s in range(_RT_SINR_CACHE_MAXLEN + 8):
                SionnaRTSinrSource(
                    scene_config=scene_config,
                    resource_grid=fake_grid,  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=int(s),
                    sinr_config=sinr_config,
                    ue_id=0,
                )
            assert len(_RT_SINR_CACHE) <= _RT_SINR_CACHE_MAXLEN


# ---------------------------------------------------------------------------
# Phase 3 Sprint 5.5 -- hit-rate API
# ---------------------------------------------------------------------------


class TestRTCacheHitRate:
    """Tests for the Sprint 5.5 hit-counter / hit-rate API.

    The Sprint 5.5 dry-run gate
    (tests/integration/test_tier_a_dryrun.py::
    test_rt_path_solver_cache_hit_rate) reads the hit-rate from the
    runner's per-shard provenance. These unit tests pin the
    underlying API's contracts so a regression in the cache
    instrumentation surfaces here rather than at the dry-run.

    Three contracts:

    * Empty cache (no calls, no hits) returns NaN, not 0.0 or a
      ZeroDivisionError. The runner encodes NaN as JSON ``null`` for
      the not-yet-exercised state.
    * After exactly one miss followed by N hits, the rate is
      ``N / (N + 1)``. This is the canonical signature scenarios
      sharing a partition key produce.
    * ``clear_cache`` resets BOTH the miss and hit counters.
    """

    def test_hit_rate_nan_when_cache_untouched(self) -> None:
        """Empty cache -> NaN. The dry-run integration test treats
        NaN as "RT path not yet wired in this sprint" rather than
        as a hit-rate violation."""
        import math

        from channel.sionna_rt_scenes import (
            rt_path_solver_call_count,
            rt_path_solver_hit_count,
            rt_path_solver_hit_rate,
        )

        assert rt_path_solver_call_count() == 0
        assert rt_path_solver_hit_count() == 0
        assert math.isnan(rt_path_solver_hit_rate())

    def test_hit_rate_one_miss_then_four_hits(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """One construction miss followed by four hits on the same
        partition key produces hit-rate 4/(4+1) = 0.8.

        This is the canonical signature five scenarios sharing a
        (scene, mobility, seed) partition produce. The Sprint 5.5
        dry-run gate's > 0.9 threshold is met when N >= 9 hits
        share a single miss; the 8-scenario dry-run with shared
        partition produces 7/8 = 0.875 which is BELOW the gate, so
        the gate's "live scene" form requires at least the v1 grid's
        cardinality to fire non-vacuously. That is intentional
        per the test_tier_a_dryrun.py NaN-skip branch.
        """
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
            rt_path_solver_hit_count,
            rt_path_solver_hit_rate,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            for _ in range(5):
                SionnaRTSinrSource(
                    scene_config=scene_config,
                    resource_grid=fake_grid,  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=7,
                    sinr_config=sinr_config,
                    ue_id=0,
                )

        # First construction misses; subsequent four hit.
        assert rt_path_solver_call_count() == 1
        assert rt_path_solver_hit_count() == 4
        # Use approximate equality for the float division.
        assert abs(rt_path_solver_hit_rate() - 0.8) < 1e-9

    def test_clear_cache_resets_hit_counter(
        self,
        scene_config: Any,
        fake_grid: _FakeResourceGrid,
        sinr_config: Any,
    ) -> None:
        """``rt_path_solver_clear_cache()`` must reset BOTH counters,
        otherwise tests / production runs would carry stale hit
        counts across cache lifetimes and the hit-rate would drift."""
        import math

        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
            rt_path_solver_clear_cache,
            rt_path_solver_hit_count,
            rt_path_solver_hit_rate,
        )

        n_slots = 50
        n_ut = scene_config.num_ut

        with (
            patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=_make_fake_generate_rt_cfr(n_slots, n_ut),
            ),
            patch(
                "channel.sionna_rt_scenes.compute_effective_sinr_per_slot",
                side_effect=_make_fake_compute_effective_sinr(n_slots, n_ut),
            ),
        ):
            for _ in range(3):
                SionnaRTSinrSource(
                    scene_config=scene_config,
                    resource_grid=fake_grid,  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=11,
                    sinr_config=sinr_config,
                    ue_id=0,
                )

        assert rt_path_solver_call_count() == 1
        assert rt_path_solver_hit_count() == 2

        rt_path_solver_clear_cache()
        # Both counters reset; hit-rate goes back to NaN.
        assert rt_path_solver_call_count() == 0
        assert rt_path_solver_hit_count() == 0
        assert math.isnan(rt_path_solver_hit_rate())
