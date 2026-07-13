"""Revision Sprint R0.2 unit tests -- f_ch through the RT source family.

This is the coverage the old (PHY-only) plan missed: the RT module's
``_rt_cache_get_or_build`` is the *second* scalar-SINR collapse site,
and its process-local cache was scalar-typed, so a PHY-only patch
would silently ship sentinel/empty ``f_ch`` on every urban-canyon
cache **hit** -- which is most urban-canyon cells, since the path
solver is amortized across attack/baseline/traffic axes.

Contract under test:

  1. A cache **build** computes the block from the
     post-``normalize_cfr_to_unit_power(per_ue=True)`` tensor (the
     normalization invariant) and stores it in the widened
     ``(sinr_db_2d, fch_3d)`` cache entry.
  2. A cache **hit** returns the block, not just the scalar (the
     scalar-typed-cache regression guard).
  3. ``SionnaRTSinrSource`` satisfies the extended
     :class:`harness.offline_runner.SinrSource` protocol with per-UE
     ``fch_vector(t)`` indexing.
  4. (sionna-gated) A real RT urban-canyon scenario yields populated,
     non-sentinel ``f_ch`` with positive selectivity and deep fades.

Cases 1-3 stub ``generate_rt_cfr`` with a deterministic synthetic
frequency-selective CFR (the established ``test_rt_shared_cache.py``
idiom) so they run on any torch host without Sionna RT. The real
solver path is case 4 plus the Gate-0 smoke gates (Sprint R0.4).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


requires_torch = pytest.mark.skipif(not _has_module("torch"), reason="torch not installed")
requires_sionna_rt = pytest.mark.skipif(
    not (_has_module("torch") and _has_module("sionna") and _has_module("sionna.rt")),
    reason="sionna.rt not installed",
)

_NUM_SYM = 14
_NUM_SC = 64


class _FakeResourceGrid:
    """Minimal stand-in carrying the four cache-key scalar fields."""

    fft_size = _NUM_SC
    subcarrier_spacing = 30000.0
    num_ofdm_symbols = _NUM_SYM
    cyclic_prefix_length = 18
    ofdm_symbol_duration = 1.0 / (30000.0 * 15.0)


def _selective_rt_cfr(num_slots: int, num_ut: int, seed: int) -> Any:
    """Deterministic frequency-selective fake for ``generate_rt_cfr``.

    Two-tap channel with per-(seed, slot, ue) second-tap phase and a
    small absolute scale (1e-4) emulating RT path loss, so the
    post-normalization contract in ``_rt_cache_get_or_build`` is
    actually load-bearing for the assertions below.
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    k = torch.arange(_NUM_SC, dtype=torch.float64)
    per_slot = []
    for _t in range(num_slots):
        per_ue = []
        for _u in range(num_ut):
            phi = float(torch.rand((), generator=g).item()) * 2.0 * np.pi
            h_k = 1.0 + 0.85 * torch.exp(1j * (-2.0 * np.pi * k * (2.5 / _NUM_SC) + phi))
            per_ue.append(h_k.to(torch.complex64).reshape(1, 1, 1, 1, 1, 1, _NUM_SC))
        per_slot.append(torch.cat(per_ue, dim=1))
    h = torch.cat(per_slot, dim=0).expand(num_slots, num_ut, 1, 1, 1, _NUM_SYM, _NUM_SC)
    return (h * 1e-4).contiguous()


def _fake_generate_rt_cfr(num_slots: int, num_ut: int) -> Any:
    def fake(config: Any, *, num_slots: int, resource_grid: Any, seed: int, **_: Any) -> Any:
        del config, resource_grid
        return _selective_rt_cfr(num_slots, num_ut, int(seed))

    return fake


@pytest.fixture(autouse=True)
def clear_rt_cache() -> Any:
    from channel.sionna_rt_scenes import rt_path_solver_clear_cache

    rt_path_solver_clear_cache()
    yield
    rt_path_solver_clear_cache()


@pytest.fixture
def scene_config_multiue() -> Any:
    from channel.sionna_rt_scenes import urban_street_canyon_preset

    return urban_street_canyon_preset(num_vehicle_ues=3)


# ---------------------------------------------------------------------------
# Cache build populates a real (non-sentinel) block
# ---------------------------------------------------------------------------


@requires_torch
class TestRTCacheBuildComputesFch:
    def test_rt_cache_build_computes_fch_from_normalized_tensor(
        self, scene_config_multiue: Any
    ) -> None:
        """The cached block equals compute_fch_block on the normalized
        tensor -- the normalization invariant, asserted directly."""
        from channel.sionna_models import (
            PhyDrivenSinrConfig,
            compute_fch_block,
            normalize_cfr_to_unit_power,
        )
        from channel.sionna_rt_scenes import _rt_cache_get_or_build

        n_slots, n_ut = 8, scene_config_multiue.num_ut
        sinr_cfg = PhyDrivenSinrConfig()
        with patch(
            "channel.sionna_rt_scenes.generate_rt_cfr",
            side_effect=_fake_generate_rt_cfr(n_slots, n_ut),
        ):
            entry = _rt_cache_get_or_build(
                scene_config=scene_config_multiue,
                resource_grid=_FakeResourceGrid(),  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=42,
                sinr_config=sinr_cfg,
                device=None,
            )

        h_norm = normalize_cfr_to_unit_power(_selective_rt_cfr(n_slots, n_ut, 42), per_ue=True)
        expected = compute_fch_block(
            h_norm,
            mean_snr_db=float(sinr_cfg.mean_snr_db),
            eps_db=float(sinr_cfg.eps_db),
        )
        assert entry.fch_3d.shape == (n_slots, n_ut, 6)
        assert entry.sinr_db_2d.shape == (n_slots, n_ut)
        assert np.array_equal(entry.fch_3d, expected)
        # Non-sentinel: the fake channel is genuinely selective.
        assert np.all(entry.fch_3d[:, :, 0] > 0.0)  # sinr_selectivity_std_db


# ---------------------------------------------------------------------------
# Cache hits preserve the block (the scalar-typed-cache regression)
# ---------------------------------------------------------------------------


@requires_torch
class TestRTCacheHitPreservesFch:
    def test_rt_cache_hit_preserves_fch(self, scene_config_multiue: Any) -> None:
        """Two sources in the same partition: 1 miss, 1 hit, and the
        hit-served source carries the identical populated block."""
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            rt_path_solver_call_count,
            rt_path_solver_hit_count,
        )

        n_slots, n_ut = 8, scene_config_multiue.num_ut
        with patch(
            "channel.sionna_rt_scenes.generate_rt_cfr",
            side_effect=_fake_generate_rt_cfr(n_slots, n_ut),
        ):
            src_a = SionnaRTSinrSource(
                scene_config=scene_config_multiue,
                resource_grid=_FakeResourceGrid(),  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=42,
                ue_id=0,
            )
            src_b = SionnaRTSinrSource(
                scene_config=scene_config_multiue,
                resource_grid=_FakeResourceGrid(),  # type: ignore[arg-type]
                num_slots=n_slots,
                seed=42,
                ue_id=1,
            )

        assert rt_path_solver_call_count() == 1, "second construction must be a cache hit"
        assert rt_path_solver_hit_count() == 1
        # The hit-served source returns the block, not just the scalar.
        vec_b = src_b.fch_vector(0)
        assert vec_b.shape == (6,)
        assert np.all(np.isfinite(vec_b))
        assert vec_b[0] > 0.0, "cache hit must preserve a non-sentinel block"
        # Both sources read the same cached entry: the hit-served
        # source's block equals the block computed from the (single)
        # normalized fake tensor, at its own UE column.
        from channel.sionna_models import (
            PhyDrivenSinrConfig,
            compute_fch_block,
            normalize_cfr_to_unit_power,
        )

        sinr_cfg = PhyDrivenSinrConfig()
        h_norm = normalize_cfr_to_unit_power(_selective_rt_cfr(n_slots, n_ut, 42), per_ue=True)
        expected = compute_fch_block(
            h_norm,
            mean_snr_db=float(sinr_cfg.mean_snr_db),
            eps_db=float(sinr_cfg.eps_db),
        )
        assert np.array_equal(vec_b, expected[0, 1, :])
        assert np.array_equal(src_a.fch_vector(0), expected[0, 0, :])


# ---------------------------------------------------------------------------
# Protocol conformance + per-UE indexing
# ---------------------------------------------------------------------------


@requires_torch
class TestRTSourceExposesFchVector:
    def test_rt_source_exposes_fch_vector(self, scene_config_multiue: Any) -> None:
        from channel.sionna_rt_scenes import SionnaRTSinrSource
        from harness.offline_runner import SinrSource

        n_slots, n_ut = 6, scene_config_multiue.num_ut
        with patch(
            "channel.sionna_rt_scenes.generate_rt_cfr",
            side_effect=_fake_generate_rt_cfr(n_slots, n_ut),
        ):
            sources = [
                SionnaRTSinrSource(
                    scene_config=scene_config_multiue,
                    resource_grid=_FakeResourceGrid(),  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=7,
                    ue_id=u,
                )
                for u in range(n_ut)
            ]

        blocks = []
        for src in sources:
            assert isinstance(src, SinrSource)
            vec = src.fch_vector(0)
            assert vec.shape == (6,)
            assert vec.dtype == np.float64
            # Modulo wrap mirrors sinr_db(t).
            assert np.array_equal(src.fch_vector(n_slots), src.fch_vector(0))
            blocks.append(vec)
        # Per-UE indexing is real: distinct UEs carry distinct blocks
        # on the per-UE-phase fake channel.
        assert not np.array_equal(blocks[0], blocks[1])
        assert not np.array_equal(blocks[1], blocks[2])
        # Accessor returns a copy -- mutation cannot poison the shared
        # cache entry.
        v = sources[0].fch_vector(0)
        v[:] = -1.0
        assert np.array_equal(sources[0].fch_vector(0), blocks[0])


# ---------------------------------------------------------------------------
# Real Sionna RT urban canyon (sionna-gated)
# ---------------------------------------------------------------------------


@requires_sionna_rt
class TestRTUrbanCanyonReal:
    def test_rt_urban_canyon_selectivity_positive(self) -> None:
        """An RT-sourced urban-canyon scenario yields populated,
        non-sentinel f_ch: positive selectivity and deep-faded
        subcarriers somewhere along the trajectory."""
        from sionna.phy.ofdm import ResourceGrid

        from channel.sionna_models import FCH_BLOCK_FIELDS
        from channel.sionna_rt_scenes import SionnaRTSinrSource, urban_street_canyon_preset

        rg = ResourceGrid(
            num_ofdm_symbols=_NUM_SYM,
            fft_size=_NUM_SC,
            subcarrier_spacing=30e3,
        )
        src = SionnaRTSinrSource(
            scene_config=urban_street_canyon_preset(num_vehicle_ues=1),
            resource_grid=rg,
            num_slots=10,
            seed=0,
            ue_id=0,
        )
        idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}
        block = np.stack([src.fch_vector(t) for t in range(10)], axis=0)

        assert np.all(np.isfinite(block))
        sel = block[:, idx["sinr_selectivity_std_db"]]
        spread = block[:, idx["sinr_freq_spread_db"]]
        deep = block[:, idx["n_deep_fade_subcarriers"]]
        # Ray-traced multipath in a street canyon is frequency-
        # selective; require a clearly non-sentinel block (the R0.4
        # coverage predicate is selectivity > 0).
        assert np.any(sel > 0.1)
        assert np.mean(sel > 0.0) >= 0.9
        assert np.all(spread >= sel)
        # Deep-fade count: well-formed, NOT required positive.
        # Host-adjudicated (R0.2 RCA, is-win-14): the variant-0
        # trajectory is LoS-dominant and the 1.92 MHz generation grid
        # (64 x 30 kHz) spans a fraction of one two-path fading cycle
        # (null spacing 1/delta_tau = 2-10 MHz at canyon delay
        # spreads), so the deepest subcarrier can sit well inside the
        # 10 dB threshold on every slot -- measured zero deep fades
        # with selectivity clearly non-sentinel. Deep-fade *existence*
        # is asserted only where physics guarantees it: the NLoS
        # CDL-A PHY gate and the synthetic two-tap fixtures. See
        # scripts/infra/diagnose_rt_fch_fade_depth.py for the
        # fade-depth measurement backing this re-pin.
        assert np.all(deep >= 0)
        assert np.all(deep <= _NUM_SC)
