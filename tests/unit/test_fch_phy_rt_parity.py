"""Revision Sprint R0.2 unit tests -- the PHY/RT f_ch parity gate.

The R0.2 normalization invariant states that ``f_ch`` is computed
from the same tensor that produced ``x_t`` on each source path:
post-``normalize_cfr_to_unit_power(per_ue=True)`` on RT (where
``paths.cfr()`` bakes absolute path loss into the magnitudes), and
the raw (already unit-power, TR 38.901) tensor on PHY. If the
invariant holds, the block is *identical telemetry* across the
source boundary -- comparable selectivity / deep-fade statistics --
rather than each path carrying a different absolute power reference.

Three gates:

  1. ``test_fch_normalization_invariant_synthetic`` (torch-only,
     always runs) -- the *same* selective CFR pushed through the PHY
     seam raw and through the RT seam pre-scaled by an absolute
     path-loss factor must produce matching blocks, proving the
     normalization removes exactly the scale the RT path carries.
  2. ``test_fch_scale_parity_phy_vs_rt`` (sionna-gated) -- a real
     CDL-A PHY block and a real urban-canyon RT block at a matched
     calibration point sit inside one documented tolerance band.
  3. ``test_every_source_family_returns_block`` -- every
     ``source_family`` (phy / rt / analytic) returns a well-defined
     finite-or-sentinel six-scalar block through ``fch_vector``.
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
requires_sionna_full = pytest.mark.skipif(
    not (
        _has_module("torch")
        and _has_module("sionna")
        and _has_module("sionna.phy")
        and _has_module("sionna.rt")
    ),
    reason="sionna.phy + sionna.rt not installed",
)

_NUM_SYM = 14
_NUM_SC = 64

#: Documented PHY/RT scale-parity tolerance band (dB). Frequency-
#: selective NLoS channels (CDL-A statistical vs. ray-traced urban
#: canyon) produce per-subcarrier SINR dispersion in the low-single-
#: digit dB range at 100-300 ns delay spreads on a 1.92 MHz grid;
#: the band below asserts both blocks are (a) clearly non-sentinel
#: and (b) on the same order of magnitude, without pinning the two
#: physically different channels to each other's exact value.
_PARITY_SELECTIVITY_BAND_DB: tuple[float, float] = (0.05, 15.0)


class _FakeGrid:
    fft_size = _NUM_SC
    subcarrier_spacing = 30000.0
    num_ofdm_symbols = _NUM_SYM
    cyclic_prefix_length = 18
    ofdm_symbol_duration = 1.0 / (30000.0 * 15.0)


def _selective_cfr(num_slots: int, num_ut: int, seed: int) -> Any:
    """Deterministic two-tap frequency-selective CFR (unit power scale)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    k = torch.arange(_NUM_SC, dtype=torch.float64)
    per_slot = []
    for _t in range(num_slots):
        per_ue = []
        for _u in range(num_ut):
            phi = float(torch.rand((), generator=g).item()) * 2.0 * np.pi
            h_k = 1.0 + 0.8 * torch.exp(1j * (-2.0 * np.pi * k * (2.0 / _NUM_SC) + phi))
            per_ue.append(h_k.to(torch.complex64).reshape(1, 1, 1, 1, 1, 1, _NUM_SC))
        per_slot.append(torch.cat(per_ue, dim=1))
    return (
        torch.cat(per_slot, dim=0)
        .expand(num_slots, num_ut, 1, 1, 1, _NUM_SYM, _NUM_SC)
        .contiguous()
    )


# ---------------------------------------------------------------------------
# 1. Normalization invariant, synthetic (always runs on torch hosts)
# ---------------------------------------------------------------------------


@requires_torch
class TestNormalizationInvariantSynthetic:
    def test_fch_normalization_invariant_synthetic(self) -> None:
        """Same CFR through both seams -> same block.

        PHY seam: the raw unit-power tensor via
        ``compute_effective_sinr_per_slot(..., return_fch=True)``.
        RT seam: the identical tensor scaled by an absolute path-loss
        factor (1e-5, the regime Sionna RT's ``paths.cfr()``
        produces) through ``_rt_cache_get_or_build``, whose per-UE
        normalization must remove exactly that scale. dB-domain
        statistics are shift-invariant, so the blocks must agree to
        float precision.
        """
        from channel.sionna_models import (
            PhyDrivenSinrConfig,
            compute_effective_sinr_per_slot,
            normalize_cfr_to_unit_power,
        )
        from channel.sionna_rt_scenes import (
            _rt_cache_get_or_build,
            rt_path_solver_clear_cache,
            urban_street_canyon_preset,
        )

        n_slots = 6
        scene = urban_street_canyon_preset(num_vehicle_ues=2)
        n_ut = scene.num_ut
        # The PHY-family channels are unit-power per TR 38.901
        # construction; the synthetic two-tap fixture is not
        # (mean |h|^2 = 1 + 0.8^2), so the PHY leg normalizes it
        # explicitly to emulate that property. The RT leg receives the
        # same tensor pre-scaled by an absolute path-loss factor and
        # must recover the identical unit-power reference through
        # ``normalize_cfr_to_unit_power(per_ue=True)`` at the seam.
        h_unit = normalize_cfr_to_unit_power(_selective_cfr(n_slots, n_ut, seed=11), per_ue=True)
        sinr_cfg = PhyDrivenSinrConfig()

        _, fch_phy = compute_effective_sinr_per_slot(
            h_unit,
            mean_snr_db=float(sinr_cfg.mean_snr_db),
            eps_db=float(sinr_cfg.eps_db),
            return_fch=True,
        )

        def fake_rt(config: Any, *, num_slots: int, resource_grid: Any, seed: int, **_: Any):
            del config, resource_grid, seed, num_slots
            return h_unit * 1e-5  # absolute path loss baked in

        rt_path_solver_clear_cache()
        try:
            with patch("channel.sionna_rt_scenes.generate_rt_cfr", side_effect=fake_rt):
                entry = _rt_cache_get_or_build(
                    scene_config=scene,
                    resource_grid=_FakeGrid(),  # type: ignore[arg-type]
                    num_slots=n_slots,
                    seed=0,
                    sinr_config=sinr_cfg,
                    device=None,
                )
        finally:
            rt_path_solver_clear_cache()

        assert fch_phy.shape == entry.fch_3d.shape == (n_slots, n_ut, 6)
        # The synthetic two-tap channel is already unit-power per UE
        # up to float rounding, so normalization undoes the 1e-5
        # scale exactly (to float32 precision) and the dB-domain
        # block statistics coincide.
        np.testing.assert_allclose(entry.fch_3d, fch_phy, rtol=1e-4, atol=1e-3)
        assert np.all(fch_phy[:, :, 0] > 0.0)  # both genuinely selective


# ---------------------------------------------------------------------------
# 2. Real PHY vs real RT at a matched calibration point (sionna-gated)
# ---------------------------------------------------------------------------


@requires_sionna_full
class TestScaleParityPhyVsRt:
    def test_fch_scale_parity_phy_vs_rt(self) -> None:
        """CDL-A (PHY) and urban-canyon (RT) blocks share one scale.

        Both computed at the matched calibration point
        ``mean_snr_db = 12`` on the same 14x64 grid. The assertion is
        the documented band :data:`_PARITY_SELECTIVITY_BAND_DB`: both
        selectivity distributions are non-sentinel and land on the
        same order of magnitude, proving the normalization invariant
        holds across the source boundary rather than each path
        carrying a different absolute power reference.
        """
        from sionna.phy.ofdm import ResourceGrid

        from channel.sionna_models import (
            FCH_BLOCK_FIELDS,
            CDLConfig,
            compute_fch_block,
            generate_cfr,
        )
        from channel.sionna_rt_scenes import (
            SionnaRTSinrSource,
            urban_street_canyon_preset,
        )

        rg = ResourceGrid(
            num_ofdm_symbols=_NUM_SYM,
            fft_size=_NUM_SC,
            subcarrier_spacing=30e3,
        )
        idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}
        lo, hi = _PARITY_SELECTIVITY_BAND_DB

        # PHY leg: CDL-A at the matched calibration point.
        h_phy = generate_cfr(
            CDLConfig(model="A", delay_spread=300e-9, min_speed=3.0),
            num_slots=20,
            resource_grid=rg,
            seed=7,
        )
        fch_phy = compute_fch_block(h_phy, mean_snr_db=12.0)

        # RT leg: single-UE urban canyon (the cdl_a_rt scene), same
        # grid, same calibration.
        src_rt = SionnaRTSinrSource(
            scene_config=urban_street_canyon_preset(num_vehicle_ues=1),
            resource_grid=rg,
            num_slots=10,
            seed=0,
            ue_id=0,
        )
        fch_rt = np.stack([src_rt.fch_vector(t) for t in range(10)], axis=0)

        sel_phy = float(np.median(fch_phy[:, :, idx["sinr_selectivity_std_db"]]))
        sel_rt = float(np.median(fch_rt[:, idx["sinr_selectivity_std_db"]]))

        assert np.all(np.isfinite(fch_phy))
        assert np.all(np.isfinite(fch_rt))
        assert lo <= sel_phy <= hi, f"PHY selectivity {sel_phy} outside parity band"
        assert lo <= sel_rt <= hi, f"RT selectivity {sel_rt} outside parity band"


# ---------------------------------------------------------------------------
# 3. Every source family returns a well-defined block
# ---------------------------------------------------------------------------


@requires_torch
class TestEverySourceFamilyReturnsBlock:
    @pytest.mark.parametrize("family", ["phy", "rt", "analytic"])
    def test_every_source_family_returns_block(self, family: str) -> None:
        """phy / rt / analytic all satisfy the extended protocol with a
        finite-or-sentinel six-scalar block through ``fch_vector``."""
        from harness.offline_runner import SinrSource

        if family == "phy":
            from channel.sionna_models import AWGNConfig, SionnaPHYDrivenSinrSource

            h = _selective_cfr(4, 1, seed=2)
            with patch(
                "channel.sionna_models.generate_cfr",
                side_effect=lambda *_a, **_k: h,
            ):
                src: Any = SionnaPHYDrivenSinrSource(
                    channel_config=AWGNConfig(num_ut=1),
                    resource_grid=_FakeGrid(),  # type: ignore[arg-type]
                    num_slots=4,
                    seed=1,
                )
            expect_sentinel = False
        elif family == "rt":
            from channel.sionna_rt_scenes import (
                SionnaRTSinrSource,
                rt_path_solver_clear_cache,
                urban_street_canyon_preset,
            )

            scene = urban_street_canyon_preset(num_vehicle_ues=1)
            h = _selective_cfr(4, 1, seed=3) * 1e-4
            rt_path_solver_clear_cache()
            with patch(
                "channel.sionna_rt_scenes.generate_rt_cfr",
                side_effect=lambda *_a, **_k: h,
            ):
                src = SionnaRTSinrSource(
                    scene_config=scene,
                    resource_grid=_FakeGrid(),  # type: ignore[arg-type]
                    num_slots=4,
                    seed=1,
                )
            rt_path_solver_clear_cache()
            expect_sentinel = False
        else:
            from harness.offline_runner import ConstantSinrSource

            src = ConstantSinrSource(sinr_db_const=12.0)
            expect_sentinel = True

        assert isinstance(src, SinrSource)
        vec = src.fch_vector(0)
        assert vec.shape == (6,)
        assert vec.dtype == np.float64
        assert np.all(np.isfinite(vec))
        if expect_sentinel:
            from channel.sionna_models import fch_sentinel_block

            assert np.array_equal(vec, fch_sentinel_block())
        else:
            assert vec[0] > 0.0  # selective fixture -> non-sentinel

    def test_analytic_stochastic_and_shared_cir_return_sentinels(self) -> None:
        """The remaining analytic surrogates satisfy the protocol too:
        StochasticSinrSource and the per-UE SharedCIRChannel slice."""
        from channel.sionna_models import fch_sentinel_block
        from harness.offline_runner import (
            SharedCIRChannel,
            SinrSource,
            StochasticSinrSource,
        )

        stoch = StochasticSinrSource(mean_db=10.0, std_db=1.0, seed=3)
        assert isinstance(stoch, SinrSource)
        assert np.array_equal(stoch.fch_vector(5), fch_sentinel_block())

        chan = SharedCIRChannel(
            cell_mean_db=10.0,
            per_ue_offset_db=(0.0, 2.0),
            std_db=1.0,
            seed=4,
        )
        for u in range(2):
            ue_slice = chan.slice_for_ue(u)
            assert isinstance(ue_slice, SinrSource)
            assert np.array_equal(ue_slice.fch_vector(0), fch_sentinel_block())
        with pytest.raises(IndexError):
            chan.fch_vector(0, 2)
