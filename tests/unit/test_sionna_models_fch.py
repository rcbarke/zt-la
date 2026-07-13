"""Revision Sprint R0.2 unit tests -- f_ch at the shared collapse seam (PHY).

Covers the computation half of the R0.2 acceptance gate:

  * the schema/channel field-order cross-check (the layering
    duplication between ``channel.sionna_models.FCH_BLOCK_FIELDS``
    and ``harness.schema.FCH_FIELDS`` cannot silently drift),
  * exact AWGN sentinels (fail-loud exact-value gates),
  * frequency-selective positivity on a CDL-A **PHY** CFR
    (sionna-gated) and on a synthetic two-tap CFR (always runs),
  * ``x_t`` bit-unchanged and the ``return_fch=False`` default path
    byte-identical to the pre-change function,
  * the block is channel-only (invariant to the scalar reduction's
    MCS/EESM knobs and deterministic across calls),
  * ``SionnaPHYDrivenSinrSource`` satisfies the extended
    :class:`harness.offline_runner.SinrSource` protocol with per-UE
    ``fch_vector(t)`` indexing.

Skip discipline mirrors ``tests/unit/test_channels.py``: torch-only
cases run on any host with torch; the CDL-A case additionally gates
on ``sionna.phy``. A minimal-install host (no torch) skips with a
clear reason rather than crashing at collection.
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
    """Return True if ``name`` is *findable* without executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


requires_torch = pytest.mark.skipif(not _has_module("torch"), reason="torch not installed")
requires_sionna_phy = pytest.mark.skipif(
    not (_has_module("torch") and _has_module("sionna") and _has_module("sionna.phy")),
    reason="sionna.phy not installed",
)

# Small grid mirroring the v1 generation numerology (14 sym x 64 sc).
_NUM_SYM = 14
_NUM_SC = 64


def _awgn_cfr(num_slots: int = 4, num_ut: int = 1) -> Any:
    """Unit flat CFR -- the AWGN channel at this layer."""
    import torch

    return torch.ones(
        (num_slots, num_ut, 1, 1, 1, _NUM_SYM, _NUM_SC),
        dtype=torch.complex64,
    )


def _two_tap_selective_cfr(num_slots: int = 6, num_ut: int = 1, seed: int = 0) -> Any:
    """Synthetic frequency-selective CFR: two-tap channel.

    ``h[k] = 1 + 0.9 * exp(-2j*pi*k*d + j*phi_t)`` produces deep
    spectral nulls (down to |h| = 0.1 -> ~20 dB fades) across the
    subcarrier axis, with a slot-varying second-tap phase so the
    per-subcarrier pattern decorrelates slot-to-slot. This gives the
    selectivity/deep-fade/coherence math a deterministic fixture that
    needs no Sionna install.
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    k = torch.arange(_NUM_SC, dtype=torch.float64)
    slots = []
    for _t in range(num_slots):
        phi = float(torch.rand((), generator=g).item()) * 2.0 * np.pi
        h_k = 1.0 + 0.9 * torch.exp(1j * (-2.0 * np.pi * k * (3.5 / _NUM_SC) + phi))
        h = h_k.to(torch.complex64).reshape(1, 1, 1, 1, 1, 1, _NUM_SC)
        h = h.expand(1, num_ut, 1, 1, 1, _NUM_SYM, _NUM_SC)
        slots.append(h)
    return torch.cat(slots, dim=0).contiguous()


def _random_cfr(num_slots: int = 5, num_ut: int = 2, seed: int = 1234) -> Any:
    """Seeded random complex CFR fixture for bit-identity checks."""
    import torch

    g = torch.Generator().manual_seed(seed)
    shape = (num_slots, num_ut, 1, 1, 1, _NUM_SYM, _NUM_SC)
    real = torch.randn(shape, generator=g)
    imag = torch.randn(shape, generator=g)
    return torch.complex(real, imag).to(torch.complex64)


# ---------------------------------------------------------------------------
# Field-order / sentinel cross-check (layering guard)
# ---------------------------------------------------------------------------


class TestFieldOrderCrossCheck:
    def test_fch_field_order_matches_schema(self) -> None:
        """channel.FCH_BLOCK_FIELDS must equal harness.schema.FCH_FIELDS.

        The channel package deliberately duplicates the tuple instead
        of importing ``harness.schema`` (layering); this test is the
        fail-loud guard that pins the duplication.
        """
        from channel.sionna_models import FCH_BLOCK_FIELDS, FCH_BLOCK_SIZE
        from harness.schema import FCH_FIELDS

        assert FCH_BLOCK_FIELDS == FCH_FIELDS
        assert FCH_BLOCK_SIZE == len(FCH_FIELDS) == 6

    def test_sentinel_block_matches_schema_sentinels(self) -> None:
        from channel.sionna_models import FCH_BLOCK_FIELDS, fch_sentinel_block
        from harness.schema import FCH_SENTINELS

        block = fch_sentinel_block()
        assert block.shape == (len(FCH_BLOCK_FIELDS),)
        assert block.dtype == np.float64
        for i, name in enumerate(FCH_BLOCK_FIELDS):
            assert block[i] == float(FCH_SENTINELS[name]), name
        # Fresh copy every call -- mutating one must not leak.
        block[0] = 99.0
        assert fch_sentinel_block()[0] == 0.0


# ---------------------------------------------------------------------------
# Exact AWGN sentinels
# ---------------------------------------------------------------------------


@requires_torch
class TestAwgnSentinelsExact:
    def test_awgn_sentinels_exact(self) -> None:
        """Exact-value gates on a flat unit CFR (fail-loud).

        selectivity == 0.0, freq_spread == 0.0, p10 == mean effective
        SINR (bitwise against the scalar path's own output),
        coherence_slot_corr == 1.0, sinr_time_delta_db == 0.0, and
        n_deep_fade_subcarriers == 0.
        """
        from channel.sionna_models import (
            FCH_BLOCK_FIELDS,
            compute_effective_sinr_per_slot,
        )

        h = _awgn_cfr(num_slots=4, num_ut=1)
        sinr_2d, fch = compute_effective_sinr_per_slot(h, mean_snr_db=12.0, return_fch=True)
        idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}

        assert fch.shape == (4, 1, 6)
        assert np.all(fch[:, :, idx["sinr_selectivity_std_db"]] == 0.0)
        assert np.all(fch[:, :, idx["sinr_freq_spread_db"]] == 0.0)
        # p10 == mean: on a flat CFR every subcarrier's SINR is
        # identical, so the p10 equals the common per-subcarrier value
        # exactly and is constant across slots. Bitwise identity with
        # the scalar x_t is NOT asserted: the frozen scalar path
        # accumulates 896 float32 REs jointly while the per-subcarrier
        # path accumulates 14, a one-ulp (~1e-6 dB) accumulation-order
        # difference the x_t bit-unchanged contract forbids removing.
        p10 = fch[:, :, idx["sinr_deep_fade_p10_db"]]
        assert np.all(p10 == p10[0, 0])
        np.testing.assert_allclose(p10, sinr_2d, rtol=0.0, atol=1e-5)
        assert np.all(fch[:, :, idx["coherence_slot_corr"]] == 1.0)
        assert np.all(fch[:, :, idx["sinr_time_delta_db"]] == 0.0)
        assert np.all(fch[:, :, idx["n_deep_fade_subcarriers"]] == 0)


# ---------------------------------------------------------------------------
# Frequency-selective positivity
# ---------------------------------------------------------------------------


@requires_torch
class TestSelectivePositivity:
    def test_synthetic_two_tap_selectivity_positive(self) -> None:
        """A deterministic two-tap CFR must be measurably selective.

        Runs on any torch host (no Sionna) so the selectivity /
        deep-fade math is exercised in CI even where the CDL case
        below skips.
        """
        from channel.sionna_models import FCH_BLOCK_FIELDS, compute_fch_block

        h = _two_tap_selective_cfr(num_slots=6)
        fch = compute_fch_block(h, mean_snr_db=12.0)
        idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}

        sel = fch[:, :, idx["sinr_selectivity_std_db"]]
        spread = fch[:, :, idx["sinr_freq_spread_db"]]
        deep = fch[:, :, idx["n_deep_fade_subcarriers"]]
        p10 = fch[:, :, idx["sinr_deep_fade_p10_db"]]
        corr = fch[:, :, idx["coherence_slot_corr"]]

        assert np.all(np.isfinite(fch))
        assert np.all(sel > 0.0)
        assert np.all(spread > sel)  # max-min bounds the std from above
        # A 0.9-amplitude second tap nulls to ~20 dB below the mean.
        assert np.any(deep > 0)
        assert np.all(p10 < 12.0 + spread.max())
        # Slot-varying tap phase decorrelates the pattern: lag-1
        # correlation must be a real correlation, not the flat-channel
        # sentinel, on at least one slot pair.
        assert np.any(corr[1:, :] < 1.0)
        assert np.all((corr >= -1.0) & (corr <= 1.0))

    @requires_sionna_phy
    def test_cdl_a_phy_selectivity_positive(self) -> None:
        """A CDL-A **PHY** CFR yields positive selectivity and deep fades."""
        from sionna.phy.ofdm import ResourceGrid

        from channel.sionna_models import (
            FCH_BLOCK_FIELDS,
            CDLConfig,
            compute_fch_block,
            generate_cfr,
        )

        rg = ResourceGrid(
            num_ofdm_symbols=_NUM_SYM,
            fft_size=_NUM_SC,
            subcarrier_spacing=30e3,
        )
        cfg = CDLConfig(model="A", delay_spread=300e-9, min_speed=3.0)
        h = generate_cfr(cfg, num_slots=20, resource_grid=rg, seed=7)
        fch = compute_fch_block(h, mean_snr_db=12.0)
        idx = {name: i for i, name in enumerate(FCH_BLOCK_FIELDS)}

        sel = fch[:, :, idx["sinr_selectivity_std_db"]]
        deep = fch[:, :, idx["n_deep_fade_subcarriers"]]
        assert np.all(np.isfinite(fch))
        assert np.all(sel > 0.0), "CDL-A must be frequency-selective on every slot"
        assert np.any(deep > 0), "CDL-A must exhibit deep-faded subcarriers"


# ---------------------------------------------------------------------------
# x_t bit-unchanged / default path byte-identical
# ---------------------------------------------------------------------------


@requires_torch
class TestXtUnchanged:
    def test_xt_unchanged(self) -> None:
        """The scalar ``x_t`` equals the pre-change reduction bit-for-bit.

        The reference reproduces the pre-R0.2 pipeline exactly:
        ``per_re = mean(|h|^2 over antenna axes) * snr_lin``,
        ``mean(dim=(2, 3))``, clamp at the eps floor, ``10*log10``,
        float64 numpy. The default (``return_fch=False``) call must
        match it bitwise, and the ``return_fch=True`` scalar must be
        bitwise identical to the default call's output.
        """
        import torch

        from channel.sionna_models import compute_effective_sinr_per_slot

        h = _random_cfr()
        mean_snr_db = 9.0
        eps_db = -60.0

        # Pre-change reference, replicated independently.
        abs_sq = h.real.square() + h.imag.square()
        per_re = abs_sq.mean(dim=(2, 3, 4)) * float(10.0 ** (mean_snr_db / 10.0))
        per_slot = torch.clamp(per_re.mean(dim=(2, 3)), min=float(10.0 ** (eps_db / 10.0)))
        reference = (10.0 * torch.log10(per_slot)).cpu().numpy().astype(np.float64)

        default_out = compute_effective_sinr_per_slot(h, mean_snr_db=mean_snr_db)
        assert isinstance(default_out, np.ndarray)
        assert np.array_equal(default_out, reference)

        sinr_2d, fch = compute_effective_sinr_per_slot(h, mean_snr_db=mean_snr_db, return_fch=True)
        assert np.array_equal(sinr_2d, default_out)
        assert fch.shape == (h.shape[0], h.shape[1], 6)


# ---------------------------------------------------------------------------
# Channel-only invariance
# ---------------------------------------------------------------------------


@requires_torch
class TestFchChannelOnly:
    def test_fch_channel_only(self) -> None:
        """The block is a function of (h_freq, calibration SNR) only.

        Varying the scalar reduction's EESM knobs -- the only
        MCS-adjacent inputs on the seam -- must not move the block,
        and two identical calls must be bitwise equal (determinism).
        The block has no report/attack input by construction (the
        signature admits none); this pins the reduction-knob
        invariance explicitly.
        """
        from channel.sionna_models import (
            compute_effective_sinr_per_slot,
            compute_fch_block,
        )

        h = _two_tap_selective_cfr(num_slots=5, seed=3)

        _, fch_a = compute_effective_sinr_per_slot(
            h, mean_snr_db=12.0, eesm_reference_mcs=14, eesm_table_index=1, return_fch=True
        )
        _, fch_b = compute_effective_sinr_per_slot(
            h, mean_snr_db=12.0, eesm_reference_mcs=27, eesm_table_index=2, return_fch=True
        )
        assert np.array_equal(fch_a, fch_b)

        fch_c = compute_fch_block(h, mean_snr_db=12.0)
        fch_d = compute_fch_block(h, mean_snr_db=12.0)
        assert np.array_equal(fch_c, fch_d)
        assert np.array_equal(fch_a, fch_c)

    def test_rejects_non_canonical_shape(self) -> None:
        import torch

        from channel.sionna_models import compute_fch_block

        with pytest.raises(ValueError, match="7-D"):
            compute_fch_block(torch.ones((2, 3, 4)), mean_snr_db=12.0)


# ---------------------------------------------------------------------------
# PHY source protocol conformance
# ---------------------------------------------------------------------------


@requires_torch
class TestPhySourceExposesFchVector:
    def test_phy_source_exposes_fch_vector(self) -> None:
        """SionnaPHYDrivenSinrSource satisfies the extended protocol.

        ``generate_cfr`` is patched with a synthetic two-UE selective
        CFR (the RT cache tests' established stubbing idiom) so the
        case runs without Sionna; per-UE indexing is asserted against
        a direct ``compute_fch_block`` call on the same tensor.
        """
        from channel.sionna_models import (
            AWGNConfig,
            SionnaPHYDrivenSinrSource,
            compute_fch_block,
        )
        from harness.offline_runner import SinrSource

        num_slots, num_ut = 5, 2
        h = _random_cfr(num_slots=num_slots, num_ut=num_ut, seed=99)

        def fake_generate_cfr(config: Any, *, num_slots: int, **_: Any) -> Any:
            del config, num_slots
            return h

        class _FakeGrid:
            fft_size = _NUM_SC
            subcarrier_spacing = 30e3
            num_ofdm_symbols = _NUM_SYM
            cyclic_prefix_length = 18

        with patch("channel.sionna_models.generate_cfr", side_effect=fake_generate_cfr):
            sources = [
                SionnaPHYDrivenSinrSource(
                    channel_config=AWGNConfig(num_ut=num_ut),
                    resource_grid=_FakeGrid(),  # type: ignore[arg-type]
                    num_slots=num_slots,
                    seed=42,
                    ue_id=u,
                )
                for u in range(num_ut)
            ]

        expected = compute_fch_block(h, mean_snr_db=12.0)
        for u, src in enumerate(sources):
            assert isinstance(src, SinrSource)
            for t in (0, 3, num_slots + 1):  # incl. the modulo wrap
                vec = src.fch_vector(t)
                assert vec.shape == (6,)
                assert vec.dtype == np.float64
                assert np.array_equal(vec, expected[t % num_slots, u, :])
        # Per-UE indexing is real: the two UEs' blocks differ on a
        # random CFR.
        assert not np.array_equal(sources[0].fch_vector(0), sources[1].fch_vector(0))
        # The accessor returns a copy -- mutating it must not poison
        # the cache.
        v = sources[0].fch_vector(0)
        v[:] = -1.0
        assert np.array_equal(sources[0].fch_vector(0), expected[0, 0, :])
