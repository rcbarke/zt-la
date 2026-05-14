"""Phase 4 Sprint 9.5 Phase A revised.

Unit tests for :func:`channel.sionna_models.normalize_cfr_to_unit_power`,
the function that restores the unit-power contract for RT-driven CFRs
before they enter :func:`compute_effective_sinr_per_slot`.

These tests exercise pure-tensor math; no Sionna RT / Sionna PHY /
hardware install required. They run anywhere PyTorch is available and
serve as the byte-equality + behavior contract for the Phase A fix.
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

from channel.sionna_models import (
    compute_effective_sinr_per_slot,
    normalize_cfr_to_unit_power,
)

torch_spec = importlib.util.find_spec("torch")
if torch_spec is None:  # pragma: no cover -- env-dependent skip
    pytest.skip("torch not installed", allow_module_level=True)

# Canonical 7-D shape:
# [num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant, num_ofdm_symbols, num_subcarriers]
_CANONICAL_SHAPE: tuple[int, int, int, int, int, int, int] = (10, 4, 1, 1, 4, 14, 128)


def _make_complex_gaussian(
    shape: tuple[int, ...],
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.complex128,
) -> torch.Tensor:
    """Synthesize a complex-Gaussian CFR with ``mean(|h|^2) == 1``."""
    g = torch.Generator().manual_seed(int(seed))
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    real = torch.randn(shape, generator=g, dtype=real_dtype) / (2.0**0.5)
    imag = torch.randn(shape, generator=g, dtype=real_dtype) / (2.0**0.5)
    return torch.complex(real, imag)


class TestNormalizeCfrToUnitPower:
    """Sprint 9.5 Phase A revised: contract for normalize_cfr_to_unit_power."""

    def test_idempotent_on_unit_power_input(self) -> None:
        """A CFR that already satisfies E[|h|^2] = 1 is unchanged
        up to floating-point rounding error.

        This pins the byte-equality contract for PHY-driven callers:
        the AWGN/TDL/CDL CFRs entering the normalization path would
        produce a near-identity rescale (scale ≈ 1.0 + epsilon), so
        AWGN/TDL/CDL shards remain bit-equivalent to v1.1 as long as
        they bypass the normalization callsite entirely (which they
        do -- this test guards the contract, not the bypass).
        """
        cfr = _make_complex_gaussian(_CANONICAL_SHAPE)
        cfr_norm = normalize_cfr_to_unit_power(cfr)
        mean_abs_sq = (cfr_norm.real.square() + cfr_norm.imag.square()).mean().item()
        assert abs(mean_abs_sq - 1.0) < 1e-9

    def test_normalization_produces_unit_power_for_small_input(self) -> None:
        """A CFR with absolute path loss baked in (small magnitudes)
        normalizes to unit power, restoring the contract for
        :func:`compute_effective_sinr_per_slot`."""
        cfr = _make_complex_gaussian(_CANONICAL_SHAPE)
        cfr_small = cfr * (10.0 ** (-70.0 / 20.0))  # mean(|h|^2) ≈ 1e-7
        mean_pre = (cfr_small.real.square() + cfr_small.imag.square()).mean().item()
        assert mean_pre < 1e-6  # confirm pre-norm regime

        cfr_norm = normalize_cfr_to_unit_power(cfr_small)
        mean_post = (cfr_norm.real.square() + cfr_norm.imag.square()).mean().item()
        assert abs(mean_post - 1.0) < 1e-9

    def test_normalization_is_uniform_scalar_shift(self) -> None:
        """The normalization is exactly a scalar multiplication.
        Per-element relative structure is preserved bit-equivalent.

        SINR_dB(h_normalized) = SINR_dB(h) + constant, with the
        constant equal to -10*log10(mean(|h|^2)).
        """
        cfr_unit = _make_complex_gaussian(_CANONICAL_SHAPE)
        cfr_small = cfr_unit * (10.0 ** (-70.0 / 20.0))

        # Disable the floor so we can see the raw shift.
        sinr_pre = compute_effective_sinr_per_slot(cfr_small, mean_snr_db=12.0, eps_db=-200.0)
        cfr_normalized = normalize_cfr_to_unit_power(cfr_small)
        sinr_post = compute_effective_sinr_per_slot(cfr_normalized, mean_snr_db=12.0, eps_db=-200.0)

        delta = sinr_post - sinr_pre
        # Uniform shift: per-slot per-UE shift is constant within
        # floating-point precision.
        assert delta.std() < 1e-5, (
            f"normalize_cfr_to_unit_power should apply a uniform shift; "
            f"got per-element shift std = {delta.std():.6e}"
        )
        # Magnitude of shift matches -10*log10(mean(|h|^2)).
        import math

        mean_pre = (cfr_small.real.square() + cfr_small.imag.square()).mean().item()
        expected_shift = -10.0 * math.log10(mean_pre)
        assert abs(delta.mean() - expected_shift) < 0.1

    def test_restores_sinr_to_mean_snr_db(self) -> None:
        """The end-to-end contract: after normalization, the
        per-slot SINR settles around ``mean_snr_db`` regardless of
        input magnitude scale.

        This is the test gate (k) cares about: a normalized
        urban_canyon_multiue CFR with mean_snr_db=12 should produce
        operating SINR ~ 12 dB, not -60 dB.
        """
        for magnitude_db in (-70.0, -50.0, -30.0, 0.0, 30.0):
            cfr_unit = _make_complex_gaussian(_CANONICAL_SHAPE, seed=0)
            cfr = cfr_unit * (10.0 ** (magnitude_db / 20.0))
            cfr_norm = normalize_cfr_to_unit_power(cfr)
            sinr_db = compute_effective_sinr_per_slot(cfr_norm, mean_snr_db=12.0)
            assert abs(sinr_db.mean() - 12.0) < 1.0, (
                f"At input magnitude {magnitude_db} dB, post-norm SINR mean "
                f"= {sinr_db.mean():.2f}; expected ~12 dB."
            )
            assert sinr_db.min() > -50.0, (
                f"Post-norm SINR should not hit the eps_db floor at "
                f"input magnitude {magnitude_db} dB; got min = {sinr_db.min():.2f}"
            )

    def test_per_ue_differentiation_preserved(self) -> None:
        """Per-UE path-loss differences survive normalization.

        Gate (l) Phase B requires per-UE differentiated CSI to
        produce per-UE differentiated outcomes. The normalization
        removes ONLY the global scale; per-UE relative power
        differences (e.g., UE 0 farther from BS than UE 3) are
        preserved as per-UE SINR differences.
        """
        n_slots, n_ue = 40, 4
        shape = (n_slots, n_ue, 1, 1, 4, 14, 128)
        cfr_base = _make_complex_gaussian(shape, seed=42)
        # Per-UE path loss: UE 0 weakest, UE 3 strongest, 2 dB steps.
        per_ue_pl_db = torch.tensor([-72.0, -70.0, -68.0, -66.0], dtype=torch.float64)
        per_ue_scale = (10.0 ** (per_ue_pl_db / 20.0)).view(1, n_ue, 1, 1, 1, 1, 1)
        cfr = cfr_base * per_ue_scale
        cfr_norm = normalize_cfr_to_unit_power(cfr)
        sinr = compute_effective_sinr_per_slot(cfr_norm, mean_snr_db=12.0)

        # Each adjacent UE pair should differ by ~2 dB.
        per_ue_means = [float(sinr[:, ue].mean()) for ue in range(n_ue)]
        for ue in range(n_ue - 1):
            delta_db = per_ue_means[ue + 1] - per_ue_means[ue]
            assert 1.5 < delta_db < 2.5, (
                f"UE {ue}->{ue+1} SINR delta = {delta_db:.2f} dB; "
                f"expected ~2.0 dB matching path-loss spec."
            )

    def test_zero_channel_passes_through_unchanged(self) -> None:
        """A pathological zero channel returns unchanged (no
        divide-by-zero); the downstream ``eps_db`` floor catches it.
        """
        cfr_zero = torch.zeros(_CANONICAL_SHAPE, dtype=torch.complex128)
        cfr_norm = normalize_cfr_to_unit_power(cfr_zero)
        assert torch.equal(cfr_zero, cfr_norm)

    def test_preserves_dtype(self) -> None:
        """Both complex64 and complex128 inputs preserve their
        dtype through normalization.

        Sionna RT defaults to complex64 on most installs; some
        Phase 2 PHY-driven fixtures use complex128 for higher
        precision. Both must round-trip cleanly.
        """
        for dtype in (torch.complex64, torch.complex128):
            cfr = _make_complex_gaussian(_CANONICAL_SHAPE, dtype=dtype)
            cfr = cfr * (10.0 ** (-70.0 / 20.0))
            cfr_norm = normalize_cfr_to_unit_power(cfr)
            assert cfr_norm.dtype == dtype
            assert cfr_norm.shape == cfr.shape
            # complex64 has reduced precision; loosen the tolerance.
            tol = 1e-5 if dtype == torch.complex64 else 1e-9
            mean_post = (cfr_norm.real.square() + cfr_norm.imag.square()).mean().item()
            assert abs(mean_post - 1.0) < tol

    def test_rejects_wrong_dimensionality(self) -> None:
        """The function rejects non-7-D inputs with a clear error."""
        bad_shape = torch.zeros((10, 4, 1, 1, 4, 14), dtype=torch.complex128)  # 6-D
        with pytest.raises(ValueError, match="expects a 7-D CFR"):
            normalize_cfr_to_unit_power(bad_shape)
