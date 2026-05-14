"""Phase 4 Sprint 9.5 Phase A revised; re-revised for the per-UE mode.

Unit tests for :func:`channel.sionna_models.normalize_cfr_to_unit_power`,
the function that restores the unit-power contract for RT-driven CFRs
before they enter :func:`compute_effective_sinr_per_slot`.

The function has two modes:

* ``per_ue=False`` (default, legacy) -- one global scalar over the
  whole 7-D tensor. :class:`TestNormalizeCfrToUnitPower` pins this
  contract; it is the mode every pre-existing caller and the Sprint
  9.5 unit suite established.
* ``per_ue=True`` -- one scalar per UE, reduced over every axis
  except the UE axis. This is the mode the multi-UE RT cache fill
  site (``sionna_rt_scenes._rt_cache_get_or_build``) now uses, after
  the Sprint 9.5 Phase A RCA found that a single global scalar
  collapses every UE onto one shared power reference.
  :class:`TestNormalizeCfrPerUeMode` pins this contract.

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
        produce a near-identity rescale (scale ~ 1.0 + epsilon), so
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
        cfr_small = cfr * (10.0 ** (-70.0 / 20.0))  # mean(|h|^2) ~ 1e-7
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
        """Legacy global mode preserves per-UE path-loss offsets.

        This pins the ``per_ue=False`` (default) behavior: a single
        global scalar rescales the whole tensor, so per-UE relative
        power differences (e.g. UE 0 farther from the BS than UE 3)
        survive as per-UE SINR offsets.

        Note that the production multi-UE RT path does NOT use this
        mode -- ``_rt_cache_get_or_build`` calls the function with
        ``per_ue=True``, which deliberately equalizes the per-UE
        linear-mean SINR (see
        :meth:`TestNormalizeCfrPerUeMode.test_per_ue_mode_equalizes_per_ue_linear_mean`).
        Under ``per_ue=True`` the per-UE differentiation that
        downstream analysis sees comes from each UE's per-slot
        trajectory/fading structure and from the attack operator,
        not from a static per-UE mean offset. This test is retained
        because the global mode is still the default and several
        single-UE callers rely on it (for a single UE the two modes
        coincide).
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
                f"UE {ue}->{ue + 1} SINR delta = {delta_db:.2f} dB; "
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


class TestNormalizeCfrPerUeMode:
    """Sprint 9.5 Phase A RCA: contract for ``per_ue=True``.

    This is the mode the multi-UE RT cache fill site
    (``sionna_rt_scenes._rt_cache_get_or_build``) uses. It normalizes
    each UE independently so every UE's linear-domain trajectory-mean
    effective SINR equals ``mean_snr_db``, instead of letting one
    global scalar collapse every UE onto a shared power reference.
    """

    def test_per_ue_mode_equalizes_per_ue_linear_mean(self) -> None:
        """Each UE's linear-domain trajectory-mean SINR equals
        ``mean_snr_db``, regardless of its input power scale.

        This is the core ``per_ue=True`` contract and the property
        the multi-UE RT path depends on. We build a CFR with four
        deliberately different per-UE power scales (12 dB total
        spread); after per-UE normalization every UE must converge
        to the *same* linear-mean operating point.
        """
        import math

        n_slots, n_ue = 40, 4
        shape = (n_slots, n_ue, 1, 1, 4, 14, 128)
        cfr_base = _make_complex_gaussian(shape, seed=42)
        # Spread per-UE power: UE 0 weakest .. UE 3 strongest, 4 dB steps.
        per_ue_pl_db = torch.tensor([-72.0, -68.0, -64.0, -60.0], dtype=torch.float64)
        per_ue_scale = (10.0 ** (per_ue_pl_db / 20.0)).view(1, n_ue, 1, 1, 1, 1, 1)
        cfr = cfr_base * per_ue_scale

        cfr_norm = normalize_cfr_to_unit_power(cfr, per_ue=True)
        sinr = compute_effective_sinr_per_slot(cfr_norm, mean_snr_db=12.0)
        sinr_t = torch.as_tensor(sinr, dtype=torch.float64)

        for ue in range(n_ue):
            lin = torch.pow(torch.tensor(10.0, dtype=torch.float64), sinr_t[:, ue] / 10.0)
            lin_mean_db = 10.0 * math.log10(float(lin.mean()))
            assert abs(lin_mean_db - 12.0) < 1e-4, (
                f"UE {ue}: per-UE normalization should drive the linear "
                f"trajectory-mean SINR to mean_snr_db=12.0; got "
                f"{lin_mean_db:.5f} dB."
            )

    def test_per_ue_mode_matches_global_for_single_ue(self) -> None:
        """For a single-UE CFR the two modes coincide.

        Pins the docstring claim that ``per_ue`` is a no-op
        distinction when ``num_ut == 1``: the per-UE reduction over
        every-axis-except-the-UE-axis reduces the same elements the
        global reduction does.
        """
        shape = (10, 1, 1, 1, 4, 14, 128)  # num_ut == 1
        cfr = _make_complex_gaussian(shape, seed=3) * (10.0 ** (-65.0 / 20.0))
        out_global = normalize_cfr_to_unit_power(cfr, per_ue=False)
        out_per_ue = normalize_cfr_to_unit_power(cfr, per_ue=True)
        assert torch.allclose(
            out_global, out_per_ue, atol=1e-12, rtol=0.0
        ), "per_ue=True and per_ue=False must produce the same output for a single-UE CFR."

    def test_per_ue_mode_is_independent_per_ue_scalar(self) -> None:
        """Within a UE the shift is constant; across UEs it differs.

        ``per_ue=True`` applies one scalar per UE: the per-slot
        relative structure inside each UE's slice is preserved
        bit-equivalent (constant dB shift), but the shift magnitude
        differs from UE to UE. The cross-UE variation of the shift
        is exactly what distinguishes this mode from the global one,
        which would apply an identical shift to every UE.
        """
        n_slots, n_ue = 40, 4
        shape = (n_slots, n_ue, 1, 1, 4, 14, 128)
        cfr_base = _make_complex_gaussian(shape, seed=42)
        per_ue_pl_db = torch.tensor([-72.0, -68.0, -64.0, -60.0], dtype=torch.float64)
        per_ue_scale = (10.0 ** (per_ue_pl_db / 20.0)).view(1, n_ue, 1, 1, 1, 1, 1)
        cfr = cfr_base * per_ue_scale

        # Disable the floor so we can read the raw shift.
        sinr_pre = compute_effective_sinr_per_slot(cfr, mean_snr_db=12.0, eps_db=-200.0)
        cfr_norm = normalize_cfr_to_unit_power(cfr, per_ue=True)
        sinr_post = compute_effective_sinr_per_slot(cfr_norm, mean_snr_db=12.0, eps_db=-200.0)
        delta = torch.as_tensor(sinr_post, dtype=torch.float64) - torch.as_tensor(
            sinr_pre, dtype=torch.float64
        )

        # Within each UE: constant shift (scalar multiply).
        for ue in range(n_ue):
            assert float(delta[:, ue].std()) < 1e-5, (
                f"UE {ue}: per-UE normalization should apply a constant "
                f"dB shift within the UE; got std {float(delta[:, ue].std()):.3e}."
            )
        # Across UEs: the shift must differ -- the four UEs had a 12 dB
        # path-loss spread, so the per-UE corrective shifts span ~12 dB.
        per_ue_shift = [float(delta[:, ue].mean()) for ue in range(n_ue)]
        shift_spread = max(per_ue_shift) - min(per_ue_shift)
        assert shift_spread > 10.0, (
            "per_ue=True must apply a different shift to each UE when the "
            f"UEs have different input power; got shift spread "
            f"{shift_spread:.2f} dB across {per_ue_shift}."
        )

    def test_per_ue_mode_zero_ue_passes_through(self) -> None:
        """A single zero-channel UE passes through unchanged while
        its non-zero neighbors are still normalized.

        Pins the per-UE zero guard: a UE in a complete shadowing
        null must not divide-by-zero or get amplified from numerical
        dust; it passes through with scale 1.0 and the downstream
        ``eps_db`` floor handles it. The other UEs in the same
        tensor are unaffected and still reach unit power.
        """
        n_slots, n_ue = 10, 4
        shape = (n_slots, n_ue, 1, 1, 4, 14, 128)
        cfr = _make_complex_gaussian(shape, seed=7) * (10.0 ** (-70.0 / 20.0))
        # UE 1 is a complete null.
        cfr[:, 1] = 0.0

        cfr_norm = normalize_cfr_to_unit_power(cfr, per_ue=True)

        # The zero UE is returned byte-identical (scale forced to 1.0).
        assert torch.equal(
            cfr_norm[:, 1], cfr[:, 1]
        ), "A zero-channel UE must pass through unchanged under per_ue=True."
        # Every non-zero UE still reaches unit power independently.
        for ue in (0, 2, 3):
            mean_post = (
                (cfr_norm[:, ue].real.square() + cfr_norm[:, ue].imag.square()).mean().item()
            )
            assert abs(mean_post - 1.0) < 1e-9, (
                f"UE {ue}: a zero sibling UE must not perturb this UE's "
                f"normalization; got mean|h|^2 = {mean_post:.3e}."
            )

    def test_per_ue_mode_preserves_dtype(self) -> None:
        """``per_ue=True`` round-trips complex64 and complex128 and
        reaches per-UE unit power in both."""
        shape = (10, 4, 1, 1, 4, 14, 128)
        for dtype in (torch.complex64, torch.complex128):
            cfr = _make_complex_gaussian(shape, dtype=dtype)
            cfr = cfr * (10.0 ** (-70.0 / 20.0))
            cfr_norm = normalize_cfr_to_unit_power(cfr, per_ue=True)
            assert cfr_norm.dtype == dtype
            assert cfr_norm.shape == cfr.shape
            tol = 1e-5 if dtype == torch.complex64 else 1e-9
            for ue in range(4):
                mean_post = (
                    (cfr_norm[:, ue].real.square() + cfr_norm[:, ue].imag.square()).mean().item()
                )
                assert abs(mean_post - 1.0) < tol
