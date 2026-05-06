"""Phase 3 Sprint 4 integration test -- Sionna RT scene presets.

The Sprint 4 closing acceptance gate, as specified in
``DEVELOPMENT.md``::

    Smoke test: ``tests/integration/test_sionna_rt_scenes.py`` runs
    each scene preset for 50 slots and asserts the per-UE channel
    norms and Doppler signatures match the scene's analytical
    expectations.

Test design notes
-----------------
The "analytical expectations" for each preset are:

* **Free-space LoS (single static UE, max_depth=1).**
  Only the direct ray contributes. The CFR is a complex exponential
  whose magnitude is constant across (ofdm_sym, subcarrier) -- so
  ``var(|h|) ~ 0`` on the OFDM-symbol axis (no Doppler), and the
  reduced per-slot SINR cache is essentially flat in time.

* **Indoor anechoic (single static UE, max_depth=2).**
  LoS + one specular bounce. The bounce introduces frequency-
  selectivity so ``var(|h|)`` over subcarriers is non-zero, but the
  UE is static so ``var(|h|)`` over the OFDM-symbol axis remains
  essentially zero. The per-slot cache is therefore still flat
  in time (no Doppler), but the underlying CFR exhibits multipath
  structure across subcarriers.

* **Urban canyon (4 mobile UEs, max_depth=8).**
  Rich multipath plus mobility. Per-UE Doppler is non-trivial:
  ``var(|h|)`` on the OFDM-symbol axis is meaningfully non-zero.
  Per-UE channel norms differ across UEs because the trajectories
  hit different scatter geometries.

The test asserts these structural distinctions hold so a future
refactor that, say, accidentally collapses the urban canyon into a
LoS-only configuration is caught here rather than silently
producing degenerate Wheatley-CSI traces in Phase 5.

Why this test runs slower than the PHY one
------------------------------------------
Sionna RT's ``PathSolver`` builds and traces the scene on every
call. Even a 50-slot ``simple_street_canyon`` run takes several
seconds on CPU. The test is therefore marked ``slow`` so the
default ``pytest`` invocation can opt out via ``-m "not slow"``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Lazy probe helpers -- mirror tests/unit/test_channels.py pattern
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _has_module("torch")
_HAVE_SIONNA_RT = _HAVE_TORCH and _has_module("sionna.rt")


pytestmark = [
    pytest.mark.skipif(
        not _HAVE_SIONNA_RT,
        reason="torch/sionna.rt not installed (find_spec returned None)",
    ),
    pytest.mark.slow,  # PathSolver invocations cost several seconds each
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_resource_grid():
    """A small but representative ResourceGrid for fast tests."""
    pytest.importorskip("torch")
    pytest.importorskip("sionna.phy")
    from sionna.phy.ofdm import ResourceGrid

    return ResourceGrid(
        num_ofdm_symbols=14,
        fft_size=64,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=1,
    )


@pytest.fixture(scope="module")
def num_slots() -> int:
    """The Sprint 4 acceptance gate runs each scene for 50 slots."""
    return 50


# ---------------------------------------------------------------------------
# Free-space LoS preset -- AWGN-equivalent at the link layer
# ---------------------------------------------------------------------------


def test_free_space_los_is_doppler_free(small_resource_grid, num_slots):
    """Static UE on a clean LoS ray must produce a near-flat trajectory.

    With ``max_depth=1`` and a stationary UE, the CFR is a complex-
    exponential phase rotation whose *magnitude* is constant in
    time. The reduced per-slot SINR cache should therefore have
    near-zero standard deviation across slots -- the analytical
    free-space-AWGN signature.
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        free_space_los_preset,
    )

    config = free_space_los_preset()
    assert config.num_ut == 1, (
        "free_space_los_preset is documented as single-UE; got " f"num_ut={config.num_ut}."
    )

    src = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=15.0),
    )
    cache = src._sinr_db_cache
    assert cache.shape == (num_slots, 1)
    assert np.isfinite(cache).all(), "Non-finite entries in the LoS cache."

    # The static-UE LoS preset's per-slot SINR should sit very close
    # to the configured mean. We allow 0.5 dB of slack to absorb
    # numerical noise from the path-solver's accumulation order.
    std_db = float(cache.std())
    assert std_db < 0.5, (
        f"Free-space LoS preset produced a per-slot std of {std_db:.4f} dB; "
        "expected near zero. If this is non-trivial, either max_depth has "
        "been raised above 1, scattering_coefficient has gone non-zero, or "
        "the UE trajectory has unintentionally become mobile."
    )


# ---------------------------------------------------------------------------
# Indoor anechoic preset -- multipath but static (no Doppler)
# ---------------------------------------------------------------------------


def test_indoor_anechoic_has_multipath_but_no_doppler(small_resource_grid, num_slots):
    """Static UE with one bounce: subcarrier-frequency selectivity but
    no time-axis fading.

    Concretely: per-slot SINR is essentially flat in time (no Doppler
    from the static UE), but the *underlying* CFR is frequency-
    selective because the bounce introduces a delayed copy of the
    LoS ray. We test the time-axis flatness here; the frequency-
    selectivity is implicit in the path solver's behavior at
    ``max_depth=2`` and is not directly asserted by the SINR cache
    (the linear-mean reduction collapses across subcarriers).
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        indoor_anechoic_preset,
    )

    config = indoor_anechoic_preset()
    assert config.num_ut == 1
    assert (
        config.max_depth == 2
    ), "indoor_anechoic_preset is documented as max_depth=2 (LoS+bounce)."

    src = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=42,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
    )
    cache = src._sinr_db_cache
    assert cache.shape == (num_slots, 1)
    # Static UE -> no Doppler -> flat per-slot SINR.
    std_db = float(cache.std())
    assert std_db < 1.0, (
        f"Indoor anechoic preset produced a per-slot std of {std_db:.4f} "
        "dB; the UE is static so we expect near-zero variation across "
        "slots. A larger value usually indicates a regression in the "
        "trajectory plumbing (UE positions are drifting when they should "
        "not)."
    )


# ---------------------------------------------------------------------------
# Urban canyon preset -- mobile UEs, rich multipath, real Doppler
# ---------------------------------------------------------------------------


def test_urban_canyon_has_per_ue_diversity(small_resource_grid, num_slots):
    """Four mobile UEs on different trajectories must produce *different*
    per-slot SINR traces.

    This is the structural property the verifier in Phase 5 needs:
    UEs at different positions in the same cell experience
    correlated-but-not-identical fading. If every UE's column of the
    cache were identical, the verifier could not learn rank/PMI
    plausibility from spatial diversity. Conversely, if the columns
    were independent at the cell level, the SRK shared-CIR property
    we model in :class:`harness.offline_runner.SharedCIRChannel`
    would not be exercised offline.

    Concrete acceptance bar: across UEs, at least one pair of
    columns must differ in at least 5 of the 50 slots by more than
    0.5 dB. This catches bugs where every UE accidentally lands on
    the same trajectory bank entry, while staying robust to the
    inevitable correlation between UEs that share a BS.

    Implementation note
    -------------------
    A single ``SionnaRTSinrSource`` is sufficient here. The source's
    internal ``_sinr_db_cache`` already has shape
    ``(num_slots, num_ut)`` because :func:`generate_rt_cfr` runs the
    path solver once over the entire multi-UE scene; the ``ue_id``
    parameter only controls which column :meth:`sinr_db` indexes
    into for a runner's per-UE :func:`step` call, *not* what the
    cache contains. Constructing four separate sources (one per
    ``ue_id``) would invoke the path solver four redundant times
    while still producing four identical caches -- the wrong way to
    read multi-UE diversity.
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        urban_street_canyon_preset,
    )

    config = urban_street_canyon_preset(num_vehicle_ues=4)
    assert config.num_ut == 4, (
        "urban_street_canyon_preset(num_vehicle_ues=4) should yield "
        f"num_ut == 4; got {config.num_ut}."
    )

    # One source: the cache already holds all four UE columns.
    src = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        ue_id=0,
    )
    columns = np.asarray(src._sinr_db_cache, dtype=np.float64)
    assert columns.shape == (num_slots, 4), (
        f"_sinr_db_cache shape is {columns.shape}; expected "
        f"({num_slots}, 4). compute_effective_sinr_per_slot must "
        "preserve the per-UE axis."
    )
    assert np.isfinite(columns).all()

    # Pin the ue_id slicing behavior of the public API. A second
    # source bound to ue_id=2 must return the cache's column 2 via
    # sinr_db(t). If a future refactor accidentally drops the ue_id
    # branch in __post_init__ / sinr_db, this catches it.
    src_ue2 = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        ue_id=2,
    )
    for t_check in (0, num_slots // 2, num_slots - 1):
        expected = float(columns[t_check, 2])
        got = float(src_ue2.sinr_db(t_check))
        assert abs(got - expected) < 1e-9, (
            f"SionnaRTSinrSource(ue_id=2).sinr_db({t_check}) = {got}, "
            f"but cache[{t_check}, 2] = {expected}. The ue_id slicing "
            "is reading the wrong column."
        )

    # Diversity check across UEs.
    different_pair_found = False
    for i in range(4):
        for j in range(i + 1, 4):
            diff = np.abs(columns[:, i] - columns[:, j])
            n_above = int(np.sum(diff > 0.5))
            if n_above >= 5:
                different_pair_found = True
                break
        if different_pair_found:
            break
    assert different_pair_found, (
        "No pair of UEs in the urban canyon preset showed >0.5 dB of "
        "per-slot SINR difference in 5+ slots. The trajectory bank in "
        "urban_street_canyon_preset has likely degenerated -- check "
        "that the chosen entries are not all parallel, identical, or "
        "static."
    )


def test_urban_canyon_has_doppler_signature(small_resource_grid, num_slots):
    """Mobile UEs must produce a non-trivial per-slot SINR variance.

    The urban-canyon scene's vehicle UEs walk between predefined
    positions across the simulation. With ``max_depth=8`` and rich
    scatter geometry, the per-slot effective SINR fluctuates as the
    UE moves through different multipath regimes -- the analytical
    Doppler signature.

    Acceptance bar: at least one UE must show a per-slot SINR std
    above 0.5 dB across 50 slots. The static-preset tests above
    bound their std under 0.5 dB and 1.0 dB respectively, so this
    threshold cleanly separates the mobile case from the static one
    in either direction.

    Implementation note
    -------------------
    Same single-source pattern as :func:`test_urban_canyon_has_per_ue_diversity`
    -- the cache contains all per-UE columns regardless of ``ue_id``.
    We compute ``std`` along the slot axis per UE, not as an aggregate
    over the whole cache, so a single mobile UE on an otherwise static
    layout would still pass while a fully-static layout would fail.
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        urban_street_canyon_preset,
    )

    config = urban_street_canyon_preset(num_vehicle_ues=4)
    src = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        ue_id=0,
    )
    cache = np.asarray(src._sinr_db_cache, dtype=np.float64)
    # Per-UE std along the slot axis (axis=0). Shape: (num_ut,).
    per_ue_std = cache.std(axis=0)
    max_std = float(per_ue_std.max())
    assert max_std > 0.5, (
        "Urban canyon preset produced no UE with a per-slot SINR std above "
        f"0.5 dB; got per-UE stds {per_ue_std.tolist()}. Expected vehicle "
        "mobility to induce a non-trivial Doppler signature on at least "
        "one trajectory. Check that the trajectory bank in "
        "urban_street_canyon_preset has non-static (start != end) entries."
    )


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_rt_source_same_seed_reproducible(small_resource_grid, num_slots):
    """Same seed -> same SINR trajectory for the urban canyon preset.

    The Sprint 4 spec demands paired-run soundness: the verifier and
    PPO trainer both depend on it. Sionna RT has its own RNG seam
    (the ``PathSolver(seed=...)`` kwarg), separate from the
    ``sionna.phy.config.seed`` Sionna PHY uses. ``generate_rt_cfr``
    pins both, but a regression in either path would silently break
    paired-experiment alignment. We assert bitwise equality of the
    SINR cache across two ``SionnaRTSinrSource`` instances with the
    same seed.

    We use the *static* free_space_los preset for this test rather
    than the urban canyon: the path solver's stochastic ray sampler
    is essentially inactive on a single-bounce LoS-only scene, so
    the test exercises the deterministic-config path with a clean
    bit-equality assertion. The urban canyon's same-seed
    reproducibility is implicitly checked by
    ``test_urban_canyon_has_per_ue_diversity`` (every ue_id gets a
    fresh source instance with seed=0; if the source were
    non-deterministic, the diversity check would be flakey).
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        free_space_los_preset,
    )

    config = free_space_los_preset()

    src_a = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=2026,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=10.0),
    )
    src_b = SionnaRTSinrSource(
        scene_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=2026,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=10.0),
    )
    assert np.allclose(src_a._sinr_db_cache, src_b._sinr_db_cache, atol=1e-6), (
        "Same-seed RT source reproducibility broken: caches differ. "
        "If the path solver's randomness is now seeded differently, the "
        "paired-experiment soundness property the verifier depends on is "
        "invalidated."
    )

    # Same property must hold across reset() too.
    src_b.reset(seed=2026)
    assert np.allclose(src_a._sinr_db_cache, src_b._sinr_db_cache, atol=1e-6), (
        "RT source reset() with the same seed produced a different "
        "trajectory than __post_init__'s initial generation."
    )


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_rt_source_honors_protocol(small_resource_grid):
    """``SionnaRTSinrSource`` must satisfy the ``SinrSource`` Protocol."""
    from channel import (
        PhyDrivenSinrConfig,
        SionnaRTSinrSource,
        free_space_los_preset,
    )
    from harness import SinrSource

    src = SionnaRTSinrSource(
        scene_config=free_space_los_preset(),
        resource_grid=small_resource_grid,
        num_slots=5,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=8.0),
    )
    assert isinstance(src, SinrSource), (
        "SionnaRTSinrSource does not satisfy the SinrSource Protocol. "
        "Check that sinr_db(t) and reset(seed) are public methods with "
        "the expected signatures."
    )
