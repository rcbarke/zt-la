"""Phase 3 Sprint 4 integration test -- Sionna PHY-driven SinrSource.

The Sprint 4 closing acceptance gate, as specified in
``DEVELOPMENT.md``::

    Smoke test: ``tests/integration/test_sionna_phy_source.py`` runs
    each PHY-driven channel for 50 slots and asserts:

      (a) shape conformance with the SYS-meets-RT tutorial reference,
      (b) reproducibility under a fixed seed (paired-run soundness),
      (c) the same harness ``step()`` consumes the new source without
          code changes.

Test design notes
-----------------
The test gates on torch / sionna.phy via the same lazy-probe
``importlib.util.find_spec`` + ``pytest.importorskip`` idiom that
``test_channels.py`` already established: a CPU-only host without
Sionna installed still passes ``pytest`` (the cases skip with a
clear reason), so the Sprint 4 acceptance gate is the
"these are installed, they pass" form.

We deliberately exercise a *small* resource grid (14 OFDM symbols x
64 subcarriers) and a *small* slot count (50) to keep wall time
under a few seconds per test on CPU. The acceptance question --
"does the new source plug into the existing harness without
breaking anything?" -- is answered the same way at 50 slots as at
500.

Why three channel families and not all eight?
``DEVELOPMENT.md`` Sprint 4 lists "AWGN, TDL-A/C/D, CDL-A/B/C/D" as
the channel matrix. We exercise (AWGN, TDL-C, CDL-A) here because
those are the three families the Phase 2 ``CHANNEL_REGISTRY`` enum
already names, and they cover the structural distinctions the
PHY-driven source must handle: AWGN (deterministic flat channel),
TDL (sum-of-sinusoids stochastic fading), CDL (clustered geometric
fading with antenna arrays). A failure in any one of those three
indicates a structural issue with the source; adding TDL-A vs
TDL-C vs TDL-D as separate test cases would only exercise different
PDPs, which the underlying ``generate_cfr`` already covers in
``tests/unit/test_channels.py``.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Lazy probe helpers -- mirror tests/unit/test_channels.py exactly so a
# minimal-install host (no torch, no sionna) skips rather than crashes
# at collection time.
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    """Return True if ``name`` is *findable* without executing its code."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _has_module("torch")
_HAVE_SIONNA_PHY = _HAVE_TORCH and _has_module("sionna.phy")


pytestmark = pytest.mark.skipif(
    not _HAVE_SIONNA_PHY,
    reason="torch/sionna.phy not installed (find_spec returned None)",
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_resource_grid():
    """A small but representative ResourceGrid for fast tests.

    14 OFDM symbols x 64 subcarriers x 30 kHz spacing keeps wall
    time well under a second per ``generate_cfr`` call while still
    covering one full slot. Mirrors the fixture in
    ``tests/unit/test_channels.py`` so behavior is comparable.
    """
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
    """The Sprint 4 acceptance gate runs each channel for 50 slots."""
    return 50


@pytest.fixture(scope="module")
def channel_configs():
    """The three channel families the Sprint 4 gate exercises.

    Returned as a list of (name, config) pairs so individual test
    cases can pytest-parametrize over them by name. Construction is
    inside a fixture so the Sionna import surfaces as a skip rather
    than a collection-time crash on minimal-install hosts.
    """
    pytest.importorskip("sionna.phy")
    from channel import AWGNConfig, CDLConfig, TDLConfig

    return [
        ("awgn", AWGNConfig(num_ut=1, num_ut_ant=1, num_bs_ant=1)),
        (
            "tdl_c",
            TDLConfig(
                model="C",
                delay_spread=100e-9,
                min_speed=3.0,
                max_speed=3.0,
                num_ut=1,
                num_ut_ant=1,
                num_bs_ant=1,
            ),
        ),
        (
            "cdl_a",
            CDLConfig(
                model="A",
                delay_spread=100e-9,
                min_speed=3.0,
                max_speed=3.0,
                num_ut=1,
                num_ut_ant=1,
                num_bs_ant=1,
            ),
        ),
    ]


# ---------------------------------------------------------------------------
# (a) Shape conformance with the SYS-meets-RT tutorial reference
# ---------------------------------------------------------------------------


def test_phy_source_shape_conforms_to_tutorial(channel_configs, small_resource_grid, num_slots):
    """The internal CFR cache must match the canonical 7-D layout.

    The SYS-meets-RT tutorial's reference shape is the 7-D layout
    documented at :data:`channel.CFR_SHAPE_DOC`. Our PHY-driven
    source consumes the CFR via :func:`generate_cfr` and reduces it
    to a 2-D ``(num_slots, num_ut)`` SINR cache, but the reduction
    is what *tightly* couples this source to the canonical layout:
    if the upstream CFR shape ever drifts, the reduction silently
    averages over the wrong axes. We assert the layout invariants
    hold by going through the public reduction one extra time and
    checking the resulting cache shape matches ``(num_slots,
    config.num_ut)`` for every channel family.
    """
    from channel import (
        PhyDrivenSinrConfig,
        SionnaPHYDrivenSinrSource,
        compute_effective_sinr_per_slot,
        generate_cfr,
    )

    for name, config in channel_configs:
        # First go through the source class -- this is the path the
        # harness will use.
        src = SionnaPHYDrivenSinrSource(
            channel_config=config,
            resource_grid=small_resource_grid,
            num_slots=num_slots,
            seed=42,
            sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0, reduction="linear_mean"),
        )
        cache = src._sinr_db_cache
        assert cache.shape == (
            num_slots,
            int(config.num_ut),
        ), f"[{name}] cache shape {cache.shape}, expected {(num_slots, int(config.num_ut))}"

        # Cross-check via the public reduction helper directly so a
        # misalignment in the source class's call surfaces as a
        # different kind of failure than a misalignment in the
        # reduction itself.
        h_freq = generate_cfr(
            config, num_slots=num_slots, resource_grid=small_resource_grid, seed=42
        )
        # generate_cfr's own validation already asserts the 7-D shape;
        # we assert the reduction lands at the 2-D cache shape.
        cache_via_helper = compute_effective_sinr_per_slot(
            h_freq, mean_snr_db=12.0, reduction="linear_mean"
        )
        assert cache_via_helper.shape == cache.shape, (
            f"[{name}] reduction helper produced a different shape "
            f"({cache_via_helper.shape}) than the source class ({cache.shape}); "
            "they must agree because the source class is just the helper plus "
            "caching."
        )
        # Sanity: every entry should be finite (no -inf, no NaN). The
        # eps_db floor in compute_effective_sinr_per_slot guards
        # against -inf when the linear mean underflows.
        assert np.isfinite(cache).all(), (
            f"[{name}] non-finite SINR in cache; this almost always means "
            "the reduction has a divide-by-zero or log of a non-positive "
            "linear value somewhere upstream."
        )


# ---------------------------------------------------------------------------
# (b) Reproducibility under a fixed seed
# ---------------------------------------------------------------------------


def test_same_seed_same_trajectory(channel_configs, small_resource_grid, num_slots):
    """Same seed -> identical SINR trajectory, slot for slot.

    This is the non-negotiable property the paired-experiment
    harness depends on: honest and attacked legs must see the same
    ``x_t`` so the only difference between traces is the attack
    injection. If two ``SionnaPHYDrivenSinrSource`` instances
    constructed with the same seed disagree, the verifier in Phase 5
    cannot learn what an "attack" looks like (the difference between
    legs would be polluted by channel divergence).

    We use ``torch.testing.assert_close`` semantics indirectly via
    a strict numpy ``array_equal`` because the cache is stored as
    float64 on CPU; bit-exactness is the right gate here.
    """
    from channel import PhyDrivenSinrConfig, SionnaPHYDrivenSinrSource

    for name, config in channel_configs:
        src_a = SionnaPHYDrivenSinrSource(
            channel_config=config,
            resource_grid=small_resource_grid,
            num_slots=num_slots,
            seed=2026,
            sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        )
        src_b = SionnaPHYDrivenSinrSource(
            channel_config=config,
            resource_grid=small_resource_grid,
            num_slots=num_slots,
            seed=2026,
            sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        )
        cache_a = src_a._sinr_db_cache
        cache_b = src_b._sinr_db_cache
        assert np.array_equal(cache_a, cache_b), (
            f"[{name}] same-seed reproducibility broken: cache_a != cache_b. "
            "This invalidates the paired-experiment property the verifier "
            "depends on; check that _seed_sionna() is being called by "
            "generate_cfr before any sampling occurs."
        )

        # Same property must hold across reset() too -- the runner
        # calls source.reset(seed) at the start of each leg.
        src_b.reset(seed=2026)
        assert np.array_equal(src_a._sinr_db_cache, src_b._sinr_db_cache), (
            f"[{name}] reset() with the same seed produced a different "
            "trajectory than __post_init__'s initial generation. "
            "_regenerate must be deterministic in seed."
        )


def test_different_seeds_differ(channel_configs, small_resource_grid, num_slots):
    """Different seeds -> different trajectories.

    AWGN is the structural exception (the channel is a flat unit-
    magnitude tensor, so the per-slot SINR is constant regardless of
    seed). For TDL/CDL we assert at least *one* slot differs between
    the two seed traces, which is a much weaker check than full
    inequality but is sufficient to catch a stuck-RNG bug.
    """
    from channel import PhyDrivenSinrConfig, SionnaPHYDrivenSinrSource

    for name, config in channel_configs:
        src_a = SionnaPHYDrivenSinrSource(
            channel_config=config,
            resource_grid=small_resource_grid,
            num_slots=num_slots,
            seed=1,
            sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        )
        src_b = SionnaPHYDrivenSinrSource(
            channel_config=config,
            resource_grid=small_resource_grid,
            num_slots=num_slots,
            seed=2,
            sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
        )
        if name == "awgn":
            # AWGN cache should be flat regardless of seed -- the
            # channel has no stochastic component. Assert that.
            assert np.allclose(src_a._sinr_db_cache, src_b._sinr_db_cache, atol=1e-6), (
                "AWGN PHY-driven cache should be seed-invariant (flat unit "
                "channel), but got different traces for seeds 1 and 2."
            )
            assert np.allclose(
                src_a._sinr_db_cache, np.full_like(src_a._sinr_db_cache, 12.0), atol=1e-6
            ), (
                "AWGN linear-mean reduction at mean_snr_db=12 should yield "
                "exactly 12 dB everywhere; got "
                f"min={src_a._sinr_db_cache.min()}, "
                f"max={src_a._sinr_db_cache.max()}."
            )
        else:
            assert not np.array_equal(src_a._sinr_db_cache, src_b._sinr_db_cache), (
                f"[{name}] seeds 1 and 2 produced bit-identical caches; "
                "this means generate_cfr is not exercising the seed argument."
            )


# ---------------------------------------------------------------------------
# (c) The harness step() consumes the new source without code changes
# ---------------------------------------------------------------------------


def test_harness_step_consumes_phy_source(small_resource_grid, num_slots):
    """End-to-end: the Sprint 5 harness ``step`` consumes the new source.

    The Sprint 4 spec mandates the new source plug into the existing
    harness without code changes downstream. We exercise that by
    constructing a single-UE TDL-C ``SionnaPHYDrivenSinrSource``,
    running ``run_offline`` (which dispatches into ``step``), and
    asserting we get back a trace with one record per slot. If the
    source's ``sinr_db(t)`` / ``reset(seed)`` contract has drifted
    relative to the analytic ``ConstantSinrSource`` /
    ``StochasticSinrSource``, the runner will raise -- the test is
    deliberately a smoke check, not a metric check.
    """
    pytest.importorskip("sionna.phy")
    pytest.importorskip("sionna.sys")

    from attacks import NullAttack
    from channel import PhyDrivenSinrConfig, SionnaPHYDrivenSinrSource, TDLConfig
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig
    from harness import (
        ATTACK_LABEL_REGISTRY,
        BASELINE_REGISTRY,
        CHANNEL_REGISTRY,
        PeriodicUrllcSchedule,
        SchedulingConfig,
        run_offline,
    )
    from link_adaptation.bler_curves import get_salad_sigmoid_params
    from link_adaptation.olla import OLLALinkAdapter

    # 1. Build the new source. tdl_c with low-mobility config.
    config = TDLConfig(
        model="C",
        delay_spread=100e-9,
        min_speed=3.0,
        max_speed=3.0,
        num_ut=1,
        num_ut_ant=1,
        num_bs_ant=1,
    )
    src = SionnaPHYDrivenSinrSource(
        channel_config=config,
        resource_grid=small_resource_grid,
        num_slots=num_slots,
        seed=7,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=12.0),
    )

    # 2. Wire honest reporter, null attack, and OLLA controller --
    #    same plumbing the Sprint 5 smoke test uses, just with a
    #    different SinrSource backing the channel. Note ``run_offline``
    #    takes the attack operator directly; it builds its own
    #    AttackInjector internally.
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=1.0, seed=11))
    controller = OLLALinkAdapter(bler_target=0.1, delta_up=1.0)
    sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

    # Reverse-lookup the integer IDs the runner expects.
    channel_id = next(k for k, v in CHANNEL_REGISTRY.items() if v == "tdl_c")
    baseline_id = next(k for k, v in BASELINE_REGISTRY.items() if v == "olla")
    attack_label_id = next(k for k, v in ATTACK_LABEL_REGISTRY.items() if v == "null")

    sched_cfg = SchedulingConfig(num_prb=51, num_prb_max=51, num_data_symbols=12)
    urllc = PeriodicUrllcSchedule(period=10)

    # 3. Run. If the runner's step() ever stops accepting our
    #    ``SinrSource`` Protocol, this raises rather than returns.
    result = run_offline(
        n_slots=num_slots,
        sinr_source=src,
        reporter=reporter,
        attack=NullAttack(),
        controller=controller,
        sigmoid_params=sigmoid,
        sched_cfg=sched_cfg,
        urllc_schedule=urllc,
        seed=42,
        channel_id=int(channel_id),
        baseline_id=int(baseline_id),
        attack_label_id=int(attack_label_id),
    )

    # 4. Smoke-check: one record per slot, no NaNs in the SINR
    #    column, mean SINR is in the right ballpark for an honest
    #    TDL-C trace at mean_snr_db=12.
    records = result.records
    assert len(records) == num_slots, (
        f"run_offline returned {len(records)} records but {num_slots} slots "
        "were requested. Either step() is being called the wrong number of "
        "times or the source's sinr_db(t) is raising on slot indices the "
        "runner expected to be valid."
    )
    sinr_true_arr = np.asarray([r.sinr_true_db for r in records], dtype=np.float64)
    assert np.isfinite(sinr_true_arr).all(), (
        "Some sinr_true_db values are non-finite. Check the eps_db floor in "
        "compute_effective_sinr_per_slot."
    )
    # Generous bound -- we are not asserting a tight SNR target,
    # only that the source isn't broken.
    mean_sinr = float(sinr_true_arr.mean())
    assert -10.0 < mean_sinr < 30.0, (
        f"Mean SINR {mean_sinr:.2f} dB is outside the [-10, 30] sanity "
        "envelope. The PHY-driven source is producing nonsense; investigate "
        "the unit-energy assumption in _per_re_sinr_lin."
    )


def test_phy_source_honors_protocol():
    """The ``SionnaPHYDrivenSinrSource`` must honor the ``SinrSource``
    Protocol structurally.

    A ``runtime_checkable`` Protocol means ``isinstance(src,
    SinrSource)`` returns True iff the object exposes the protocol's
    methods. We check that here so a future refactor that accidentally
    renames ``sinr_db`` to ``get_sinr_db`` (or similar) fails the test
    rather than silently breaking the runner's dispatch.
    """
    pytest.importorskip("sionna.phy")

    from channel import AWGNConfig, PhyDrivenSinrConfig, SionnaPHYDrivenSinrSource
    from harness import SinrSource

    pytest.importorskip("torch")
    from sionna.phy.ofdm import ResourceGrid

    rg = ResourceGrid(
        num_ofdm_symbols=14, fft_size=32, subcarrier_spacing=30e3, num_tx=1, num_streams_per_tx=1
    )
    src = SionnaPHYDrivenSinrSource(
        channel_config=AWGNConfig(num_ut=1),
        resource_grid=rg,
        num_slots=5,
        seed=0,
        sinr_config=PhyDrivenSinrConfig(mean_snr_db=8.0),
    )
    assert isinstance(src, SinrSource), (
        "SionnaPHYDrivenSinrSource does not satisfy the SinrSource Protocol. "
        "Check that sinr_db(t) and reset(seed) are public methods with the "
        "expected signatures."
    )
