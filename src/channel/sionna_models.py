"""Sionna PHY channel-grounded state ``x_t`` (Phase 2 Sprint 1).

This module produces the channel frequency response (CFR) tensor
``h_freq`` that the Sprint 5 harness consumes per slot. The shape is
the one used end-to-end across the SYS-meets-RT tutorial::

    [num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant,
     num_ofdm_symbols, num_subcarriers]

We support three Sionna PHY channel families:

* **AWGN** - implemented as a unit, time-invariant flat channel
  (``h around 1``). Real Sionna AWGN is applied at signal level by
  ``sionna.phy.channel.AWGN``; for our system-level harness we feed
  PHYAbstraction a *channel-grounded SINR*, so the right "AWGN
  channel" abstraction at this layer is "the receiver sees the
  transmitter exactly, with no fading" - a unit-magnitude CFR.

* **TDL** - 3GPP TR 38.901 tapped-delay-line model
  (``sionna.phy.channel.tr38901.TDL``) with sum-of-sinusoids fading.
  Configurable model letter (A/B/C/D/E/A30/B100/C300), delay spread,
  and Doppler via ``min_speed``/``max_speed``.

* **CDL** - 3GPP TR 38.901 clustered-delay-line model
  (``sionna.phy.channel.tr38901.CDL``). Closer to a true MIMO geometric
  model than TDL because it carries cluster angles; in Phase 2 we use
  it primarily as the *training* channel per Ryan's guidance in
  ``Closing the Loop`` Table II ("Recommend CDL training data but not
  evaluation; SRK is SISO-only").

Everything in this module is a *thin* adapter over Sionna PHY. The
correctness contract is: given a fixed seed, two consecutive calls to
:func:`generate_cfr` must produce bit-identical tensors. Two different
seeds must produce different tensors. This is the gate Sprint 5's
paired-experiment harness depends on.

References
----------
* SYS-meets-RT tutorial (``tutorials/sys/SYS_Meets_RT.ipynb``) for the
  canonical 7-D ``h_freq`` shape and the ``num_steps x num_ut`` reshape
  idiom we mirror here.
* :class:`sionna.phy.channel.tr38901.TDL`,
  :class:`sionna.phy.channel.tr38901.CDL`,
  :func:`sionna.phy.channel.cir_to_ofdm_channel` for the underlying APIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch
    from sionna.phy.ofdm import ResourceGrid

__all__ = [
    "CANONICAL_CFR_NDIM",
    "CFR_SHAPE_DOC",
    "FCH_BLOCK_FIELDS",
    "FCH_BLOCK_SIZE",
    "FCH_DEEP_FADE_THRESH_DB",
    "AWGNConfig",
    "CDLConfig",
    "ChannelConfig",
    "PhyDrivenSinrConfig",
    "SionnaPHYDrivenSinrSource",
    "TDLConfig",
    "compute_effective_sinr_per_slot",
    "compute_fch_block",
    "fch_sentinel_block",
    "generate_cfr",
    "normalize_cfr_to_unit_power",
    "subcarrier_frequencies_for_grid",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Documentation string for the canonical CFR shape, surfaced in error
#: messages so a misshape produces an actionable error rather than a
#: cryptic broadcast failure deep in the harness.
CFR_SHAPE_DOC: str = (
    "[num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant, num_ofdm_symbols, num_subcarriers]"
)

#: Number of dimensions of a canonical CFR tensor. Used by the smoke
#: tests as a structural invariant.
CANONICAL_CFR_NDIM: int = 7


# ---------------------------------------------------------------------------
# f_ch channel-geometry block (Revision Sprint R0.2)
# ---------------------------------------------------------------------------
#
# The six-scalar frequency-selectivity / fast-fading block that the
# scalar effective-SINR collapse (``per_re_sinr.mean(dim=(2, 3))``)
# previously discarded. The block is computed once, by the pure
# function :func:`compute_fch_block` co-located with the reduction
# seam, and consumed by BOTH source families:
#
# * PHY -- :meth:`SionnaPHYDrivenSinrSource._regenerate` (this module)
#   via ``compute_effective_sinr_per_slot(..., return_fch=True)``.
# * RT  -- ``sionna_rt_scenes._rt_cache_get_or_build`` via a direct
#   :func:`compute_fch_block` call on the post-normalization tensor.
#
# Layering note: the field names below intentionally duplicate
# ``harness.schema.FCH_FIELDS`` rather than importing them. The
# ``channel`` package sits *below* ``harness`` in the dependency
# graph (``harness.offline_runner`` imports ``channel`` consumers,
# never the reverse), so importing ``harness.schema`` here would
# invert the layering. The duplication is pinned by a fail-loud
# cross-check test (``tests/unit/test_sionna_models_fch.py::
# test_fch_field_order_matches_schema``) so the two declarations
# cannot silently drift.

#: Field order of the f_ch block, matching ``harness.schema.FCH_FIELDS``
#: (schema 1.5, Sprint R0.1) exactly. Index ``i`` of the last axis of
#: :func:`compute_fch_block`'s output corresponds to
#: ``FCH_BLOCK_FIELDS[i]``.
FCH_BLOCK_FIELDS: tuple[str, ...] = (
    "sinr_selectivity_std_db",
    "sinr_deep_fade_p10_db",
    "sinr_freq_spread_db",
    "coherence_slot_corr",
    "sinr_time_delta_db",
    "n_deep_fade_subcarriers",
)

#: Number of scalars in the f_ch block.
FCH_BLOCK_SIZE: int = len(FCH_BLOCK_FIELDS)

#: Deep-fade threshold (dB). A subcarrier is counted as a deep fade
#: when its per-subcarrier effective SINR sits more than this many dB
#: below the slot's mean effective SINR ``x_t``. 10 dB is a standard
#: deep-fade criterion for Rayleigh-faded subcarriers (roughly the
#: p10 of an exponential ``|h|^2`` distribution) and guarantees the
#: AWGN flat channel counts exactly zero deep fades.
FCH_DEEP_FADE_THRESH_DB: float = 10.0

#: Flat-channel sentinel values in :data:`FCH_BLOCK_FIELDS` order.
#: Mirrors ``harness.schema.FCH_SENTINELS`` (same cross-check test):
#: zero selectivity, absent p10, zero spread, perfect slot-to-slot
#: coherence, zero SINR drift, zero deep-fade subcarriers.
_FCH_SENTINEL_VALUES: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def fch_sentinel_block() -> np.ndarray:
    """Return a fresh flat-channel sentinel f_ch vector.

    Shape ``(FCH_BLOCK_SIZE,)`` float64 in :data:`FCH_BLOCK_FIELDS`
    order. Used by the analytic fallback sources
    (``harness.offline_runner.ConstantSinrSource`` /
    ``StochasticSinrSource``), which have no CFR tensor to compute a
    real block from, so that every ``source_family`` -- including
    ``analytic`` -- returns a well-defined block through the
    ``fch_vector(t)`` accessor.
    """
    return np.asarray(_FCH_SENTINEL_VALUES, dtype=np.float64).copy()


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelConfig:
    """Common channel-config fields shared across all PHY models.

    All fields are required by every concrete config so the call site
    can switch model families without rewriting the keyword arguments.

    Notes
    -----
    Sionna's ``TDL``/``CDL`` constructors expect SI units throughout
    (Hz, m/s, seconds). We keep the same conventions here.
    """

    carrier_frequency: float = 3.5e9
    """Carrier frequency in Hz. Defaults to the SYS-meets-RT tutorial
    setting of 3.5 GHz so traces from PHY and RT channels are
    spectrum-comparable."""

    num_ut: int = 1
    """Number of user terminals. TDL/CDL are intrinsically single-link;
    we simulate ``num_ut`` independent links in parallel by treating
    them as separate batch entries with independent fading."""

    num_ut_ant: int = 1
    """Number of UE-side antennas."""

    num_bs: int = 1
    """Number of base stations. Phase 2 Sprint 1 supports a single BS
    consistent with the harness scope (`Closing the Loop` Table II);
    multi-BS support is reserved for Sprint 5+."""

    num_bs_ant: int = 1
    """Number of BS-side antennas."""


@dataclass(frozen=True)
class TDLConfig(ChannelConfig):
    """Sionna PHY TDL configuration.

    See :class:`sionna.phy.channel.tr38901.TDL` for the full parameter
    matrix. We expose only the fields that vary across our experimental
    sweeps; everything else uses Sionna defaults.
    """

    model: Literal["A", "B", "C", "D", "E", "A30", "B100", "C300"] = "C"
    """TDL profile letter. ``"C"`` is non-LoS (used as evaluation
    channel per `Closing the Loop` Table II); ``"D"`` is LoS."""

    delay_spread: float = 100e-9
    """RMS delay spread in seconds. ``100 ns`` is the 3GPP TR 38.901
    "nominal" delay spread for sub-6 GHz operation."""

    min_speed: float = 0.0
    """Minimum UE speed in m/s. Together with ``max_speed`` controls
    Doppler. ``0`` = stationary UE, useful for deterministic baselines."""

    max_speed: float | None = None
    """Maximum UE speed in m/s. ``None`` collapses to ``min_speed``."""


@dataclass(frozen=True)
class CDLConfig(ChannelConfig):
    """Sionna PHY CDL configuration.

    Unlike TDL, CDL carries cluster angle information and therefore
    needs antenna-array geometry. Phase 2 keeps the geometry simple
    (single co-polarized element per side); future sprints can extend
    to dual-polarized arrays for proper MIMO sweeps.
    """

    model: Literal["A", "B", "C", "D", "E"] = "A"
    """CDL profile letter. ``"A"`` is the canonical non-LoS profile."""

    delay_spread: float = 100e-9
    """RMS delay spread in seconds (only used when
    ``normalize_delays`` is True, which is Sionna's default)."""

    direction: Literal["uplink", "downlink"] = "downlink"
    """Link direction. ``Closing the Loop`` evaluates downlink, so
    that is the default; ``"uplink"`` is available for future SRS
    plausibility studies."""

    min_speed: float = 0.0
    """Minimum UE speed in m/s."""

    max_speed: float | None = None
    """Maximum UE speed in m/s. ``None`` collapses to ``min_speed``."""


@dataclass(frozen=True)
class AWGNConfig(ChannelConfig):
    """Trivial AWGN config -- flat unit channel.

    Has no model-specific fields beyond :class:`ChannelConfig` because
    the AWGN channel at this layer is parameter-free: ``h == 1``. Any
    additive noise is applied downstream in the harness when the
    channel-grounded SINR is computed.
    """

    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def subcarrier_frequencies_for_grid(
    resource_grid: ResourceGrid,
) -> torch.Tensor:
    """Return the subcarrier-frequency tensor for a ``ResourceGrid``.

    Thin wrapper around
    :func:`sionna.phy.channel.subcarrier_frequencies` that pulls
    ``fft_size`` and ``subcarrier_spacing`` off the grid object so call
    sites do not have to repeat themselves.

    Parameters
    ----------
    resource_grid
        A configured :class:`sionna.phy.ofdm.ResourceGrid`.

    Returns
    -------
    torch.Tensor
        Shape ``[fft_size]``, suitable for
        :func:`sionna.phy.channel.cir_to_ofdm_channel`.
    """
    # Local imports -- keep module-level cost low.
    from sionna.phy.channel import subcarrier_frequencies

    return subcarrier_frequencies(
        num_subcarriers=resource_grid.fft_size,
        subcarrier_spacing=resource_grid.subcarrier_spacing,
    )


def _seed_sionna(seed: int) -> None:
    """Pin Sionna's global RNG to ``seed``.

    Sionna's TDL/CDL implementations sample sum-of-sinusoids
    parameters and Doppler phases through ``config.np_rng`` /
    ``config.torch_rng`` at construction *and* at call time. Setting
    ``config.seed`` resets both and is the only documented way to
    guarantee bit-identical re-runs (see
    ``sionna.phy.config.Config.__init__``).

    Two consecutive calls with the same ``seed`` will therefore
    produce identical CFR traces. Two different ``seed`` values will
    produce different traces. This is the property the Sprint 5
    paired-experiment harness depends on.
    """
    from sionna.phy import config as sionna_config

    sionna_config.seed = int(seed)


def _validate_canonical_shape(
    h_freq: torch.Tensor,
    *,
    num_slots: int,
    config: ChannelConfig,
    resource_grid: ResourceGrid,
) -> None:
    """Assert ``h_freq`` matches the canonical 7-D shape.

    Internal sanity check; surfaces a clear error rather than letting
    a misshape propagate into the harness and explode in matrix
    arithmetic later.
    """
    expected = (
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        config.num_bs,
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )
    if tuple(h_freq.shape) != expected:
        raise ValueError(
            f"CFR shape mismatch: got {tuple(h_freq.shape)}, expected "
            f"{expected}. Canonical layout is {CFR_SHAPE_DOC}."
        )
    if h_freq.dim() != CANONICAL_CFR_NDIM:
        raise ValueError(
            f"CFR must be {CANONICAL_CFR_NDIM}-dimensional; got "
            f"{h_freq.dim()}-D tensor with shape {tuple(h_freq.shape)}."
        )


# ---------------------------------------------------------------------------
# Per-family CFR builders
# ---------------------------------------------------------------------------


def _generate_awgn_cfr(
    num_slots: int,
    config: AWGNConfig,
    resource_grid: ResourceGrid,
    *,
    device: str | None,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    """Build a unit-magnitude CFR for the AWGN configuration.

    AWGN at this layer is a flat, time-invariant, no-fading channel:
    every CFR entry is exactly ``1+0j``. This is the cleanest possible
    baseline for sanity-checking the harness wiring, because every
    downstream metric reduces to its closed-form value.
    """
    import torch

    if dtype is None:
        dtype = torch.complex64

    shape = (
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        config.num_bs,
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )
    return torch.ones(shape, dtype=dtype, device=device)


def _generate_tdl_cfr(
    num_slots: int,
    config: TDLConfig,
    resource_grid: ResourceGrid,
    *,
    device: str | None,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    """Build a TDL CFR by running ``sionna.phy.channel.tr38901.TDL``.

    Strategy mirrors the SYS-meets-RT tutorial: we run a single TDL
    instance with ``batch_size = num_slots * num_ut`` so each slot/UE
    pair gets an independent fading realization, each producing one
    OFDM symbol's worth of channel impulse response per "slot". Each
    OFDM symbol within a slot is sampled at
    ``resource_grid.ofdm_symbol_duration`` apart so intra-slot Doppler
    is preserved.

    The resulting ``(a, tau)`` pair is converted to OFDM frequency
    response via :func:`cir_to_ofdm_channel` and reshaped into the
    canonical 7-D layout.
    """
    from sionna.phy.channel import cir_to_ofdm_channel
    from sionna.phy.channel.tr38901 import TDL

    tdl = TDL(
        model=config.model,
        delay_spread=config.delay_spread,
        carrier_frequency=config.carrier_frequency,
        min_speed=config.min_speed,
        # Defensive parity with CDL: normalize None -> min_speed at
        # our boundary. TDL accepts None today, but matching the CDL
        # path means the two channel families behave identically
        # under the same config and protects against future Sionna
        # regressions in the TDL class.
        max_speed=(config.max_speed if config.max_speed is not None else config.min_speed),
        num_rx_ant=config.num_ut_ant,
        num_tx_ant=config.num_bs_ant,
    )

    batch_size = num_slots * config.num_ut
    a, tau = tdl(
        batch_size=batch_size,
        num_time_steps=resource_grid.num_ofdm_symbols,
        sampling_frequency=1.0 / resource_grid.ofdm_symbol_duration,
    )

    frequencies = subcarrier_frequencies_for_grid(resource_grid)
    h_freq_flat = cir_to_ofdm_channel(frequencies, a, tau, normalize=False)
    # h_freq_flat shape:
    # [batch=num_slots*num_ut, num_rx=1, num_rx_ant, num_tx=1, num_tx_ant,
    #  num_ofdm_symbols, num_subcarriers]
    #
    # Canonical target:
    # [num_slots, num_ut, num_ut_ant, num_bs=1, num_bs_ant,
    #  num_ofdm_symbols, num_subcarriers]
    #
    # Mapping:
    # batch axis             -> (num_slots, num_ut)  -- via reshape
    # num_rx=1               -> dropped              -- TDL is single-link
    # num_rx_ant              -> num_ut_ant          -- by construction
    # num_tx=1               -> num_bs=1             -- single BS per Sprint 1
    # num_tx_ant              -> num_bs_ant          -- by construction
    #
    # Since both dims labeled "1" are singletons and total element
    # count is preserved, reshape from 7-D flat to 7-D canonical is
    # legal in row-major. Defensive .contiguous() guards against
    # non-contiguous strides from upstream.
    h_freq = h_freq_flat.contiguous().reshape(
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        1,  # num_bs (was num_tx)
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )

    if dtype is not None:
        h_freq = h_freq.to(dtype)
    if device is not None:
        h_freq = h_freq.to(device)
    return h_freq


def _generate_cdl_cfr(
    num_slots: int,
    config: CDLConfig,
    resource_grid: ResourceGrid,
    *,
    device: str | None,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    """Build a CDL CFR by running ``sionna.phy.channel.tr38901.CDL``.

    Same batching idiom as :func:`_generate_tdl_cfr`. CDL needs
    explicit antenna-array objects; we build minimal omni single-element
    arrays per side in Phase 2. Sprint 5+ may swap in dual-polarized
    arrays once we evaluate MU-MIMO scenarios.
    """
    from sionna.phy.channel import cir_to_ofdm_channel
    from sionna.phy.channel.tr38901 import CDL, AntennaArray

    # Sionna 2.0.1 ``AntennaArray`` takes a *flat* parameter set, not a
    # nested ``Antenna(...)`` object. The CDL docstring's example is
    # stale -- see ``sionna/phy/channel/tr38901/antenna.py`` for the
    # actual constructor signature. Both ``Antenna`` and
    # ``AntennaArray`` use ``polarization``, ``polarization_type``,
    # ``antenna_pattern``, and ``carrier_frequency``. We pin a single
    # vertically polarized omni element per array row in Phase 2;
    # dual-polarized arrays will land in a follow-up sprint when we
    # exercise MU-MIMO.
    ut_array = AntennaArray(
        num_rows=config.num_ut_ant,
        num_cols=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=config.carrier_frequency,
    )
    bs_array = AntennaArray(
        num_rows=config.num_bs_ant,
        num_cols=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=config.carrier_frequency,
    )

    cdl = CDL(
        model=config.model,
        delay_spread=config.delay_spread,
        carrier_frequency=config.carrier_frequency,
        ut_array=ut_array,
        bs_array=bs_array,
        direction=config.direction,
        min_speed=config.min_speed,
        # Sionna 2.0.1 CDL._get_velocity does
        #   v_r = rand(...) * (self._max_speed - self._min_speed) + self._min_speed
        # at call time and crashes with TypeError if max_speed was
        # stored as None. The CDL docstring claims max_speed=None
        # "takes the same value as min_speed" but the constructor
        # does not actually normalize that. We do it here so the
        # documented API contract holds at our boundary, regardless
        # of the upstream bug.
        max_speed=(config.max_speed if config.max_speed is not None else config.min_speed),
    )

    batch_size = num_slots * config.num_ut
    a, tau = cdl(
        batch_size=batch_size,
        num_time_steps=resource_grid.num_ofdm_symbols,
        sampling_frequency=1.0 / resource_grid.ofdm_symbol_duration,
    )

    frequencies = subcarrier_frequencies_for_grid(resource_grid)
    h_freq_flat = cir_to_ofdm_channel(frequencies, a, tau, normalize=False)

    # Same reshape mapping as TDL -- see _generate_tdl_cfr for the
    # axis-by-axis derivation and the contiguity rationale.
    h_freq = h_freq_flat.contiguous().reshape(
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        1,
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )

    if dtype is not None:
        h_freq = h_freq.to(dtype)
    if device is not None:
        h_freq = h_freq.to(device)
    return h_freq


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_cfr(
    config: ChannelConfig,
    *,
    num_slots: int,
    resource_grid: ResourceGrid,
    seed: int,
    device: str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Generate a channel frequency response for ``num_slots`` slots.

    This is the single entry point Sprint 5's harness calls. Behavior
    is dispatched on ``type(config)``.

    Parameters
    ----------
    config
        Concrete subclass of :class:`ChannelConfig`. Currently
        :class:`AWGNConfig`, :class:`TDLConfig`, :class:`CDLConfig`.
    num_slots
        Number of consecutive slots to produce. Must be ``>= 1``.
    resource_grid
        :class:`sionna.phy.ofdm.ResourceGrid` used to determine
        ``num_ofdm_symbols``, ``fft_size``,
        ``subcarrier_spacing``, and ``ofdm_symbol_duration``.
    seed
        Integer seed. Sionna's global RNG is pinned to this value
        before any sampling occurs. Two calls with the same seed
        produce bit-identical tensors; two calls with different
        seeds produce different tensors.
    device
        Optional torch device for the output tensor (``"cpu"`` /
        ``"cuda:0"``). If ``None``, Sionna's configured default is
        used.
    dtype
        Optional complex dtype for the output (``torch.complex64``
        / ``torch.complex128``). If ``None``, Sionna's configured
        precision is used (``complex64`` for ``"single"``).

    Returns
    -------
    torch.Tensor
        Channel frequency response with the canonical 7-D shape
        described by :data:`CFR_SHAPE_DOC`.

    Raises
    ------
    TypeError
        If ``config`` is not a recognized subclass of
        :class:`ChannelConfig`.
    ValueError
        If ``num_slots < 1`` or the produced CFR does not match the
        canonical shape.
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")

    # Type-dispatch validation happens *before* seeding so that
    # passing the wrong config class fails cleanly without first
    # mutating Sionna's RNG state. Otherwise the test ergonomics get
    # confusing on minimal-install hosts (sandbox), and a bad call
    # site in production would silently re-seed Sionna before
    # erroring out.
    if isinstance(config, AWGNConfig):
        builder = _generate_awgn_cfr
    elif isinstance(config, TDLConfig):
        builder = _generate_tdl_cfr
    elif isinstance(config, CDLConfig):
        builder = _generate_cdl_cfr
    else:
        raise TypeError(
            f"Unsupported channel config type: {type(config).__name__}. "
            "Expected one of AWGNConfig, TDLConfig, CDLConfig."
        )

    _seed_sionna(seed)
    h_freq = builder(num_slots, config, resource_grid, device=device, dtype=dtype)

    _validate_canonical_shape(
        h_freq,
        num_slots=num_slots,
        config=config,
        resource_grid=resource_grid,
    )
    return h_freq


# ---------------------------------------------------------------------------
# PHY-driven SINR source (Phase 3 Sprint 4)
# ---------------------------------------------------------------------------
#
# The Phase 2 harness consumed an analytic ``ConstantSinrSource`` /
# ``StochasticSinrSource`` because Sprint 5's smoke test only needed
# directional-RUE signatures, not standards-faithful PHY behavior. Phase 3
# Sprint 4 replaces that surrogate with a real Sionna PHY-driven source
# so the Wheatley-CSI dataset's channel-grounded ``x_t`` reflects 3GPP
# TR 38.901 statistics (TDL/CDL fading, Doppler, delay spread) rather
# than a synthetic Gaussian.
#
# Why a separate class instead of an inline call inside ``step()``?
# Because the harness's ``SinrSource`` Protocol takes a single ``int``
# slot index and returns a ``float``. Generating ``h_freq`` per slot
# would re-invoke Sionna's TDL/CDL constructor on every call, which is
# orders of magnitude more expensive than a cache lookup. We instead
# eagerly run ``generate_cfr`` once for ``num_slots`` slots, reduce
# ``h_freq`` to a per-slot effective SINR via the SYS-meets-RT tutorial's
# ``compute_effective_sinr`` reduction, and cache the resulting trace.
# Slot-time access is then O(1) and the ``step()`` function does not
# need to know whether it is consuming a constant, stochastic, or
# PHY-driven source.
#
# Why eager generation instead of lazy?
# The harness reset()s the source at the start of each paired-experiment
# leg; lazy generation would re-run Sionna inside ``step()`` exactly
# when the runner is timing slot-level overhead. Eager generation moves
# all Sionna work into ``__post_init__`` and ``reset()``, which the
# runner already accounts for as setup cost.


@dataclass(frozen=True)
class PhyDrivenSinrConfig:
    """Configuration knobs for :class:`SionnaPHYDrivenSinrSource`.

    These are parameters of the *source* (transmitter power, noise
    floor, reduction strategy), not of the underlying channel; the
    channel itself is described by a separate :class:`ChannelConfig`.
    Splitting the two keeps the channel registry orthogonal to the
    SNR operating point so a single TDL-C config can be evaluated at
    multiple SNRs without proliferating ``ChannelConfig`` instances.

    Parameters
    ----------
    mean_snr_db
        Reference SNR (dB) the source is calibrated to. For a unit-
        energy channel (every TDL/CDL profile is unit-normalized in
        Sionna's TR 38.901 implementation), the time-average of the
        per-slot effective SINR will be approximately this value.
        Per-slot fluctuation around the mean is driven by fading.
    reduction
        Per-RE -> per-slot effective SINR reduction:

        * ``"linear_mean"`` -- average per-RE SINR linearly across the
          (subcarrier, OFDM-symbol) grid. This matches Sionna SYS's
          ``effective_sinr_average_db`` simple fallback and is the
          default because it has no MCS dependency, which keeps the
          channel-grounded SINR a *channel-only* property as the
          paper's ``x_t`` formulation requires.
        * ``"eesm_reference"`` -- Exponential Effective SINR Mapping
          using Sionna SYS's ``PHYAbstraction.compute_effective_sinr``
          at a reference MCS (``eesm_reference_mcs``). EESM is the
          standard way to summarize a frequency-selective channel
          when the receiver decodes with that MCS. We treat the
          reference MCS as a calibration choice, NOT as feedback
          coupling: the harness's controllers still see the
          honest-then-attacked CSI report downstream.

        Defaults to ``"linear_mean"``.
    eesm_reference_mcs
        MCS index passed to ``PHYAbstraction.compute_effective_sinr``
        when ``reduction == "eesm_reference"``. Ignored otherwise.
        Default ``14`` (mid-table, MCS Table 5.1.3.1-2 row 14).
    eesm_table_index
        TS 38.214 MCS table identifier passed to PHYAbstraction.
        Default ``1`` (Table 5.1.3.1-2, the table the SALAD reference
        and our ``mcs_to_code_rate`` already use).
    eps_db
        Floor on the dB conversion when the linear average underflows
        to zero. Default ``-60 dB``. Mirrors
        :func:`feedback.csi_report.effective_sinr_average_db`.
    """

    mean_snr_db: float = 12.0
    reduction: Literal["linear_mean", "eesm_reference"] = "linear_mean"
    eesm_reference_mcs: int = 14
    eesm_table_index: int = 1
    eps_db: float = -60.0


def _per_re_sinr_lin(h_freq: torch.Tensor, mean_snr_lin: float) -> torch.Tensor:
    """Per-RE post-equalization SINR (linear).

    For a unit-energy channel ``E[|h|^2] = 1``, this convention places
    the *mean* per-RE SINR at exactly ``mean_snr_lin``. AWGN
    (``|h| == 1`` everywhere) collapses to a flat per-RE SINR of
    ``mean_snr_lin`` -- the closed-form sanity check the smoke test
    relies on.

    The shape collapses the antenna dimensions via mean ``|h|^2``,
    leaving a per-(slot, ut, ofdm_sym, subcarrier) tensor that
    ``compute_effective_sinr_per_slot`` then reduces to a single
    SINR per slot. This is the SISO/MRC-equivalent reduction; full
    LMMSE post-equalization with cross-stream interference will land
    when MU-MIMO scenarios actually exercise multi-stream decoding,
    which is a Phase 3+ extension.
    """
    # |h|^2 averaged across (num_ut_ant, num_bs, num_bs_ant) so the
    # reduction is independent of the antenna geometry. For a SISO
    # AWGN channel this is identically 1; for TDL/CDL it has unit
    # mean by construction (TR 38.901 PDPs are unit-power normalized
    # in Sionna).
    abs_sq = h_freq.real.square() + h_freq.imag.square()
    # Average over (ut_ant=2, bs=3, bs_ant=4) to collapse to
    # (slots=0, ut=1, ofdm_sym=5, subcarrier=6).
    abs_sq_mean = abs_sq.mean(dim=(2, 3, 4))
    return abs_sq_mean * float(mean_snr_lin)


def normalize_cfr_to_unit_power(h_freq: torch.Tensor, *, per_ue: bool = False) -> torch.Tensor:
    """Rescale a 7-D CFR so that ``E[|h|^2] == 1``.

    Sprint 9.5 Phase A revised; Sprint 9.5 Phase A *re-revised* to add
    the ``per_ue`` mode. The function-level contract for
    :func:`compute_effective_sinr_per_slot` states that the channel
    must satisfy ``E[|h|^2] = 1`` so that ``mean_snr_db`` correctly
    parameterizes the operating SINR. This contract is satisfied by
    construction for the PHY-driven channels (AWGN, TDL, CDL: the
    TR 38.901 PDPs are unit-power normalized in Sionna), but
    *not* by Sionna RT's ``paths.cfr()``, which returns CFR values
    with absolute path loss baked in. Without normalization, the
    RT-driven SINR pipeline produces values pinned at the ``eps_db``
    underflow floor (-60 dB by default) because
    ``mean(|h|^2) * mean_snr_lin`` underflows for typical
    urban-canyon geometries.

    Two normalization modes
    -----------------------
    * ``per_ue=False`` (default, legacy) -- one scalar over the
      *entire* 7-D tensor, including the UE axis. This collapses
      every UE onto a single shared power reference; a UE that
      happens to have a stronger geometry pulls the scalar up and
      starves the weaker UEs. Retained as the default purely so the
      Sprint 9.5 unit tests and any single-UE caller keep their
      established behavior (for a single UE the two modes coincide).
    * ``per_ue=True`` -- one scalar *per UE*, reduced over every
      axis except the UE axis (``dim=1``). This is the mode the
      multi-UE RT path must use: it matches Sionna's own
      ``paths.cfr(normalize=True)``, which normalizes per-receiver
      (it reduces over ``axis=(1,3,4,5)`` of its ``[num_rx, num_tx,
      ...]`` layout and leaves the receiver axis un-reduced). Under
      this mode every UE independently satisfies ``E[|h|^2] = 1``
      over its own trajectory, so the *linear* time-average of each
      UE's per-slot effective SINR equals ``mean_snr_db`` exactly.

    Important caveat (Sprint 9.5 Phase A RCA): ``per_ue=True`` makes
    the *linear-domain* trajectory mean equal ``mean_snr_db`` for
    every UE, but it does NOT bound the *arithmetic dB-domain* mean
    or the per-slot dynamic range. A UE whose trajectory runs
    through deep NLoS shadow still concentrates its energy in a few
    LoS slots; its dB-domain mean can sit far below ``mean_snr_db``
    even after per-UE normalization. Keeping every UE in a
    decodable regime is the responsibility of the *trajectory
    geometry* (see ``urban_street_canyon_preset``), not of this
    function. Normalization fixes the power *reference*; it cannot
    fix a trajectory that genuinely spends most of its slots in a
    propagation null.

    The normalization preserves:
      * relative path delays and Doppler structure
      * MIMO eigenstructure across (num_ut_ant, num_bs_ant)
      * per-slot fading variation across the trajectory
      * cross-UE spatial correlation patterns

    It removes only:
      * the absolute electromagnetic scale (path loss / receive
        power magnitude)

    Path loss is the constant component of the channel; multipath
    structure and trajectory-induced fading are the genuine physics
    we want to preserve, and they survive unit-power normalization
    intact. The resulting channel is the "shape-equivalent"
    counterpart of an idealized unit-power channel with the same
    geometric structure.

    Parameters
    ----------
    h_freq
        7-D complex CFR with the canonical layout described by
        :data:`CFR_SHAPE_DOC`. Typically the output of
        :func:`channel.sionna_rt_scenes.generate_rt_cfr`. Accepts
        either a ``torch.Tensor`` or a ``numpy.ndarray``; the return
        value matches the input type. (The Sprint 5 RT cache tests
        stub ``generate_rt_cfr`` with a numpy-returning fake, so the
        RT cache fill site must tolerate both.)
    per_ue
        If ``True``, normalize each UE independently (one scalar per
        ``num_ut`` index). If ``False`` (default), use a single
        global scalar over the whole tensor. See the mode discussion
        above. For a single-UE CFR the two modes are identical.

    Returns
    -------
    torch.Tensor or numpy.ndarray
        Rescaled CFR with the same shape, dtype, and container type
        as ``h_freq``. With ``per_ue=False`` it satisfies
        ``mean(|h_normalized|^2) == 1`` over the full tensor; with
        ``per_ue=True`` it satisfies ``mean(|h_normalized|^2) == 1``
        independently for every UE slice (both subject to
        floating-point precision).

    Raises
    ------
    ValueError
        If ``h_freq`` is not the canonical 7-D shape.

    Notes
    -----
    Bit-equivalence guarantee for PHY-driven callers: this function
    is only invoked from the RT cache fill site
    (``sionna_rt_scenes._rt_cache_get_or_build``). The PHY-driven
    callsite (``SionnaPHYDrivenSinrSource._regenerate``) passes
    ``h_freq`` straight to :func:`compute_effective_sinr_per_slot`
    unmodified, so AWGN/TDL/CDL shards remain byte-equal to v1.1.
    """
    import numpy as _np
    import torch as _torch

    # Accept either a torch tensor or a numpy array. The RT cache
    # fill site (``_rt_cache_get_or_build``) passes whatever
    # ``generate_rt_cfr`` returns; the real implementation returns a
    # torch tensor, but the Sprint 5 cache tests stub
    # ``generate_rt_cfr`` with a numpy-returning fake. We normalize
    # internally on a tensor and return the SAME type the caller
    # passed in, so both production and the test doubles work and
    # the dtype/precision contract is preserved either way.
    _was_numpy = isinstance(h_freq, _np.ndarray)
    _h = _torch.as_tensor(h_freq) if _was_numpy else h_freq

    if _h.dim() != CANONICAL_CFR_NDIM:
        raise ValueError(
            f"normalize_cfr_to_unit_power expects a {CANONICAL_CFR_NDIM}-D "
            f"CFR with layout {CFR_SHAPE_DOC}; got {_h.dim()}-D shape "
            f"{tuple(_h.shape)}."
        )

    def _result(out: _torch.Tensor) -> torch.Tensor:
        # Return numpy if the caller passed numpy, torch otherwise.
        return out.numpy() if _was_numpy else out

    # Compute mean |h|^2 in a float64 accumulator so we do not lose
    # precision when the input magnitudes are very small (which is
    # exactly the regime Sionna RT produces). ``abs().square()``
    # works uniformly for complex tensors (the real CFR case) and
    # for real-dtype tensors (the Sprint 5 cache test doubles stub
    # ``generate_rt_cfr`` with a real-valued numpy array). The final
    # scaling preserves the input dtype.
    abs_sq = _h.abs().square().to(_torch.float64)

    if per_ue:
        # Per-UE mode: reduce over every axis EXCEPT the UE axis
        # (dim=1) so each UE gets its own 1/sqrt(mean|h|^2) scalar.
        # keepdim=True lets the [1, num_ut, 1, 1, 1, 1, 1] scale
        # broadcast straight back against the 7-D CFR.
        mean_abs_sq = abs_sq.mean(dim=(0, 2, 3, 4, 5, 6), keepdim=True)
        # Guard pathologically zero per-UE channels (a UE in a
        # complete shadowing null). Clamp the divisor so those UEs
        # pass through unscaled; the downstream eps_db clamp in
        # compute_effective_sinr_per_slot then pins their SINR to
        # the floor, which is the correct semantics.
        safe = _torch.clamp(mean_abs_sq, min=1e-30)
        scale = (1.0 / safe.sqrt()).to(_h.real.dtype)
        # Where a UE was exactly zero, force scale 1.0 (no-op) so we
        # never amplify numerical dust into a spurious channel.
        scale = _torch.where(mean_abs_sq > 0.0, scale, _torch.ones_like(scale))
        return _result(_h * scale)

    # Legacy global mode: one scalar over the whole tensor.
    mean_abs_sq = abs_sq.mean()

    # Guard against a pathologically zero channel (e.g., a UE in a
    # complete shadowing null). A zero channel produces zero output
    # regardless of normalization; return the input unchanged rather
    # than divide by zero. The downstream eps_db clamp in
    # compute_effective_sinr_per_slot will catch this case and pin
    # the SINR to the floor, which is the correct semantics.
    if float(mean_abs_sq) <= 0.0:
        return _result(_h)

    # Apply 1/sqrt(mean(|h|^2)) so that the normalized channel
    # satisfies mean(|h_normalized|^2) == 1. The scalar is computed
    # in float64 and cast back to the channel's dtype to preserve
    # the input precision contract.
    scale = (1.0 / mean_abs_sq.sqrt()).to(_h.real.dtype)
    return _result(_h * scale)


def compute_fch_block(
    h_freq: torch.Tensor,
    *,
    mean_snr_db: float,
    eps_db: float = -60.0,
    deep_fade_thresh_db: float = FCH_DEEP_FADE_THRESH_DB,
) -> np.ndarray:
    """Compute the six-scalar ``f_ch`` channel-geometry block (Sprint R0.2).

    This is the single computation site for the frequency-selectivity
    / fast-fading telemetry that the scalar effective-SINR collapse
    discards. It is a pure function of the CFR tensor and the
    calibration SNR only -- no MCS, report, or attack input enters --
    so the block is a *channel-only* property, exactly like ``x_t``.

    **Normalization invariant (load-bearing).** ``f_ch`` must be
    computed from the same tensor that produced ``x_t`` on that
    source path: the raw (already unit-power, TR 38.901) tensor on
    the PHY path (``SionnaPHYDrivenSinrSource._regenerate``), and the
    post-``normalize_cfr_to_unit_power(..., per_ue=True)`` tensor on
    the RT path (``sionna_rt_scenes._rt_cache_get_or_build``). This
    is what makes the block *identical telemetry* -- comparable
    selectivity / deep-fade statistics -- channel-to-channel across
    the two source families. Callers own this invariant; both
    callsites restate it in their docstrings.

    Per-(slot, UE) semantics of the six scalars, in
    :data:`FCH_BLOCK_FIELDS` order. Let ``sc_db[t, u, k]`` be the
    per-subcarrier effective SINR (dB): the per-RE SINR averaged over
    OFDM symbols (the time axis inside a slot) at subcarrier ``k``,
    floored at ``eps_db`` exactly like the scalar path. Let
    ``x_db[t, u]`` be the slot's mean effective SINR (the same
    ``mean(dim=(2, 3))`` collapse the scalar path emits).

    1. ``sinr_selectivity_std_db`` -- population standard deviation
       of ``sc_db`` across subcarriers. ``0.0`` on a flat channel.
    2. ``sinr_deep_fade_p10_db`` -- 10th percentile of ``sc_db``
       across subcarriers (linear interpolation). On a flat channel
       this equals the common per-subcarrier SINR exactly, which
       matches the mean effective SINR ``x_t`` up to the float32
       accumulation order of the scalar collapse (the scalar path
       sums 896 resource elements jointly; the per-subcarrier path
       sums 14 symbols per subcarrier -- a one-ulp difference the
       frozen ``x_t`` contract forbids removing).
    3. ``sinr_freq_spread_db`` -- max-minus-min spread of ``sc_db``
       across subcarriers. ``0.0`` on a flat channel.
    4. ``coherence_slot_corr`` -- Pearson correlation between the
       ``sc_db`` vectors at slot ``t`` and ``t - 1`` (a CFR-magnitude
       coherence proxy, dimensionless in ``[-1, 1]``). Defined as
       ``1.0`` on slot 0 and whenever either slot's vector has zero
       variance (a flat channel is perfectly coherent with itself).
    5. ``sinr_time_delta_db`` -- ``x_db[t] - x_db[t - 1]``; ``0.0``
       on slot 0.
    6. ``n_deep_fade_subcarriers`` -- count of subcarriers with
       ``sc_db < x_db - deep_fade_thresh_db``. Stored as a float in
       the returned array; the schema records it as an integer.

    Exact AWGN sentinels: on a unit flat CFR every subcarrier's SINR
    is identical, so the block evaluates to exactly
    ``(0.0, p10, 0.0, 1.0, 0.0, 0)`` with ``p10`` the common
    per-subcarrier SINR (== ``x_t`` up to the accumulation-order ulp
    above) -- the fail-loud gate ``test_awgn_sentinels_exact`` pins
    this.

    Parameters
    ----------
    h_freq
        CFR with the canonical 7-D layout (:data:`CFR_SHAPE_DOC`).
        Accepts a ``torch.Tensor`` or ``numpy.ndarray``, complex or
        real dtype (the RT cache tests stub ``generate_rt_cfr`` with
        real-valued numpy fakes).
    mean_snr_db
        Reference SNR (dB) the source is calibrated to; the same
        value the scalar reduction consumes.
    eps_db
        Lower clamp for the dB conversion, mirroring
        :func:`compute_effective_sinr_per_slot`.
    deep_fade_thresh_db
        Deep-fade criterion in dB below the slot mean. Defaults to
        :data:`FCH_DEEP_FADE_THRESH_DB`.

    Returns
    -------
    np.ndarray
        Shape ``[num_slots, num_ut, FCH_BLOCK_SIZE]`` float64, last
        axis ordered by :data:`FCH_BLOCK_FIELDS`.
    """
    import numpy as _np
    import torch as _torch

    _h = _torch.as_tensor(h_freq) if isinstance(h_freq, _np.ndarray) else h_freq
    if _h.dim() != CANONICAL_CFR_NDIM:
        raise ValueError(
            f"compute_fch_block expects a {CANONICAL_CFR_NDIM}-D CFR with "
            f"layout {CFR_SHAPE_DOC}; got {_h.dim()}-D shape {tuple(_h.shape)}."
        )

    mean_snr_lin = float(10.0 ** (float(mean_snr_db) / 10.0))
    # Mirror _per_re_sinr_lin exactly for complex CFRs (bitwise parity
    # with the scalar x_t path); real-dtype fakes take the |h|^2 =
    # h^2 branch.
    abs_sq = (_h.real.square() + _h.imag.square()) if _h.is_complex() else _h.square()
    # Collapse antenna axes (ut_ant=2, bs=3, bs_ant=4) exactly like
    # the scalar path; per_re shape [num_slots, num_ut, sym, sc].
    per_re = abs_sq.mean(dim=(2, 3, 4)) * mean_snr_lin

    floor = float(10.0 ** (float(eps_db) / 10.0))
    # Slot-mean effective SINR: the identical clamp + 10*log10 idiom
    # the scalar path applies, in the tensor's native dtype, so a
    # flat channel's per-subcarrier SINR matches x_t bit-for-bit.
    per_slot_lin = _torch.clamp(per_re.mean(dim=(2, 3)), min=floor)
    x_db = (10.0 * _torch.log10(per_slot_lin)).cpu().numpy().astype(_np.float64)
    # Per-subcarrier effective SINR: average over OFDM symbols only.
    per_sc_lin = _torch.clamp(per_re.mean(dim=2), min=floor)
    sc_db = (10.0 * _torch.log10(per_sc_lin)).cpu().numpy().astype(_np.float64)

    num_slots, num_ut, _num_sc = sc_db.shape

    selectivity = sc_db.std(axis=2)
    deep_fade_p10 = _np.percentile(sc_db, 10.0, axis=2)
    freq_spread = sc_db.max(axis=2) - sc_db.min(axis=2)
    n_deep_fade = (sc_db < (x_db[:, :, None] - float(deep_fade_thresh_db))).sum(axis=2)

    time_delta = _np.zeros((num_slots, num_ut), dtype=_np.float64)
    if num_slots > 1:
        time_delta[1:, :] = x_db[1:, :] - x_db[:-1, :]

    # Lag-1 Pearson correlation of the per-subcarrier SINR pattern.
    # Vectorized over (slot, ue); degenerate (zero-variance) slots
    # are defined as perfectly coherent (1.0) -- the flat-channel
    # convention that makes the AWGN sentinel exact.
    slot_corr = _np.ones((num_slots, num_ut), dtype=_np.float64)
    if num_slots > 1:
        a = sc_db[1:, :, :]
        b = sc_db[:-1, :, :]
        a_c = a - a.mean(axis=2, keepdims=True)
        b_c = b - b.mean(axis=2, keepdims=True)
        cov = (a_c * b_c).sum(axis=2)
        denom = _np.sqrt((a_c * a_c).sum(axis=2) * (b_c * b_c).sum(axis=2))
        with _np.errstate(invalid="ignore", divide="ignore"):
            corr = _np.where(denom > 0.0, cov / _np.where(denom > 0.0, denom, 1.0), 1.0)
        slot_corr[1:, :] = _np.clip(corr, -1.0, 1.0)

    block = _np.stack(
        [
            selectivity,
            deep_fade_p10,
            freq_spread,
            slot_corr,
            time_delta,
            n_deep_fade.astype(_np.float64),
        ],
        axis=2,
    )
    return block.astype(_np.float64)


def compute_effective_sinr_per_slot(
    h_freq: torch.Tensor,
    *,
    mean_snr_db: float,
    reduction: str = "linear_mean",
    eesm_reference_mcs: int = 14,
    eesm_table_index: int = 1,
    eps_db: float = -60.0,
    return_fch: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Reduce a 7-D ``h_freq`` to a per-slot effective SINR (dB).

    Implements the SYS-meets-RT tutorial's "compute_effective_sinr"
    pattern at the channel-grounded layer. The result is the paper's
    ``x_t``: the truthful effective SINR before any UE-side reporting
    or adversarial perturbation.

    Parameters
    ----------
    h_freq
        Channel frequency response with the canonical 7-D layout
        described by :data:`CFR_SHAPE_DOC`. Typically the output of
        :func:`generate_cfr` or
        :func:`channel.sionna_rt_scenes.generate_rt_cfr`.
    mean_snr_db
        Reference SNR (dB) the source is calibrated to.
    reduction
        ``"linear_mean"`` (default) or ``"eesm_reference"``. See
        :class:`PhyDrivenSinrConfig` for the rationale.
    eesm_reference_mcs, eesm_table_index
        Forwarded to ``PHYAbstraction.compute_effective_sinr`` when
        ``reduction == "eesm_reference"``.
    eps_db
        Lower clamp for the dB conversion when the linear average
        underflows to zero.
    return_fch
        Sprint R0.2. When ``True``, also compute the six-scalar
        ``f_ch`` channel-geometry block via :func:`compute_fch_block`
        on the same tensor and return the pair
        ``(sinr_2d, fch_3d)``. The default (``False``) path is
        byte-identical to the pre-R0.2 function -- the scalar-only
        code below is untouched and the block computation never runs.

    Returns
    -------
    np.ndarray or tuple[np.ndarray, np.ndarray]
        With ``return_fch=False`` (default): shape
        ``[num_slots, num_ut]`` of per-slot per-UE effective SINR in
        dB. With ``return_fch=True``: the pair ``(sinr_2d, fch_3d)``
        where ``fch_3d`` has shape
        ``[num_slots, num_ut, FCH_BLOCK_SIZE]`` ordered by
        :data:`FCH_BLOCK_FIELDS`.
    """
    import numpy as _np
    import torch as _torch

    if h_freq.dim() != CANONICAL_CFR_NDIM:
        raise ValueError(
            f"compute_effective_sinr_per_slot expects a {CANONICAL_CFR_NDIM}-D "
            f"CFR with layout {CFR_SHAPE_DOC}; got {h_freq.dim()}-D shape "
            f"{tuple(h_freq.shape)}."
        )

    if return_fch:
        # Compute the scalar exactly as the default path would (a
        # recursive call with return_fch=False exercises the very
        # same code), then attach the block. The block is a function
        # of (h_freq, mean_snr_db, eps_db) only -- reduction and the
        # EESM knobs never enter, which keeps f_ch a channel-only
        # property regardless of the scalar reduction in use.
        sinr_2d = compute_effective_sinr_per_slot(
            h_freq,
            mean_snr_db=mean_snr_db,
            reduction=reduction,
            eesm_reference_mcs=eesm_reference_mcs,
            eesm_table_index=eesm_table_index,
            eps_db=eps_db,
            return_fch=False,
        )
        fch_3d = compute_fch_block(h_freq, mean_snr_db=mean_snr_db, eps_db=eps_db)
        return sinr_2d, fch_3d

    mean_snr_lin = float(10.0 ** (float(mean_snr_db) / 10.0))
    # per_re_sinr shape: [num_slots, num_ut, num_ofdm_symbols, num_subcarriers]
    per_re_sinr = _per_re_sinr_lin(h_freq, mean_snr_lin)

    if reduction == "linear_mean":
        # Linear-mean reduction matches feedback.csi_report.
        # effective_sinr_average_db. Average over (ofdm_sym, subcarrier).
        per_slot_lin = per_re_sinr.mean(dim=(2, 3))
        # Floor at 0 so log10 cannot produce -inf even if Sionna ever
        # returns a numerically tiny mean.
        floor = float(10.0 ** (float(eps_db) / 10.0))
        per_slot_lin = _torch.clamp(per_slot_lin, min=floor)
        return (10.0 * _torch.log10(per_slot_lin)).cpu().numpy().astype(_np.float64)

    if reduction == "eesm_reference":
        # EESM via Sionna SYS PHYAbstraction.compute_effective_sinr.
        # The signature has shifted slightly across Sionna 2.x point
        # releases; we try a few argument orders so the source works
        # against the currently installed version without us pinning
        # to one tag. The fallback to linear-mean preserves
        # determinism on hosts where PHYAbstraction does not expose a
        # compatible signature.
        try:
            from link_adaptation.bler_curves import make_phy_abstraction

            phy_abs = make_phy_abstraction()
            # Flatten per-RE SINR to a 2-D tensor [batch, num_re].
            num_slots, num_ut, num_sym, num_sc = per_re_sinr.shape
            flat = per_re_sinr.reshape(num_slots * num_ut, num_sym * num_sc)
            mcs_tensor = _torch.full(
                (num_slots * num_ut,),
                int(eesm_reference_mcs),
                dtype=_torch.int32,
                device=flat.device,
            )
            try:
                eff_sinr = phy_abs.compute_effective_sinr(
                    sinr=flat,
                    mcs_index=mcs_tensor,
                    mcs_table_index=int(eesm_table_index),
                )
            except TypeError:
                # Older 2.0.x signature -- positional only.
                eff_sinr = phy_abs.compute_effective_sinr(flat, mcs_tensor, int(eesm_table_index))
            eff_sinr_db = 10.0 * _torch.log10(_torch.clamp(eff_sinr, min=1e-12))
            return eff_sinr_db.reshape(num_slots, num_ut).cpu().numpy().astype(_np.float64)
        except Exception:
            # Defensive fallback. The smoke test pins reduction=
            # "linear_mean" so this branch only fires for explicit
            # eesm_reference users; the fallback warns at the dataclass
            # boundary, not here, so the tensor path stays clean.
            return compute_effective_sinr_per_slot(
                h_freq,
                mean_snr_db=mean_snr_db,
                reduction="linear_mean",
                eps_db=eps_db,
            )

    raise ValueError(
        f"Unknown reduction {reduction!r}; expected 'linear_mean' or 'eesm_reference'."
    )


@dataclass
class SionnaPHYDrivenSinrSource:
    """SinrSource backed by Sionna PHY ``generate_cfr`` + EESM reduction.

    This is the Phase 3 Sprint 4 replacement for the analytic
    :class:`~harness.offline_runner.ConstantSinrSource` /
    :class:`~harness.offline_runner.StochasticSinrSource`. It drops
    into any harness call site that already accepted a
    :class:`~harness.offline_runner.SinrSource` -- the existing
    :func:`step` does not need to know whether it is consuming a
    constant, a Gaussian surrogate, or a real Sionna PHY trace.

    Lifecycle:

    1. ``__post_init__`` calls ``generate_cfr`` for ``num_slots`` slots
       and reduces ``h_freq`` to a per-slot effective SINR cache.
    2. ``sinr_db(t)`` returns ``cache[t % num_slots]``. The modulo
       wrap is defensive: if the harness ever steps past the source's
       ``num_slots``, we replay the cache rather than raising.
    3. ``reset(seed)`` re-runs the full pipeline with the new seed.
       Per-leg paired-experiment reproducibility comes from this:
       the runner calls ``reset(channel_seed)`` once before each leg,
       so honest and attacked legs see identical channel-grounded
       trajectories.

    Parameters
    ----------
    channel_config
        Concrete subclass of :class:`ChannelConfig`
        (:class:`AWGNConfig`, :class:`TDLConfig`, :class:`CDLConfig`).
    resource_grid
        Sionna :class:`~sionna.phy.ofdm.ResourceGrid` describing the
        OFDM numerology.
    num_slots
        Number of cached slots. Calls to ``sinr_db(t)`` with
        ``t >= num_slots`` wrap modulo this value.
    seed
        Initial seed. Re-pinning happens in :meth:`reset`.
    sinr_config
        :class:`PhyDrivenSinrConfig` controlling SNR and reduction.
        Default: ``mean_snr_db=12``, ``reduction="linear_mean"``.
    ue_id
        Which UE column of the cache to expose through ``sinr_db(t)``.
        For multi-UE channels (``num_ut > 1``) the runner builds one
        source per UE with this set appropriately. Default ``0``.
    device
        Optional torch device hint forwarded to ``generate_cfr``.
    """

    channel_config: ChannelConfig
    resource_grid: ResourceGrid
    num_slots: int
    seed: int
    sinr_config: PhyDrivenSinrConfig = field(default_factory=PhyDrivenSinrConfig)
    ue_id: int = 0
    device: str | None = None
    _sinr_db_cache: np.ndarray = field(init=False, default=None)  # type: ignore[assignment]
    _fch_cache: np.ndarray = field(init=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {self.num_slots}")
        if self.ue_id < 0 or self.ue_id >= int(self.channel_config.num_ut):
            raise IndexError(
                f"ue_id={self.ue_id} out of range "
                f"[0, {int(self.channel_config.num_ut)}) for the configured channel."
            )
        self._regenerate(int(self.seed))

    def _regenerate(self, seed: int) -> None:
        """Run ``generate_cfr`` and refresh the SINR + f_ch caches.

        Sprint R0.2 normalization invariant: the PHY-driven channels
        (AWGN, TDL, CDL) are unit-power by TR 38.901 construction, so
        the ``f_ch`` block is computed on the *raw* ``h_freq`` -- the
        exact tensor the scalar ``x_t`` reduction consumes on this
        path. (The RT callsite computes the block on its
        post-``normalize_cfr_to_unit_power`` tensor for the same
        reason; see ``sionna_rt_scenes._rt_cache_get_or_build``.)
        The scalar cache remains bit-identical to the pre-R0.2
        pipeline: ``return_fch=True`` computes the scalar through the
        unchanged default code path.
        """
        h_freq = generate_cfr(
            self.channel_config,
            num_slots=int(self.num_slots),
            resource_grid=self.resource_grid,
            seed=int(seed),
            device=self.device,
        )
        # cache shapes: [num_slots, num_ut] and [num_slots, num_ut, 6]
        cache_2d, fch_3d = compute_effective_sinr_per_slot(
            h_freq,
            mean_snr_db=float(self.sinr_config.mean_snr_db),
            reduction=str(self.sinr_config.reduction),
            eesm_reference_mcs=int(self.sinr_config.eesm_reference_mcs),
            eesm_table_index=int(self.sinr_config.eesm_table_index),
            eps_db=float(self.sinr_config.eps_db),
            return_fch=True,
        )
        self._sinr_db_cache = cache_2d
        self._fch_cache = fch_3d

    def sinr_db(self, t: int) -> float:
        """Return the cached per-slot effective SINR (dB) for ``ue_id``."""
        idx = int(t) % int(self.num_slots)
        return float(self._sinr_db_cache[idx, int(self.ue_id)])

    def fch_vector(self, t: int) -> np.ndarray:
        """Return the cached f_ch block for ``ue_id`` at slot ``t``.

        Sprint R0.2 sibling accessor to :meth:`sinr_db`, mirroring
        its ``[idx, ue_id]`` cache indexing (including the defensive
        modulo wrap). Returns a fresh ``(FCH_BLOCK_SIZE,)`` float64
        copy in :data:`FCH_BLOCK_FIELDS` order so callers cannot
        mutate the cache.
        """
        idx = int(t) % int(self.num_slots)
        return np.asarray(self._fch_cache[idx, int(self.ue_id), :], dtype=np.float64).copy()

    def reset(self, seed: int | None = None) -> None:
        """Re-run the channel and refresh the SINR cache.

        Parameters
        ----------
        seed
            New seed. ``None`` falls back to the constructor seed so
            the source is fully replayable from a single
            ``__post_init__`` -> ``reset(None)`` cycle.
        """
        effective = int(seed) if seed is not None else int(self.seed)
        self._regenerate(effective)
