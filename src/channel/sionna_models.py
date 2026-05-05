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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch
    from sionna.phy.ofdm import ResourceGrid

__all__ = [
    "ChannelConfig",
    "TDLConfig",
    "CDLConfig",
    "AWGNConfig",
    "generate_cfr",
    "subcarrier_frequencies_for_grid",
    "CFR_SHAPE_DOC",
    "CANONICAL_CFR_NDIM",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Documentation string for the canonical CFR shape, surfaced in error
#: messages so a misshape produces an actionable error rather than a
#: cryptic broadcast failure deep in the harness.
CFR_SHAPE_DOC: str = (
    "[num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant, " "num_ofdm_symbols, num_subcarriers]"
)

#: Number of dimensions of a canonical CFR tensor. Used by the smoke
#: tests as a structural invariant.
CANONICAL_CFR_NDIM: int = 7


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
