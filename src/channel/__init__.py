"""Stage 1 -- Channel-grounded state ``x_t`` (#II, #V).

Sionna PHY model wrappers and Sionna RT scene generation. CIR export
and the SRK CIR translator shim land in Phase 9.

Public API:

* :data:`CFR_SHAPE_DOC` and :data:`CANONICAL_CFR_NDIM` -- invariants for
  the channel frequency response tensor that every downstream stage of
  the harness consumes.
* :func:`generate_cfr` -- entry point for Sionna PHY channels (TDL, CDL,
  AWGN). Dispatches on the concrete config class.
* :func:`generate_rt_cfr` -- entry point for Sionna RT scenes.
* Configuration dataclasses :class:`AWGNConfig`, :class:`TDLConfig`,
  :class:`CDLConfig`, :class:`RTSceneConfig`,
  :class:`PhyDrivenSinrConfig`.
* :func:`subcarrier_frequencies_for_grid` -- convenience helper used by
  both PHY and RT paths.

Phase 3 Sprint 4 additions:

* :class:`SionnaPHYDrivenSinrSource` -- ``SinrSource`` adapter over
  Sionna PHY ``generate_cfr``. Drop-in replacement for the analytic
  ``ConstantSinrSource`` / ``StochasticSinrSource``.
* :class:`SionnaRTSinrSource` -- ``SinrSource`` adapter over Sionna RT
  ``generate_rt_cfr``. Same interface, scene-driven CFR.
* :func:`compute_effective_sinr_per_slot` -- SYS-meets-RT-style
  per-RE -> per-slot effective SINR reduction.
* :func:`urban_street_canyon_preset` -- 4-UE rooftop-BS scene mirroring
  the Globecom 2026 MARL paper's setup.
* :func:`indoor_anechoic_preset` -- single-UE quasi-anechoic scene;
  closest analogue to SRK's controllable-RF setup so the SRK-eligible
  Tier-B subset has an RT counterpart.
* :func:`free_space_los_preset` -- single-UE LoS-only scene;
  AWGN-equivalent for Boccuzzi RUE-regression continuity.

The two ``generate_*`` functions return tensors with identical shape
and semantics so the Sprint 5 harness can switch channel sources with
no code change downstream.
"""

from channel.sionna_models import (
    CANONICAL_CFR_NDIM,
    CFR_SHAPE_DOC,
    AWGNConfig,
    CDLConfig,
    ChannelConfig,
    PhyDrivenSinrConfig,
    SionnaPHYDrivenSinrSource,
    TDLConfig,
    compute_effective_sinr_per_slot,
    generate_cfr,
    subcarrier_frequencies_for_grid,
)
from channel.sionna_rt_scenes import (
    RTSceneConfig,
    SionnaRTSinrSource,
    free_space_los_preset,
    generate_rt_cfr,
    indoor_anechoic_preset,
    rt_path_solver_call_count,
    rt_path_solver_clear_cache,
    urban_street_canyon_preset,
)

__all__ = [
    "CANONICAL_CFR_NDIM",
    "CFR_SHAPE_DOC",
    "AWGNConfig",
    "CDLConfig",
    "ChannelConfig",
    "PhyDrivenSinrConfig",
    "RTSceneConfig",
    "SionnaPHYDrivenSinrSource",
    "SionnaRTSinrSource",
    "TDLConfig",
    "compute_effective_sinr_per_slot",
    "free_space_los_preset",
    "generate_cfr",
    "generate_rt_cfr",
    "indoor_anechoic_preset",
    "rt_path_solver_call_count",
    "rt_path_solver_clear_cache",
    "subcarrier_frequencies_for_grid",
    "urban_street_canyon_preset",
]
