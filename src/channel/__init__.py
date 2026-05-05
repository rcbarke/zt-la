"""Stage 1 -- Channel-grounded state ``x_t`` (#II, #V).

Sionna PHY model wrappers and Sionna RT scene generation. CIR export
and the SRK CIR translator shim land in Phase 9.

Public API (Phase 2 Sprint 1):

* :data:`CFR_SHAPE_DOC` and :data:`CANONICAL_CFR_NDIM` -- invariants for
  the channel frequency response tensor that every downstream stage of
  the harness consumes.
* :func:`generate_cfr` -- entry point for Sionna PHY channels (TDL, CDL,
  AWGN). Dispatches on the concrete config class.
* :func:`generate_rt_cfr` -- entry point for Sionna RT scenes.
* Configuration dataclasses :class:`AWGNConfig`, :class:`TDLConfig`,
  :class:`CDLConfig`, :class:`RTSceneConfig`.
* :func:`subcarrier_frequencies_for_grid` -- convenience helper used by
  both PHY and RT paths.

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
    TDLConfig,
    generate_cfr,
    subcarrier_frequencies_for_grid,
)
from channel.sionna_rt_scenes import (
    RTSceneConfig,
    generate_rt_cfr,
)

__all__ = [
    "AWGNConfig",
    "CANONICAL_CFR_NDIM",
    "CDLConfig",
    "CFR_SHAPE_DOC",
    "ChannelConfig",
    "RTSceneConfig",
    "TDLConfig",
    "generate_cfr",
    "generate_rt_cfr",
    "subcarrier_frequencies_for_grid",
]
