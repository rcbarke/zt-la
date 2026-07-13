"""Stage 1 -- Channel-grounded state ``x_t`` (#II, #V).

Sionna PHY model wrappers, Sionna RT scene generation, and the SRK
CIR translator that bridges Sionna RT exports to the SRK CUDA channel
emulator's file loader. The translator is the gateway between the
offline Wheatley-CSI dataset and SRK online runs (Phase 3 Sprint 6).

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

Phase 3 Sprint 6 additions (SRK CIR translator):

* :func:`translate_cir_to_srk` -- numpy-pure ``(a, tau)`` -> SRK CIR
  pack. The runtime caller extracts ``(a, tau)`` from a Sionna RT
  paths object via :func:`paths_to_cir_arrays` (Sprint 9 wiring) and
  hands the arrays in.
* :func:`batch_translate_manifest` -- joblib-parallel batch driver.
  Reads a Wheatley-CSI sweep manifest, filters to SRK-eligible Tier-B,
  groups by ``(channel, seed, mobility, n_slots)`` partition, and
  writes one SRK CIR pack per partition with per-scenario provenance.
* :func:`passthrough_cir_pack` -- factory for the SRK pass-through
  CIR; used by the round-trip soundness tests.
* :func:`read_srk_cir_pack` / :func:`write_srk_cir_pack` -- on-disk
  round-trip helpers and reference Python parser.
* :class:`SRKCIRPack` -- in-memory pack value type.
* :exc:`CIRTruncationError` -- raised when ``num_taps`` exceeds the
  256-sample SRK ceiling.
* :data:`SRK_TAP_CEILING` -- 256, the SRK CUDA emulator's tap-delay
  bound.
* :func:`paths_to_cir_arrays` -- Sionna RT extraction shim (Sprint 9
  wiring; lazy import).

The two ``generate_*`` functions return tensors with identical shape
and semantics so the Sprint 5 harness can switch channel sources with
no code change downstream.
"""

from channel.cir_translator import (
    SRK_TAP_CEILING,
    CIRTruncationError,
    SRKCIRPack,
    batch_translate_manifest,
    passthrough_cir_pack,
    paths_to_cir_arrays,
    read_srk_cir_pack,
    translate_cir_to_srk,
    write_srk_cir_pack,
)
from channel.sionna_models import (
    CANONICAL_CFR_NDIM,
    CFR_SHAPE_DOC,
    FCH_BLOCK_FIELDS,
    FCH_BLOCK_SIZE,
    FCH_DEEP_FADE_THRESH_DB,
    AWGNConfig,
    CDLConfig,
    ChannelConfig,
    PhyDrivenSinrConfig,
    SionnaPHYDrivenSinrSource,
    TDLConfig,
    compute_effective_sinr_per_slot,
    compute_fch_block,
    fch_sentinel_block,
    generate_cfr,
    normalize_cfr_to_unit_power,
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
    "FCH_BLOCK_FIELDS",
    "FCH_BLOCK_SIZE",
    "FCH_DEEP_FADE_THRESH_DB",
    "SRK_TAP_CEILING",
    "AWGNConfig",
    "CDLConfig",
    "CIRTruncationError",
    "ChannelConfig",
    "PhyDrivenSinrConfig",
    "RTSceneConfig",
    "SRKCIRPack",
    "SionnaPHYDrivenSinrSource",
    "SionnaRTSinrSource",
    "TDLConfig",
    "batch_translate_manifest",
    "compute_effective_sinr_per_slot",
    "compute_fch_block",
    "fch_sentinel_block",
    "free_space_los_preset",
    "generate_cfr",
    "generate_rt_cfr",
    "indoor_anechoic_preset",
    "normalize_cfr_to_unit_power",
    "passthrough_cir_pack",
    "paths_to_cir_arrays",
    "read_srk_cir_pack",
    "rt_path_solver_call_count",
    "rt_path_solver_clear_cache",
    "subcarrier_frequencies_for_grid",
    "translate_cir_to_srk",
    "urban_street_canyon_preset",
    "write_srk_cir_pack",
]
