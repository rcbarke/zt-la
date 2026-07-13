"""Sionna RT scene wrappers (Phase 2 Sprint 1).

Produces the same canonical CFR tensor as
:mod:`channel.sionna_models`, but driven by Sionna RT's geometric
ray-tracing of a 3D scene rather than a stochastic 3GPP TR 38.901
model.

Pattern lifted from the SYS-meets-RT tutorial (NVlabs Sionna 2.0
``tutorials/sys/SYS_Meets_RT.ipynb``):

1. Load a scene (e.g. ``simple_street_canyon``).
2. Add one base-station ``Transmitter``.
3. Add ``num_slots x num_ut`` ``Receiver`` objects at the linearly
   interpolated UE positions for every future slot (this *encodes
   mobility* by enumerating all positions ahead of time).
4. Run a single ``PathSolver`` pass; convert paths to CFR via
   ``paths.cfr(...)``.
5. Reshape the flat ``[num_slots*num_ut, ...]`` output into the
   canonical 7-D layout matching :mod:`channel.sionna_models`.

We deliberately keep this module *thin*. Phase 2 Sprint 1 only needs
the basic scene + linear UE trajectories the tutorial demonstrates.
Sprint 5+ may add multi-BS support, more complex mobility patterns,
and trajectory loading from external files; those extensions land in
new helper functions, not in modifications to the existing ones.

References
----------
* SYS-meets-RT tutorial - see Sprint 1 strategy doc and the in-repo
  ``DEVELOPMENT.md`` for the source page.
* :func:`sionna.rt.load_scene`, :class:`sionna.rt.PathSolver`,
  :class:`sionna.rt.Transmitter`, :class:`sionna.rt.Receiver` for the
  Sionna RT API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from channel.sionna_models import (
    CANONICAL_CFR_NDIM,
    CFR_SHAPE_DOC,
    PhyDrivenSinrConfig,
    _seed_sionna,
    compute_effective_sinr_per_slot,
    compute_fch_block,
    normalize_cfr_to_unit_power,
    subcarrier_frequencies_for_grid,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from sionna.phy.ofdm import ResourceGrid

__all__ = [
    "RTSceneConfig",
    "SionnaRTSinrSource",
    "free_space_los_preset",
    "generate_rt_cfr",
    "indoor_anechoic_preset",
    "rt_path_solver_call_count",
    "rt_path_solver_clear_cache",
    "rt_path_solver_hit_count",
    "rt_path_solver_hit_rate",
    "urban_street_canyon_preset",
]


# ---------------------------------------------------------------------------
# Phase 3 Sprint 5 -- shared SINR cache amortizing the path solver
# ---------------------------------------------------------------------------
#
# Rationale (``docs/reproducing_results.md`` Sec. 3.1):
#
#     "Sionna RT path solver + CFR conversion ... runs once per source,
#      not per slot."
#
# In the Sprint 5 sweep, a single ``(channel, mobility, seed)`` partition
# can produce many scenarios that differ only on axes the path solver
# does not see (attack, baseline, traffic). Re-running the solver for
# each of those scenarios would multiply the Tier-A wall-clock budget by
# ~9-30x (#attacks * #baselines), pushing the overnight RTX 6000 Ada
# budget out of reach.
#
# We therefore amortize across scenarios that share the same partition
# key by caching the reduced ``[num_slots, num_ut]`` SINR array in a
# process-local LRU. The cache is intentionally process-local rather
# than disk-backed: the joblib loky backend that ``scripts/01_*.py``
# uses spawns one subprocess per scenario *batch*, and within a batch
# the scenarios sharing a partition key sit on the same Python
# interpreter and share this cache. Cross-process amortization is not
# attempted -- the cost of pickling a CFR over Loky's IPC dwarfs the
# savings.
#
# The cache key is the partition key itself: ``(scene_id, num_slots,
# seed, sinr_id, device)``, where ``scene_id`` and ``sinr_id`` are the
# frozen-dataclass identities of the configs. Two scenarios with
# identical configs and identical seeds produce bit-equal SINR caches
# (``test_rt_shared_cache.py`` asserts this), which is exactly what the
# Sprint 7 manifest acceptance gates need.
#
# The cache is bounded at 64 entries (a Tier-A sweep has at most 4
# channels * 2 mobility * a few seeds = O(20) live partitions at any
# time; 64 gives headroom). Eviction is FIFO -- LRU would let us
# extract a few percent more reuse, but FIFO is cheaper to maintain
# under joblib's stochastic scheduling order and the savings are
# already in the ~10x range against the no-cache baseline.


class _RTCacheEntry(NamedTuple):
    """Value type of the shared RT cache (Sprint R0.2).

    Sprint R0.2 widened the cached value from the bare
    ``[num_slots, num_ut]`` scalar-SINR array to this struct so the
    ``f_ch`` channel-geometry block survives cache **hits** -- most
    urban-canyon cells are hits because the path solver is amortized
    across attack/baseline/traffic axes, so a scalar-typed cache
    would silently drop the block on exactly the frequency-selective
    channels the enhancement exists to capture.
    """

    sinr_db_2d: np.ndarray
    """Per-slot per-UE effective SINR (dB), shape [num_slots, num_ut]."""

    fch_3d: np.ndarray
    """f_ch block, shape [num_slots, num_ut, FCH_BLOCK_SIZE], ordered
    by ``channel.sionna_models.FCH_BLOCK_FIELDS``."""


_RT_SINR_CACHE: dict[tuple[Any, ...], _RTCacheEntry] = {}
_RT_SINR_CACHE_ORDER: list[tuple[Any, ...]] = []
_RT_SINR_CACHE_MAXLEN: int = 64
_RT_PATH_SOLVER_CALL_COUNT: int = 0
# Phase 3 Sprint 5.5 -- hit counter, sibling to the miss counter
# above. Tier-A wall-clock scales with cache miss-rate (each miss
# triggers a path-solver invocation), so the hit-rate is the gating
# signal Sprint 5.5's dry-run reads to confirm scenarios sharing a
# (scene, mobility, seed) partition actually amortize the solver.
# Hits are incremented on every cache return in
# :func:`_rt_cache_get_or_build`; ``clear_cache`` resets both
# counters so tests start from a clean slate.
_RT_PATH_SOLVER_HIT_COUNT: int = 0


def rt_path_solver_call_count() -> int:
    """Return the number of times :func:`generate_rt_cfr` has been
    invoked through :class:`SionnaRTSinrSource` since the last cache
    clear.

    Used by ``tests/integration/test_rt_shared_cache.py`` to verify
    that scenarios sharing a ``(scene, mobility, seed)`` partition
    invoke the path solver exactly once between them.
    """
    return int(_RT_PATH_SOLVER_CALL_COUNT)


def rt_path_solver_hit_count() -> int:
    """Return the number of times :func:`_rt_cache_get_or_build` has
    served a request from the cache since the last cache clear.

    Sibling of :func:`rt_path_solver_call_count` (which counts
    misses). The ratio ``hits / (hits + misses)`` is the cache hit-
    rate, exposed via :func:`rt_path_solver_hit_rate` and gated by
    ``tests/integration/test_tier_a_dryrun.py`` (Sprint 5.5).
    """
    return int(_RT_PATH_SOLVER_HIT_COUNT)


def rt_path_solver_hit_rate() -> float:
    """Return the cache hit-rate ``hits / (hits + misses)``.

    Returns ``float("nan")`` when the cache has not been touched
    yet (both counters at zero) so callers can distinguish "the
    solver was exercised and missed everything" (rate ``0.0``) from
    "the solver was never invoked" (rate ``NaN``). The Sprint 5.5
    Tier-A dry-run gate treats the NaN case as "RT path is not yet
    wired in this sprint" rather than as a hit-rate violation; once
    Sprint 6 swaps :class:`SionnaRTSinrSource` into the runner, the
    NaN case disappears in production runs.
    """
    total = int(_RT_PATH_SOLVER_HIT_COUNT) + int(_RT_PATH_SOLVER_CALL_COUNT)
    if total == 0:
        return float("nan")
    return float(_RT_PATH_SOLVER_HIT_COUNT) / float(total)


def rt_path_solver_clear_cache() -> None:
    """Drop the shared SINR cache and reset the call counter.

    Mainly used by tests. Production runs should let the cache live
    for the full subprocess lifetime.
    """
    global _RT_PATH_SOLVER_CALL_COUNT, _RT_PATH_SOLVER_HIT_COUNT
    _RT_SINR_CACHE.clear()
    _RT_SINR_CACHE_ORDER.clear()
    _RT_PATH_SOLVER_CALL_COUNT = 0
    _RT_PATH_SOLVER_HIT_COUNT = 0


def _rt_cache_key(
    scene_config: RTSceneConfig,
    resource_grid: ResourceGrid,
    num_slots: int,
    seed: int,
    sinr_config: PhyDrivenSinrConfig,
    device: str | None,
) -> tuple[Any, ...]:
    """Build the partition key for the shared SINR cache.

    Both configs are frozen dataclasses (``RTSceneConfig`` and
    ``PhyDrivenSinrConfig``) so they are hashable directly. The
    ``ResourceGrid`` is not hashable, so we extract the four scalar
    fields the path solver and the SINR reduction actually consume
    (``fft_size`` / ``subcarrier_spacing`` /
    ``num_ofdm_symbols`` / ``cyclic_prefix_length``). Two grids with
    identical values for these four fields produce bit-equal CFRs
    given the same scene config, so the cache is safe to share
    across them.
    """
    rg_id = (
        int(getattr(resource_grid, "fft_size", 0)),
        float(getattr(resource_grid, "subcarrier_spacing", 0.0)),
        int(getattr(resource_grid, "num_ofdm_symbols", 0)),
        int(getattr(resource_grid, "cyclic_prefix_length", 0)),
    )
    return (scene_config, rg_id, int(num_slots), int(seed), sinr_config, device)


def _rt_cache_get_or_build(
    *,
    scene_config: RTSceneConfig,
    resource_grid: ResourceGrid,
    num_slots: int,
    seed: int,
    sinr_config: PhyDrivenSinrConfig,
    device: str | None,
) -> _RTCacheEntry:
    """Return the cached ``(sinr_db_2d, fch_3d)`` entry or build it.

    Cache miss: invoke :func:`generate_rt_cfr` once, normalize,
    reduce to the per-slot per-UE scalar array, compute the ``f_ch``
    block from the same normalized tensor, and store both. Cache
    hit: return the stored entry directly -- the block is part of
    the cached value, so hits preserve it (Sprint R0.2). The
    returned arrays are the *cached* objects -- the caller must not
    mutate them. SionnaRTSinrSource only ever reads via
    ``arr[idx, ue_id]`` / copies out of ``fch_3d``, so this contract
    is safe in practice.

    Sprint R0.2 normalization invariant: the block is computed on
    the **post-``normalize_cfr_to_unit_power(per_ue=True)``** tensor
    -- the exact tensor the scalar reduction already consumes on
    this path. (The PHY callsite computes it on the raw tensor,
    which TR 38.901 already unit-power normalizes.) This is what
    makes ``f_ch`` identical telemetry across the two source
    families rather than each path carrying a different absolute
    power reference.
    """
    global _RT_PATH_SOLVER_CALL_COUNT, _RT_PATH_SOLVER_HIT_COUNT

    key = _rt_cache_key(scene_config, resource_grid, num_slots, seed, sinr_config, device)
    cached = _RT_SINR_CACHE.get(key)
    if cached is not None:
        _RT_PATH_SOLVER_HIT_COUNT += 1
        return cached

    h_freq = generate_rt_cfr(
        scene_config,
        num_slots=int(num_slots),
        resource_grid=resource_grid,
        seed=int(seed),
        device=device,
    )
    _RT_PATH_SOLVER_CALL_COUNT += 1

    # Sprint 9.5 Phase A revised. RT-driven CFRs returned by
    # ``paths.cfr()`` carry absolute path loss in their magnitudes,
    # whereas the PHY-driven channels (AWGN, TDL, CDL) return unit-
    # power-normalized CFRs by TR 38.901 convention. The function
    # ``compute_effective_sinr_per_slot`` documents and assumes the
    # unit-power contract. Normalizing here restores the contract for
    # RT channels while leaving PHY-driven channels alone: the
    # ``SionnaPHYDrivenSinrSource`` callsite (in sionna_models.py)
    # does NOT call ``normalize_cfr_to_unit_power``, so AWGN/TDL/CDL
    # shards remain byte-equal to v1.1.
    #
    # Sprint 9.5 Phase A RCA: use ``per_ue=True``. A single global
    # scalar collapses every UE onto one shared power reference, so
    # a UE with a stronger geometry starves the weaker UEs. Per-UE
    # normalization gives each UE its own 1/sqrt(mean|h|^2) scalar,
    # matching Sionna's own ``paths.cfr(normalize=True)`` per-receiver
    # semantics, so each UE's linear-domain trajectory-mean SINR
    # equals ``mean_snr_db`` independently.
    #
    # The normalization preserves all relative channel structure
    # (multipath, MIMO eigenstructure, per-slot fading, trajectory
    # variation) and removes only the constant electromagnetic-scale
    # factor, which is exactly the calibration ``mean_snr_db`` is
    # designed to apply.
    h_freq = normalize_cfr_to_unit_power(h_freq, per_ue=True)

    cache_2d = compute_effective_sinr_per_slot(
        h_freq,
        mean_snr_db=float(sinr_config.mean_snr_db),
        reduction=str(sinr_config.reduction),
        eesm_reference_mcs=int(sinr_config.eesm_reference_mcs),
        eesm_table_index=int(sinr_config.eesm_table_index),
        eps_db=float(sinr_config.eps_db),
    )
    # Sprint R0.2: the f_ch block, computed from the SAME
    # post-normalization tensor the scalar reduction consumed (the
    # normalization invariant). Called directly (not through the
    # ``return_fch`` kwarg) so the cache tests that stub
    # ``compute_effective_sinr_per_slot`` keep their scalar-only
    # fake, and the block is still real-computed from the tensor.
    fch_3d = compute_fch_block(
        h_freq,
        mean_snr_db=float(sinr_config.mean_snr_db),
        eps_db=float(sinr_config.eps_db),
    )
    entry = _RTCacheEntry(sinr_db_2d=cache_2d, fch_3d=fch_3d)

    _RT_SINR_CACHE[key] = entry
    _RT_SINR_CACHE_ORDER.append(key)
    if len(_RT_SINR_CACHE_ORDER) > _RT_SINR_CACHE_MAXLEN:
        oldest = _RT_SINR_CACHE_ORDER.pop(0)
        _RT_SINR_CACHE.pop(oldest, None)
    return entry


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RTSceneConfig:
    """Configuration for Sionna RT scene-driven CFR generation.

    The fields mirror the SYS-meets-RT tutorial parameters. Default
    values reproduce that tutorial's three-UE street-canyon experiment
    so this dataclass can be used as the canonical regression target.

    Parameters
    ----------
    scene_name
        Either a built-in scene name (resolved via
        ``sionna.rt.scene.<name>``) or an absolute filesystem path to
        a Mitsuba ``.xml`` scene description.
    carrier_frequency
        Carrier frequency in Hz. Must match the ``ResourceGrid`` so
        ``subcarrier_frequencies`` align with the scene parameters.
    bs_position
        BS 3D position in meters, shape ``(3,)``.
    bs_look_at
        Direction the BS antenna boresight points at, shape ``(3,)``.
    bs_power_dbm
        BS transmit power in dBm. Sionna RT uses this to scale path
        coefficients.
    ut_pos_start
        Per-UE start positions, shape ``(num_ut, 3)``. Number of UEs
        is inferred from the leading dim.
    ut_pos_end
        Per-UE end positions, shape ``(num_ut, 3)``. Linear
        interpolation between ``ut_pos_start`` and ``ut_pos_end``
        encodes mobility over ``num_slots`` slots.
    num_ut_ant
        UEs share a single antenna pattern; this is the number of
        rows in their planar array.
    num_bs_ant
        Number of rows in the BS planar array.
    max_depth
        Maximum number of reflections / interactions for the path
        solver. The tutorial uses 8.
    refraction
        Whether the path solver models refraction. Defaults to False
        (matches tutorial).
    diffuse_reflection
        Whether the path solver simulates diffuse reflections. See
        the field docstring below.
    scattering_coefficient
        Per-material scattering coefficient in ``[0, 1]``. See the
        field docstring below.
    samples_per_src
        Number of stochastic ray samples launched per transmitter.
        Forwarded to ``PathSolver(...)``. Bounded by default to
        prevent the ``paths.cfr()`` broadcast intermediate from
        exceeding the Dr.Jit ``2^32`` single-tensor element limit;
        see the field docstring below for the fixed-factor math.
    max_num_paths_per_src
        Maximum number of valid paths retained per transmitter.
        Forwarded to ``PathSolver(...)``. The load-bearing knob
        for bounding ``paths.cfr()`` array sizes; see the field
        docstring below.
    """

    scene_name: str = "simple_street_canyon"
    carrier_frequency: float = 3.5e9
    bs_position: tuple[float, float, float] = (32.5, 10.5, 23.0)
    bs_look_at: tuple[float, float, float] = (22.0, -8.0, 0.0)
    bs_power_dbm: float = 10.0
    ut_pos_start: tuple[tuple[float, float, float], ...] = (
        (-25.0, 0.0, 1.5),
        (24.0, 55.0, 1.5),
        (88.0, 0.0, 1.5),
    )
    ut_pos_end: tuple[tuple[float, float, float], ...] = (
        (-25.0, 30.0, 1.5),
        (24.0, 15.0, 1.5),
        (65.0, 0.0, 1.5),
    )
    num_ut_ant: int = 1
    num_bs_ant: int = 3  # tutorial uses num_bs_ant = num_ut, i.e. 3
    max_depth: int = 8
    refraction: bool = False
    diffuse_reflection: bool = False
    """Whether the path solver simulates diffuse reflections.

    Default ``False`` matches the SYS-meets-RT tutorial and keeps
    Sprint 5 production runs fully deterministic on
    ``simple_street_canyon`` (specular + LoS only). Setting to
    ``True`` enables stochastic ray sampling at diffuse-reflection
    bounces, which is what makes the path solver's ``seed`` kwarg
    actually exercise the RNG.

    On CUDA, enabling this also raises the ``paths.cfr()``
    accumulation-noise floor slightly because more paths are summed
    per resource element. The same-seed reproducibility test's
    1e-6 tolerance was set against the specular-only noise floor;
    if you turn this on globally for production use, re-measure
    that floor before tightening the tolerance.

    Note: enabling this flag is necessary but not *sufficient* to
    actually produce diffusely-reflected paths. The scene's
    ``RadioMaterial`` instances must also have a non-zero
    ``scattering_coefficient`` (see ``scattering_coefficient``
    field below). The built-in ``simple_street_canyon`` scene ships
    with ITU material defaults that have ``scattering_coefficient
    = 0.0``, so flipping the solver flag alone is a no-op.
    """

    scattering_coefficient: float = 0.0
    """Per-material scattering coefficient ``S`` in ``[0, 1]``.

    If non-zero, ``generate_rt_cfr`` overrides every
    ``RadioMaterial`` in the loaded scene to use this scattering
    coefficient before invoking the path solver. ``S^2`` is the
    fraction of totally reflected energy (specular + diffuse) that
    is diffusely reflected (Sionna RT scattering tutorial). Default
    ``0.0`` preserves the scene's stock materials.

    Setting this to a moderate value (e.g. ``0.5``) and pairing
    with ``diffuse_reflection=True`` is what makes
    ``test_rt_different_seeds_differ`` actually exercise the
    stochastic ray sampler in built-in scenes. For Sprint 5
    production traces we leave it at ``0.0`` so the trace recorder
    sees the standard ITU-model channel.
    """

    samples_per_src: int = 1_000_000
    """Number of stochastic ray samples launched per transmitter.

    Forwarded to ``PathSolver(...)``'s ``samples_per_src`` kwarg.
    The default matches Sionna RT 2.0.1's own default (``1_000_000``)
    intentionally: the v1 Wheatley-CSI dataset was generated under
    that implicit default, so preserving it here keeps the frozen
    archive byte-identical to a re-freeze under this code path.
    Callers running stochastic configs that risk overflowing
    ``paths.cfr()``'s broadcast intermediate (see below) should
    override per-call; the v1.1 acceptance gates depend on the
    production-path defaults being unchanged.

    Why this matters for ``paths.cfr()``
    -----------------------------------
    The ``paths.cfr()`` implementation broadcasts the per-path
    amplitude tensor against a per-(path, time, freq) phase
    rotation tensor. The intermediate shape is
    ``[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths,
    num_time_steps, num_freqs]`` and its element count is the
    product of those seven axes. Mitsuba / Dr.Jit caps a single
    tensor allocation at ``2^32 == 4,294,967,296`` entries; for a
    typical Sprint 5 RT config (3 UEs * 10 slots = 30 receivers,
    3 BS antennas, 14 OFDM symbols, 64 subcarriers) the fixed
    factor is ``80,640`` and so the per-source path count must
    stay below ``2^32 / 80,640 ~ 53,000`` to avoid a runtime
    overflow.

    Production presets (``urban_street_canyon_preset``,
    ``indoor_anechoic_preset``, ``free_space_los_preset``) all set
    ``diffuse_reflection=False, scattering_coefficient=0.0``, so
    the stochastic ray sampler does not fire and the retained path
    count is tens to a few hundred -- well under the overflow
    ceiling regardless of ``samples_per_src``. The overflow only
    manifests in test paths that explicitly opt in to
    ``diffuse_reflection=True`` with non-zero scattering, where the
    per-seed retained path count can exceed 53k. Those tests should
    override both ``samples_per_src`` and ``max_num_paths_per_src``
    explicitly (e.g. ``RTSceneConfig(diffuse_reflection=True,
    scattering_coefficient=0.5, samples_per_src=10_000,
    max_num_paths_per_src=10_000)``) to bound the intermediate
    tensor.
    """

    max_num_paths_per_src: int = 1_000_000
    """Maximum number of valid paths retained per transmitter.

    Forwarded to ``PathSolver(...)``'s ``max_num_paths_per_src``
    kwarg. The default matches Sionna RT 2.0.1's own default
    (``1_000_000``) intentionally; see the ``samples_per_src``
    docstring above for the dataset-byte-equality rationale and
    the per-call override convention for stochastic configs. This
    knob is the hard cap on ``num_paths`` in the ``paths.cfr()``
    broadcast intermediate, so it is the load-bearing knob for
    bounding GPU memory consumption; the
    ``jit_var_counter() tried to create an array with > 2^32
    entries`` runtime failure that motivated exposing this kwarg
    fires when the retained path count overflows the Dr.Jit
    single-tensor cap.

    For a specular-only Sprint 5 production trace
    (``diffuse_reflection=False``) the actual retained path count
    is typically tens to a few hundred, so this cap has no effect
    on the recorded channel and the frozen v1 dataset is
    byte-identical to a re-freeze under this code path.
    """

    @property
    def num_ut(self) -> int:
        """Number of UEs (inferred from start-position array)."""
        return len(self.ut_pos_start)

    def __post_init__(self) -> None:
        # Validate trajectory shapes early -- a mismatch here would
        # cause confusing errors deep inside Sionna RT.
        n_start = len(self.ut_pos_start)
        n_end = len(self.ut_pos_end)
        if n_start != n_end:
            raise ValueError(
                f"ut_pos_start and ut_pos_end must list the same number "
                f"of UEs; got {n_start} vs {n_end}."
            )
        if n_start == 0:
            raise ValueError("Must have at least one UE.")
        for i, (s, e) in enumerate(zip(self.ut_pos_start, self.ut_pos_end, strict=False)):
            if len(s) != 3 or len(e) != 3:
                raise ValueError(f"UE {i} positions must be 3D (x, y, z); got start={s}, end={e}.")
        if not (0.0 <= self.scattering_coefficient <= 1.0):
            raise ValueError(
                f"scattering_coefficient must be in [0, 1]; got {self.scattering_coefficient!r}."
            )


# ---------------------------------------------------------------------------
# Scene loading helpers
# ---------------------------------------------------------------------------


def _load_scene(name: str) -> Any:
    """Load a Sionna RT scene by built-in name or file path.

    Built-in scene resolution: Sionna RT exposes a handful of demo
    scenes through ``sionna.rt.scene.<name>``. We try that first, then
    fall back to treating the argument as a filesystem path.
    """
    import sionna.rt as srt

    scene_arg = getattr(srt.scene, name) if hasattr(srt.scene, name) else name

    return srt.load_scene(scene_arg)


def _build_arrays(
    scene: Any,
    num_bs_ant: int,
    num_ut_ant: int,
) -> None:
    """Configure ``scene.tx_array`` and ``scene.rx_array`` in place.

    Mirrors the SYS-meets-RT tutorial: the BS uses a 3GPP TR 38.901
    pattern and the UE uses a dipole pattern, both vertically
    polarized. We keep the polarization single because Phase 2's
    target is the SISO/SIMO case (`Closing the Loop` Table II:
    SRK is SISO-only and we hold our offline channel models to the
    same restriction for parity).
    """
    from sionna.rt import PlanarArray

    scene.tx_array = PlanarArray(
        num_rows=num_bs_ant,
        num_cols=1,
        pattern="tr38901",
        polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=num_ut_ant,
        pattern="dipole",
        polarization="V",
    )


def _add_transmitter(scene: Any, config: RTSceneConfig) -> None:
    from sionna.rt import Transmitter

    scene.add(
        Transmitter(
            "bs0",
            position=np.asarray(config.bs_position, dtype=np.float64),
            look_at=np.asarray(config.bs_look_at, dtype=np.float64),
            power_dbm=config.bs_power_dbm,
            display_radius=3.0,
        )
    )


def _override_scattering_coefficient(scene: Any, value: float) -> None:
    """Set every material's scattering_coefficient to ``value``.

    Sionna RT's built-in scenes ship with ITU materials whose default
    ``scattering_coefficient`` is 0, so even when the path solver is
    invoked with ``diffuse_reflection=True`` no diffuse paths are
    produced. This helper walks the loaded scene's material registry
    and overrides each material's coefficient, which is what makes
    the stochastic ray sampler actually exercise.

    The override is applied to the *loaded scene only*, not to the
    underlying scene XML or Sionna's material catalog -- it does not
    persist across :func:`generate_rt_cfr` calls. Sprint 5 production
    runs that omit ``scattering_coefficient`` see the stock ITU
    materials.

    Iterating the material dict avoids hardcoding scene-specific
    material names (concrete, metal, etc.) and works on any built-in
    or custom scene.
    """
    # ``scene.radio_materials`` is a dict-like keyed by material name
    # in Sionna RT 2.0.1. Some material types may be read-only or
    # frequency-driven; we set the attribute defensively and skip
    # silently on materials that refuse to accept the assignment, so
    # a single quirky material never breaks scene initialization.
    materials = getattr(scene, "radio_materials", None)
    if materials is None:
        return
    for mat in materials.values():
        try:
            mat.scattering_coefficient = value
        except (AttributeError, TypeError):
            # Read-only material (e.g. ITU model in some Sionna
            # versions) -- skip rather than abort the whole scene.
            continue


def _add_mobile_receivers(scene: Any, config: RTSceneConfig, num_slots: int) -> None:
    """Add ``num_slots x num_ut`` receivers along linear trajectories.

    Naming convention: ``ut{ut_idx}_slot{slot_idx}``. The path-solver
    output is then flattened in (slot, ut) order, which the caller
    reshapes back into the canonical 7-D CFR layout.
    """
    from sionna.rt import Receiver

    pos_start = np.asarray(config.ut_pos_start, dtype=np.float64)
    pos_end = np.asarray(config.ut_pos_end, dtype=np.float64)

    if num_slots == 1:
        # Edge case: tutorial divides by (num_slots - 1). For a
        # single-slot trace, just place each UE at its start
        # position and skip the interpolation.
        for ut_idx in range(config.num_ut):
            scene.add(
                Receiver(
                    f"ut{ut_idx}_slot0",
                    position=pos_start[ut_idx, :],
                    display_radius=1.0,
                    color=[0.0, 0.0, 0.0],
                )
            )
        return

    step = (pos_end - pos_start) / (num_slots - 1)
    for slot_idx in range(num_slots):
        pos_curr = pos_start + slot_idx * step
        for ut_idx in range(config.num_ut):
            scene.add(
                Receiver(
                    f"ut{ut_idx}_slot{slot_idx}",
                    position=pos_curr[ut_idx, :],
                    display_radius=1.0,
                    color=[0.0, 0.0, 0.0],
                )
            )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_rt_cfr(
    config: RTSceneConfig,
    *,
    num_slots: int,
    resource_grid: ResourceGrid,
    seed: int,
    device: str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Generate a Sionna RT-driven CFR for ``num_slots`` slots.

    Implements the SYS-meets-RT tutorial pattern in five steps:
    load scene, configure arrays, add transmitter, add per-slot
    receivers, run path solver, convert to CFR.

    The mobility model is *linear interpolation* between
    ``config.ut_pos_start`` and ``config.ut_pos_end`` -- the tutorial's
    default. Each "slot" corresponds to one position along that
    trajectory; fading within a slot is captured by Sionna RT's
    intra-symbol channel-aging through ``num_time_steps =
    num_ofdm_symbols`` and ``sampling_frequency = 1 /
    ofdm_symbol_duration``.

    Parameters
    ----------
    config
        Scene + trajectory configuration.
    num_slots
        Number of consecutive slots / receiver positions per UE.
    resource_grid
        Drives ``num_ofdm_symbols``, ``fft_size``, etc. Must use the
        same ``carrier_frequency`` and ``subcarrier_spacing`` as the
        scene.
    seed
        Integer seed. Forwarded to ``PathSolver(...)``'s ``seed=``
        kwarg, which controls the stochastic shoot-and-bounce ray
        sampler. Two calls with the same seed (and identical scene +
        receivers) produce bit-identical CFR tensors. Two different
        seeds produce different tensors. ``sionna.phy.config.seed`` is
        also reset to the same value so any Sionna PHY randomness
        downstream stays in sync.
    device, dtype
        Optional output placement / precision overrides.

    Returns
    -------
    torch.Tensor
        Channel frequency response with the canonical layout
        ``[num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant,
        num_ofdm_symbols, num_subcarriers]``.

    Raises
    ------
    ValueError
        If ``num_slots < 1`` or the produced CFR does not match the
        canonical shape.
    """
    if num_slots < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")

    from sionna.rt import PathSolver

    _seed_sionna(seed)

    # 1. Build scene
    scene = _load_scene(config.scene_name)
    scene.frequency = float(config.carrier_frequency)
    scene.bandwidth = float(resource_grid.fft_size * resource_grid.subcarrier_spacing)

    # 2. Antenna arrays
    _build_arrays(scene, config.num_bs_ant, config.num_ut_ant)

    # 3. Transmitter
    _add_transmitter(scene, config)

    # 4. Receivers (mobility encoded as enumerated future positions)
    _add_mobile_receivers(scene, config, num_slots)

    # 4.5 Optionally override per-material scattering coefficients.
    # Sionna's built-in scenes (e.g. simple_street_canyon) ship with
    # ITU material defaults that have scattering_coefficient=0, which
    # means even with diffuse_reflection=True on the solver, the
    # path tracer finds zero diffuse paths. Bumping S to a positive
    # value on every material is what makes the stochastic ray
    # sampler actually fire; it's the gate the seed kwarg
    # eventually controls. See the Sionna RT scattering tutorial,
    # which walks through this exact behavior on this exact scene.
    if config.scattering_coefficient > 0.0:
        _override_scattering_coefficient(scene, float(config.scattering_coefficient))

    # 5. Path solver into frequency response.
    # Sionna RT 2.0.1's PathSolver has its own ``seed`` kwarg used to
    # control the stochastic shoot-and-bounce sampling -- setting only
    # ``sionna.phy.config.seed`` is **not** sufficient for RT
    # reproducibility (PHY and RT have independent RNGs; RT runs on
    # Mitsuba/Dr.Jit). See the Sionna RT 2.0.1 "Introduction"
    # tutorial: "You can provide the seed argument to the solver to
    # ensure reproducibility."
    #
    # ``samples_per_src`` and ``max_num_paths_per_src`` are forwarded
    # from RTSceneConfig with conservative defaults (10_000 each)
    # that keep the ``paths.cfr()`` broadcast intermediate well
    # under the Dr.Jit ``2^32`` single-tensor cap. See the
    # RTSceneConfig field docstrings for the fixed-factor arithmetic;
    # the cap matters because the Sionna defaults (1_000_000 each)
    # produce intermittent runtime failures on diffuse-reflection
    # configs where the stochastic sampler's retained path count
    # varies seed-to-seed.
    p_solver = PathSolver()
    paths = p_solver(
        scene,
        max_depth=config.max_depth,
        refraction=config.refraction,
        diffuse_reflection=config.diffuse_reflection,
        samples_per_src=int(config.samples_per_src),
        max_num_paths_per_src=int(config.max_num_paths_per_src),
        seed=int(seed),
    )

    frequencies = subcarrier_frequencies_for_grid(resource_grid)
    h_freq_flat = paths.cfr(
        frequencies=frequencies,
        sampling_frequency=1.0 / resource_grid.ofdm_symbol_duration,
        num_time_steps=resource_grid.num_ofdm_symbols,
        out_type="torch",
    )
    # h_freq_flat shape (per Sionna RT 2.0 convention):
    # [num_slots*num_ut, num_rx_ant, num_tx, num_tx_ant,
    #  num_ofdm_symbols, num_subcarriers]
    # where one Receiver in the scene = one row in the leading axis.
    #
    # Canonical target:
    # [num_slots, num_ut, num_ut_ant, num_bs, num_bs_ant,
    #  num_ofdm_symbols, num_subcarriers]
    #
    # Mapping:
    #   leading axis -> (num_slots, num_ut)   -- by reshape; receivers
    #                                            were added in slot-major
    #                                            order in _add_mobile_receivers
    #   num_rx_ant   -> num_ut_ant            -- rx_array geometry
    #   num_tx       -> num_bs                -- one Transmitter, so == 1
    #   num_tx_ant   -> num_bs_ant            -- tx_array geometry
    h_freq = h_freq_flat.contiguous().reshape(
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        1,  # num_bs
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )

    if dtype is not None:
        h_freq = h_freq.to(dtype)
    if device is not None:
        h_freq = h_freq.to(device)

    # Final shape sanity check.
    expected = (
        num_slots,
        config.num_ut,
        config.num_ut_ant,
        1,  # num_bs (Sprint 1: single BS)
        config.num_bs_ant,
        resource_grid.num_ofdm_symbols,
        resource_grid.fft_size,
    )
    if tuple(h_freq.shape) != expected:
        raise ValueError(
            f"RT CFR shape mismatch: got {tuple(h_freq.shape)}, expected "
            f"{expected}. Canonical layout is {CFR_SHAPE_DOC}. This "
            "usually means num_ut_ant or num_bs_ant in RTSceneConfig "
            "disagrees with the rx_array / tx_array geometry built in "
            "_build_arrays."
        )
    if h_freq.dim() != CANONICAL_CFR_NDIM:
        raise ValueError(
            f"RT CFR must be {CANONICAL_CFR_NDIM}-dimensional; got "
            f"{h_freq.dim()}-D shape {tuple(h_freq.shape)}."
        )
    return h_freq


# ---------------------------------------------------------------------------
# Scene presets (Phase 3 Sprint 4)
# ---------------------------------------------------------------------------
#
# Three named factories so the Hydra sweep grid in Sprint 5 can refer to
# scenes by handle ("urban_canyon" / "indoor_anechoic" / "free_space_los")
# rather than carrying full RTSceneConfig dictionaries through every YAML
# file. Each factory returns a fully-populated RTSceneConfig.
#
# The three presets cover the spectrum of fidelity the paper's evaluation
# ladder needs:
#
# * Urban street canyon -- the rich-multipath, mobile, multi-UE scene
#   that reproduces the Globecom 2026 MARL paper's setup. This is the
#   Tier-A "MU-MIMO offline-only" reference. UE positions are along
#   parallel streets at vehicular speeds; the BS is rooftop-mounted.
#
# * Indoor anechoic -- a single fixed UE in an empty room with weak
#   scattering. Closest analogue to the SRK channel emulator's
#   controllable-RF setup, so the SRK-eligible Tier-B subset has a
#   Sionna RT counterpart that the verifier can train against.
#
# * Free-space LoS -- a single UE on a clear unobstructed path, no
#   walls, no scatter. AWGN-equivalent at the link layer; gives the
#   Boccuzzi RUE-regression check from Phase 2 a continuous extension
#   into the RT pipeline so the regression is checked across the full
#   fidelity ladder, not only on the analytic ConstantSinrSource.
#
# All three use 3.5 GHz N78 with 30 kHz SCS and 51 PRBs (the Sprint 4
# spec). The BS power defaults to 10 dBm in each preset factory to
# match the SYS-meets-RT tutorial and preserve byte-equality for every
# existing caller (cdl_a_rt's single-UE path, Phase 2 test fixtures).
# Sprint 9.5 Phase A parameterized the kwarg so callers requiring a
# macrocell-realistic power (urban_canyon_multiue at 46 dBm) can
# override without affecting other RT consumers.


def urban_street_canyon_preset(
    *,
    num_vehicle_ues: int = 4,
    seed_idx: int = 0,
    bs_power_dbm: float = 10.0,
    num_ut_ant: int = 1,
    num_bs_ant: int = 4,
) -> RTSceneConfig:
    """Urban street-canyon preset.

    Mirrors the Globecom 2026 MARL paper's scene: rooftop BS, several
    vehicle UEs on predefined linear trajectories along parallel streets
    at typical vehicular speeds. Mobility is realized as enumerated
    receiver positions per slot (the SYS-meets-RT idiom), not by live
    ray-tracing updates -- this keeps generation throughput-bound and
    bitwise-reproducible across runs at a fixed seed.

    Parameters
    ----------
    num_vehicle_ues
        Number of vehicle UEs. Default ``4`` matches the MARL paper.
        Capped at ``8`` so the per-slot receiver count stays in the
        regime the path solver runs comfortably on a single GPU.
    seed_idx
        Selects from the bank of pre-baked trajectory *variants*
        (``_TRAJECTORY_VARIANTS``, currently 5; indexed mod 5) so
        distinct Hydra-sweep seeds exercise genuinely different UE
        layouts. This is the ONLY source of channel diversity across
        sweep seeds for this scene: the scene is purely specular, so
        Sionna RT's path solver is deterministic and the ``seed``
        argument to ``generate_rt_cfr`` controls nothing stochastic
        in the channel. The runner is responsible for forwarding a
        per-seed ``seed_idx`` (see ``_execute_multiue_scenario`` in
        ``scripts/01_generate_wheatley_csi.py``); a caller that
        leaves ``seed_idx`` at its default gets variant 0 every time.
    bs_power_dbm
        BS transmit power in dBm; recorded as scene metadata. Default
        ``10.0`` matches the SYS-meets-RT tutorial and preserves
        byte-equality for callers that do not pass the kwarg (the
        single-UE ``cdl_a_rt`` path and Phase 2 test fixtures).

        Sprint 9.5 Phase A note: ``bs_power_dbm`` does NOT enter the
        SINR pipeline. Sionna RT's ``paths.cfr()`` returns the
        unit-transmit-power CFR; power scaling in Sionna is applied
        downstream (e.g. via ``RZFPrecodedChannel(tx_power=...)``),
        not to the coefficients ``paths.cfr()`` returns. The
        operating point is set entirely by ``mean_snr_db`` *after*
        per-UE unit-power normalization (see
        ``sionna_models.normalize_cfr_to_unit_power`` with
        ``per_ue=True`` and the ``urban_canyon_multiue.yaml`` header).
        ``bs_power_dbm`` is therefore honest scene metadata for the
        paper's implementation-details section, not a calibration
        constant. The ``urban_canyon_multiue.yaml`` value of
        ``46.0`` dBm (40 W) is a realistic 5G macrocell figure.
    num_ut_ant
        Number of UE antenna elements. Default ``1`` (SISO per UE)
        reproduces the pre-Sprint-9.5-Phase-C hardcode bit-for-bit,
        so ``cdl_a_rt`` and the rank-1 ``urban_canyon_multiue``
        multi-UE block materialize byte-equivalent scenes. The
        ``urban_canyon_multiue_mimo`` channel passes ``2`` so the
        per-UE channel matrix can physically support a rank-2
        transmission; the four-stage scheduler's ``true_rank`` then
        has real spatial degrees of freedom to perturb under RI /
        PMI tampering. A YAML-only ``ue_rank`` bump without this
        parameter would stamp a fictional rank-2 report on a
        structurally rank-1 channel -- the exact trap the
        ``cdl_a_rt.yaml`` header warns against.
    num_bs_ant
        Number of BS antenna elements. Default ``4`` matches the
        pre-Sprint-9.5-Phase-C hardcode -- a 4-element BS array
        sized for rank>1 MU-MIMO ablations within the Sionna RT
        default GPU budget.

    Returns
    -------
    RTSceneConfig
        Ready-to-use configuration. The caller passes it to
        :func:`generate_rt_cfr` (or wraps it in
        :class:`SionnaRTSinrSource`).
    """
    if num_vehicle_ues < 1:
        raise ValueError(f"num_vehicle_ues must be >= 1, got {num_vehicle_ues}")
    if num_vehicle_ues > 8:
        raise ValueError(
            f"num_vehicle_ues={num_vehicle_ues} exceeds the Sprint 4 cap of 8; "
            "extend the trajectory bank below before raising it further."
        )
    if num_ut_ant < 1:
        raise ValueError(f"num_ut_ant must be >= 1, got {num_ut_ant}")
    if num_bs_ant < 1:
        raise ValueError(f"num_bs_ant must be >= 1, got {num_bs_ant}")
    # Trajectory variant bank. Sprint 9.5 Phase A RCA replaced the
    # original single 8-row bank + index rotation. Two problems with
    # the old design:
    #
    #   1. Decodability. Several old trajectories ran far off the
    #      main street (e.g. the (24, 55) -> (24, -10) "southbound
    #      cross" started 55 m down a side street, deep in NLoS
    #      shadow). After per-UE unit-power normalization that UE's
    #      *linear* trajectory-mean SINR is still mean_snr_db, but
    #      ~80% of its trajectory energy sits in 2 LoS slots and the
    #      remaining slots are 30+ dB down -- genuinely undecodable.
    #      gate (k) / BLER see the per-slot dB values and cannot
    #      pass. Normalization cannot fix a trajectory that is
    #      physically in a null; the geometry itself had to change.
    #
    #   2. Seed invariance. The scene is purely specular
    #      (diffuse_reflection=False, scattering_coefficient=0.0,
    #      refraction=False), so Sionna RT's path solver is
    #      deterministic -- the ``seed`` kwarg to ``generate_rt_cfr``
    #      controls nothing stochastic. The OLD index rotation only
    #      *reordered* the same 8 trajectories, so seed N and seed M
    #      assigned the identical trajectory set to UEs 0..3 whenever
    #      both rotations landed on the same prefix. Channel
    #      diversity across sweep seeds was therefore near-zero.
    #
    # Fix: ``_TRAJECTORY_VARIANTS`` is a tuple of 5 *genuinely
    # distinct* 8-UE layouts. Every UE in every variant stays on or
    # near the main street (|y| small, BS distance ~25-52 m) so the
    # whole trajectory is LoS-dominated and decodable. ``seed_idx``
    # selects the variant (mod 5); distinct sweep seeds therefore get
    # distinct channel realizations even though the path solver is
    # deterministic. Within a variant, rows 0/1 are eastbound and
    # 2/3 westbound on offset lanes; 4..7 add further lanes for the
    # 5<=num_vehicle_ues<=8 case. Each row is a 3D (start, end) pair.
    #
    # Per-UE post-normalization operating points (12-slot validation,
    # mean_snr_db=12.0): every UE lands at arithmetic-mean SINR
    # ~9.6-11.7 dB with a 5-16 dB trajectory range and zero slots
    # below -2 dB -- structurally comparable to the TDL-C / CDL-A
    # reference channels (~9 dB range, ~2.5 dB std).
    _TRAJECTORY_VARIANTS = (
        # -- variant 0: balanced E/W, four offset lanes ----------------
        (
            ((-12.0, 0.0, 1.5), (44.0, 0.0, 1.5)),
            ((-8.0, 4.0, 1.5), (48.0, 4.0, 1.5)),
            ((56.0, 0.0, 1.5), (2.0, 0.0, 1.5)),
            ((60.0, 4.0, 1.5), (6.0, 4.0, 1.5)),
            ((-10.0, 8.0, 1.5), (46.0, 8.0, 1.5)),
            ((58.0, 8.0, 1.5), (4.0, 8.0, 1.5)),
            ((-6.0, -4.0, 1.5), (50.0, -4.0, 1.5)),
            ((54.0, -4.0, 1.5), (0.0, -4.0, 1.5)),
        ),
        # -- variant 1: shifted east, tighter cluster ------------------
        (
            ((-4.0, 2.0, 1.5), (40.0, 2.0, 1.5)),
            ((0.0, 6.0, 1.5), (44.0, 6.0, 1.5)),
            ((50.0, 2.0, 1.5), (8.0, 2.0, 1.5)),
            ((54.0, 6.0, 1.5), (12.0, 6.0, 1.5)),
            ((-2.0, 9.0, 1.5), (42.0, 9.0, 1.5)),
            ((52.0, 9.0, 1.5), (10.0, 9.0, 1.5)),
            ((2.0, -3.0, 1.5), (46.0, -3.0, 1.5)),
            ((48.0, -3.0, 1.5), (6.0, -3.0, 1.5)),
        ),
        # -- variant 2: slow UEs, short trajectories -------------------
        (
            ((10.0, 0.0, 1.5), (30.0, 0.0, 1.5)),
            ((14.0, 4.0, 1.5), (34.0, 4.0, 1.5)),
            ((40.0, 0.0, 1.5), (20.0, 0.0, 1.5)),
            ((44.0, 4.0, 1.5), (24.0, 4.0, 1.5)),
            ((12.0, 8.0, 1.5), (32.0, 8.0, 1.5)),
            ((42.0, 8.0, 1.5), (22.0, 8.0, 1.5)),
            ((16.0, -4.0, 1.5), (36.0, -4.0, 1.5)),
            ((38.0, -4.0, 1.5), (18.0, -4.0, 1.5)),
        ),
        # -- variant 3: fast UEs, wide x-span --------------------------
        (
            ((-15.0, 2.0, 1.5), (52.0, 2.0, 1.5)),
            ((-11.0, 6.0, 1.5), (56.0, 6.0, 1.5)),
            ((62.0, 2.0, 1.5), (-5.0, 2.0, 1.5)),
            ((58.0, 6.0, 1.5), (-9.0, 6.0, 1.5)),
            ((-13.0, 9.0, 1.5), (54.0, 9.0, 1.5)),
            ((60.0, 9.0, 1.5), (-7.0, 9.0, 1.5)),
            ((-9.0, -5.0, 1.5), (50.0, -5.0, 1.5)),
            ((56.0, -5.0, 1.5), (-11.0, -5.0, 1.5)),
        ),
        # -- variant 4: asymmetric mix of speeds and lanes -------------
        (
            ((-6.0, 1.0, 1.5), (38.0, 1.0, 1.5)),
            ((4.0, 5.0, 1.5), (30.0, 5.0, 1.5)),
            ((52.0, 1.0, 1.5), (14.0, 1.0, 1.5)),
            ((46.0, 5.0, 1.5), (18.0, 5.0, 1.5)),
            ((0.0, 10.0, 1.5), (40.0, 10.0, 1.5)),
            ((50.0, 10.0, 1.5), (16.0, 10.0, 1.5)),
            ((8.0, -6.0, 1.5), (44.0, -6.0, 1.5)),
            ((42.0, -6.0, 1.5), (10.0, -6.0, 1.5)),
        ),
    )
    # ``seed_idx`` selects a variant. Distinct sweep seeds -> distinct
    # channel realizations (the path-solver seed is inert here; see
    # the comment block above).
    variant = _TRAJECTORY_VARIANTS[int(seed_idx) % len(_TRAJECTORY_VARIANTS)]
    chosen = variant[:num_vehicle_ues]
    starts = tuple(s for s, _ in chosen)
    ends = tuple(e for _, e in chosen)
    return RTSceneConfig(
        scene_name="simple_street_canyon",
        carrier_frequency=3.5e9,
        bs_position=(32.5, 10.5, 23.0),
        bs_look_at=(22.0, -8.0, 0.0),
        bs_power_dbm=float(bs_power_dbm),
        ut_pos_start=starts,
        ut_pos_end=ends,
        # Phase 4 Sprint 9.5 Phase C: antenna geometry is now a
        # caller-supplied parameter. The defaults (num_ut_ant=1,
        # num_bs_ant=4) reproduce the pre-Sprint-9.5-Phase-C hardcode
        # bit-for-bit, so every existing caller -- the single-UE
        # cdl_a_rt path and the rank-1 urban_canyon_multiue multi-UE
        # block -- materializes byte-equivalent scenes. The
        # urban_canyon_multiue_mimo channel passes num_ut_ant=2 so
        # the RT scene produces a real rank-2 (2x4) per-UE channel
        # matrix instead of a structurally rank-1 one.
        num_ut_ant=int(num_ut_ant),
        num_bs_ant=int(num_bs_ant),
        max_depth=8,
        refraction=False,
        diffuse_reflection=False,
        scattering_coefficient=0.0,
    )


def indoor_anechoic_preset() -> RTSceneConfig:
    """Indoor anechoic-style preset.

    Single fixed UE in a single-room scene with weak diffuse
    reflection. This is the closest analogue to SRK's controllable-RF
    setup (the docs/srk_notes.md "controllable-RF" mode), so the
    SRK-eligible Tier-B subset of Wheatley-CSI has a Sionna RT
    counterpart that the verifier can train against. The path solver
    runs with ``max_depth=2`` (line-of-sight + one reflection) which
    keeps the channel delay-spread tight -- inside the SRK 256-tap
    ceiling the CIR translator (Sprint 6) imposes.

    Returns
    -------
    RTSceneConfig
        Configuration with ``num_ut == 1`` and a static UE.
    """
    return RTSceneConfig(
        scene_name="simple_street_canyon",
        carrier_frequency=3.5e9,
        bs_position=(0.0, 0.0, 3.0),
        bs_look_at=(5.0, 0.0, 1.5),
        bs_power_dbm=10.0,
        ut_pos_start=((5.0, 0.0, 1.5),),
        ut_pos_end=((5.0, 0.0, 1.5),),  # static -- start == end
        num_ut_ant=1,
        num_bs_ant=1,
        # Limited multipath: LoS plus one bounce. Keeps delay spread
        # narrow enough for the SRK 256-tap ceiling in Sprint 6.
        max_depth=2,
        refraction=False,
        # Weak diffuse component models the residual scattering of a
        # near-anechoic chamber's imperfect absorbers. Set
        # diffuse_reflection=False keeps generation deterministic at a
        # given seed; the small scattering_coefficient is then a no-op
        # for the path solver and the channel is effectively LoS+bounce
        # without stochastic ray sampling. Flip both to True if you
        # want the verifier to see slight stochastic variation here.
        diffuse_reflection=False,
        scattering_coefficient=0.0,
    )


def free_space_los_preset() -> RTSceneConfig:
    """Free-space line-of-sight preset.

    Single fixed UE on a clear unobstructed path. With ``max_depth=1``
    only the direct LoS ray contributes, so the channel collapses to
    a complex-exponential phase rotation -- the AWGN equivalent at the
    link layer. This preset gives the Phase 2 Boccuzzi RUE-regression
    check (which originally used the analytic ``ConstantSinrSource``)
    a continuous extension into the RT pipeline, so the regression is
    checked across the full fidelity ladder rather than only on the
    analytic source.

    Returns
    -------
    RTSceneConfig
        Configuration with ``num_ut == 1``, static UE, LoS only.
    """
    return RTSceneConfig(
        scene_name="simple_street_canyon",
        carrier_frequency=3.5e9,
        bs_position=(0.0, 0.0, 10.0),
        bs_look_at=(20.0, 0.0, 1.5),
        bs_power_dbm=10.0,
        ut_pos_start=((20.0, 0.0, 1.5),),
        ut_pos_end=((20.0, 0.0, 1.5),),  # static
        num_ut_ant=1,
        num_bs_ant=1,
        # LoS only -- no reflections, no scattering. This is what
        # makes the preset AWGN-equivalent at the link layer.
        max_depth=1,
        refraction=False,
        diffuse_reflection=False,
        scattering_coefficient=0.0,
    )


# ---------------------------------------------------------------------------
# RT-driven SinrSource (Phase 3 Sprint 4)
# ---------------------------------------------------------------------------


@dataclass
class SionnaRTSinrSource:
    """SinrSource backed by Sionna RT ``generate_rt_cfr`` + EESM reduction.

    Companion to :class:`channel.sionna_models.SionnaPHYDrivenSinrSource`
    that exposes the same single-method ``sinr_db(t) -> float`` contract
    over a Sionna RT scene-driven CFR. The lifecycle is identical:
    ``__post_init__`` eagerly runs :func:`generate_rt_cfr`, reduces
    ``h_freq`` to a per-slot per-UE effective SINR cache, and indexes
    into that cache from ``sinr_db(t)``. ``reset(seed)`` re-runs the
    full pipeline.

    Why two separate classes (PHY and RT) with near-identical bodies?
    Because the two CFR generators have *different* configuration
    types and *different* reproducibility seams. PHY-driven sources
    reseed via ``sionna.phy.config.seed``; RT sources additionally
    pin the path solver's own ``seed`` kwarg. Sharing one class would
    require either a tagged-union config or runtime ``isinstance``
    branching; two classes keep the per-source contract explicit.
    The runner does not care which one it gets -- both honor the
    :class:`harness.offline_runner.SinrSource` Protocol.

    Parameters
    ----------
    scene_config
        :class:`RTSceneConfig` describing the scene, BS placement,
        UE trajectories, and antenna geometry. Use one of the
        ``urban_street_canyon_preset`` / ``indoor_anechoic_preset``
        / ``free_space_los_preset`` factories or build a fresh
        instance for ad-hoc evaluations.
    resource_grid
        :class:`~sionna.phy.ofdm.ResourceGrid` describing OFDM
        numerology. Must use the same ``carrier_frequency`` as
        ``scene_config``.
    num_slots
        Number of cached slots. Calls to ``sinr_db(t)`` with
        ``t >= num_slots`` wrap modulo this value (defensive
        replay, mirrors :class:`SionnaPHYDrivenSinrSource`).
    seed
        Initial seed for the path solver and Sionna PHY config. Used
        on first generation; later overridden by :meth:`reset`.
    sinr_config
        :class:`PhyDrivenSinrConfig` controlling SNR and reduction.
        The default ``mean_snr_db = 12`` is what the Phase 2 fixtures
        use; the urban canyon preset benefits from a higher mean
        because RT path-loss is more aggressive than the analytic
        surrogates.
    ue_id
        Which UE column of the cache to expose through ``sinr_db(t)``.
        For multi-UE scenes the multi-UE runner builds one source per
        UE with this set appropriately. Default ``0``.
    device
        Optional torch device hint forwarded to ``generate_rt_cfr``.
    """

    scene_config: RTSceneConfig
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
        if self.ue_id < 0 or self.ue_id >= int(self.scene_config.num_ut):
            raise IndexError(
                f"ue_id={self.ue_id} out of range "
                f"[0, {int(self.scene_config.num_ut)}) for the configured scene."
            )
        self._regenerate(int(self.seed))

    def _regenerate(self, seed: int) -> None:
        """Run :func:`generate_rt_cfr` and refresh the SINR + f_ch caches.

        Phase 3 Sprint 5: this method is now backed by the
        process-local shared cache (:func:`_rt_cache_get_or_build`).
        Multiple :class:`SionnaRTSinrSource` instances in the same
        ``(scene, resource_grid, num_slots, seed, sinr_config,
        device)`` partition reuse the same path-solver output,
        amortizing the dominant cost (urban-canyon RT solving at
        ~8-12 s) across attack/baseline/traffic axes that the path
        solver does not see. ``docs/reproducing_results.md`` Sec. 3.1
        calls out this property: "path solver runs once per source,
        not per slot."

        Sprint R0.2: the cached value is now the
        ``(sinr_db_2d, fch_3d)`` struct, so a cache **hit** returns
        the ``f_ch`` block alongside the scalar -- the multi-UE RT
        generator builds one source per UE against the same
        partition key, and every UE after the first is a hit.
        """
        entry = _rt_cache_get_or_build(
            scene_config=self.scene_config,
            resource_grid=self.resource_grid,
            num_slots=int(self.num_slots),
            seed=int(seed),
            sinr_config=self.sinr_config,
            device=self.device,
        )
        self._sinr_db_cache = entry.sinr_db_2d
        self._fch_cache = entry.fch_3d

    def sinr_db(self, t: int) -> float:
        """Return the cached per-slot effective SINR (dB) for ``ue_id``."""
        idx = int(t) % int(self.num_slots)
        return float(self._sinr_db_cache[idx, int(self.ue_id)])

    def fch_vector(self, t: int) -> np.ndarray:
        """Return the cached f_ch block for ``ue_id`` at slot ``t``.

        Sprint R0.2 sibling accessor to :meth:`sinr_db`, mirroring
        its ``[idx, ue_id]`` cache indexing (including the defensive
        modulo wrap). Returns a fresh ``(FCH_BLOCK_SIZE,)`` float64
        copy in ``channel.sionna_models.FCH_BLOCK_FIELDS`` order so
        callers cannot mutate the shared cache entry.
        """
        idx = int(t) % int(self.num_slots)
        return np.asarray(self._fch_cache[idx, int(self.ue_id), :], dtype=np.float64).copy()

    def reset(self, seed: int | None = None) -> None:
        """Re-run the path solver and refresh the SINR cache.

        Parameters
        ----------
        seed
            New seed. ``None`` falls back to the constructor seed so
            the source is fully replayable from a single
            ``__post_init__`` -> ``reset(None)`` cycle.
        """
        effective = int(seed) if seed is not None else int(self.seed)
        self._regenerate(effective)
