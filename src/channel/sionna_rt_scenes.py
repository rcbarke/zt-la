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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from channel.sionna_models import (
    CANONICAL_CFR_NDIM,
    CFR_SHAPE_DOC,
    _seed_sionna,
    subcarrier_frequencies_for_grid,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from sionna.phy.ofdm import ResourceGrid

__all__ = [
    "RTSceneConfig",
    "generate_rt_cfr",
]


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
                raise ValueError(
                    f"UE {i} positions must be 3D (x, y, z); got " f"start={s}, end={e}."
                )
        if not (0.0 <= self.scattering_coefficient <= 1.0):
            raise ValueError(
                f"scattering_coefficient must be in [0, 1]; got "
                f"{self.scattering_coefficient!r}."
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
    p_solver = PathSolver()
    paths = p_solver(
        scene,
        max_depth=config.max_depth,
        refraction=config.refraction,
        diffuse_reflection=config.diffuse_reflection,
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
