"""BLER curve loaders and evaluators (Stage 4 / Phase 2 Sprint 0).

This module exposes the two block-error-rate (BLER) models that Closing
the Loop's link-adaptation pipeline uses, and keeps them deliberately
distinct.

* **SALAD's sigmoid model** (``salad_bler_db``) is a low-cost analytical
  approximation of the per-MCS BLER curve, fitted offline once and shipped
  as a CSV. SALAD's student/teacher SINR estimators use it *as their
  internal model* of the channel — they ask "given the SINR I think the
  channel has, what BLER would my model predict, and is that consistent
  with the ACK/NACK I just observed?"

* **Sionna's PHYAbstraction** (``make_phy_abstraction``) is the
  ground-truth simulator used by the harness. It loads precomputed BLER
  tables, interpolates to a fine SINR grid, computes effective SINR via
  EESM, and returns whether each transport block decoded successfully —
  this is what generates the HARQ ACK/NACK that the link-adaptation loop
  consumes.

Keeping these models distinct is intentional, not accidental. SALAD's
paper relies on the asymmetry: SALAD has a *model* of BLER, the *real
channel* has its own BLER, and the SALAD estimator's job is to close that
gap from observed feedback. Reusing one for the other would silently
collapse the very gap SALAD is designed to track.

The Phase 2 trace recorder will log values from both models per-slot so
downstream Phase 4-7 analysis can see them side-by-side.

References
----------
* SALAD source: ``third_party/salad/algos/`` and ``utils/estimators.py``
* SALAD BLER table: ``third_party/salad/data/bler_table_sigmoid_fit.csv``
* Sionna SYS PHYAbstraction:
  ``sionna.sys.phy_abstraction.PHYAbstraction``

See also `docs/architecture.md` §8 for the module-to-stage map.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ctl._third_party import salad_root

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    # Avoid forcing a torch / sionna import at module-load time. The
    # harness will pay that import cost lazily through
    # ``make_phy_abstraction()``.
    from sionna.sys import PHYAbstraction

__all__ = [
    # SALAD sigmoid model
    "SALAD_BLER_TABLE_PATH",
    "SaladSigmoidParams",
    "load_salad_bler_table",
    "get_salad_sigmoid_params",
    "salad_bler_db",
    # Sionna ground-truth simulator
    "make_phy_abstraction",
    # Diagnostics
    "salad_known_reference_point",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Path to SALAD's vendored sigmoid-fit BLER table.
SALAD_BLER_TABLE_PATH: Path = salad_root() / "data" / "bler_table_sigmoid_fit.csv"

#: Numerical clip used by SALAD's :class:`utils.interpolators.Sigmoid` to
#: keep BLER strictly inside the open interval ``(0, 1)``. We mirror it
#: bit-for-bit so our reimplementation here matches SALAD's evaluator.
_SALAD_SIGMOID_CLIP: float = 1e-16

#: Categories present in the SALAD CSV. Mapping to Sionna's
#: ``mcs_category`` integer convention (0 = PUSCH/uplink,
#: 1 = PDSCH/downlink, per Sionna SYS link_adaptation.py docstring).
_SALAD_CATEGORY_CHOICES: tuple[str, ...] = ("PDSCH", "PUSCH")

#: Code block sizes available in the SALAD sigmoid fit. Picking a CBS
#: outside this set will raise.
_SALAD_CBS_CHOICES: tuple[int, ...] = (24, 100, 500, 1000, 2000)


# ---------------------------------------------------------------------------
# SALAD sigmoid table
# ---------------------------------------------------------------------------


class SaladSigmoidParams(dict):
    """Sigmoid parameters indexed by MCS for one (category, table_index, CBS).

    Stored as a dict with exactly two keys to match SALAD's own format
    (``utils.misc.get_bler_sigmoid_params``):

    * ``"center"`` — ``np.ndarray`` of shape ``(n_mcs,)``, sigmoid center
      in dB, one entry per *available* MCS row in the table.
    * ``"scale"``  — ``np.ndarray`` of shape ``(n_mcs,)``, sigmoid scale
      in dB.

    The companion attribute ``mcs_index`` records which MCS index each
    row corresponds to (needed because the SALAD table starts at MCS=2
    or MCS=3 depending on the configuration). Use it to map an external
    MCS request back to the row index expected by ``salad_bler_db``.

    Notes
    -----
    The class subclasses ``dict`` so the SALAD upstream call sites that
    do ``params['center']`` continue to work unchanged.
    """

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        mcs_index: np.ndarray,
        category: str,
        table_index: int,
        cbs: int,
    ) -> None:
        super().__init__(center=center, scale=scale)
        if center.shape != scale.shape:
            raise ValueError(
                f"center and scale must have the same shape; "
                f"got {center.shape} vs {scale.shape}"
            )
        if center.shape != mcs_index.shape:
            raise ValueError(
                f"mcs_index shape {mcs_index.shape} must match center " f"shape {center.shape}"
            )
        self.mcs_index: np.ndarray = mcs_index
        self.category: str = category
        self.table_index: int = table_index
        self.cbs: int = cbs

    @property
    def mcs_min(self) -> int:
        """Lowest MCS index present in this fit."""
        return int(self.mcs_index.min())

    @property
    def mcs_max(self) -> int:
        """Highest MCS index present in this fit."""
        return int(self.mcs_index.max())


def load_salad_bler_table() -> pd.DataFrame:
    """Load the vendored SALAD sigmoid-fit BLER table.

    Returns
    -------
    pandas.DataFrame
        A copy of the CSV with columns ``category``, ``table_index``,
        ``MCS``, ``spectral_efficiency``, ``CBS_num_info_bits``,
        ``sigmoid_center_db``, ``sigmoid_scale_db``, ``fit_loss``.

    Raises
    ------
    FileNotFoundError
        If the vendored CSV is missing — usually because
        ``third_party/salad/`` has not been populated.
    """
    if not SALAD_BLER_TABLE_PATH.is_file():
        raise FileNotFoundError(
            f"SALAD BLER sigmoid table not found at {SALAD_BLER_TABLE_PATH}. "
            "Initialize the third_party/salad submodule with "
            "`git submodule update --init --recursive` (or run "
            "`bash scripts/infra/sync_third_party.sh`)."
        )
    df = pd.read_csv(SALAD_BLER_TABLE_PATH)
    expected_cols = {
        "category",
        "table_index",
        "MCS",
        "spectral_efficiency",
        "CBS_num_info_bits",
        "sigmoid_center_db",
        "sigmoid_scale_db",
        "fit_loss",
    }
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"SALAD BLER table at {SALAD_BLER_TABLE_PATH} is missing "
            f"expected columns: {sorted(missing)}"
        )
    return df


def get_salad_sigmoid_params(
    *,
    category: str = "PDSCH",
    table_index: int = 1,
    cbs: int = 2000,
    bler_table_df: pd.DataFrame | None = None,
) -> SaladSigmoidParams:
    """Get sigmoid (center, scale) per MCS for one configuration.

    This is the generalized form of SALAD's
    :func:`utils.misc.get_bler_sigmoid_params`, which only supports
    ``category == 'PDSCH'``. We accept ``'PUSCH'`` as well so the
    same loader serves both downlink (Closing the Loop's primary surface)
    and uplink (used by SALAD's own tutorials).

    Parameters
    ----------
    category
        ``"PDSCH"`` for downlink (default — matches the Closing the Loop
        threat model) or ``"PUSCH"`` for uplink.
    table_index
        5G NR MCS table index. The shipped CSV covers ``1`` and ``2``.
    cbs
        Code block size in information bits. Must be one of
        ``{24, 100, 500, 1000, 2000}``.
    bler_table_df
        Optional pre-loaded DataFrame from :func:`load_salad_bler_table`.
        If ``None``, the CSV is loaded fresh; pass an explicit df when
        repeated lookups should share one read.

    Returns
    -------
    SaladSigmoidParams
        Dict-like with keys ``"center"`` and ``"scale"`` (numpy arrays
        ordered by ascending MCS) and an attached ``mcs_index`` array
        for de-aliasing.

    Raises
    ------
    ValueError
        On unknown category, missing table_index, or unsupported CBS.
    """
    if category not in _SALAD_CATEGORY_CHOICES:
        raise ValueError(f"Unknown category {category!r}; supported: " f"{_SALAD_CATEGORY_CHOICES}")
    if cbs not in _SALAD_CBS_CHOICES:
        raise ValueError(f"Unsupported CBS {cbs}; available: {_SALAD_CBS_CHOICES}")

    df = bler_table_df if bler_table_df is not None else load_salad_bler_table()

    sub = df[
        (df["category"] == category)
        & (df["table_index"] == table_index)
        & (df["CBS_num_info_bits"] == cbs)
    ].sort_values(by="MCS")

    if sub.empty:
        raise ValueError(
            f"No SALAD BLER rows for category={category!r}, "
            f"table_index={table_index}, CBS={cbs}. Available "
            f"table_index values: "
            f"{sorted(df['table_index'].unique().tolist())}"
        )

    return SaladSigmoidParams(
        center=sub["sigmoid_center_db"].to_numpy(dtype=np.float64),
        scale=sub["sigmoid_scale_db"].to_numpy(dtype=np.float64),
        mcs_index=sub["MCS"].to_numpy(dtype=np.int64),
        category=category,
        table_index=int(table_index),
        cbs=int(cbs),
    )


def salad_bler_db(
    sinr_db: np.ndarray | float,
    sigmoid_params: SaladSigmoidParams,
    mcs: int | np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate SALAD's sigmoid BLER model at given SINR(s) and MCS index.

    The SALAD model is::

        likelihood(SINR_dB) = sigmoid((SINR_dB - center) / scale)
        BLER(SINR_dB)       = 1 - likelihood(SINR_dB)

    with both ``likelihood`` and ``BLER`` clipped to
    ``[1e-16, 1 - 1e-16]`` to avoid numerical issues. This matches
    ``utils.interpolators.Sigmoid`` in the vendored SALAD source byte-
    for-byte.

    Parameters
    ----------
    sinr_db
        SINR value(s) in dB. Scalar or array-like of any shape.
    sigmoid_params
        The ``SaladSigmoidParams`` returned by
        :func:`get_salad_sigmoid_params`.
    mcs
        Which MCS to evaluate. If ``None``, BLER is evaluated for every
        MCS in ``sigmoid_params`` and the leading axis of the result
        indexes MCS. If a scalar, only that MCS row is used and the
        result has the same shape as ``sinr_db``.

    Returns
    -------
    numpy.ndarray
        BLER values in ``[1e-16, 1 - 1e-16]``. Shape:

        * ``sinr_db.shape`` if ``mcs`` is a scalar
        * ``(n_mcs, *sinr_db.shape)`` if ``mcs`` is None
    """
    sinr_arr = np.asarray(sinr_db, dtype=np.float64)
    centers = sigmoid_params["center"]
    scales = sigmoid_params["scale"]

    if mcs is None:
        # Broadcast over all MCS in the table. Output shape:
        # (n_mcs, *sinr_arr.shape).
        z = (sinr_arr[None, ...] - centers.reshape((-1,) + (1,) * sinr_arr.ndim)) / scales.reshape(
            (-1,) + (1,) * sinr_arr.ndim
        )
    else:
        # Resolve MCS request to row index in the params table.
        idx = _resolve_mcs_to_row(mcs, sigmoid_params)
        z = (sinr_arr - centers[idx]) / scales[idx]

    # Extreme SINRs (e.g. the clip-test fixture at ±1000 dB) blow exp(-z)
    # to inf. The result is exactly the clip floor/ceiling, so the
    # warning is noise; suppress only ``over`` and ``invalid`` so any
    # genuine numerical issues elsewhere still surface.
    with np.errstate(over="ignore", invalid="ignore"):
        likelihood = 1.0 / (1.0 + np.exp(-z))
    bler = 1.0 - likelihood
    return np.clip(bler, _SALAD_SIGMOID_CLIP, 1.0 - _SALAD_SIGMOID_CLIP)


def _resolve_mcs_to_row(mcs: int | np.ndarray, sigmoid_params: SaladSigmoidParams) -> np.ndarray:
    """Map MCS index (5G NR convention) to row index in ``sigmoid_params``."""
    mcs_arr = np.asarray(mcs, dtype=np.int64)
    table = sigmoid_params.mcs_index
    # np.searchsorted gives a candidate row; verify exact match so we
    # never silently return BLER for the wrong MCS.
    candidate = np.searchsorted(table, mcs_arr)
    safe = np.clip(candidate, 0, table.size - 1)
    out_of_range = candidate >= table.size
    not_exact = table[safe] != mcs_arr
    if np.any(out_of_range) or np.any(not_exact):
        bad = mcs_arr[out_of_range | not_exact]
        raise ValueError(
            f"MCS index/indices {bad.tolist()} not present in SALAD "
            f"sigmoid table (category={sigmoid_params.category}, "
            f"table_index={sigmoid_params.table_index}, "
            f"cbs={sigmoid_params.cbs}). Available MCS: "
            f"{table.tolist()}"
        )
    return candidate


# ---------------------------------------------------------------------------
# Known reference point (used by tests and verify_environment.py)
# ---------------------------------------------------------------------------


def salad_known_reference_point() -> dict[str, Any]:
    """Return a stable (config, expected) tuple for round-trip tests.

    The reference point is the (PDSCH, table_index=1, MCS=14, CBS=2000)
    fit from the shipped SALAD CSV. We picked it because the row's
    ``sigmoid_scale_db`` is small (~0.039 dB), giving a steep curve that
    is robust to floating-point noise around the known
    ``BLER(SINR=center) == 0.5`` waypoint.

    Returns
    -------
    dict
        Fields:

        * ``category`` (str)
        * ``table_index`` (int)
        * ``mcs`` (int)
        * ``cbs`` (int)
        * ``sigmoid_center_db`` (float) — the upstream-pinned center
        * ``sigmoid_scale_db`` (float) — the upstream-pinned scale
        * ``waypoints`` (list of (sinr_db, expected_bler)) — analytic
          values our evaluator must reproduce exactly.
    """
    center = 7.332648651840015
    scale = 0.03892351768536269

    # At SINR == center, sigmoid == 0.5, so BLER == 0.5 exactly.
    # At SINR = center + 5*scale ≈ 7.527 dB, BLER ≈ 1 - sigmoid(5) ≈ 6.69e-3.
    # At SINR = center - 5*scale ≈ 7.138 dB, BLER ≈ 1 - sigmoid(-5) ≈ 0.9933.
    waypoints: list[tuple[float, float]] = [
        (center, 0.5),
        (center + 5.0 * scale, 1.0 - 1.0 / (1.0 + np.exp(-5.0))),
        (center - 5.0 * scale, 1.0 - 1.0 / (1.0 + np.exp(5.0))),
    ]
    return {
        "category": "PDSCH",
        "table_index": 1,
        "mcs": 14,
        "cbs": 2000,
        "sigmoid_center_db": center,
        "sigmoid_scale_db": scale,
        "waypoints": waypoints,
    }


# ---------------------------------------------------------------------------
# Sionna PHYAbstraction (ground-truth simulator)
# ---------------------------------------------------------------------------


def make_phy_abstraction(
    precision: str = "single",
    device: str | None = None,
    **phy_abstraction_kwargs: Any,
) -> PHYAbstraction:
    """Instantiate a :class:`sionna.sys.PHYAbstraction` for the harness.

    PHYAbstraction is the ground-truth BLER simulator used by the
    link-adaptation harness (Phase 2 onward). At construction time it
    loads precomputed BLER tables from
    ``sionna/sys/bler_tables/`` and interpolates them on a fine
    SINR/CBS grid.

    Parameters
    ----------
    precision
        ``"single"`` or ``"double"``. Single is the SYS+RT tutorial
        default and is fast enough for offline dataset generation.
    device
        ``"cpu"``, ``"cuda"``, or ``None`` (use Sionna's configured
        default). If CUDA is unavailable, falls back to CPU silently —
        Phase 2 must run on either.
    **phy_abstraction_kwargs
        Forwarded to ``PHYAbstraction(...)``. Use this to override the
        BLER table file, the EESM beta map, or interpolation grids.

    Returns
    -------
    sionna.sys.PHYAbstraction
        A ready-to-call PHY abstraction block. The object is moved to
        ``device`` if one is requested.

    Notes
    -----
    The Sionna import is deferred until this function is actually
    called so that ``import ctl`` and ``import link_adaptation`` stay
    cheap and CPU-only test environments can still load the module.
    """
    # Local imports — see docstring rationale.
    import torch
    from sionna.phy import config as sionna_config
    from sionna.sys import PHYAbstraction

    sionna_config.precision = precision

    # Resolve device early so we can configure Sionna's global default
    # *before* PHYAbstraction's constructor allocates internal tensors.
    # Without this, `phy_abs.to('cpu')` would only move the nn.Module
    # parameters to CPU while EESM and the BLER-table interpolators
    # would still create tensors on whatever ``config.device`` says
    # (typically ``cuda`` on a CUDA-enabled host) — yielding mixed-
    # device tensors at call time. See Sionna's
    # ``sionna.phy.utils.scalar_to_shaped_tensor`` which falls back to
    # ``config.device`` when no explicit device is provided.
    if device is not None:
        if device == "cuda" and not torch.cuda.is_available():
            # Phase 2 must run on CPU-only hosts; record the downgrade
            # in the trace metadata at the harness layer.
            device = "cpu"
        sionna_config.device = device

    phy_abs = PHYAbstraction(**phy_abstraction_kwargs)
    if device is not None:
        phy_abs = phy_abs.to(device)
    return phy_abs
