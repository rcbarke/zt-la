"""Fairness metrics for multi-UE traces (Phase 3 Sprint 8).

Closes a small but load-bearing gap in :mod:`metrics`: the
Sprint 7 acceptance gate (e) (PF Jain index in [0.85, 1.0])
needs Jain's index over per-UE delivered bits, but the Sprint 5
metric module ships only RUE / BLER / stability / deadline
helpers. This module adds:

* :func:`per_ue_delivered_bits` -- aggregate
  ``num_allocated_re * code_rate`` (decoded slots only) over
  every record per ``ue_id``. The MARL paper's Eq. (8) cell-
  throughput proxy.
* :func:`jains_index` -- Jain's fairness index over a per-UE
  vector. Globecom MARL paper's Eq. (7) verbatim, with an
  explicit zero-vector / single-UE branch.
* :func:`per_ue_jain_index` -- composition: a single call that
  takes a multi-UE trace (column dict or record list) and
  returns the Jain index without the caller having to do the
  per-UE aggregation by hand.

The functions accept the same dual input form as
:mod:`metrics.rue` (record list or column dict); the column
form is the zero-copy fast path used by Sprint 7's gate (e).

References
----------
* Globecom 2026 MARL paper (Dorcheh et al. 2026), Eq. (7)-(8).
* Sprint 7 gate (e) wiring -- see
  ``scripts/infra/check_dataset.py::gate_e_jain_fairness``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = [
    "jains_index",
    "per_ue_delivered_bits",
    "per_ue_jain_index",
]


def _column(window: object, name: str) -> np.ndarray:
    """Extract a column as a 1-D numpy array.

    Mirrors :func:`metrics.rue._column` so the dual-input contract
    is identical between this module and the RUE module.
    """
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        "metrics.fairness input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def per_ue_delivered_bits(window: Any) -> dict[int, float]:
    """Aggregate delivered-bits proxy per UE over a multi-UE trace.

    For each per-(slot, UE) record in ``window``, contributes
    ``num_allocated_re * code_rate`` to the UE's total **only when
    the slot was decoded successfully**. Undecoded slots
    contribute zero per the MARL paper's Eq. (8) goodput
    convention and the Sprint 5 ``rue_good`` binary surrogate.

    Returns
    -------
    dict[int, float]
        ``{ue_id: delivered_bits}`` for every UE that appears in
        the trace at least once. The dict is dense over the UE
        ID set actually present (no zero-filled entries for absent
        IDs); callers that want a fixed-shape vector should follow
        with ``[bits.get(i, 0.0) for i in range(num_ues)]``.

    Notes
    -----
    The returned values are floats (per-UE bit counts), not
    bps/Hz/cell. The Jain index is invariant to a positive
    multiplicative scaling of its input, so the linear-scaled
    proxy is fine for fairness analysis even though the absolute
    bit count is configuration-dependent.
    """
    ue_id = _column(window, "ue_id")
    re_alloc = _column(window, "num_allocated_re").astype(np.float64)
    code_rate = _column(window, "code_rate").astype(np.float64)
    decoded = _column(window, "decoded").astype(np.bool_)

    # Per-record bit count: zero out undecoded slots.
    bits = np.where(decoded, re_alloc * code_rate, 0.0)

    out: dict[int, float] = {}
    if ue_id.size == 0:
        return out
    unique_ues = np.unique(ue_id)
    for u in unique_ues:
        mask = ue_id == u
        out[int(u)] = float(bits[mask].sum())
    return out


def jains_index(per_ue_throughput: list[float] | np.ndarray) -> float:
    """Jain's fairness index over a per-UE throughput vector.

    Formula (Globecom MARL paper Eq. (7))::

        J = (sum_u T_u)^2 / (n * sum_u T_u^2)

    Range is ``[1/n, 1]`` for non-negative inputs with at least
    one positive entry. Returns ``1.0`` for the degenerate
    single-UE case (Jain's index is undefined for n=1; the
    1.0 convention is the canonical "perfect fairness" extension)
    and ``0.0`` for the all-zero vector (no goodput at all).

    Parameters
    ----------
    per_ue_throughput
        Non-negative per-UE values. May be any 1-D iterable; the
        helper coerces to ``np.float64``.

    Returns
    -------
    float
        Jain's fairness index in ``[0, 1]``.

    Raises
    ------
    ValueError
        If any entry is negative (Jain's index is only defined on
        non-negative inputs).
    """
    arr = np.asarray(per_ue_throughput, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0.0):
        neg = arr[arr < 0.0]
        raise ValueError(
            f"jains_index: input must be non-negative; got {neg.size} negative entries "
            f"(min={float(neg.min())})"
        )
    if arr.size == 1:
        # Degenerate case. Jain's index is undefined for n=1; the
        # canonical "perfect fairness" convention is 1.0 so the
        # gate (e) sanity check does not spuriously fire on a
        # single-UE shard that managed to slip through the
        # multi-UE filter.
        return 1.0
    s = float(arr.sum())
    s2 = float((arr * arr).sum())
    if s2 == 0.0:
        # All-zero vector -- no goodput delivered. The standard
        # Jain formula is 0/0; we return 0.0 because the gate (e)
        # band [0.85, 1.0] should NOT include "no goodput" as a
        # passing condition.
        return 0.0
    return (s * s) / (float(arr.size) * s2)


def per_ue_jain_index(window: Any) -> float:
    """Composition: Jain's index over per-UE delivered bits.

    Convenience wrapper that runs :func:`per_ue_delivered_bits`
    then :func:`jains_index`. This is the exact statistic
    Sprint 7 gate (e) computes against PF multi-UE shards.

    Parameters
    ----------
    window
        Multi-UE trace as a record list or column dict. Must
        contain at least one record per UE ID present.

    Returns
    -------
    float
        Jain's fairness index over the per-UE delivered-bits
        vector.
    """
    bits_by_ue = per_ue_delivered_bits(window)
    if not bits_by_ue:
        return 0.0
    # Convert to an array in stable UE-ID order so two consecutive
    # calls return byte-equal floats.
    bits_vec = [bits_by_ue[k] for k in sorted(bits_by_ue.keys())]
    return jains_index(bits_vec)
