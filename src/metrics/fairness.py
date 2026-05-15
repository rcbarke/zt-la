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
    "re_aggregate_jain_per_strength",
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


# ---------------------------------------------------------------------------
# Phase 4 Sprint 10 Phase A -- per-strength Jain re-aggregation
# ---------------------------------------------------------------------------


def _parse_scenario_id_tokens(scenario_id: str) -> dict[str, str]:
    """Parse the ``__``-separated token grammar of a Wheatley-CSI
    scenario id.

    The scenario id follows the Phase 3 grammar (see
    :mod:`harness.sweep` for the canonical emitter)::

        tierA__ch_<channel>__atk_<attack>__<strength_token>__bl_<baseline>
        __tr_<traffic>__mob_<mobility>__seed_<seed>__nues_<nues>
        __alloc_<allocator>[__sel_ue_<id>]

    Tokens carry a short prefix (``ch_``, ``bl_``, ``alloc_``, etc.)
    followed by the value. The ``<strength_token>`` segment is the
    only token whose prefix is variable -- it is
    ``<strength_field>_<value>`` where ``<strength_field>`` is one of
    ``strength_db``, ``amplitude_db``, ``p_flip``, ``strength``,
    ``codebook_index``, etc., and ``<value>`` is the float with dots
    encoded as underscores (e.g. ``strength_db_15_0`` for 15.0 dB).

    Returns a dict with the recognized prefix tokens. Unrecognized
    tokens are silently dropped. The strength token is intentionally
    NOT parsed here because the field name varies by attack family;
    :func:`_extract_strength_from_shard_id` does that under an
    explicit ``strength_field`` argument.

    Parameters
    ----------
    scenario_id
        The ``__``-separated scenario id.

    Returns
    -------
    dict[str, str]
        Map from short prefix (``ch``, ``bl``, ``atk``, ``alloc``,
        ``tr``, ``mob``, ``seed``, ``nues``, ``sel_ue``, ``tier``) to
        its value. Missing prefixes are simply absent from the dict.
    """
    out: dict[str, str] = {}
    tokens = scenario_id.split("__")
    if not tokens:
        return out
    # Tier prefix has no separator (``tierA``, ``tierB``).
    if tokens[0].startswith("tier"):
        out["tier"] = tokens[0][len("tier") :]
    # Two-char and three-char prefixes are handled together; the
    # order in this tuple is irrelevant because token matching is
    # one-to-one (every token has at most one prefix). ``sel_ue_``
    # must be checked before ``alloc_`` because both start at the
    # same position; however since tokens are matched by
    # startswith, the explicit ``sel_ue_`` prefix is unambiguous.
    recognized_prefixes: tuple[str, ...] = (
        "ch_",
        "bl_",
        "atk_",
        "alloc_",
        "tr_",
        "mob_",
        "seed_",
        "nues_",
        "sel_ue_",
    )
    for token in tokens[1:]:
        for prefix in recognized_prefixes:
            if token.startswith(prefix):
                out[prefix.rstrip("_")] = token[len(prefix) :]
                break
    return out


def _extract_strength_from_shard_id(
    scenario_id: str,
    strength_field: str,
) -> float | None:
    """Parse the strength_value from a scenario id under a known field.

    For ``strength_field="strength_db"`` and a scenario id containing
    ``strength_db_15_0``, returns ``15.0``. For
    ``strength_field="p_flip"`` and ``p_flip_0_25``, returns ``0.25``.
    For ``strength_field="strength"`` and ``strength_0``, returns
    ``0.0``.

    The dot-encoded-as-underscore convention is the same one
    :mod:`harness.sweep` uses to flatten float strength values into
    filename-safe tokens. ``_`` -> ``.`` and ``str.float`` parses the
    value.

    Returns ``None`` when the scenario id contains no matching token
    or when the matched token's suffix does not parse as a float.
    This lets the caller silently skip malformed shards rather than
    propagating a ValueError into the figure pipeline.

    Note: when ``strength_field == "strength"``, a token like
    ``strength_db_15_0`` would also share the ``strength_`` prefix.
    We guard against this by requiring the suffix to parse cleanly
    as a float; ``"db_15_0".replace("_", ".") = "db.15.0"`` fails
    the ``float`` cast, so the parse skips it correctly and the
    helper continues scanning the token list.

    Parameters
    ----------
    scenario_id
        The ``__``-separated scenario id.
    strength_field
        Field name as recorded in the per-cell summary
        (``strength_db``, ``amplitude_db``, ``p_flip``, ``strength``,
        ...).

    Returns
    -------
    float or None
        The parsed strength value, or ``None`` if not parsable.
    """
    prefix = f"{strength_field}_"
    for token in scenario_id.split("__"):
        if not token.startswith(prefix):
            continue
        value_str = token[len(prefix) :]
        try:
            return float(value_str.replace("_", "."))
        except ValueError:
            continue
    return None


def re_aggregate_jain_per_strength(
    shard_ids: list[str],
    jain_per_shard: list[float],
    *,
    strength_field: str,
    channel_filter: str | None = None,
    baseline_filter: str | None = None,
) -> dict[tuple[str, float], list[float]]:
    """Re-aggregate per-shard Jain values by ``(allocator, strength_value)``.

    Sprint 5's :func:`attacks.impact.jain_fairness.compute_per_cell_jain`
    emits one ``PerCellJain`` per ``(allocator, attack)`` cell that
    aggregates Jain values across the full strength sweep (all values
    in a single bootstrap CI). The Sprint 10 Phase A fig_1 Panel (d)
    needs the per-strength curve under ``ri_inflate`` -- not the
    sweep-wide mean -- so this helper walks the per-shard arrays the
    Sprint 5 cell already carries (``shard_ids`` aligned with
    ``throughput_jain_per_shard`` / ``prb_jain_per_shard``) and
    re-bins them by strength.

    The helper is intentionally minimal: it does NOT recompute a
    bootstrap CI per bin. Callers that want a CI should run
    :func:`metrics.paired_bootstrap.paired_bootstrap_ci` on the
    returned bin values. The figure builder in Sprint 10 Phase A
    plots the per-bin mean without a ribbon because Panel (d) is a
    structural-effect visualization, not a statistical-test panel
    (the structural effect is the OLLA Jain drop from ~0.999 at
    strength=0 to ~0.72 at strength>=1 on rank-2 MIMO; the strength
    axis is not a monotone continuous variable in a way that makes a
    CI ribbon interpretable).

    Optional filters let the caller pre-filter to one channel and/or
    one baseline. The ``urban_canyon_multiue`` (rank-1) and
    ``urban_canyon_multiue_mimo`` (rank-2) channels both contribute
    shards to the Sprint 5 ``ri_inflate`` cell; only the latter
    exhibits the spatial-attack signature, so the figure pipeline
    filters to MIMO via ``channel_filter`` before plotting.

    Parameters
    ----------
    shard_ids
        Per-shard scenario id list, typically
        ``PerCellJain.shard_ids`` from the Sprint 5 emit.
    jain_per_shard
        Per-shard Jain value list, aligned 1-1 with ``shard_ids``.
        Either throughput-Jain or PRB-Jain works; the helper does
        not distinguish.
    strength_field
        Strength-axis field name as recorded in the per-cell
        summary. For ``ri_inflate`` this is ``"strength"``.
    channel_filter
        If given, only shards whose parsed ``ch_<...>`` token
        equals ``channel_filter`` contribute. Else all channels
        contribute.
    baseline_filter
        If given, only shards whose parsed ``bl_<...>`` token
        equals ``baseline_filter`` contribute. Else all baselines
        contribute.

    Returns
    -------
    dict[tuple[str, float], list[float]]
        Map from ``(allocator, strength_value)`` to the list of
        Jain values across shards that fell in that bin. The bin
        values preserve the original per-shard order so a
        downstream consumer can match them back to the source
        shard ids. Bins that received no shards are absent from
        the returned dict.

    Raises
    ------
    ValueError
        If ``shard_ids`` and ``jain_per_shard`` have different
        lengths.
    """
    if len(shard_ids) != len(jain_per_shard):
        raise ValueError(
            f"re_aggregate_jain_per_strength: shard_ids ({len(shard_ids)}) and "
            f"jain_per_shard ({len(jain_per_shard)}) must have the same length"
        )
    out: dict[tuple[str, float], list[float]] = {}
    for sid, jain in zip(shard_ids, jain_per_shard, strict=True):
        tokens = _parse_scenario_id_tokens(sid)
        if channel_filter is not None and tokens.get("ch") != channel_filter:
            continue
        if baseline_filter is not None and tokens.get("bl") != baseline_filter:
            continue
        allocator = tokens.get("alloc")
        if allocator is None:
            continue
        strength_value = _extract_strength_from_shard_id(sid, strength_field)
        if strength_value is None:
            continue
        key = (allocator, round(float(strength_value), 9))
        out.setdefault(key, []).append(float(jain))
    return out
