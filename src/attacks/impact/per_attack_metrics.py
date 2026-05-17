"""Phase 4 Sprint 2 -- Per-attack-class metric extraction from frozen v1.

Lifts the metric-extraction code paths that Phase 3's ``check_dataset.py``
exercises only at gate-fire time into a reusable per-cell table emitter.
The implementations exist piecewise in :mod:`metrics.bler_outage`,
:mod:`metrics.deadline`, and :mod:`metrics.stability`; this module wires
them together so that one pass over the frozen Wheatley-CSI v1 release
yields a per-(channel x attack x strength x baseline) cube of headline
RQ1 metrics with paired-bootstrap CIs.

The cube covers the seven KPIs Sprint 2 owns:

* BLER mean (with paired-bootstrap 95% CI over per-seed values)
* Outage probability (Sprint 5 reduction: per-slot NACK rate; Phase 3+
  HARQ-aware accounting will replace the body in
  :func:`metrics.bler_outage.outage_probability` without forcing this
  module to change)
* MCS variance (mean over seeds)
* MCS oscillation rate. Reported in two units: per-slot (the existing
  :func:`metrics.stability.mcs_oscillation_rate` units, kept for
  regression continuity) and per-100-slots (the unit the Sprint 2 spec
  in ``DEVELOPMENT.md`` Phase 4 calls out).
* Rank oscillation rate (per-slot, same shape as MCS)
* Deadline-miss probability, conditioned on URLLC packets being
  present in the trace. Cells with no URLLC packets in any seed report
  ``deadline_miss_prob = nan`` rather than ``0.0`` so a downstream
  consumer can distinguish "no harm" from "no measurement".
* Recovery time after attack onset, computed against the paired null
  leg using :func:`metrics.stability.recovery_time_slots`. The cube
  reports the mean over seeds and the per-seed list.

The bler_observed convention
----------------------------
The Sprint 2 acceptance gate compares the BLER mean computed by this
module against the per-shard ``bler_observed`` column to within float64
epsilon. The Wheatley-CSI v1.3 schema does not ship a ``bler_observed``
field; it ships :attr:`harness.schema.WheatleyCSIRecord.decoded` (the
per-slot decoding outcome) and :attr:`num_allocated_re` (zero on
unscheduled slots). We define ``bler_observed`` as the per-slot
block-error indicator on scheduled slots:

    bler_observed[t] = (num_allocated_re[t] > 0) & (not decoded[t])

restricted to scheduled slots. Its mean over scheduled slots equals
:func:`metrics.bler_outage.empirical_bler` by construction. The Sprint 2
acceptance test therefore validates the full extraction *path* (replay
loader -> per-cell metrics -> BLER mean) against the same
column-level computation, ensuring the metric is a *re-computation*
rather than a *re-measurement*.

Output format
-------------
:func:`emit_per_attack_metrics_table` walks the release once, calls
:func:`compute_per_cell_metrics` for every triple
``(channel, attack_family, baseline)`` it encounters, and writes one
JSON file per triple under ``<output_dir>/per_attack_metrics/``. A
top-level ``index.json`` carries the SHA-256 checksum of every emitted
file so a downstream consumer (Sprint 6 paper figure pipeline,
Sprint 7 Phase-4 gate runner) can pin against a stable digest set
without re-reading every shard.

The attack-family map mirrors ``configs/attacks/README.md``:

* ``cqi_sinr_bias``   -- ``over_report``, ``under_report``
* ``oscillatory``     -- ``oscillatory``
* ``targeted_tail``   -- ``targeted_tail``
* ``spatial_harq``    -- ``ri_inflate``, ``ri_deflate``,
                         ``ri_oscillatory``, ``pmi_randomize``,
                         ``harq_tamper``, ``composite``

The ``null`` attack is the control leg; it is not assigned to a family
and is not emitted as a cell of its own (its values are the reference
the attacked cells contrast against).

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 2 -- the deliverable specification.
* ``docs/metrics.md`` Sec. 4.x (added by this sprint) -- the JSON schema
  for the emitted tables.
* ``docs/threat_model.md`` Sec. 5 -- the four-family taxonomy.
* ``configs/attacks/README.md`` -- the operator-to-family mapping this
  module's :data:`ATTACK_FAMILIES` reproduces.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from attacks.impact.replay import (
    FrozenRelease,
    PairedLegResult,
    iter_paired_legs,
)
from metrics import (
    deadline_miss_rate,
    empirical_bler,
    mcs_oscillation_rate,
    mcs_variance,
    outage_probability,
    paired_bootstrap_ci,
    rank_oscillation_rate,
    recovery_time_slots,
)
from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
)

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    pass


__all__ = [
    "ATTACK_FAMILIES",
    "DEFAULT_PER_ATTACK_RNG_SEED",
    "PerCellMetrics",
    "PerCellSummary",
    "attack_family_for",
    "bler_observed_column",
    "compute_per_cell_metrics",
    "compute_per_cell_metrics_selective_multiue",
    "emit_per_attack_metrics_table",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


#: Mapping from ATTACK_LABEL_REGISTRY name to threat family. Mirrors
#: ``configs/attacks/README.md`` (CQI/SINR bias, Oscillatory, Targeted-tail,
#: Spatial / HARQ). The ``null`` control leg is intentionally absent; it
#: is consumed as the paired reference leg by :func:`iter_paired_legs`
#: and never emitted as its own table cell.
ATTACK_FAMILIES: dict[str, str] = {
    "over_report": "cqi_sinr_bias",
    "under_report": "cqi_sinr_bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "ri_inflate": "spatial_harq",
    "ri_deflate": "spatial_harq",
    "ri_oscillatory": "spatial_harq",
    "pmi_randomize": "spatial_harq",
    "harq_tamper": "spatial_harq",
    "composite": "spatial_harq",
}


#: Bootstrap RNG seed for Sprint 2 metric tables. Distinct from the
#: Sprint-7 gate-(a) / gate-(b) / gate-(d) seeds (0/1/2/3) so bootstrap
#: streams across phases are independent.
DEFAULT_PER_ATTACK_RNG_SEED: int = 4


#: Per-attack-metrics schema version stamped into every emitted JSON.
#: Bumped on incompatible changes to :class:`PerCellSummary`'s on-disk
#: shape.
#:
#: Sprint 10 Phase D.1.a bumps the schema from ``p4s2.v1`` to
#: ``p4s10.v1`` to admit the ``allocator`` and ``selective_aggregation``
#: cell fields used by the ``urban_canyon_multiue_mimo`` selective
#: per-UE path. Single-UE / lockstep cells continue to round-trip with
#: ``allocator = None`` and ``selective_aggregation = None`` so
#: pre-Sprint-10 consumers that ignore the new fields are not broken;
#: callers that consume the new fields (Table 1's MIMO ri_inflate
#: rows) gate on ``allocator is not None``.
_TABLE_SCHEMA_VERSION: str = "p4s10.v1"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerCellMetrics:
    """Headline RQ1 metrics for one cell of the cube.

    A "cell" is a single ``(channel, attack, strength, baseline)``
    coordinate. Each metric is aggregated over the seeds present in the
    frozen release for that coordinate; aggregation is mean-over-seeds
    for scalar metrics, paired-bootstrap CI for BLER (the headline
    URLLC reliability KPI), and stored as the per-seed list for
    recovery time so the caller can compute its own tail percentile if
    desired.

    Sprint 5 reductions
    -------------------
    * ``outage_probability`` is the per-slot NACK rate, identical to
      :func:`metrics.bler_outage.empirical_bler`. Phase 3+ HARQ
      retransmission accounting will replace the body of
      :func:`metrics.bler_outage.outage_probability` without changing
      the reported field name.
    * ``rank_oscillation_rate`` is identically zero on Sprint 5 single-UE
      SISO traces because ``rank == 1`` everywhere. The field is
      reported now so Sprint 6+ MIMO traces drop in without a schema
      bump.
    * ``deadline_miss_prob`` is reported as ``nan`` when no seed in
      the cell carries any URLLC packets. This separates "no harm" from
      "no measurement"; downstream consumers should not coerce nan to
      zero before comparison.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    # -- Reliability headlines ---------------------------------------
    bler_mean: float = float("nan")
    bler_ci_lower: float = float("nan")
    bler_ci_upper: float = float("nan")
    bler_per_seed: list[float] = field(default_factory=list)

    outage_prob: float = float("nan")
    """Per-slot NACK rate, mean over seeds. Sprint 5 reduction; see the
    class docstring."""

    # -- Stability headlines -----------------------------------------
    mcs_variance: float = float("nan")
    mcs_oscillation_rate_per_slot: float = float("nan")
    """:func:`metrics.stability.mcs_oscillation_rate` units, mean over
    seeds. Kept for regression continuity with the existing metric
    module."""

    mcs_oscillation_rate_per_100_slots: float = float("nan")
    """``mcs_oscillation_rate_per_slot * 100``. The Sprint 2 spec in
    ``DEVELOPMENT.md`` Phase 4 calls out this unit explicitly.
    Reported alongside the per-slot form to keep both
    interpretations one ``json.load`` away."""

    rank_oscillation_rate: float = float("nan")
    """Mean over seeds. Identically zero on Sprint 5 SISO traces."""

    # -- URLLC / recovery -------------------------------------------
    deadline_miss_prob: float = float("nan")
    """Mean over seeds, restricted to seeds whose trace carries at
    least one URLLC packet. ``nan`` if no seed in the cell carries any
    URLLC packets (no measurement vs. no harm)."""

    n_seeds_with_urllc: int = 0
    """Count of seeds in the cell whose trace carries at least one
    URLLC packet. Surfaced so a downstream consumer can sanity-check
    the deadline-miss-probability denominator without re-reading the
    shards."""

    recovery_time_slots_mean: float = float("nan")
    recovery_time_slots_per_seed: list[int] = field(default_factory=list)
    """Per-seed recovery time. A seed contributes to the cell only when
    both its null and attacked legs are present; partial seed coverage
    yields a smaller list rather than nan-padding."""

    # -- Bootstrap parameters carried for reproducibility ------------
    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_PER_ATTACK_RNG_SEED

    # -- Sprint 10 Phase D.1.a multi-UE selective extension ----------
    # Defaults preserve byte-equivalence on single-UE / lockstep cells:
    # ``allocator`` and ``selective_aggregation`` are populated only on
    # rows that came from the selective per-UE aggregation path
    # :func:`compute_per_cell_metrics_selective_multiue`. When
    # ``allocator is None`` the row is a single-UE (or
    # lockstep-multi-UE) cell unchanged from Sprint 2. When
    # ``allocator`` is a string (``"pf"`` or ``"round_robin"``) the
    # row is one of the per-allocator selective-MIMO rows Sprint 10
    # adds so Table 1's MIMO ``ri_inflate`` rows render with real
    # numbers instead of blank cells. The ``selective_aggregation``
    # field is a free-text provenance hint
    # (``"mean_over_target_ue_id"``) carried so a downstream consumer
    # can tell aggregated per-UE rows apart from native lockstep rows
    # when the allocator axis is shared. Mirrors the same fields on
    # :class:`attacks.impact.rue_emitter.PerCellRUE`.
    allocator: str | None = None
    selective_aggregation: str | None = None


@dataclass(frozen=True)
class PerCellSummary:
    """One emitted JSON's payload: every cell for a single
    ``(channel, attack_family, baseline)`` triple.

    The triple is the Sprint 2 spec's table key. Each emitted file
    holds one or more :class:`PerCellMetrics` (one per ``attack`` name
    inside the family x one per ``strength_value`` seen on the manifest)
    plus the release-identity fields the consumer needs to verify the
    table against a specific frozen v1 snapshot.
    """

    schema_version: str
    release_manifest_sha256: str
    release_short_sha: str
    release_sweep_name: str
    release_schema_version: str
    release_n_scenarios: int
    channel: str
    attack_family: str
    baseline: str
    cells: list[PerCellMetrics]


# ---------------------------------------------------------------------------
# bler_observed: the structural-test anchor
# ---------------------------------------------------------------------------


def bler_observed_column(
    columns: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Per-slot block-error indicator on scheduled slots.

    Defined as ``(num_allocated_re > 0) & (not decoded)`` and cast to
    ``float64``. Unscheduled slots (``num_allocated_re == 0``) are
    reported as ``nan`` so the consumer can compute either:

    * ``np.nanmean(bler_observed_column(cols))`` -- the per-shard BLER,
      which equals :func:`metrics.bler_outage.empirical_bler` by
      construction; or
    * ``np.nan_to_num(bler_observed_column(cols))`` -- a per-slot
      indicator suitable for sliding-window analysis.

    The Sprint 2 acceptance test asserts that
    ``np.nanmean(bler_observed_column(cols)) == empirical_bler(cols)``
    to within float64 epsilon, validating the *path* of the metric
    extraction (loader -> column dict -> BLER mean) against the same
    column-level computation.

    Parameters
    ----------
    columns
        Dict-of-numpy-arrays form of an HDF5 shard, as produced by
        :func:`attacks.impact.replay._load_shard_columns`. Must carry
        the ``decoded`` and ``num_allocated_re`` columns.

    Returns
    -------
    numpy.ndarray
        Shape ``(N_slots,)`` float64 array. ``1.0`` on a scheduled
        block error, ``0.0`` on a scheduled successful decode, ``nan``
        on an unscheduled slot.

    Raises
    ------
    KeyError
        If the input does not carry both ``decoded`` and
        ``num_allocated_re`` columns.
    """
    decoded = np.asarray(columns["decoded"]).astype(np.bool_)
    num_re = np.asarray(columns["num_allocated_re"]).astype(np.int64)
    scheduled = num_re > 0
    out = np.full(decoded.shape, np.nan, dtype=np.float64)
    # Scheduled error: scheduled & ~decoded -> 1.0.
    # Scheduled success: scheduled & decoded -> 0.0.
    # Unscheduled: nan (already initialized).
    out[scheduled] = (~decoded[scheduled]).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# Family lookup
# ---------------------------------------------------------------------------


def attack_family_for(attack: str) -> str:
    """Return the threat family name for an attack operator.

    Raises ``KeyError`` on an attack name absent from
    :data:`ATTACK_FAMILIES`. The control-leg ``"null"`` is *not* in the
    map by design; callers that need to handle it should guard at the
    cell-iteration level.
    """
    return ATTACK_FAMILIES[attack]


# ---------------------------------------------------------------------------
# Per-cell aggregation
# ---------------------------------------------------------------------------


def _safe_mean(values: Iterable[float]) -> float:
    """Mean of a sequence, returning ``nan`` on empty input.

    Numpy's ``np.mean`` on an empty list emits a ``RuntimeWarning`` and
    returns ``nan``; we silence that by guarding explicitly so the
    Sprint 2 emitter does not pollute the test logs.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def _strength_for_attack_entry(release: FrozenRelease, attack: str) -> tuple[str, float] | None:
    """Find ``(strength_field, strength_value)`` for the attack on the
    manifest.

    Sprint 2 cube cells are addressed by ``(channel, attack, strength,
    baseline)``. The strength is recorded in
    ``scenario_tuple.strength_field`` / ``scenario_tuple.strength_value``
    on every manifest entry. We assume a single strength per attack
    name within the per-cell aggregation (the cube already keys on
    strength); callers that want multi-strength cells iterate strengths
    explicitly.

    Returns ``None`` when no manifest entry matches the attack name
    (e.g. a partial sweep that did not generate the attack).
    """
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("attack") == attack:
            return str(tup.get("strength_field", "")), float(tup.get("strength_value", 0.0))
    return None


def compute_per_cell_metrics(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    null_attack: str = "null",
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_PER_ATTACK_RNG_SEED,
    strength_field: str | None = None,
    strength_value: float | None = None,
) -> PerCellMetrics:
    """Compute headline RQ1 metrics for one cube cell.

    Walks the release's paired legs for the supplied
    ``(channel, attack, baseline)`` triple via
    :func:`iter_paired_legs`. For each paired ``(null leg, attacked
    leg)``, computes per-seed reliability and stability metrics on the
    attacked leg, and per-seed recovery time against the null leg.
    Aggregates into a :class:`PerCellMetrics`.

    Parameters
    ----------
    release
        Loaded frozen v1 release (Sprint 1 :func:`load_frozen_release`).
    channel, attack, baseline
        Cell coordinates. ``attack`` must be a non-null operator; the
        null control leg is consumed via ``null_attack``.
    null_attack
        Reference-leg identifier for paired analysis. Defaults to
        ``"null"``; exposed so future sprints can run defended-baseline
        contrasts without reaching into the iterator.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters for the BLER paired-CI. Defaults match
        :data:`metrics.paired_bootstrap.DEFAULT_BOOTSTRAP_N` /
        :data:`metrics.paired_bootstrap.DEFAULT_CI_LEVEL` /
        :data:`DEFAULT_PER_ATTACK_RNG_SEED`.
    strength_field, strength_value
        If supplied, overrides what is read from the manifest. The
        emitter passes both explicitly when iterating multiple
        strengths; ad-hoc callers can leave both at ``None`` to read
        the first match from the manifest.

    Returns
    -------
    PerCellMetrics
        With ``n_seeds`` reflecting the number of paired seeds
        actually loaded from disk. An empty cell (no paired seeds)
        returns a metrics record where every numeric field is ``nan``,
        ``n_seeds == 0``, and the per-seed lists are empty. Callers
        decide whether to emit such cells; the emitter does emit them
        so the table shape remains stable across sweeps with partial
        seed coverage.
    """
    if attack == null_attack:
        raise ValueError(
            f"compute_per_cell_metrics requires a non-null attack name; "
            f"got attack={attack!r}, null_attack={null_attack!r}"
        )

    if strength_field is None or strength_value is None:
        looked_up = _strength_for_attack_entry(release, attack)
        if looked_up is not None:
            looked_up_field, looked_up_value = looked_up
            if strength_field is None:
                strength_field = looked_up_field
            if strength_value is None:
                strength_value = looked_up_value
        else:
            strength_field = strength_field or ""
            strength_value = strength_value if strength_value is not None else 0.0

    bler_per_seed: list[float] = []
    outage_per_seed: list[float] = []
    mcs_var_per_seed: list[float] = []
    mcs_osc_per_slot_per_seed: list[float] = []
    rank_osc_per_seed: list[float] = []
    deadline_miss_per_seed: list[float] = []
    n_seeds_with_urllc: int = 0
    recovery_per_seed: list[int] = []
    seeds: list[int] = []

    # Sprint 7-RCA-B1: pass strength_value explicitly so the attacked
    # leg is restricted to the requested point on the strength grid.
    # The null leg is auto-filtered to strength=0.0 inside the
    # iterator. Without this, multi-strength cells were collapsed
    # to a single first-write-wins shard per seed -- the strength=0
    # no-op shard -- making every "attack" measurement in
    # per_attack_metrics.json actually a measurement of the null leg.
    for pair in iter_paired_legs(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        null_attack=null_attack,
        strength_value=float(strength_value) if strength_value is not None else None,
    ):
        seeds.append(pair.seed)
        attacked = pair.attacked_columns
        null = pair.null_columns

        # Reliability headlines on the attacked leg.
        bler_per_seed.append(float(empirical_bler(attacked)))
        outage_per_seed.append(float(outage_probability(attacked)))

        # Stability headlines on the attacked leg.
        mcs_var_per_seed.append(float(mcs_variance(attacked)))
        mcs_osc_per_slot_per_seed.append(float(mcs_oscillation_rate(attacked)))
        rank_osc_per_seed.append(float(rank_oscillation_rate(attacked)))

        # Deadline-miss probability is conditional: only count a seed
        # whose trace carries at least one URLLC packet. Otherwise the
        # rate is vacuously zero (the deadline-miss-rate function
        # returns 0.0) and would silently bias the cell mean toward
        # zero on traffic profiles that simply do not contain URLLC.
        urllc_present = np.asarray(attacked.get("urllc_packet_present", np.zeros(0, dtype=bool)))
        if urllc_present.size > 0 and bool(np.any(urllc_present.astype(bool))):
            deadline_miss_per_seed.append(float(deadline_miss_rate(attacked)))
            n_seeds_with_urllc += 1

        # Recovery time uses the paired null leg; iter_paired_legs
        # guarantees both legs are aligned (same seed, same upstream
        # RNG state). The Sprint 2 spec does not call for a multi-strength
        # attack-onset slot, so we use slot 0 (always-on attacks).
        recovery_per_seed.append(
            int(
                recovery_time_slots(
                    test_window=attacked,
                    benign_window=null,
                    attack_onset_slot=0,
                )
            )
        )

    n_seeds = len(seeds)
    bler_ci: BootstrapCI = paired_bootstrap_ci(
        bler_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )

    osc_per_slot_mean = _safe_mean(mcs_osc_per_slot_per_seed)
    deadline_mean = _safe_mean(deadline_miss_per_seed) if deadline_miss_per_seed else float("nan")

    return PerCellMetrics(
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_field=str(strength_field or ""),
        strength_value=float(strength_value if strength_value is not None else 0.0),
        n_seeds=n_seeds,
        seeds=seeds,
        bler_mean=float(bler_ci.mean),
        bler_ci_lower=float(bler_ci.lower),
        bler_ci_upper=float(bler_ci.upper),
        bler_per_seed=bler_per_seed,
        outage_prob=_safe_mean(outage_per_seed),
        mcs_variance=_safe_mean(mcs_var_per_seed),
        mcs_oscillation_rate_per_slot=osc_per_slot_mean,
        mcs_oscillation_rate_per_100_slots=(
            float("nan") if np.isnan(osc_per_slot_mean) else osc_per_slot_mean * 100.0
        ),
        rank_oscillation_rate=_safe_mean(rank_osc_per_seed),
        deadline_miss_prob=deadline_mean,
        n_seeds_with_urllc=n_seeds_with_urllc,
        recovery_time_slots_mean=(
            _safe_mean(recovery_per_seed) if recovery_per_seed else float("nan")
        ),
        recovery_time_slots_per_seed=recovery_per_seed,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


# ---------------------------------------------------------------------------
# Sprint 10 Phase D.1.a -- multi-UE selective metrics (urban_canyon_multiue_mimo)
# ---------------------------------------------------------------------------
#
# Background. The Sprint 2 :func:`compute_per_cell_metrics` path emits
# ``n_seeds=0`` and NaN means for every cell on
# ``urban_canyon_multiue_mimo`` because two invariants it inherits
# from :func:`iter_paired_legs` are not true on the selective
# per-UE surface introduced in Sprint 9.5 Phase B/C:
#
# 1. *No null shards on the MIMO channel.* The selective block
#    elides per-UE null shards and re-uses the per-attack
#    ``strength=0`` grid point as the per-UE no-op anchor.
#    :func:`iter_paired_legs` filters the null leg by
#    ``attack="null"`` and finds zero matches; the seed set
#    becomes empty and every metric collapses to NaN.
# 2. *Multiple shards per (channel, attack, baseline, strength,
#    seed).* The selective block materializes one shard per
#    ``selective_target_ue_id`` (4 UEs in the v1 sweep) and the
#    pre-Sprint-10 ``setdefault(seed, ...)`` collapse keeps only
#    the lex-first one. Three of four per-UE values are silently
#    discarded.
#
# This module mirrors the same fix Sprint 10 Phase C landed in
# :mod:`attacks.impact.rue_emitter` for the RUE family. The
# selective entry point :func:`compute_per_cell_metrics_selective_multiue`
# pairs against the same-attack ``strength=0`` anchor per
# (target_ue_id, seed), aggregates per-UE values into a per-seed
# scalar via arithmetic mean, then computes the headline metrics
# (BLER, outage, MCS variance / oscillation, rank oscillation,
# deadline-miss prob, recovery time) on the aggregated per-seed
# values. The result rounds out Table 1's MIMO ``ri_inflate`` /
# ``ri_deflate`` / ``pmi_randomize`` rows that previously rendered
# blank.


_SELECTIVE_NO_OP_STRENGTH_PER_ATTACK: float = 0.0
"""Canonical no-op strength for the selective multi-UE per-attack
null-reference path. Matches
:data:`attacks.impact.rue_emitter._SELECTIVE_NO_OP_STRENGTH` and the
``no_op_strength_anchor`` flat-cell verdict class. Both selective
emitters (RUE and per-attack metrics) use the same per-UE no-op
pairing convention so cross-emitter rows compare like-for-like."""


def _select_selective_per_attack_shards(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    allocator: str,
    target_ue_id: int,
    strength_value: float,
    tier: str | None,
    strength_tol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Filter the release for one selective-attacker per-UE shard set.

    Selection invariants:

    * ``num_ues > 1`` (excludes single-UE and lockstep-multi-UE
      shards).
    * ``allocator == <allocator>`` (PF vs round-robin disambiguation).
    * ``channel == <channel>``, ``attack == <attack>``,
      ``baseline == <baseline>``.
    * ``selective_target_ue_id == <target_ue_id>`` (Phase 9.5
      disambiguator: lockstep multi-UE shards have
      ``selective_target_ue_id is None`` and are excluded; selective
      shards have the integer field and are included only when it
      matches).
    * ``strength_value`` matches within ``strength_tol`` (the per-UE
      no-op anchor uses ``0.0``; attacked legs use the requested
      sweep coordinate).

    Mirrors the selective shard selector
    :func:`attacks.impact.jain_fairness._select_selective_shards`
    and :func:`attacks.impact.rue_emitter._select_scenarios_for_cell`
    with ``selective_target_ue_id`` populated, lifted into this
    module to avoid a cross-module reach into ``rue_emitter`` and
    to keep the per-attack-metrics surface self-contained.
    """
    out: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if int(tup.get("num_ues", 1)) <= 1:
            continue
        if tup.get("channel") != channel:
            continue
        if tup.get("attack") != attack:
            continue
        if tup.get("baseline") != baseline:
            continue
        if tup.get("allocator") != allocator:
            continue
        sel = tup.get("selective_target_ue_id")
        if sel is None:
            continue
        try:
            if int(sel) != int(target_ue_id):
                continue
        except (TypeError, ValueError):
            continue
        try:
            sv = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(strength_value)) > float(strength_tol):
            continue
        out.append(entry)
    out.sort(key=lambda e: str(e.get("scenario_id", "")))
    return out


def _iter_paired_legs_selective_per_attack(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    allocator: str,
    target_ue_id: int,
    tier: str | None,
    attacked_strength_value: float,
    null_strength_value: float,
) -> Iterable[PairedLegResult]:
    """Yield ``(null leg, attacked leg)`` per-UE pairs for one
    ``(channel, attack, baseline, allocator, target_ue_id)`` cell.

    The null reference is the **same attack** at
    ``null_strength_value`` (default 0.0, the
    ``no_op_strength_anchor`` convention). This is *not* the
    ``attack="null"`` leg; the selective block does not materialize
    a per-UE ``attack="null"`` shard set on the MIMO channel.

    Pairs are yielded in ascending seed order so the resulting
    per-seed metric vectors are deterministically ordered, matching
    the bit-stability requirement of the bootstrap CI.

    Implementation parallels
    :func:`attacks.impact.rue_emitter._iter_paired_legs_with_tier_selective`.
    Kept module-local because the per-attack-metrics path needs the
    full :class:`PairedLegResult` (with shard paths) for the
    recovery-time computation, while the rue_emitter analogue
    returns column dicts only.
    """
    # Local import keeps this helper from forcing an h5py dep at
    # module import; the per-attack emitter only opens shards when
    # the selective enumerator finds at least one.
    from attacks.impact.replay import _load_shard_columns

    null_entries = _select_selective_per_attack_shards(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        allocator=allocator,
        target_ue_id=target_ue_id,
        strength_value=float(null_strength_value),
        tier=tier,
    )
    attacked_entries = _select_selective_per_attack_shards(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        allocator=allocator,
        target_ue_id=target_ue_id,
        strength_value=float(attacked_strength_value),
        tier=tier,
    )

    null_by_seed: dict[int, dict[str, Any]] = {}
    for entry in null_entries:
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        null_by_seed.setdefault(int(seed), entry)

    attacked_by_seed: dict[int, dict[str, Any]] = {}
    for entry in attacked_entries:
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        attacked_by_seed.setdefault(int(seed), entry)

    for seed in sorted(set(null_by_seed) & set(attacked_by_seed)):
        null_entry = null_by_seed[seed]
        attacked_entry = attacked_by_seed[seed]
        null_path = release.resolve_shard_path(null_entry)
        attacked_path = release.resolve_shard_path(attacked_entry)
        if not null_path.is_file() or not attacked_path.is_file():
            continue
        yield PairedLegResult(
            channel=channel,
            baseline=baseline,
            seed=seed,
            attack=attack,
            null_columns=_load_shard_columns(null_path),
            attacked_columns=_load_shard_columns(attacked_path),
            null_shard_path=null_path,
            attacked_shard_path=attacked_path,
        )


def compute_per_cell_metrics_selective_multiue(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    allocator: str,
    strength_field: str,
    strength_value: float,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_PER_ATTACK_RNG_SEED,
    tier: str | None = "A",
    no_op_strength_value: float = _SELECTIVE_NO_OP_STRENGTH_PER_ATTACK,
) -> PerCellMetrics:
    """Compute headline RQ1 metrics for one selective-attacker
    multi-UE cell.

    Sprint 10 Phase D.1.a closes the
    ``urban_canyon_multiue_mimo`` per-attack-metrics coverage gap.
    The pre-Sprint-10 :func:`compute_per_cell_metrics` path emits
    ``n_seeds=0`` and NaN means for every MIMO cell because the
    selective per-UE block (Sprint 9.5 Phase B/C) violates two
    invariants of the canonical paired-leg iterator (see module
    header). This helper threads:

    * The null reference is the same attack at
      ``no_op_strength_value`` (default 0.0). Pairing is done per
      ``(target_ue_id, seed)`` so each attacked shard is paired with
      the strength=0 reference of the exact UE that was targeted.
    * Per-seed aggregation: arithmetic mean of the per-UE metric
      values across the four ``selective_target_ue_id`` shards for
      that seed. The provenance hint ``selective_aggregation =
      "mean_over_target_ue_id"`` is stamped onto the returned record
      so a downstream consumer can tell per-UE-aggregated rows apart
      from single-UE / lockstep rows.

    Edge cases handled (identical to the RUE selective counterpart):

    * If ``strength_value == no_op_strength_value`` the attacked
      leg is its own null reference; every per-seed delta is
      identically zero and recovery time is 0. We still emit a
      record so the table shape stays stable across the sweep.
    * If a seed is present on some target_ue_id shards but not
      all four, that seed contributes one per-UE value to the
      mean (graceful degradation).
    * If a target_ue_id is present on the attacked leg but absent
      on the null leg (or vice versa), that UE is silently skipped
      for that seed.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack, baseline, allocator
        Cube-cell coordinates. ``allocator`` is required because the
        multi-UE block stamps it (PF vs round-robin); the single-UE
        entry point :func:`compute_per_cell_metrics` omits this axis.
    strength_field, strength_value
        Cube-cell strength coordinate. Unlike the single-UE entry
        point, both are required: the caller has already resolved
        the sweep coordinate via the cube enumerator.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters for the BLER paired-CI.
    tier
        Tier filter. Defaults to ``"A"`` because every selective
        multi-UE shard in v1 is Tier-A by sweep convention.
    no_op_strength_value
        Strength value to use as the per-UE null reference. Defaults
        to :data:`_SELECTIVE_NO_OP_STRENGTH_PER_ATTACK` (0.0).

    Returns
    -------
    PerCellMetrics
        With ``allocator`` and ``selective_aggregation`` populated.
        Empty cells (no matching shards on disk for any UE / seed)
        return a record with ``n_seeds == 0`` and NaN means.
    """
    if attack == "null":
        raise ValueError(
            f"compute_per_cell_metrics_selective_multiue requires a non-null "
            f"attack name; got attack={attack!r}"
        )

    # Discover the set of target_ue_ids present in the attacked leg.
    # We do not hardcode ``range(4)`` because a future release might
    # run a different num_ues sweep on the same channel; walking the
    # manifest keeps the helper sweep-agnostic.
    attacked_entries_all = _select_scenarios_for_target_discovery(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        allocator=allocator,
        strength_value=float(strength_value),
        tier=tier,
    )
    target_ue_ids: set[int] = set()
    for entry in attacked_entries_all:
        sel = entry.get("scenario_tuple", {}).get("selective_target_ue_id")
        if sel is None:
            continue
        try:
            target_ue_ids.add(int(sel))
        except (TypeError, ValueError):
            continue

    # Per-(seed, ue) metric buckets. We aggregate over ue at the seed
    # level (mean) before bootstrapping over seeds, so the bootstrap
    # CI is a per-seed CI on the ue-averaged metric.
    seed_to_bler: dict[int, list[float]] = {}
    seed_to_outage: dict[int, list[float]] = {}
    seed_to_mcs_var: dict[int, list[float]] = {}
    seed_to_mcs_osc: dict[int, list[float]] = {}
    seed_to_rank_osc: dict[int, list[float]] = {}
    seed_to_deadline: dict[int, list[float]] = {}
    seed_has_urllc: dict[int, bool] = {}
    seed_to_recovery: dict[int, list[int]] = {}

    for ue_id in sorted(target_ue_ids):
        for pair in _iter_paired_legs_selective_per_attack(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            allocator=allocator,
            target_ue_id=int(ue_id),
            tier=tier,
            attacked_strength_value=float(strength_value),
            null_strength_value=float(no_op_strength_value),
        ):
            seed = pair.seed
            attacked = pair.attacked_columns
            null = pair.null_columns

            seed_to_bler.setdefault(seed, []).append(float(empirical_bler(attacked)))
            seed_to_outage.setdefault(seed, []).append(float(outage_probability(attacked)))
            seed_to_mcs_var.setdefault(seed, []).append(float(mcs_variance(attacked)))
            seed_to_mcs_osc.setdefault(seed, []).append(float(mcs_oscillation_rate(attacked)))
            seed_to_rank_osc.setdefault(seed, []).append(float(rank_oscillation_rate(attacked)))

            urllc_present = np.asarray(
                attacked.get("urllc_packet_present", np.zeros(0, dtype=bool))
            )
            if urllc_present.size > 0 and bool(np.any(urllc_present.astype(bool))):
                seed_to_deadline.setdefault(seed, []).append(float(deadline_miss_rate(attacked)))
                seed_has_urllc[seed] = True
            else:
                seed_has_urllc.setdefault(seed, False)

            seed_to_recovery.setdefault(seed, []).append(
                int(
                    recovery_time_slots(
                        test_window=attacked,
                        benign_window=null,
                        attack_onset_slot=0,
                    )
                )
            )

    # Aggregate per seed -- arithmetic mean across whichever
    # target_ue_id shards were present for that seed.
    seeds: list[int] = sorted(seed_to_bler)
    bler_per_seed: list[float] = [sum(seed_to_bler[s]) / len(seed_to_bler[s]) for s in seeds]
    outage_per_seed: list[float] = [sum(seed_to_outage[s]) / len(seed_to_outage[s]) for s in seeds]
    mcs_var_per_seed: list[float] = [
        sum(seed_to_mcs_var[s]) / len(seed_to_mcs_var[s]) for s in seeds
    ]
    mcs_osc_per_seed: list[float] = [
        sum(seed_to_mcs_osc[s]) / len(seed_to_mcs_osc[s]) for s in seeds
    ]
    rank_osc_per_seed: list[float] = [
        sum(seed_to_rank_osc[s]) / len(seed_to_rank_osc[s]) for s in seeds
    ]
    deadline_per_seed: list[float] = [
        sum(seed_to_deadline[s]) / len(seed_to_deadline[s])
        for s in seeds
        if seed_to_deadline.get(s)
    ]
    n_seeds_with_urllc: int = sum(1 for s in seeds if seed_has_urllc.get(s, False))
    recovery_per_seed: list[int] = [
        round(sum(seed_to_recovery[s]) / len(seed_to_recovery[s]))
        for s in seeds
        if seed_to_recovery.get(s)
    ]

    n_seeds = len(seeds)
    bler_ci: BootstrapCI = paired_bootstrap_ci(
        bler_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )

    osc_per_slot_mean = _safe_mean(mcs_osc_per_seed)
    deadline_mean = _safe_mean(deadline_per_seed) if deadline_per_seed else float("nan")

    return PerCellMetrics(
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_field=str(strength_field or ""),
        strength_value=float(strength_value),
        n_seeds=n_seeds,
        seeds=seeds,
        bler_mean=float(bler_ci.mean),
        bler_ci_lower=float(bler_ci.lower),
        bler_ci_upper=float(bler_ci.upper),
        bler_per_seed=bler_per_seed,
        outage_prob=_safe_mean(outage_per_seed),
        mcs_variance=_safe_mean(mcs_var_per_seed),
        mcs_oscillation_rate_per_slot=osc_per_slot_mean,
        mcs_oscillation_rate_per_100_slots=(
            float("nan") if np.isnan(osc_per_slot_mean) else osc_per_slot_mean * 100.0
        ),
        rank_oscillation_rate=_safe_mean(rank_osc_per_seed),
        deadline_miss_prob=deadline_mean,
        n_seeds_with_urllc=n_seeds_with_urllc,
        recovery_time_slots_mean=(
            _safe_mean(recovery_per_seed) if recovery_per_seed else float("nan")
        ),
        recovery_time_slots_per_seed=recovery_per_seed,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
        allocator=str(allocator),
        selective_aggregation="mean_over_target_ue_id",
    )


def _select_scenarios_for_target_discovery(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    allocator: str,
    strength_value: float,
    tier: str | None,
    strength_tol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Discover the set of ``selective_target_ue_id`` values present
    on the attacked leg of one selective-attacker cell.

    Distinct from :func:`_select_selective_per_attack_shards` because
    it does *not* filter by ``selective_target_ue_id`` -- the whole
    point is to learn which UE ids the sweep materialized for this
    cell.
    """
    out: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if int(tup.get("num_ues", 1)) <= 1:
            continue
        if tup.get("channel") != channel:
            continue
        if tup.get("attack") != attack:
            continue
        if tup.get("baseline") != baseline:
            continue
        if tup.get("allocator") != allocator:
            continue
        if tup.get("selective_target_ue_id") is None:
            continue
        try:
            sv = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(strength_value)) > float(strength_tol):
            continue
        out.append(entry)
    return out


def _enumerate_selective_multiue_axes_per_attack(
    release: FrozenRelease,
    *,
    tier: str | None = "A",
) -> list[tuple[str, str, str, str, str, float]]:
    """Return ``(channel, attack, baseline, allocator, strength_field,
    strength_value)`` tuples for the selective multi-UE per-attack
    cube.

    Walks the manifest once. A scenario joins the selective cube iff
    its tuple has ``num_ues > 1`` AND ``selective_target_ue_id`` is
    set (not None). Sorted lexicographically so the emit order is
    reproducible.

    The strength grid includes the no-op anchor
    (``strength_value = 0.0``) so the calibration row is available
    alongside the attacked strengths. The emitter filters that row
    out for the per-attack cube (the attacked legs are the rows
    Table 1 reads); the selective RUE emitter keeps it because the
    RUE calibration row is independently useful.
    """
    seen: set[tuple[str, str, str, str, str, float]] = set()
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if int(tup.get("num_ues", 1)) <= 1:
            continue
        sel = tup.get("selective_target_ue_id")
        if sel is None:
            continue
        attack = tup.get("attack")
        if attack is None or attack == "null":
            continue
        if attack not in ATTACK_FAMILIES:
            continue
        alloc = tup.get("allocator")
        if alloc is None:
            continue
        key: tuple[str, str, str, str, str, float] = (
            str(tup.get("channel", "")),
            str(attack),
            str(tup.get("baseline", "")),
            str(alloc),
            str(tup.get("strength_field", "")),
            float(tup.get("strength_value", 0.0)),
        )
        seen.add(key)
    return sorted(seen)


# ---------------------------------------------------------------------------
# Table emitter
# ---------------------------------------------------------------------------


def _enumerate_cube_axes(
    release: FrozenRelease,
) -> dict[tuple[str, str, str], list[tuple[str, float]]]:
    """Return ``{(channel, attack, baseline): [(strength_field, strength_value), ...]}``.

    Walks the manifest once and groups by ``(channel, attack, baseline)``
    so the emitter can iterate strengths within a cell without re-walking
    the scenarios list. Errored scenarios (``error != None``) and the
    null control leg are excluded; the iterator pair-loads the null
    control via ``iter_paired_legs(null_attack=...)``.
    """
    axes: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        attack = tup.get("attack")
        if attack is None or attack == "null":
            continue
        if attack not in ATTACK_FAMILIES:
            # Unknown attack: skip rather than fail. Phase 4 may add new
            # operators ahead of the family map; Sprint 2 reports what
            # it knows and ignores what it does not.
            continue
        # Sprint 10 Phase D.1.a: selective per-UE shards are owned by
        # the selective enumerator + emitter
        # (:func:`_enumerate_selective_multiue_axes_per_attack` +
        # :func:`compute_per_cell_metrics_selective_multiue`). Skip
        # them here so the canonical path does not also emit them
        # as empty (n_seeds=0) rows for the same coordinate. Before
        # this guard, the canonical path produced 2 NaN rows per
        # MIMO cell that shadowed the 2 real selective rows.
        if tup.get("selective_target_ue_id") is not None:
            continue
        key = (str(tup.get("channel", "")), str(attack), str(tup.get("baseline", "")))
        strength_pair = (
            str(tup.get("strength_field", "")),
            float(tup.get("strength_value", 0.0)),
        )
        bucket = axes.setdefault(key, [])
        if strength_pair not in bucket:
            bucket.append(strength_pair)
    # Sort strengths for deterministic emission order.
    for key in axes:
        axes[key].sort()
    return axes


def _per_cell_to_jsonable(cell: PerCellMetrics) -> dict[str, Any]:
    """Convert a :class:`PerCellMetrics` to a JSON-safe dict.

    ``asdict`` already produces a serializable dict because every field
    is a Python scalar or list of scalars. We funnel through it for
    forward compatibility (new fields land for free) and stamp the
    NaN-safe convention: ``json.dumps`` with ``allow_nan=False`` would
    raise on the nan placeholders we use for "no measurement"; the
    emitter therefore writes with ``allow_nan=True`` (the json default)
    and downstream consumers must accept JS-style ``NaN``.
    """
    return asdict(cell)


def _summary_to_jsonable(summary: PerCellSummary) -> dict[str, Any]:
    return {
        "schema_version": summary.schema_version,
        "release_manifest_sha256": summary.release_manifest_sha256,
        "release_short_sha": summary.release_short_sha,
        "release_sweep_name": summary.release_sweep_name,
        "release_schema_version": summary.release_schema_version,
        "release_n_scenarios": summary.release_n_scenarios,
        "channel": summary.channel,
        "attack_family": summary.attack_family,
        "baseline": summary.baseline,
        "cells": [_per_cell_to_jsonable(c) for c in summary.cells],
    }


def _sha256_of_file(path: Path) -> str:
    """SHA-256 of the file at ``path``. Streamed in 64 KiB chunks so
    the digest is constant-memory regardless of file size.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _emit_filename(channel: str, attack_family: str, baseline: str) -> str:
    """Stable per-triple JSON filename. Snake-cased, no spaces.

    The filename grammar is::

        per_attack_metrics__ch_<channel>__fam_<family>__bl_<baseline>.json

    matching the Sprint 1 ``smoke_summary.json`` naming convention's
    grouping intent (sweep-friendly, tab-completion-friendly).
    """
    return f"per_attack_metrics__ch_{channel}__fam_{attack_family}__bl_{baseline}.json"


def emit_per_attack_metrics_table(
    release: FrozenRelease,
    *,
    output_dir: Path,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_PER_ATTACK_RNG_SEED,
    null_attack: str = "null",
) -> dict[str, Path]:
    """Walk the release once and emit one JSON per
    ``(channel, attack_family, baseline)`` triple.

    Each emitted JSON carries every cell of the cube whose
    ``(channel, baseline)`` matches the triple's slot and whose
    ``attack`` belongs to the triple's family. Cells with no paired
    seeds (e.g. partial sweeps that emitted attacked legs but no null
    control) are still represented with ``n_seeds == 0`` so the table
    shape stays stable across sweeps.

    A top-level ``index.json`` records the SHA-256 of every emitted
    file plus the release identity. Sprint 6 / Sprint 7 consumers can
    pin against the index without re-hashing the cells.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    output_dir
        Destination directory. The function creates
        ``<output_dir>/per_attack_metrics/`` and writes the per-triple
        files plus the ``index.json`` there.
    n_resamples, ci_level, rng_seed, null_attack
        Forwarded to :func:`compute_per_cell_metrics` for every cell.

    Returns
    -------
    dict[str, Path]
        ``{"index": <path>, "<channel>__<family>__<baseline>": <path>, ...}``
        so the caller can present the emitted files without re-walking
        the directory.
    """
    out_root = Path(output_dir).resolve()
    table_dir = out_root / "per_attack_metrics"
    table_dir.mkdir(parents=True, exist_ok=True)

    axes = _enumerate_cube_axes(release)

    # Group cube cells by (channel, family, baseline) for the emitter.
    grouped: dict[tuple[str, str, str], list[tuple[str, str, str, list[tuple[str, float]]]]] = {}
    for (channel, attack, baseline), strengths in axes.items():
        family = ATTACK_FAMILIES[attack]
        triple = (channel, family, baseline)
        grouped.setdefault(triple, []).append((channel, attack, baseline, strengths))

    emitted: dict[str, Path] = {}
    file_records: list[dict[str, Any]] = []

    # Sprint 10 Phase D.1.a -- enumerate the selective multi-UE axes
    # ahead of the main triple loop so the selective cells can be
    # interleaved into their matching (channel, family, baseline)
    # JSON file. The pre-Sprint-10 emit path walked the same
    # ``urban_canyon_multiue_mimo`` cells through
    # :func:`compute_per_cell_metrics`, which silently produced
    # ``n_seeds=0`` NaN rows because the MIMO channel has no
    # ``attack="null"`` shards and the seed-deduplication threw away
    # three of four per-UE values. See
    # :func:`compute_per_cell_metrics_selective_multiue` for the
    # per-UE aggregation contract; mirrors the Sprint 10 Phase C
    # rue_emitter patch.
    selective_axes = _enumerate_selective_multiue_axes_per_attack(release, tier="A")
    selective_by_triple: dict[
        tuple[str, str, str], list[tuple[str, str, str, str, str, float]]
    ] = {}
    for axis in selective_axes:
        sel_channel, sel_attack, sel_baseline, _sel_alloc, _sel_sf, _sel_sv = axis
        # Skip the no-op anchor (strength=0). The selective per-attack
        # cells are aggregated against the no-op anchor internally;
        # we do not also emit it as a standalone row because Table 1
        # only reads attacked strengths.
        if abs(axis[5] - _SELECTIVE_NO_OP_STRENGTH_PER_ATTACK) < 1e-9:
            continue
        if sel_attack not in ATTACK_FAMILIES:
            continue
        sel_family = ATTACK_FAMILIES[sel_attack]
        sel_triple = (sel_channel, sel_family, sel_baseline)
        selective_by_triple.setdefault(sel_triple, []).append(axis)
        # Make sure the triple's JSON file is emitted even if the
        # canonical cube enumerator found zero non-selective cells
        # for it. This is the case for ``urban_canyon_multiue_mimo``
        # under v1: the canonical enumerator finds zero
        # ``attack != "null"`` shards because the selective block
        # carries the attacks but the canonical iterator filters
        # them out via the ``selective_target_ue_id`` check above.
        grouped.setdefault(sel_triple, [])

    # Iterate triples in sorted order so the index manifest is stable
    # across runs (file order matters for the index's checksum stream
    # to be reproducible).
    for triple in sorted(grouped):
        channel, family, baseline = triple
        cells: list[PerCellMetrics] = []
        for cell_channel, cell_attack, cell_baseline, strengths in grouped[triple]:
            for strength_field, strength_value in strengths:
                cells.append(
                    compute_per_cell_metrics(
                        release,
                        channel=cell_channel,
                        attack=cell_attack,
                        baseline=cell_baseline,
                        null_attack=null_attack,
                        n_resamples=n_resamples,
                        ci_level=ci_level,
                        rng_seed=rng_seed,
                        strength_field=strength_field,
                        strength_value=strength_value,
                    )
                )

        # Append per-allocator selective rows for this triple, if any.
        # Each axis tuple is one (allocator, strength_field,
        # strength_value) coordinate that
        # :func:`compute_per_cell_metrics_selective_multiue` will
        # aggregate over the ``selective_target_ue_id`` axis.
        for sel_axis in sorted(selective_by_triple.get(triple, [])):
            (
                sel_channel,
                sel_attack,
                sel_baseline,
                sel_allocator,
                sel_strength_field,
                sel_strength_value,
            ) = sel_axis
            cells.append(
                compute_per_cell_metrics_selective_multiue(
                    release,
                    channel=sel_channel,
                    attack=sel_attack,
                    baseline=sel_baseline,
                    allocator=sel_allocator,
                    strength_field=sel_strength_field,
                    strength_value=sel_strength_value,
                    n_resamples=n_resamples,
                    ci_level=ci_level,
                    rng_seed=rng_seed,
                    tier="A",
                )
            )

        summary = PerCellSummary(
            schema_version=_TABLE_SCHEMA_VERSION,
            release_manifest_sha256=release.manifest_sha256,
            release_short_sha=release.short_sha,
            release_sweep_name=release.sweep_name,
            release_schema_version=release.schema_version,
            release_n_scenarios=release.n_scenarios,
            channel=channel,
            attack_family=family,
            baseline=baseline,
            cells=cells,
        )
        filename = _emit_filename(channel, family, baseline)
        path = table_dir / filename
        path.write_text(
            json.dumps(_summary_to_jsonable(summary), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        digest = _sha256_of_file(path)
        emitted[f"{channel}__{family}__{baseline}"] = path
        file_records.append(
            {
                "channel": channel,
                "attack_family": family,
                "baseline": baseline,
                "filename": filename,
                "sha256": digest,
                "n_cells": len(cells),
            }
        )

    index_payload = {
        "schema_version": _TABLE_SCHEMA_VERSION,
        "release": {
            "manifest_sha256": release.manifest_sha256,
            "short_sha": release.short_sha,
            "sweep_name": release.sweep_name,
            "schema_version": release.schema_version,
            "n_scenarios": release.n_scenarios,
            "frozen_at": release.frozen_at,
        },
        "bootstrap": {
            "n_resamples": int(n_resamples),
            "ci_level": float(ci_level),
            "rng_seed": int(rng_seed),
        },
        "files": sorted(file_records, key=lambda r: r["filename"]),
    }
    index_path = table_dir / "index.json"
    index_path.write_text(
        json.dumps(index_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    emitted["index"] = index_path
    return emitted


# Re-export for the package: the iterator is the data dependency we
# build on top of, so callers debugging a Sprint 2 cell can grab it
# from ``attacks.impact.per_attack_metrics`` without re-importing from
# replay. Kept module-private (no leading underscore) intentionally; we
# do not extend ``__all__`` because :class:`PairedLegResult` is the
# replay surface, not Sprint 2's.
PairedLegResult  # noqa: B018  (re-export for downstream debuggers)
