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


#: Sprint 2 schema version stamped into every emitted JSON. Bumped on
#: incompatible changes to :class:`PerCellSummary`'s on-disk shape.
_TABLE_SCHEMA_VERSION: str = "p4s2.v1"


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
