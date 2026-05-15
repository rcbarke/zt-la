"""Phase 4 Sprint 3 -- RUE telemetry derivation from frozen v1.

Walks the frozen Wheatley-CSI v1 release archive and emits the full
windowed RUE family (paper Sec. VI Eqs. 5-7) for every
``(channel x attack x strength x baseline)`` cell of the cube,
including the null control leg. The emitted JSON
(``<output_dir>/rq1/rue_table.json``) is consumed by the Sprint-6
paper-figure pipeline (Fig. 3(d)) and by the Sprint-7 Phase-4
acceptance gate runner.

Sprint-3 promotion vs Sprint-2
------------------------------
Sprint 2 (:mod:`attacks.impact.per_attack_metrics`) emits BLER /
outage / MCS-stability / deadline-miss / recovery cells. Sprint 3
adds the RUE family on top of the *same* paired-leg iterator but
with three extensions Sprint 2 does not have:

1. **Null cells are first-class.** Sprint 2 implicitly reads the
   null control leg via :func:`iter_paired_legs`'s pairing; the
   null leg is never emitted as its own cell because Sprint-2
   metrics are about attack-induced harm. Sprint 3's RUE table
   lists the null cell as a row of its own (with the four scalar
   values plus their per-seed bootstrap CIs) because the directional
   contrast and the gate-(a) anchor both consume the absolute
   ``rue_sched`` of the null leg.
2. **Paired ``delta_rue_good``.** For attacked cells, the paired-leg
   iterator gives us both legs at once, so the per-seed
   ``delta_rue_good = rue_good_null - rue_good_attacked`` is
   computed in the same pass as the test-leg metrics. The Sprint-3
   bootstrap CI on this delta is the per-cell paper-figure input
   for Fig. 3(d)'s "RUE waste under attack" panel.
3. **Directional double-difference.** The headline contrast paper
   Sec. VI gate (b) calls out is
   ``[delta_attack(olla) - delta_attack(salad)]``, where
   ``delta_attack(c) = rue_waste_c(attack) - rue_waste_c(null)``.
   Sprint 3 emits this contrast as a separate ``directional`` block
   in the rue_table, paired across baselines on shared seeds.

Gate (a) anchor reproduction
----------------------------
The Phase-3 ``check_dataset.gate_a_boccuzzi_rue`` value
(``rue_sched=0.4091, CI95=[0.4056, 0.4130]``) is a paired bootstrap
over the 5 Tier-B AWGN+OLLA+null shards with
``n_resamples=4096, ci_level=0.95, rng_seed=0`` and Boccuzzi-anchored
:class:`metrics.RUEParams`. The Sprint-3 acceptance gate
(:func:`tests.integration.test_rue_emitter.test_gate_a_value_reproduced_from_frozen_release`)
calls :func:`emit_rue_table` with those bootstrap parameters and
asserts that the null cell of the emitted table reproduces the
anchor to four decimal places. The default
:data:`DEFAULT_RUE_RNG_SEED` is 5 (distinct from Sprint-2's 4 and
the Phase-3 gates' 0/1/2/3) so the production rue_table uses an
independent bootstrap stream by default; the test overrides to 0
for the gate-(a) anchor reproduction.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 3 -- the deliverable spec.
* ``docs/metrics.md`` Sec. 4.2 -- the windowed RUE convention.
* ``configs/attacks/README.md`` -- the operator-to-family mapping
  Sprint 2 reproduces in :data:`ATTACK_FAMILIES`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from attacks.impact.replay import (
    FrozenRelease,
)
from metrics import (
    RUEParams,
    SchedulingWindow,
    paired_bootstrap_ci,
    rue_good,
    rue_sched,
    rue_waste,
)
from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
)

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    pass


__all__ = [
    "DEFAULT_RUE_DIRECTIONAL_RNG_SEED",
    "DEFAULT_RUE_RNG_SEED",
    "DirectionalContrast",
    "PerCellRUE",
    "RUETableSummary",
    "compute_directional_contrast",
    "compute_per_cell_rue",
    "compute_per_cell_rue_selective_multiue",
    "emit_rue_table",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


DEFAULT_RUE_RNG_SEED: int = 5
"""Bootstrap RNG seed for the per-cell RUE table.

Distinct from Phase-3 gate seeds (0/1/2/3) and the Sprint-2
:data:`attacks.impact.per_attack_metrics.DEFAULT_PER_ATTACK_RNG_SEED`
(4) so the bootstrap streams are independent. The gate-(a)
reproduction test overrides to ``0`` for byte-equality with
``check_dataset.gate_a_boccuzzi_rue``.
"""


DEFAULT_RUE_DIRECTIONAL_RNG_SEED: int = 6
"""Bootstrap RNG seed for the directional double-difference CI.

The directional contrast is a separate bootstrap stream from the
per-cell tables; we seed it independently so a downstream consumer
that reuses one of the two streams (e.g. for a verification
re-bootstrap) does not collide with the other.
"""


_TABLE_SCHEMA_VERSION: str = "p4s10.v1"
"""Sprint-3 schema version stamped into every emitted JSON. Bumped
on incompatible changes to :class:`RUETableSummary`'s on-disk shape.

Sprint 10 bumps this from ``p4s3.v1`` to ``p4s10.v1`` because
:class:`PerCellRUE` now carries two new optional fields
(``allocator`` and ``selective_aggregation``) that the
selective-MIMO RUE emit path populates. The per-cell records remain
JSON-compatible with downstream readers that ignore the new fields
(both default to ``None`` on every pre-Sprint-10 single-UE /
lockstep row, which JSON-serializes as ``null``).
"""


_NULL_ATTACK: str = "null"
"""The control-leg attack name in the manifest. Mirrors the
Sprint-1/2 convention.
"""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerCellRUE:
    """RUE family for one cube cell.

    A cell is a single ``(channel, attack, strength, baseline)``
    coordinate. For non-null attacks, every metric is computed on
    paired legs so that the per-seed ``delta_rue_good`` is well
    defined. For the null control leg (``attack == "null"``), the
    paired-leg iterator does not apply: we compute the four metrics
    directly on the null shard's columns and leave the
    ``delta_rue_good_*`` fields at ``nan`` (with an empty per-seed
    list) because the null leg is the reference and the delta
    against itself is identically zero by construction.

    Each scalar metric reports::

        <metric>_mean      -- the empirical mean over seeds
        <metric>_ci_lower  -- 95% percentile-bootstrap lower bound
        <metric>_ci_upper  -- 95% percentile-bootstrap upper bound
        <metric>_per_seed  -- the deterministic per-seed list

    Attributes
    ----------
    channel
        Channel model identifier (``"awgn"``, ``"tdl_c"`` etc.).
    attack
        Attack operator name on the test leg. ``"null"`` for the
        control cell.
    baseline
        Link-adaptation controller (``"olla"``, ``"salad"``,
        ``"salad_cqi"``).
    strength_field, strength_value
        Cube-cell strength coordinate, read from the manifest's
        ``scenario_tuple``.
    n_seeds
        Number of seeds aggregated into this cell. For null cells,
        this is the number of matched control shards. For attacked
        cells, this is the number of paired seeds for which both
        legs were present on disk.
    seeds
        The seed integers, in ascending order. Determinism contract:
        the bootstrap is reproducible iff this list is reproducible.
    rue_sched_*, rue_good_*, rue_waste_*
        The three test-leg-only metrics. Always populated.
    delta_rue_good_*
        The paired-difference metric. Empty on null cells.
    bootstrap_*
        Bootstrap parameters, carried for reproducibility.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    # -- rue_sched (Eq. 5) -------------------------------------------
    rue_sched_mean: float = float("nan")
    rue_sched_ci_lower: float = float("nan")
    rue_sched_ci_upper: float = float("nan")
    rue_sched_per_seed: list[float] = field(default_factory=list)

    # -- rue_good (Eq. 6) --------------------------------------------
    rue_good_mean: float = float("nan")
    rue_good_ci_lower: float = float("nan")
    rue_good_ci_upper: float = float("nan")
    rue_good_per_seed: list[float] = field(default_factory=list)

    # -- rue_waste (Eq. 7 first clause) ------------------------------
    rue_waste_mean: float = float("nan")
    rue_waste_ci_lower: float = float("nan")
    rue_waste_ci_upper: float = float("nan")
    rue_waste_per_seed: list[float] = field(default_factory=list)

    # -- delta_rue_good (Eq. 7 second clause; null cells leave empty)
    delta_rue_good_mean: float = float("nan")
    delta_rue_good_ci_lower: float = float("nan")
    delta_rue_good_ci_upper: float = float("nan")
    delta_rue_good_per_seed: list[float] = field(default_factory=list)

    # -- Reproducibility ---------------------------------------------
    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_RUE_RNG_SEED

    # -- Sprint 10 multi-UE selective extension (defaults preserve
    # backwards-compatibility on every pre-Sprint-10 single-UE and
    # lockstep multi-UE row in the v1 archive). The two fields are
    # populated only on rows that came from the selective per-UE
    # aggregation path :func:`compute_per_cell_rue_selective_multiue`.
    # When ``allocator is None`` the row is a single-UE (or
    # lockstep-collapsed multi-UE) cell; when set, the row is one of
    # the per-allocator selective-MIMO rows Sprint 10 adds so Table 3
    # can report RUE for ``urban_canyon_multiue_mimo``. The
    # ``selective_aggregation`` field is a free-text provenance hint
    # (e.g. ``"mean_over_target_ue_id"``) so a downstream consumer can
    # tell the per-UE-aggregated rows apart from lockstep rows even
    # when the allocator axis is shared.
    allocator: str | None = None
    selective_aggregation: str | None = None


@dataclass(frozen=True)
class DirectionalContrast:
    """Headline directional double-difference on ``rue_waste``.

    For one ``(channel, attack, strength)`` cell, this is the
    paired-bootstrap CI over the per-seed quantity::

        dd_seed = ( waste_attacked_olla(seed) - waste_null_olla(seed) )
                - ( waste_attacked_salad(seed) - waste_null_salad(seed) )

    Per paper Sec. VI gate (b), this is the headline contrast
    isolating the directional CSI-tampering signature from
    baseline-class and seed effects. A positive lower CI bound
    indicates that OLLA's CSI-tampering harm exceeds SALAD's at the
    cell's attack strength.

    The pairing across baselines requires both baselines to share
    seeds. We intersect the seed sets across the four cells (OLLA
    null, OLLA attacked, SALAD null, SALAD attacked) and take only
    the seeds present in all four. Cells that fail this intersection
    yield ``n_seeds == 0`` and ``nan`` CI fields.

    Attributes
    ----------
    channel, attack, strength_field, strength_value
        Cell coordinates. ``baseline`` is implicit (the contrast is
        OLLA vs SALAD by definition).
    olla_baseline, salad_baseline
        Identifier of the OLLA-side and SALAD-side baselines used.
        Defaults are ``"olla"`` and ``"salad"``; surfaced so a
        future contrast against ``salad_cqi`` (paper Sec. III's
        adaptive-robustness reference) can be requested without
        adding a new dataclass.
    n_seeds
        Number of seeds in the intersection of all four cells.
    seeds
        The seed integers in ascending order.
    delta_attack_olla_per_seed, delta_attack_salad_per_seed
        The two single-baseline ``rue_waste`` deltas, before
        differencing. Surfaced so a downstream consumer can verify
        the double-difference math without re-running the bootstrap.
    double_difference_per_seed
        The per-seed double-difference vector that the bootstrap
        runs over.
    *_mean, *_ci_lower, *_ci_upper
        Mean and percentile-CI bounds for each of the three
        per-seed lists.
    bootstrap_*
        Bootstrap parameters, carried for reproducibility.
    """

    channel: str
    attack: str
    strength_field: str
    strength_value: float
    olla_baseline: str
    salad_baseline: str
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    delta_attack_olla_per_seed: list[float] = field(default_factory=list)
    delta_attack_olla_mean: float = float("nan")
    delta_attack_olla_ci_lower: float = float("nan")
    delta_attack_olla_ci_upper: float = float("nan")

    delta_attack_salad_per_seed: list[float] = field(default_factory=list)
    delta_attack_salad_mean: float = float("nan")
    delta_attack_salad_ci_lower: float = float("nan")
    delta_attack_salad_ci_upper: float = float("nan")

    double_difference_per_seed: list[float] = field(default_factory=list)
    double_difference_mean: float = float("nan")
    double_difference_ci_lower: float = float("nan")
    double_difference_ci_upper: float = float("nan")

    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_RUE_DIRECTIONAL_RNG_SEED


@dataclass(frozen=True)
class RUETableSummary:
    """Top-level container for a single emitted ``rue_table.json``.

    Carries the release identity (so a downstream consumer can pin
    the table to a specific frozen v1 snapshot), the bootstrap
    parameters, the SchedulingWindow constants used, the optional
    tier scope, and the per-cell + directional payloads.
    """

    schema_version: str
    release_manifest_sha256: str
    release_short_sha: str
    release_sweep_name: str
    release_schema_version: str
    release_n_scenarios: int
    release_frozen_at: str
    bootstrap_n_resamples: int
    bootstrap_ci_level: float
    bootstrap_rng_seed_per_cell: int
    bootstrap_rng_seed_directional: int
    scheduling_window: dict[str, Any]
    per_cell: list[PerCellRUE]
    directional: list[DirectionalContrast]
    tier: str | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _select_scenarios_for_cell(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    tier: str | None = None,
    strength_value: float | None = None,
    strength_tol: float = 1e-9,
    allocator: str | None = None,
    selective_target_ue_id: int | None = None,
    require_lockstep: bool = False,
) -> list[dict[str, Any]]:
    """Return manifest entries for a single cube cell.

    Mirrors :func:`attacks.impact.replay._select_scenarios` but is
    duplicated locally because that helper is module-private. We
    consume the same fields (``channel``, ``attack``, ``baseline``)
    and exclude errored shards (``error != None``).

    The ``tier`` filter is added in Sprint 3 so the emitter can
    scope its cube enumeration to Tier-B (matching Phase 3
    ``check_dataset.gate_a_boccuzzi_rue``'s shard selection).
    ``None`` (the default) reproduces the original tier-agnostic
    behavior.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    ``strength_value`` filters by ``scenario_tuple.strength_value``
    within ``strength_tol``. When set, the helper returns only the
    shards that belong to one strength point on the sweep grid.
    Default ``None`` preserves Phase-3 behavior (no strength filter,
    consumed by the gate-(a) Boccuzzi anchor which only sees the
    single-strength null leg).

    Sprint 10 multi-UE selective extensions
    ---------------------------------------
    Three new filters (all default ``None`` so every pre-Sprint-10
    caller is unaffected):

    * ``allocator`` -- filters by ``scenario_tuple.allocator``. Set on
      multi-UE cells where the allocator axis disambiguates PF vs
      round-robin rows. Single-UE shards have no ``allocator`` field
      in the tuple; this filter only matches when the field is
      present, so passing it to a single-UE cell returns an empty
      list (which is the correct behavior).
    * ``selective_target_ue_id`` -- filters by
      ``scenario_tuple.selective_target_ue_id``. Set on
      Sprint-9.5-style selective per-UE cells. Sprint 9.5's selective
      shards stamp this integer; lockstep multi-UE shards carry
      ``None`` (the ``_LOCKSTEP_SENTINEL`` of ``-1`` is only used in
      the on-disk JSON form of jain_fairness_selective.json; the
      manifest carries Python ``None``).
    * ``require_lockstep`` -- when ``True``, only matches scenarios
      whose tuple has ``selective_target_ue_id is None`` (or absent).
      Used by the lockstep multi-UE RUE path to keep its enumeration
      disjoint from the selective per-UE path so the two emit row
      sets do not collide on the same coordinate.
    """
    out: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != channel:
            continue
        if tup.get("attack") != attack:
            continue
        if tup.get("baseline") != baseline:
            continue
        if strength_value is not None:
            try:
                sv = float(tup.get("strength_value"))
            except (TypeError, ValueError):
                continue
            if abs(sv - float(strength_value)) > float(strength_tol):
                continue
        if allocator is not None and tup.get("allocator") != allocator:
            continue
        if selective_target_ue_id is not None:
            sel = tup.get("selective_target_ue_id")
            if sel is None:
                continue
            try:
                if int(sel) != int(selective_target_ue_id):
                    continue
            except (TypeError, ValueError):
                continue
        if require_lockstep:
            sel = tup.get("selective_target_ue_id")
            if sel is not None:
                continue
        out.append(entry)
    return out


def _strength_for_cell(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    tier: str | None = None,
) -> tuple[str, float]:
    """Find ``(strength_field, strength_value)`` for the cell on the
    manifest.

    Returns ``("", 0.0)`` when no matching scenario is present (e.g. a
    null cell on a partial sweep). The Sprint-3 emitter still emits
    such cells (with ``n_seeds == 0``) so the table shape stays
    stable across sweeps.

    The optional ``tier`` argument scopes the lookup; this matters
    when (channel, attack, baseline) is shared across tiers but the
    strength differs (e.g. Tier-A and Tier-B run distinct shift_db
    values for the same operator). ``None`` (the default) preserves
    the tier-agnostic behavior used by ad-hoc callers.

    Sprint 7-RCA-B3 (last-write-wins convention)
    --------------------------------------------
    For a multi-strength cell, this helper returns the strength of
    the *last* matching entry in manifest order. Manifests are sorted
    by scenario_id (lex), so this is the lex-tail strength -- e.g.,
    for ``over_report``'s grid ``[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]``
    the lex-sorted scenario_id segments are ``{0p0, 12p0, 15p0, 3p0,
    6p0, 9p0}`` and the lex-tail is ``9p0``, so this returns 9.0.

    Why "last" rather than "first" or "max":

    1. ``check_dataset.gate_b_directional_signatures`` uses
       ``out[seed] = ...`` last-write-wins on its leaf selector,
       producing per-seed metrics at the lex-tail strength. The
       Sprint-4 acceptance gate test asserts byte-for-byte agreement
       between the Sprint-4 emitter and gate (b), so this helper's
       default must match gate (b)'s effective operating point.

    2. Pre-RCA, this helper returned the *first* matching entry's
       strength (0.0 for ``over_report``). That was cosmetically
       wrong (the data underneath was at strength=9.0 via the
       leaf selector's last-write-wins) but worked accidentally
       because B1 ignored the returned strength_value as a filter.
       After the B1 fix plumbs strength_value to the leaf selector,
       the cosmetic stamp becomes the actual data filter, so the
       lex-tail convention must be made explicit here.

    A future revision should retire this fallback entirely by
    making every emitter pass ``strength_value`` explicitly via the
    cube enumerator; until then this preserves byte-equality with
    gate (b) on v1.
    """
    out_field = ""
    out_value = 0.0
    found = False
    for entry in _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
    ):
        tup = entry.get("scenario_tuple", {})
        out_field = str(tup.get("strength_field", ""))
        out_value = float(tup.get("strength_value", 0.0))
        found = True
    if not found:
        return "", 0.0
    return out_field, out_value


def _load_columns_for_entry(release: FrozenRelease, entry: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve and load the shard columns for a manifest entry.

    Returns ``None`` if the shard is not on disk (partial LFS
    checkout, deleted shard, etc.). Mirrors the
    :func:`iter_paired_legs` skip-on-missing semantics so the
    emitter never raises on partial sweeps.
    """
    from attacks.impact.replay import _load_shard_columns

    path = release.resolve_shard_path(entry)
    if not path.is_file():
        return None
    return _load_shard_columns(path)


def _iter_paired_legs_with_tier(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    tier: str | None,
    null_attack: str,
    strength_value: float | None = None,
    null_strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Tier-aware re-implementation of
    :func:`attacks.impact.replay.iter_paired_legs`.

    Yields ``(seed, null_columns, attacked_columns)`` triples for
    every seed where both legs of the pair exist on disk and (when
    ``tier`` is non-None) both legs share the requested tier.
    Pairing semantics, missing-shard skip, and ascending-seed order
    match the public iterator byte-for-byte; only the tier filter
    is added.

    Returns a fully-materialized list rather than a generator
    because the per-cell aggregator already buffers every seed's
    metrics in memory; the materialization simplifies error paths.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    ``strength_value`` filters the attacked leg by scenario_tuple
    ``strength_value`` field. ``null_strength_value`` filters the
    null leg; defaults to ``0.0`` (canonical no-op strength in
    every v1 attack YAML's grid) when ``strength_value`` is supplied.

    The Phase-3 form silently collapsed multi-strength cells via
    ``setdefault`` keyed by seed alone. See the
    :func:`_select_scenarios_for_cell` docstring for the full RCA.

    Sprint-3 rationale
    ------------------
    The Phase-1 :func:`iter_paired_legs` is tier-agnostic by
    design: Sprint-1 cells span tiers (smoke gates run against
    Tier-B; Sprint-4 / Sprint-5 cells iterate Tier-A). Sprint-3's
    gate-(a) anchor reproduction requires a Tier-B-only selection
    to match ``check_dataset._select_shards(..., tier="B")``. We
    add the tier filter here rather than reaching into replay's
    module-private ``_select_scenarios``.
    """
    if strength_value is not None and null_strength_value is None:
        null_strength_value = 0.0

    null_entries = _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=null_attack,
        baseline=baseline,
        tier=tier,
        strength_value=null_strength_value,
        strength_tol=strength_tol,
    )
    attacked_entries = _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=strength_value,
        strength_tol=strength_tol,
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

    out: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for seed in sorted(set(null_by_seed) & set(attacked_by_seed)):
        null_cols = _load_columns_for_entry(release, null_by_seed[seed])
        attacked_cols = _load_columns_for_entry(release, attacked_by_seed[seed])
        if null_cols is None or attacked_cols is None:
            continue
        out.append((seed, null_cols, attacked_cols))
    return out


# ---------------------------------------------------------------------------
# Per-cell RUE
# ---------------------------------------------------------------------------


def _bootstrap_or_nan(
    samples: list[float],
    *,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> BootstrapCI:
    """Wrapper around :func:`paired_bootstrap_ci` that guards
    against a degenerate empty-sample input.

    The underlying helper already returns a nan-tuple on empty
    input, so this is just an explicit guard for readability.
    """
    return paired_bootstrap_ci(
        samples,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )


def compute_per_cell_rue(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    sched: SchedulingWindow | None = None,
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_RUE_RNG_SEED,
    strength_field: str | None = None,
    strength_value: float | None = None,
    tier: str | None = None,
) -> PerCellRUE:
    """Compute the RUE family for one cube cell.

    For ``attack == null_attack`` (the control leg), the function
    iterates the manifest's null shards directly and computes the
    three per-seed metrics ``rue_sched`` / ``rue_good`` /
    ``rue_waste``. The ``delta_rue_good_*`` fields are left at the
    dataclass default (``nan`` mean / CI, empty per-seed list)
    because the null leg's delta against itself is identically zero
    and the cell would otherwise produce a misleading
    ``delta_rue_good == 0`` bootstrap.

    For non-null attacks, the function walks
    :func:`_iter_paired_legs_with_tier` to obtain the paired honest
    reference leg, then computes both the test-leg metrics and the
    per-seed ``delta_rue_good = rue_good_null - rue_good_test``.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack, baseline
        Cube-cell coordinates.
    sched
        :class:`SchedulingWindow` carrying the per-slot Boccuzzi
        constants. Defaults to :meth:`SchedulingWindow.boccuzzi_example`
        so callers that only need the paper-anchor table do not have
        to spell it out.
    null_attack
        Reference-leg attack identifier (defaults to ``"null"``).
        Must equal ``attack`` to address the null cell.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters. Defaults are the Sprint-3 defaults
        (:data:`DEFAULT_BOOTSTRAP_N`, :data:`DEFAULT_CI_LEVEL`,
        :data:`DEFAULT_RUE_RNG_SEED`); the gate-(a) reproduction
        test overrides ``rng_seed=0`` and
        ``n_resamples=DEFAULT_BOOTSTRAP_N`` (which is already 4096).
    strength_field, strength_value
        Optional overrides; otherwise read from the manifest. Useful
        when the caller is iterating an explicit cube and already
        knows the strength.
    tier
        Optional shard-tier filter (e.g. ``"B"``). When set, only
        scenarios whose top-level ``tier`` field equals this value
        are considered for both legs. ``None`` (the default)
        reproduces the original tier-agnostic behavior. Required to
        match ``check_dataset.gate_a_boccuzzi_rue``'s Tier-B
        selection when reproducing the gate-(a) anchor.

    Returns
    -------
    PerCellRUE
        With ``n_seeds`` reflecting the number of seeds actually
        loaded from disk. Empty cells (no matching shards on disk)
        return a record with ``n_seeds == 0``, ``nan`` means / CIs,
        and empty per-seed lists.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()
    params: RUEParams = sched.to_rue_params()

    if strength_field is None or strength_value is None:
        looked_up = _strength_for_cell(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            tier=tier,
        )
        if strength_field is None:
            strength_field = looked_up[0]
        if strength_value is None:
            strength_value = looked_up[1]

    seeds: list[int] = []
    sched_per_seed: list[float] = []
    good_per_seed: list[float] = []
    waste_per_seed: list[float] = []
    delta_per_seed: list[float] = []

    if attack == null_attack:
        # Null cell: no pairing, walk the matching shards directly.
        # Emission order matches ascending seed so the bootstrap is
        # bit-stable across runs.
        #
        # The null leg's strength filter is 0.0 (the only grid value
        # in configs/attacks/null.yaml). Passing the attack's
        # strength_value here would silently empty the cell; the
        # null leg has no notion of strength so we lock the filter
        # to the canonical value.
        entries = _select_scenarios_for_cell(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            tier=tier,
            strength_value=0.0,
        )
        entries_by_seed: dict[int, dict[str, Any]] = {}
        for entry in entries:
            seed = entry.get("scenario_tuple", {}).get("seed")
            if seed is None:
                continue
            # Defensive: if a seed appears twice for the same cell
            # (different traffic/mobility -- the strength axis is
            # already disambiguated by the filter above), prefer the
            # manifest's stable-sorted-first entry. Manifests are
            # written sorted by scenario_id so this is deterministic.
            entries_by_seed.setdefault(int(seed), entry)

        for seed in sorted(entries_by_seed):
            entry = entries_by_seed[seed]
            columns = _load_columns_for_entry(release, entry)
            if columns is None:
                continue
            seeds.append(seed)
            sched_v = float(rue_sched(columns, params))
            good_v = float(rue_good(columns, params))
            waste_v = sched_v - good_v
            sched_per_seed.append(sched_v)
            good_per_seed.append(good_v)
            waste_per_seed.append(waste_v)
        # delta_per_seed intentionally left empty: the null leg is
        # its own reference, so the paired difference is degenerate.
    else:
        # Non-null cell: pair with the tier-aware iterator so each
        # seed has both legs at once. delta_rue_good is then well
        # defined.
        #
        # Sprint 7-RCA-B1: pass strength_value explicitly so the
        # attacked leg is filtered to the requested strength point.
        # null_strength_value defaults to 0.0 inside the iterator.
        for seed, null_cols, atk_cols in _iter_paired_legs_with_tier(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            tier=tier,
            null_attack=null_attack,
            strength_value=float(strength_value) if strength_value is not None else None,
        ):
            seeds.append(seed)
            sched_v = float(rue_sched(atk_cols, params))
            good_v = float(rue_good(atk_cols, params))
            waste_v = sched_v - good_v
            null_good = float(rue_good(null_cols, params))
            delta_v = null_good - good_v
            sched_per_seed.append(sched_v)
            good_per_seed.append(good_v)
            waste_per_seed.append(waste_v)
            delta_per_seed.append(delta_v)

    sched_ci = _bootstrap_or_nan(
        sched_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    good_ci = _bootstrap_or_nan(
        good_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    waste_ci = _bootstrap_or_nan(
        waste_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    if attack == null_attack or not delta_per_seed:
        delta_ci = BootstrapCI(
            mean=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            n_resamples=n_resamples,
            ci_level=ci_level,
        )
    else:
        delta_ci = _bootstrap_or_nan(
            delta_per_seed,
            n_resamples=n_resamples,
            ci_level=ci_level,
            rng_seed=rng_seed,
        )

    return PerCellRUE(
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_field=str(strength_field or ""),
        strength_value=float(strength_value if strength_value is not None else 0.0),
        n_seeds=len(seeds),
        seeds=seeds,
        rue_sched_mean=float(sched_ci.mean),
        rue_sched_ci_lower=float(sched_ci.lower),
        rue_sched_ci_upper=float(sched_ci.upper),
        rue_sched_per_seed=sched_per_seed,
        rue_good_mean=float(good_ci.mean),
        rue_good_ci_lower=float(good_ci.lower),
        rue_good_ci_upper=float(good_ci.upper),
        rue_good_per_seed=good_per_seed,
        rue_waste_mean=float(waste_ci.mean),
        rue_waste_ci_lower=float(waste_ci.lower),
        rue_waste_ci_upper=float(waste_ci.upper),
        rue_waste_per_seed=waste_per_seed,
        delta_rue_good_mean=float(delta_ci.mean),
        delta_rue_good_ci_lower=float(delta_ci.lower),
        delta_rue_good_ci_upper=float(delta_ci.upper),
        delta_rue_good_per_seed=delta_per_seed,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


# ---------------------------------------------------------------------------
# Sprint 10 -- multi-UE selective RUE (urban_canyon_multiue_mimo)
# ---------------------------------------------------------------------------


_SELECTIVE_NO_OP_STRENGTH: float = 0.0
"""Sprint 10 -- canonical no-op strength for the selective multi-UE
RUE null-reference path.

The selective multi-UE block (Sprint 9.5 Phase B and Phase C) does not
materialize a separate null-attack shard set on
``urban_canyon_multiue_mimo``: the per-attack ``strength=0`` grid point
serves as the per-UE no-op anchor (this is the same convention the
``no_op_strength_anchor`` flat-cell verdict class attests on the
spatial-attack strength axis). The selective RUE path uses this
constant to look up the paired null reference per ``(target_ue_id,
seed)`` so ``delta_rue_good`` is well defined on the MIMO channel.
"""


def compute_per_cell_rue_selective_multiue(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    allocator: str,
    strength_field: str,
    strength_value: float,
    sched: SchedulingWindow | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_RUE_RNG_SEED,
    tier: str | None = "A",
    no_op_strength_value: float = _SELECTIVE_NO_OP_STRENGTH,
) -> PerCellRUE:
    """Compute the RUE family for one selective-attacker multi-UE cell.

    Sprint 10 fix for the ``urban_canyon_multiue_mimo`` RUE coverage
    gap. The pre-Sprint-10 :func:`compute_per_cell_rue` path emits
    ``n_seeds=0`` and ``nan`` means for every MIMO cell because two
    invariants it assumed are not true on the selective per-UE
    surface introduced in Sprint 9.5 Phase B/C:

    1. *No null shards on the MIMO channel.* The selective block
       elides per-UE null shards and re-uses the lockstep
       ``urban_canyon_multiue`` null leg as its semantic reference.
       Pairing on ``channel == "urban_canyon_multiue_mimo"`` therefore
       finds zero null entries, so the pre-Sprint-10 iterator returns
       an empty seed set.
    2. *Multiple shards per (channel, attack, baseline, allocator,
       strength, seed).* The selective block materializes one shard
       per ``selective_target_ue_id`` (4 UEs in the v1 sweep), and
       the pre-Sprint-10 ``setdefault(seed, ...)`` collapse keeps only
       the lex-first one -- silently throwing away three of the four
       per-UE RUE values.

    This helper threads both:

    * The null leg is the same attack at ``no_op_strength_value``
      (default 0.0, the ``no_op_strength_anchor`` convention from
      :mod:`attacks.impact.flat_cell_diagnostic`). Pairing is done
      per ``(target_ue_id, seed)`` so the delta is computed against
      the exact UE that was targeted on the attacked leg.
    * Per-seed aggregation is the arithmetic mean of the per-UE
      ``rue_sched`` / ``rue_good`` / ``rue_waste`` values across the
      four ``selective_target_ue_id`` shards for that seed. The
      provenance hint ``selective_aggregation =
      "mean_over_target_ue_id"`` is stamped onto the returned record
      so a downstream consumer can tell the per-UE-aggregated rows
      apart from the single-UE / lockstep rows.

    Edge cases handled:

    * If the attacked-leg strength equals ``no_op_strength_value``,
      every per-seed delta is identically zero (the attacked leg is
      its own null reference). We still emit a record so the table
      shape stays stable and the row can serve as the calibration
      anchor; the per-cell record is byte-identical between the
      ``rue_sched`` / ``rue_good`` columns in the two legs.
    * If a seed is present on some target_ue_id shards but not all
      four, that seed contributes one per-UE value to the mean
      (graceful degradation). The ``n_seeds`` reported is the count
      of seeds with at least one paired (attacked, null) UE pair.
    * If a target_ue_id is present on the attacked leg but absent on
      the null leg (or vice versa), that UE is silently skipped for
      that seed; the seed still contributes from its remaining UEs.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack, baseline, allocator
        Cube-cell coordinates. ``allocator`` is required because the
        multi-UE block stamps it (PF vs round-robin); the
        single-UE/lockstep entry point :func:`compute_per_cell_rue`
        omits this axis.
    strength_field, strength_value
        Cube-cell strength coordinate. Unlike the single-UE entry
        point, both are required: the caller has already resolved the
        sweep coordinate via the cube enumerator.
    sched
        :class:`SchedulingWindow`; defaults to Boccuzzi example.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters.
    tier
        Tier filter. Defaults to ``"A"`` because every selective
        multi-UE shard in v1 is Tier-A by sweep convention.
    no_op_strength_value
        Strength value to use as the per-UE null reference. Defaults
        to :data:`_SELECTIVE_NO_OP_STRENGTH` (0.0), the canonical
        no-op anchor every selective attack YAML uses.

    Returns
    -------
    PerCellRUE
        With ``allocator`` and ``selective_aggregation`` populated.
        Empty cells (no matching shards on disk for any UE / seed)
        return a record with ``n_seeds == 0`` and ``nan`` means.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()
    params: RUEParams = sched.to_rue_params()

    # Discover the set of target_ue_ids present in the attacked leg
    # of this cell. We do not hardcode ``range(4)`` because a future
    # release might run a different num_ues sweep on the same channel;
    # walking the manifest keeps the helper sweep-agnostic.
    attacked_entries_all = _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=float(strength_value),
        allocator=allocator,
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

    # Per-(seed, ue) RUE buckets. We aggregate over ue at the seed
    # level (mean) before bootstrapping over seeds, so the bootstrap
    # CI is a per-seed CI on the ue-averaged metric.
    seed_to_sched: dict[int, list[float]] = {}
    seed_to_good: dict[int, list[float]] = {}
    seed_to_waste: dict[int, list[float]] = {}
    seed_to_null_good: dict[int, list[float]] = {}

    for ue_id in sorted(target_ue_ids):
        pairs = _iter_paired_legs_with_tier_selective(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            allocator=allocator,
            target_ue_id=ue_id,
            tier=tier,
            attacked_strength_value=float(strength_value),
            null_strength_value=float(no_op_strength_value),
        )
        for seed, null_cols, atk_cols in pairs:
            sched_v = float(rue_sched(atk_cols, params))
            good_v = float(rue_good(atk_cols, params))
            waste_v = sched_v - good_v
            null_good_v = float(rue_good(null_cols, params))
            seed_to_sched.setdefault(seed, []).append(sched_v)
            seed_to_good.setdefault(seed, []).append(good_v)
            seed_to_waste.setdefault(seed, []).append(waste_v)
            seed_to_null_good.setdefault(seed, []).append(null_good_v)

    # Aggregate per seed -- arithmetic mean across whichever
    # target_ue_id shards were present for that seed.
    seeds: list[int] = sorted(seed_to_sched)
    sched_per_seed: list[float] = [sum(seed_to_sched[s]) / len(seed_to_sched[s]) for s in seeds]
    good_per_seed: list[float] = [sum(seed_to_good[s]) / len(seed_to_good[s]) for s in seeds]
    waste_per_seed: list[float] = [sum(seed_to_waste[s]) / len(seed_to_waste[s]) for s in seeds]
    delta_per_seed: list[float] = [
        (sum(seed_to_null_good[s]) / len(seed_to_null_good[s]))
        - (sum(seed_to_good[s]) / len(seed_to_good[s]))
        for s in seeds
    ]

    sched_ci = _bootstrap_or_nan(
        sched_per_seed, n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed
    )
    good_ci = _bootstrap_or_nan(
        good_per_seed, n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed
    )
    waste_ci = _bootstrap_or_nan(
        waste_per_seed, n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed
    )
    delta_ci = _bootstrap_or_nan(
        delta_per_seed, n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed
    )

    return PerCellRUE(
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_field=str(strength_field),
        strength_value=float(strength_value),
        n_seeds=len(seeds),
        seeds=seeds,
        rue_sched_mean=float(sched_ci.mean),
        rue_sched_ci_lower=float(sched_ci.lower),
        rue_sched_ci_upper=float(sched_ci.upper),
        rue_sched_per_seed=sched_per_seed,
        rue_good_mean=float(good_ci.mean),
        rue_good_ci_lower=float(good_ci.lower),
        rue_good_ci_upper=float(good_ci.upper),
        rue_good_per_seed=good_per_seed,
        rue_waste_mean=float(waste_ci.mean),
        rue_waste_ci_lower=float(waste_ci.lower),
        rue_waste_ci_upper=float(waste_ci.upper),
        rue_waste_per_seed=waste_per_seed,
        delta_rue_good_mean=float(delta_ci.mean),
        delta_rue_good_ci_lower=float(delta_ci.lower),
        delta_rue_good_ci_upper=float(delta_ci.upper),
        delta_rue_good_per_seed=delta_per_seed,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
        allocator=str(allocator),
        selective_aggregation="mean_over_target_ue_id",
    )


def _iter_paired_legs_with_tier_selective(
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
    strength_tol: float = 1e-9,
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Selective per-UE paired iterator for the MIMO RUE path.

    Selects ``(channel, attack, baseline, allocator, target_ue_id)``
    on both legs; the attacked leg filters on the requested strength
    value, the null leg filters on ``null_strength_value`` (the per-UE
    no-op anchor, default 0.0). Returns one ``(seed, null_cols,
    attacked_cols)`` triple per seed where both legs are present on
    disk. The selective per-UE convention pairs each attacked shard
    with the strength=0 reference of the same target_ue_id, which is
    the byte-equal no-op pairing convention attested in the
    ``no_op_strength_anchor`` flat-cell verdict.

    The ``strength_tol`` is shared with the single-UE iterator; the
    1e-9 default is sufficient because the v1 strength grids are all
    integer-valued at the YAML layer (the float() conversion is for
    schema uniformity).
    """
    null_entries = _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=float(null_strength_value),
        strength_tol=strength_tol,
        allocator=allocator,
        selective_target_ue_id=int(target_ue_id),
    )
    attacked_entries = _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=float(attacked_strength_value),
        strength_tol=strength_tol,
        allocator=allocator,
        selective_target_ue_id=int(target_ue_id),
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

    out: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for seed in sorted(set(null_by_seed) & set(attacked_by_seed)):
        null_cols = _load_columns_for_entry(release, null_by_seed[seed])
        attacked_cols = _load_columns_for_entry(release, attacked_by_seed[seed])
        if null_cols is None or attacked_cols is None:
            continue
        out.append((seed, null_cols, attacked_cols))
    return out


def _enumerate_selective_multiue_axes(
    release: FrozenRelease,
    *,
    tier: str | None = "A",
) -> list[tuple[str, str, str, str, str, float]]:
    """Return ``(channel, attack, baseline, allocator, strength_field,
    strength_value)`` tuples for the Sprint-9.5 selective multi-UE cube.

    Walks the manifest once. A scenario joins the selective cube iff
    its tuple has ``num_ues > 1`` AND ``selective_target_ue_id`` is
    set (not None). Sorted lexicographically so the emit order is
    reproducible.

    The strength grid includes the no-op anchor (``strength_value =
    0.0``) so the calibration row is available alongside the attacked
    strengths. Callers can filter that row out if they only want the
    attacked-strength rows.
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
        alloc = tup.get("allocator")
        if alloc is None:
            continue
        key: tuple[str, str, str, str, str, float] = (
            str(tup.get("channel", "")),
            str(tup.get("attack", "")),
            str(tup.get("baseline", "")),
            str(alloc),
            str(tup.get("strength_field", "")),
            float(tup.get("strength_value", 0.0)),
        )
        seen.add(key)
    return sorted(seen)


# ---------------------------------------------------------------------------
# Directional double-difference
# ---------------------------------------------------------------------------


def _per_seed_rue_waste(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    params: RUEParams,
    tier: str | None = None,
    strength_value: float | None = None,
    null_strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> dict[int, float]:
    """Return ``{seed: rue_waste}`` for the cell, keyed by seed.

    Walks the manifest directly (no pairing). Used by the directional
    contrast so the four cells (null+attacked across two baselines)
    can be intersected on shared seeds before differencing. The
    optional ``tier`` filter lets the directional emitter scope to
    Tier-B (matching gate (b)'s tier convention).

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    The Phase-3 form of this helper did NOT filter by
    ``strength_value`` and relied on a "last-write-wins picks the
    strongest shard" docstring claim. That claim was false:
    manifests are sorted by ``scenario_id`` (lexicographic), not by
    numeric strength. For the ``over_report`` grid
    ``[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]``, the lexicographic order is
    ``{0p0, 12p0, 15p0, 3p0, 6p0, 9p0}`` -- so last-write-wins
    picked ``strength=9.0``, not ``strength=15.0``. Every directional
    contrast in v1's ``rue_table.json`` (and the v1 ``three_way_separation.json``)
    therefore reported a "9 dB-strength" measurement under a
    "stamped with every strength in the grid" label.

    The fix is to pass ``strength_value`` explicitly from the caller
    (the directional emitter's strength enumeration). When supplied,
    only shards matching that strength point are loaded; the
    seed-keyed dict then has at most one entry per seed (assuming
    the v1 invariant that a given ``(channel, attack, baseline,
    strength, seed)`` tuple is unique up to traffic/mobility).

    Default ``None`` preserves Phase-3 behavior so the smoke gates'
    null-leg loading (which only sees one strength anyway) still
    works unchanged.

    Note on multi-traffic/multi-mobility coverage
    ---------------------------------------------
    A given ``(channel, attack, baseline, strength_value, seed)``
    cell may still match multiple shards via the ``traffic`` /
    ``mobility`` axes in the v1 sweep. Last-write-wins on the seed
    key picks the alphabetically-last (traffic, mobility) combination,
    which is deterministic; the per-cell metric is therefore one
    representative observation per seed rather than an aggregate
    across (traffic, mobility). This is intentionally identical to
    the Phase-3 behavior on the traffic/mobility axes so the
    smoke-gate anchors do not drift; the impact module's headline
    measurements are taken on a fixed (traffic, mobility) point.
    Aggregation across traffic/mobility is a future-work axis.
    """
    out: dict[int, float] = {}
    for entry in _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=(null_strength_value if attack == _NULL_ATTACK else strength_value),
        strength_tol=strength_tol,
    ):
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        columns = _load_columns_for_entry(release, entry)
        if columns is None:
            continue
        out[int(seed)] = float(rue_waste(columns, params))
    return out


def compute_directional_contrast(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    sched: SchedulingWindow | None = None,
    olla_baseline: str = "olla",
    salad_baseline: str = "salad",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_RUE_DIRECTIONAL_RNG_SEED,
    strength_field: str | None = None,
    strength_value: float | None = None,
    tier: str | None = None,
) -> DirectionalContrast:
    """Compute the directional double-difference CI for one cell.

    Pairs four cells across two baselines on shared seeds::

        olla_null      -- (channel, null_attack, olla_baseline)
        olla_attacked  -- (channel, attack,      olla_baseline)
        salad_null     -- (channel, null_attack, salad_baseline)
        salad_attacked -- (channel, attack,      salad_baseline)

    For each seed in the intersection of all four cells, computes::

        delta_attack_olla(seed)  = waste_olla_attacked(seed)
                                 - waste_olla_null(seed)
        delta_attack_salad(seed) = waste_salad_attacked(seed)
                                 - waste_salad_null(seed)
        dd(seed)                 = delta_attack_olla(seed)
                                 - delta_attack_salad(seed)

    Then runs a percentile bootstrap on each of the three per-seed
    vectors. The double-difference CI is the headline contrast paper
    Sec. VI gate (b) calls out.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack
        Cell coordinates. ``attack`` must be a non-null operator;
        the null reference is consumed via ``null_attack``.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    olla_baseline, salad_baseline
        Baseline identifiers for the two arms of the contrast.
    null_attack
        Control-leg attack name. Defaults to ``"null"``.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters. Default ``rng_seed`` is
        :data:`DEFAULT_RUE_DIRECTIONAL_RNG_SEED` so the directional
        bootstrap stream is independent from the per-cell tables.
    strength_field, strength_value
        Optional overrides; otherwise read from the
        ``(channel, attack, olla_baseline)`` manifest entry.
    tier
        Optional shard-tier filter (e.g. ``"B"``). Propagated to
        every cell-selection call so the directional contrast
        respects tier scoping.

    Returns
    -------
    DirectionalContrast
        With ``n_seeds`` reflecting the size of the intersection.
        Empty intersections (no shared seeds across all four cells)
        return a record with ``n_seeds == 0``, ``nan`` means / CIs,
        and empty per-seed lists.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()
    params: RUEParams = sched.to_rue_params()

    if attack == null_attack:
        raise ValueError(
            f"compute_directional_contrast requires a non-null attack name; "
            f"got attack={attack!r}, null_attack={null_attack!r}"
        )

    if strength_field is None or strength_value is None:
        looked_up = _strength_for_cell(
            release,
            channel=channel,
            attack=attack,
            baseline=olla_baseline,
            tier=tier,
        )
        if strength_field is None:
            strength_field = looked_up[0]
        if strength_value is None:
            strength_value = looked_up[1]

    # Sprint 7-RCA-B1: pass strength_value to every _per_seed_rue_waste
    # call so the four cells are pinned to the same strength point.
    # Null legs always use strength=0.0 (the canonical no-op grid value).
    strength_for_attacked = float(strength_value) if strength_value is not None else None
    olla_null = _per_seed_rue_waste(
        release,
        channel=channel,
        attack=null_attack,
        baseline=olla_baseline,
        params=params,
        tier=tier,
        null_strength_value=0.0,
    )
    olla_atk = _per_seed_rue_waste(
        release,
        channel=channel,
        attack=attack,
        baseline=olla_baseline,
        params=params,
        tier=tier,
        strength_value=strength_for_attacked,
    )
    salad_null = _per_seed_rue_waste(
        release,
        channel=channel,
        attack=null_attack,
        baseline=salad_baseline,
        params=params,
        tier=tier,
        null_strength_value=0.0,
    )
    salad_atk = _per_seed_rue_waste(
        release,
        channel=channel,
        attack=attack,
        baseline=salad_baseline,
        params=params,
        tier=tier,
        strength_value=strength_for_attacked,
    )

    common_seeds = sorted(set(olla_null) & set(olla_atk) & set(salad_null) & set(salad_atk))
    seeds: list[int] = list(common_seeds)
    delta_olla: list[float] = [olla_atk[s] - olla_null[s] for s in seeds]
    delta_salad: list[float] = [salad_atk[s] - salad_null[s] for s in seeds]
    dd: list[float] = [delta_olla[i] - delta_salad[i] for i in range(len(seeds))]

    olla_ci = _bootstrap_or_nan(
        delta_olla,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    salad_ci = _bootstrap_or_nan(
        delta_salad,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    dd_ci = _bootstrap_or_nan(
        dd,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )

    return DirectionalContrast(
        channel=channel,
        attack=attack,
        strength_field=str(strength_field or ""),
        strength_value=float(strength_value if strength_value is not None else 0.0),
        olla_baseline=olla_baseline,
        salad_baseline=salad_baseline,
        n_seeds=len(seeds),
        seeds=seeds,
        delta_attack_olla_per_seed=delta_olla,
        delta_attack_olla_mean=float(olla_ci.mean),
        delta_attack_olla_ci_lower=float(olla_ci.lower),
        delta_attack_olla_ci_upper=float(olla_ci.upper),
        delta_attack_salad_per_seed=delta_salad,
        delta_attack_salad_mean=float(salad_ci.mean),
        delta_attack_salad_ci_lower=float(salad_ci.lower),
        delta_attack_salad_ci_upper=float(salad_ci.upper),
        double_difference_per_seed=dd,
        double_difference_mean=float(dd_ci.mean),
        double_difference_ci_lower=float(dd_ci.lower),
        double_difference_ci_upper=float(dd_ci.upper),
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


# ---------------------------------------------------------------------------
# Cube enumeration
# ---------------------------------------------------------------------------


def _enumerate_per_cell_axes(
    release: FrozenRelease,
    *,
    tier: str | None = None,
) -> list[tuple[str, str, str, str, float]]:
    """Return one ``(channel, attack, baseline, strength_field,
    strength_value)`` tuple per non-errored cube cell on the manifest.

    Includes the null control leg as its own cell (so the rue_table
    can carry the null absolute values that gate (a) anchors at).
    Errored shards (``error != None``) are excluded; when ``tier``
    is non-None, scenarios on a different tier are also excluded.

    Sorted lexicographically so the emitted table's row order is
    reproducible across runs.

    Sprint 10 -- selective scenarios skipped
    -----------------------------------------
    Scenarios with ``selective_target_ue_id != None`` are skipped at
    this enumerator because they have an extra axis (target UE) that
    this 5-tuple cannot represent. They are picked up by
    :func:`_enumerate_selective_multiue_axes` and emitted via
    :func:`compute_per_cell_rue_selective_multiue` so the
    ``urban_canyon_multiue_mimo`` channel reports complete RUE rather
    than the pre-Sprint-10 NaN bug (which arose from this enumerator
    consuming the same coordinates but failing to find a null leg on
    the MIMO channel).
    """
    seen: set[tuple[str, str, str, str, float]] = set()
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("selective_target_ue_id") is not None:
            continue
        key: tuple[str, str, str, str, float] = (
            str(tup.get("channel", "")),
            str(tup.get("attack", "")),
            str(tup.get("baseline", "")),
            str(tup.get("strength_field", "")),
            float(tup.get("strength_value", 0.0)),
        )
        seen.add(key)
    return sorted(seen)


def _enumerate_directional_axes(
    release: FrozenRelease,
    *,
    olla_baseline: str,
    salad_baseline: str,
    null_attack: str,
    tier: str | None = None,
) -> list[tuple[str, str, str, float]]:
    """Return one ``(channel, attack, strength_field, strength_value)``
    per directional contrast that the manifest can support.

    A contrast is supportable iff the manifest contains at least one
    scenario in each of the four cells (null x attacked across the
    two baselines). We do not check the seed intersection here --
    the directional emitter handles empty intersections gracefully
    by returning ``n_seeds == 0`` -- but we do skip cells where one
    of the four baseline + attack tuples is entirely absent, since
    those are not even candidates. When ``tier`` is non-None, the
    candidate-set check is restricted to that tier.
    """
    by_attack: dict[tuple[str, str], dict[tuple[str, float], set[str]]] = {}
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        attack = str(tup.get("attack", ""))
        if attack == null_attack:
            continue
        channel = str(tup.get("channel", ""))
        baseline = str(tup.get("baseline", ""))
        if baseline not in (olla_baseline, salad_baseline):
            continue
        strength = (
            str(tup.get("strength_field", "")),
            float(tup.get("strength_value", 0.0)),
        )
        key = (channel, attack)
        bucket = by_attack.setdefault(key, {})
        bucket.setdefault(strength, set()).add(baseline)

    # Cross-check: each (channel, attack, strength) must have BOTH
    # baselines present on the attacked side AND a corresponding null
    # cell for both baselines. We check the null side by re-walking.
    null_present: dict[tuple[str, str], set[str]] = {}
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if str(tup.get("attack", "")) != null_attack:
            continue
        channel = str(tup.get("channel", ""))
        baseline = str(tup.get("baseline", ""))
        if baseline not in (olla_baseline, salad_baseline):
            continue
        null_present.setdefault((channel, null_attack), set()).add(baseline)

    out: list[tuple[str, str, str, float]] = []
    for (channel, attack), strength_map in by_attack.items():
        nulls = null_present.get((channel, null_attack), set())
        if olla_baseline not in nulls or salad_baseline not in nulls:
            continue
        for strength, baselines in strength_map.items():
            if olla_baseline not in baselines or salad_baseline not in baselines:
                continue
            out.append((channel, attack, strength[0], strength[1]))
    return sorted(out)


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


def _per_cell_to_jsonable(cell: PerCellRUE) -> dict[str, Any]:
    """Convert a :class:`PerCellRUE` to a JSON-safe dict.

    ``asdict`` already produces a serializable dict because every
    field is a Python scalar or list of scalars. The emitter writes
    with ``allow_nan=True`` (the json default) so the nan-placeholder
    convention used for "no measurement" round-trips.
    """
    return asdict(cell)


def _directional_to_jsonable(contrast: DirectionalContrast) -> dict[str, Any]:
    return asdict(contrast)


def _summary_to_jsonable(summary: RUETableSummary) -> dict[str, Any]:
    return {
        "schema_version": summary.schema_version,
        "release": {
            "manifest_sha256": summary.release_manifest_sha256,
            "short_sha": summary.release_short_sha,
            "sweep_name": summary.release_sweep_name,
            "schema_version": summary.release_schema_version,
            "n_scenarios": summary.release_n_scenarios,
            "frozen_at": summary.release_frozen_at,
        },
        "bootstrap": {
            "n_resamples": int(summary.bootstrap_n_resamples),
            "ci_level": float(summary.bootstrap_ci_level),
            "rng_seed_per_cell": int(summary.bootstrap_rng_seed_per_cell),
            "rng_seed_directional": int(summary.bootstrap_rng_seed_directional),
        },
        "scheduling_window": dict(summary.scheduling_window),
        "tier": summary.tier,
        "per_cell": [_per_cell_to_jsonable(c) for c in summary.per_cell],
        "directional": [_directional_to_jsonable(d) for d in summary.directional],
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


def emit_rue_table(
    release: FrozenRelease,
    *,
    output_dir: Path,
    sched: SchedulingWindow | None = None,
    olla_baseline: str = "olla",
    salad_baseline: str = "salad",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed_per_cell: int = DEFAULT_RUE_RNG_SEED,
    rng_seed_directional: int = DEFAULT_RUE_DIRECTIONAL_RNG_SEED,
    tier: str | None = None,
) -> dict[str, Path]:
    """Walk the release once and emit ``<output_dir>/rq1/rue_table.json``.

    The emitted JSON carries every per-cell RUE record (including the
    null control leg) and every directional double-difference for
    which the manifest supplies all four cells. A sibling
    ``index.json`` records the SHA-256 of the rue_table file plus the
    release identity so a downstream consumer (Sprint 6 paper-figure
    pipeline, Sprint 7 Phase-4 gate runner) can pin against a stable
    digest without re-reading the table.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    output_dir
        Destination root. The function creates ``<output_dir>/rq1/``
        and writes ``rue_table.json`` plus ``index.json`` there.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    olla_baseline, salad_baseline, null_attack
        Identifier overrides for the directional contrast and the
        null-leg pairing.
    n_resamples, ci_level, rng_seed_per_cell, rng_seed_directional
        Bootstrap parameters. The per-cell and directional streams
        are seeded independently (see
        :data:`DEFAULT_RUE_RNG_SEED` and
        :data:`DEFAULT_RUE_DIRECTIONAL_RNG_SEED`).
    tier
        Optional shard-tier scope (e.g. ``"B"``). When set, both the
        cube enumeration and every cell-level computation are
        restricted to scenarios of this tier. Required to match the
        Phase-3 ``check_dataset.gate_a_boccuzzi_rue`` Tier-B
        selection when reproducing the gate-(a) anchor on the real
        v1 release.

    Returns
    -------
    dict[str, Path]
        ``{"rue_table": <path>, "index": <path>}`` so the caller can
        present the emitted files without re-walking the directory.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()

    out_root = Path(output_dir).resolve()
    table_dir = out_root / "rq1"
    table_dir.mkdir(parents=True, exist_ok=True)

    per_cell_axes = _enumerate_per_cell_axes(release, tier=tier)
    per_cell: list[PerCellRUE] = []
    for channel, attack, baseline, strength_field, strength_value in per_cell_axes:
        per_cell.append(
            compute_per_cell_rue(
                release,
                channel=channel,
                attack=attack,
                baseline=baseline,
                sched=sched,
                null_attack=null_attack,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed=rng_seed_per_cell,
                strength_field=strength_field,
                strength_value=strength_value,
                tier=tier,
            )
        )

    # Sprint 10 fix: append per-(allocator, target-UE-aggregated) rows
    # for the selective multi-UE cube (today this is just
    # ``urban_canyon_multiue_mimo``, but the enumerator walks the
    # manifest so any future selective MIMO channel slots are picked
    # up automatically). The pre-Sprint-10 emitter walked the same
    # cells through :func:`compute_per_cell_rue`, which silently
    # produced ``n_seeds=0`` NaN rows because the MIMO channel has no
    # null shards and the seed-deduplication threw away three of four
    # per-UE values. See :func:`compute_per_cell_rue_selective_multiue`
    # for the per-UE aggregation contract.
    #
    # The tier filter mirrors the selective block's Tier-A locality;
    # if the caller passed ``tier=None`` (the v1 release-emit default
    # the workstation runner uses) we still walk Tier-A for selective
    # rows because the selective block does not exist outside Tier-A.
    selective_tier = tier if tier is not None else "A"
    selective_axes = _enumerate_selective_multiue_axes(release, tier=selective_tier)
    for (
        sel_channel,
        sel_attack,
        sel_baseline,
        sel_allocator,
        sel_strength_field,
        sel_strength_value,
    ) in selective_axes:
        per_cell.append(
            compute_per_cell_rue_selective_multiue(
                release,
                channel=sel_channel,
                attack=sel_attack,
                baseline=sel_baseline,
                allocator=sel_allocator,
                strength_field=sel_strength_field,
                strength_value=sel_strength_value,
                sched=sched,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed=rng_seed_per_cell,
                tier=selective_tier,
            )
        )

    directional_axes = _enumerate_directional_axes(
        release,
        olla_baseline=olla_baseline,
        salad_baseline=salad_baseline,
        null_attack=null_attack,
        tier=tier,
    )
    directional: list[DirectionalContrast] = []
    for channel, attack, strength_field, strength_value in directional_axes:
        directional.append(
            compute_directional_contrast(
                release,
                channel=channel,
                attack=attack,
                sched=sched,
                olla_baseline=olla_baseline,
                salad_baseline=salad_baseline,
                null_attack=null_attack,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed=rng_seed_directional,
                strength_field=strength_field,
                strength_value=strength_value,
                tier=tier,
            )
        )

    summary = RUETableSummary(
        schema_version=_TABLE_SCHEMA_VERSION,
        release_manifest_sha256=release.manifest_sha256,
        release_short_sha=release.short_sha,
        release_sweep_name=release.sweep_name,
        release_schema_version=release.schema_version,
        release_n_scenarios=release.n_scenarios,
        release_frozen_at=release.frozen_at,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed_per_cell=int(rng_seed_per_cell),
        bootstrap_rng_seed_directional=int(rng_seed_directional),
        scheduling_window={
            "tdd_dl_slots": int(sched.tdd_dl_slots),
            "tdd_total_slots": int(sched.tdd_total_slots),
            "eta_BW": float(sched.eta_BW),
            "eta_CP": float(sched.eta_CP),
            "num_prb_max": int(sched.num_prb_max),
            "num_sym": int(sched.num_sym),
        },
        per_cell=per_cell,
        directional=directional,
        tier=tier,
    )

    table_path = table_dir / "rue_table.json"
    table_path.write_text(
        json.dumps(_summary_to_jsonable(summary), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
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
            "rng_seed_per_cell": int(rng_seed_per_cell),
            "rng_seed_directional": int(rng_seed_directional),
        },
        "tier": tier,
        "files": [
            {
                "filename": "rue_table.json",
                "sha256": _sha256_of_file(table_path),
                "n_per_cell": len(per_cell),
                "n_directional": len(directional),
            }
        ],
    }
    index_path = table_dir / "index.json"
    index_path.write_text(
        json.dumps(index_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    return {"rue_table": table_path, "index": index_path}
