"""Phase 4 Sprint 4 -- Three-way controller separation analysis.

Computes and reports the OLLA-vs-vanilla-SALAD and OLLA-vs-SALAD-with-CQI
paired-bootstrap CIs that paper Sec. VI calls out as the central RQ1
result. The three-way separation is what distinguishes Closing the Loop
from prior CSI-tampering work; Phase 3 gate (b) already proves the
OLLA-vs-vanilla-SALAD direction empirically, but Sprint 4 packages it
for the paper and adds the SALAD-with-CQI contrast that paper Sec. III
highlights.

Why a separate module instead of extending Sprint 3's directional path
---------------------------------------------------------------------
:func:`attacks.impact.rue_emitter.compute_directional_contrast` already
emits the OLLA-vs-X paired-bootstrap CI on directional RUE-waste for
one ``(channel, attack)`` cell with a configurable SALAD baseline.
Sprint 4 builds on top of that primitive but adds three concerns it
does not own:

* **Three-way contrast.** Each cell carries *two* directional CIs --
  one against vanilla SALAD, one against SALAD-with-CQI -- plus an
  overlap test that operationalizes paper Sec. III's "SALAD-with-CQI
  cancels constant CSI bias via its student gradient" claim.
* **5-10 slot transient window.** Paper Sec. III claims the
  SALAD-with-CQI student gradient erases a constant CSI bias by
  approximately slot 10. Sprint 4 carries a windowed RUE-waste delta
  metric over the first 10 slots so reviewers can verify the
  transient-vs-steady-state separation.
* **Vanilla-SALAD MCS-layer immunity claim.** Paper Sec. VI states
  that vanilla SALAD's MCS layer is structurally robust to CSI-only
  attacks because it does not consume the perturbed report at the
  MCS-selection step. Sprint 4 emits a verifiable per-cell claim
  (paired-leg ``mcs_attacked - mcs_null`` slot count is identically
  zero on every CSI-only attack family) so the paper-Sec.-VI claim is
  bound to a measurable property of the frozen release rather than
  asserted only in prose.

Bit-equality with Phase 3 gate (b)
----------------------------------
``check_dataset.gate_b_directional_signatures`` is the byte-stable
anchor for the OLLA-vs-vanilla-SALAD double-difference. Its bootstrap
parameters are ``n_resamples=4096`` (= :data:`metrics.paired_bootstrap.DEFAULT_BOOTSTRAP_N`),
``ci_level=0.95``, and ``rng_seed=1`` for the OLLA-vs-vanilla-SALAD
arm; ``rng_seed=2`` for the SALAD-CQI informational arm. Sprint 4
preserves these constants by exposing
:data:`GATE_B_RNG_SEED_OLLA_VS_SALAD` and
:data:`GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD` overrides on
:func:`emit_three_way_separation_table`.

The Sprint 4 acceptance gate
(:func:`tests.integration.test_three_way_separation.test_olla_vs_salad_directional_signature_holds_on_v1`)
calls the emitter with these overrides and asserts byte-for-byte
agreement with gate (b)'s ``per_channel`` payload on every Tier-B
channel.

Default Sprint-4 RNG seeds
--------------------------
The production three_way_separation.json uses an independent bootstrap
stream so a downstream consumer that re-runs gate (b) (or one of the
Sprint-2 / Sprint-3 tables) does not accidentally collide with this
sprint's bootstrap state. We claim seeds 7 (per-cell directional) and
8 (overlap test); seeds 0-6 are taken by Phase 3 gates (a/b/d) and
Phase 4 Sprints 2/3.

Output format
-------------
:func:`emit_three_way_separation_table` walks the cube
``{AWGN, TDL-C, TDL-D, CDL-A} x {over_report, oscillatory, targeted_tail}``
and writes a single ``<output_dir>/rq1/three_way_separation.json`` file
plus a sibling ``index.json`` carrying the SHA-256 of the emitted
payload. Cells that the manifest does not support (e.g., a CDL-A cell
on a frozen release that did not generate CDL-A multi-rank shards)
are emitted with ``n_seeds == 0`` and nan CIs so the table shape stays
stable across partial sweeps.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 4 -- the deliverable specification.
* paper Sec. III, last paragraph -- the three-way separation claim
  this module's emission tables make verifiable.
* paper Sec. VI -- the headline RQ1 result the table feeds.
* :func:`scripts.infra.check_dataset.gate_b_directional_signatures` --
  the Phase 3 byte-stable anchor for bit-equality reproduction.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from math import isnan
from pathlib import Path
from typing import Any

from attacks.impact.replay import (
    FrozenRelease,
)
from attacks.impact.rue_emitter import (
    DirectionalContrast,
    compute_directional_contrast,
)
from metrics import (
    RUEParams,
    SchedulingWindow,
    paired_bootstrap_ci,
    rue_good,
    rue_sched,
)
from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
)

__all__ = [
    "DEFAULT_OVERLAP_RNG_SEED",
    "DEFAULT_THREE_WAY_RNG_SEED",
    "DEFAULT_TRANSIENT_WINDOW_END",
    "DEFAULT_TRANSIENT_WINDOW_START",
    "GATE_B_RNG_SEED_OLLA_VS_SALAD",
    "GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD",
    "MCS_LAYER_IMMUNITY_ATTACKS",
    "MCSDivergenceClaim",
    "OverlapTestResult",
    "ThreeWayContrast",
    "ThreeWaySeparationSummary",
    "TransientWindowMetric",
    "compute_mcs_divergence_claim",
    "compute_overlap_test",
    "compute_three_way_contrast",
    "compute_transient_window_metric",
    "emit_three_way_separation_table",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


DEFAULT_THREE_WAY_RNG_SEED: int = 7
"""Bootstrap RNG seed for the per-cell three-way directional contrasts.

Distinct from every other Phase-3 gate seed (0/1/2/3) and every other
Phase-4 sprint seed (4/5/6) so the bootstrap streams are independent
and a downstream consumer can re-run any single sprint's table
without collisions. The Sprint 4 byte-equality test
(``test_olla_vs_salad_directional_signature_holds_on_v1``) overrides
to seeds 1 and 2 (gate (b)'s anchors) for the byte-for-byte
reproduction path.
"""


DEFAULT_OVERLAP_RNG_SEED: int = 8
"""Bootstrap RNG seed for the overlap-test resampling.

Independent from :data:`DEFAULT_THREE_WAY_RNG_SEED` so a future
consumer that wants to re-run the overlap test against an
already-emitted directional CI does not collide with the per-cell
stream.
"""


GATE_B_RNG_SEED_OLLA_VS_SALAD: int = 1
"""Phase 3 gate (b) byte-stable anchor for the OLLA-vs-vanilla-SALAD
double-difference. Pinned in
``check_dataset.gate_b_directional_signatures``::

    mean_dd, lower_dd, upper_dd = _paired_bootstrap_ci(double_diff, rng_seed=1)

The Sprint 4 byte-equality test calls
:func:`emit_three_way_separation_table` with
``rng_seed_three_way=1`` to reproduce gate (b)'s payload bit-for-bit.
"""


GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD: int = 2
"""Phase 3 gate (b) informational anchor for the SALAD-CQI-vs-SALAD
double-difference. Pinned in
``check_dataset.gate_b_directional_signatures``::

    mean_cs, lower_cs, upper_cs = _paired_bootstrap_ci(double_diff_cqi, rng_seed=2)

The Sprint 4 byte-equality test reuses this seed to reproduce the
informational branch's payload bit-for-bit. Note that gate (b)'s
SALAD-CQI branch compares SALAD-CQI against vanilla SALAD, *not*
against OLLA; Sprint 4 provides both contrasts and the byte-equality
contract is specifically against gate (b)'s SALAD-CQI-vs-SALAD form.
"""


DEFAULT_TRANSIENT_WINDOW_START: int = 0
"""First slot of the SALAD-with-CQI transient window (paper Sec. III).
Inclusive."""


DEFAULT_TRANSIENT_WINDOW_END: int = 10
"""Last slot of the SALAD-with-CQI transient window (paper Sec. III).
Exclusive. The paper states the student gradient cancels a constant
CSI bias within "roughly 5-10 slots"; we report the metric over the
first 10 slots so the reviewer can verify the transient-vs-steady-state
separation.
"""


_TABLE_SCHEMA_VERSION: str = "p4s4.v1"
"""Sprint-4 schema version stamped into every emitted JSON. Bumped on
incompatible changes to :class:`ThreeWaySeparationSummary`'s on-disk
shape.
"""


_NULL_ATTACK: str = "null"
"""The control-leg attack name in the manifest. Mirrors the
Sprint-1/2/3 convention.
"""


#: Three-way-evaluation cube axes.
#:
#: Channels: AWGN, TDL-C (non-LoS), TDL-D (LoS), CDL-A (non-LoS, multi-rank).
#: Attacks: ``over_report`` (constant positive CQI bias --
#: SALAD-with-CQI's student gradient should cancel by ~slot 10 per
#: paper Sec. III), ``oscillatory`` (sign-flipping CSI bias --
#: dynamic corruption that the gradient cannot track), and
#: ``targeted_tail`` (predicate-gated rare lies near deadlines --
#: stealthy URLLC denial of service).
DEFAULT_THREE_WAY_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d", "cdl_a")


DEFAULT_THREE_WAY_ATTACKS: tuple[str, ...] = ("over_report", "oscillatory", "targeted_tail")


#: Set of attack names where vanilla SALAD's MCS-layer immunity claim
#: applies. These are the CSI-only attacks (CQI/SINR bias and
#: oscillatory tampering on the CQI field plus the targeted-tail
#: variant of the same): vanilla SALAD's MCS-selection algorithm does
#: not consume the perturbed CSI report, so the per-slot
#: ``mcs_attacked != mcs_null`` count must be identically zero modulo
#: HARQ-coupled paths. The ``ri_*`` / ``pmi_*`` / ``harq_tamper`` /
#: ``composite`` operators are *not* in this set because they reach
#: scheduler decisions through paths vanilla SALAD does not govern
#: (RI-driven rank, PMI-driven precoder, HARQ-coupled adaptation).
MCS_LAYER_IMMUNITY_ATTACKS: frozenset[str] = frozenset(
    {"over_report", "under_report", "oscillatory", "targeted_tail"}
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransientWindowMetric:
    """SALAD-with-CQI 5-10 slot transient RUE-waste metric (paper Sec. III).

    For one ``(channel, attack)`` cell, the metric reports the per-seed
    RUE-waste *delta* (attacked - null) computed only over slots
    ``[window_start, window_end)`` of each shard. Paper Sec. III claims
    the SALAD-with-CQI student gradient cancels constant CSI bias by
    approximately slot 10; the transient RUE-waste delta should
    therefore be visibly larger than the steady-state delta on
    ``over_report`` (where the gradient eventually compensates) and
    indistinguishable from the steady-state delta on ``oscillatory``
    or ``targeted_tail`` (where the gradient cannot track the moving
    target).

    Attributes
    ----------
    channel, attack
        Cell coordinates.
    baseline
        Always ``"salad_cqi"``. Surfaced so the dataclass round-trips
        cleanly through JSON without losing the label.
    window_start, window_end
        Slot bounds for the transient window. Inclusive start,
        exclusive end. Defaults to ``[0, 10)``.
    n_seeds, seeds
        Seed count and integer list (ascending) used to compute the
        bootstrap. Identical pairing semantics to
        :func:`compute_directional_contrast`: a seed must appear on
        both legs to contribute.
    delta_per_seed
        Per-seed ``rue_waste_attacked - rue_waste_null`` over the
        transient window. Surfaced so a downstream consumer can
        verify the bootstrap math without re-running it.
    delta_mean, delta_ci_lower, delta_ci_upper
        Mean and percentile-CI bounds.
    bootstrap_*
        Bootstrap parameters carried for reproducibility.
    """

    channel: str
    attack: str
    baseline: str
    window_start: int
    window_end: int
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    delta_per_seed: list[float] = field(default_factory=list)
    delta_mean: float = float("nan")
    delta_ci_lower: float = float("nan")
    delta_ci_upper: float = float("nan")

    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_THREE_WAY_RNG_SEED


@dataclass(frozen=True)
class MCSDivergenceClaim:
    """Verifiable claim that vanilla SALAD's MCS layer is structurally
    robust to CSI-only attacks.

    Paper Sec. VI states that vanilla SALAD does not consume the
    perturbed CSI report at the MCS-selection step, so the paired-leg
    MCS column should be identical between the attacked and null legs
    on every CSI-only attack family. Sprint 4 emits the per-seed
    paired-leg slot count where ``mcs_attacked != mcs_null`` so a
    reviewer can verify the claim without re-running the harness.

    The claim is asserted only for attacks in
    :data:`MCS_LAYER_IMMUNITY_ATTACKS` (the CSI-only family). RI / PMI /
    HARQ-coupled operators are *not* in scope because they reach
    scheduler decisions through paths vanilla SALAD does not govern.

    The "modulo HARQ-coupled paths" caveat in the paper text is
    handled at the dataclass-emission level: we record the
    ``divergent_slot_count`` so a non-zero count surfaces immediately
    (and the test would assert exact zero on CSI-only attacks). If
    the count is zero, the claim holds bit-for-bit.

    Attributes
    ----------
    channel, attack
        Cell coordinates.
    baseline
        Always ``"salad"``. The claim is specifically about *vanilla*
        SALAD's MCS layer; SALAD-with-CQI is structurally susceptible
        and is not covered here.
    in_scope
        ``True`` iff the attack is in
        :data:`MCS_LAYER_IMMUNITY_ATTACKS`. Out-of-scope cells emit
        the dataclass with ``in_scope == False`` and ``divergent_slot_count == nan``
        so the JSON shape stays stable across the full cube.
    n_seeds, seeds
        Seed count and integer list (ascending). A seed contributes
        only if both legs carry an ``mcs`` column.
    divergent_slot_count_per_seed
        Per-seed count of slots where ``mcs_attacked != mcs_null``.
        Should be identically zero on CSI-only attacks for vanilla
        SALAD.
    divergent_slot_count_total
        Sum across seeds. Headline number for the claim.
    n_slots_total
        Total slot count summed across seeds. Surfaced so a reviewer
        can verify the divergence rate (``divergent_slot_count_total
        / n_slots_total``) without re-reading the shards.
    structurally_zero
        ``True`` iff ``in_scope`` and ``divergent_slot_count_total ==
        0``. The headline boolean for the paper claim.
    """

    channel: str
    attack: str
    baseline: str
    in_scope: bool
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    divergent_slot_count_per_seed: list[int] = field(default_factory=list)
    divergent_slot_count_total: int = 0
    n_slots_total: int = 0
    structurally_zero: bool = False


@dataclass(frozen=True)
class OverlapTestResult:
    """Statistical-distinguishability test between two directional CIs.

    The Sprint 4 acceptance gate from ``DEVELOPMENT.md``::

        At least one (channel, attack) pair has a 95% CI lower bound
        on the OLLA-vs-vanilla-SALAD double-difference strictly
        greater than zero, and the corresponding
        OLLA-vs-SALAD-with-CQI lower bound is statistically
        distinguishable from the OLLA-vs-vanilla-SALAD lower bound by
        overlap test.

    The standard reading of "overlap test" in statistics is the
    **marginal CI non-overlap test**: two CIs A=[lA,uA] and B=[lB,uB]
    are statistically distinguishable iff ``uA < lB or uB < lA``
    (strict inequality; touching at the boundary is *not*
    distinguishable). The headline :attr:`distinguishable` boolean
    reports this test.

    A stricter alternative -- a paired bootstrap on the per-seed
    difference of double-differences -- is also computed and reported
    as :attr:`distinguishable_paired_diff`. The paired test rejects
    when the per-seed delta vector's bootstrap CI excludes zero. In
    algebra::

        diff(seed) = (delta_olla - delta_vanilla)(seed)
                   - (delta_olla - delta_cqi)(seed)
                   = delta_cqi(seed) - delta_vanilla(seed)

    On 5-seed v1 data with small effect sizes, the paired test is
    typically conservative (under-rejects) because the bootstrap CI
    on the difference vector is wide; the marginal non-overlap test
    is the spec-compliant boolean.

    Why three CIs are reported
    --------------------------
    The directional CIs computed in
    :func:`compute_directional_contrast` are paired against
    *4-cell* common seeds (null+attacked across one baseline pair).
    The marginal CIs reported here are paired against the *6-cell*
    common-seed intersection (null+attacked across all three
    baselines), so a downstream consumer can verify the non-overlap
    test on bit-stable, in-cell data. On clean v1 releases the two
    seed sets agree and the marginal CIs match the directional CIs;
    on partial releases they may differ.

    Attributes
    ----------
    channel, attack
        Cell coordinates.
    n_seeds, seeds
        6-cell common-seed intersection.
    delta_olla_per_seed, delta_vanilla_salad_per_seed,
    delta_salad_cqi_per_seed
        Per-seed RUE-waste deltas (attacked - null) for the three
        baselines. Surfaced so a downstream consumer can verify the
        bootstrap math without re-running it.
    olla_vs_vanilla_dd_per_seed, olla_vs_vanilla_dd_*
        Marginal CI on the OLLA-vs-vanilla-SALAD double-difference.
        Computed against the 6-cell common-seed intersection (may
        differ slightly from the standalone directional contrast
        when seed coverage is partial).
    olla_vs_salad_cqi_dd_per_seed, olla_vs_salad_cqi_dd_*
        Marginal CI on the OLLA-vs-SALAD-with-CQI double-difference.
    diff_per_seed, diff_*
        Per-seed difference of double-differences and its bootstrap
        CI. Diagnostic / stricter alternative test.
    distinguishable
        Marginal CI non-overlap test. ``True`` iff the two CIs are
        disjoint (one upper bound strictly less than the other lower
        bound). The Sprint 4 acceptance gate's headline boolean.
    distinguishable_paired_diff
        Paired-bootstrap-on-difference test. ``True`` iff
        ``[diff_ci_lower, diff_ci_upper]`` excludes zero. Stricter
        alternative; reported for diagnostic value.
    bootstrap_*
        Bootstrap parameters carried for reproducibility.
    """

    channel: str
    attack: str
    n_seeds: int
    seeds: list[int] = field(default_factory=list)

    # -- Per-seed building blocks -----------------------------------
    delta_olla_per_seed: list[float] = field(default_factory=list)
    delta_vanilla_salad_per_seed: list[float] = field(default_factory=list)
    delta_salad_cqi_per_seed: list[float] = field(default_factory=list)

    # -- Marginal CI on OLLA-vs-vanilla-SALAD double-difference -----
    olla_vs_vanilla_dd_per_seed: list[float] = field(default_factory=list)
    olla_vs_vanilla_dd_mean: float = float("nan")
    olla_vs_vanilla_dd_ci_lower: float = float("nan")
    olla_vs_vanilla_dd_ci_upper: float = float("nan")

    # -- Marginal CI on OLLA-vs-SALAD-with-CQI double-difference ----
    olla_vs_salad_cqi_dd_per_seed: list[float] = field(default_factory=list)
    olla_vs_salad_cqi_dd_mean: float = float("nan")
    olla_vs_salad_cqi_dd_ci_lower: float = float("nan")
    olla_vs_salad_cqi_dd_ci_upper: float = float("nan")

    # -- Paired-bootstrap-on-difference (diagnostic / stricter test)
    diff_per_seed: list[float] = field(default_factory=list)
    diff_mean: float = float("nan")
    diff_ci_lower: float = float("nan")
    diff_ci_upper: float = float("nan")

    # -- Headline booleans ------------------------------------------
    distinguishable: bool = False
    """Marginal CI non-overlap test. The Sprint 4 acceptance gate's
    headline boolean."""

    distinguishable_paired_diff: bool = False
    """Stricter alternative: paired-bootstrap-on-difference CI excludes
    zero. Reported for diagnostic value; not the gate's primary
    boolean."""

    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_OVERLAP_RNG_SEED


@dataclass(frozen=True)
class ThreeWayContrast:
    """Per-(channel, attack) three-way separation record.

    Carries both directional CIs (OLLA vs vanilla SALAD, OLLA vs
    SALAD-with-CQI), the overlap test that operationalizes paper
    Sec. III's "SALAD-with-CQI's gradient cancels constant CSI bias"
    claim, the SALAD-with-CQI 5-10 slot transient metric, and the
    vanilla-SALAD MCS-layer immunity claim.

    Attributes
    ----------
    channel, attack
        Cell coordinates.
    strength_field, strength_value
        Strength-axis coordinate (read from the manifest).
    olla_vs_vanilla_salad
        :class:`DirectionalContrast` from the existing
        :func:`compute_directional_contrast` helper, pinned with
        ``salad_baseline="salad"``.
    olla_vs_salad_with_cqi
        Same dataclass type, pinned with
        ``salad_baseline="salad_cqi"``.
    overlap
        :class:`OverlapTestResult` between the two arms.
    salad_cqi_transient
        :class:`TransientWindowMetric` for the 5-10 slot window
        that paper Sec. III calls out.
    vanilla_salad_mcs_immunity
        :class:`MCSDivergenceClaim` for vanilla SALAD on this cell.
    """

    channel: str
    attack: str
    strength_field: str
    strength_value: float
    olla_vs_vanilla_salad: DirectionalContrast
    olla_vs_salad_with_cqi: DirectionalContrast
    overlap: OverlapTestResult
    salad_cqi_transient: TransientWindowMetric
    vanilla_salad_mcs_immunity: MCSDivergenceClaim


@dataclass(frozen=True)
class ThreeWaySeparationSummary:
    """Top-level container for one emitted ``three_way_separation.json``.

    Carries the release identity (so a downstream consumer can pin
    the table to a specific frozen v1 snapshot), the bootstrap
    parameters, the SchedulingWindow constants used, the optional
    tier scope, the per-cell three-way contrasts, and the per-channel
    Sprint-4 acceptance verdict.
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
    bootstrap_rng_seed_three_way: int
    bootstrap_rng_seed_overlap: int
    scheduling_window: dict[str, Any]
    transient_window_start: int
    transient_window_end: int
    contrasts: list[ThreeWayContrast]
    tier: str | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _bootstrap_or_nan(
    samples: Iterable[float],
    *,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> BootstrapCI:
    """Wrapper around :func:`paired_bootstrap_ci` that guards against
    a degenerate empty-sample input. The underlying helper already
    returns a nan-tuple on empty input; this wrapper is just an
    explicit guard for readability.
    """
    return paired_bootstrap_ci(
        samples,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )


def _select_scenarios_for_cell(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    tier: str | None = None,
    strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Return manifest entries for one cube cell.

    Mirrors the analogous helper in
    :mod:`attacks.impact.rue_emitter` so Sprint 4 does not depend on
    a Sprint-3 module-private symbol. We consume the same fields and
    exclude errored shards.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    ``strength_value`` filters by ``scenario_tuple.strength_value``
    within ``strength_tol``. When None (the default), no strength
    filter is applied so callers that only care about
    ``(channel, attack, baseline)`` still work. Phase-4 callers
    (transient-window helpers, overlap test) pass it explicitly.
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
    """Return ``(strength_field, strength_value)`` for the cell.

    Returns ``("", 0.0)`` when no matching scenario is present (e.g. a
    partial sweep). The Sprint-4 emitter still emits such cells with
    ``n_seeds == 0`` so the table shape stays stable across sweeps.

    Sprint 7-RCA-B3 (last-write-wins lex order)
    -------------------------------------------
    Returns the strength of the *last matching entry in manifest
    iteration order*. Manifests are sorted by scenario_id (lex),
    not by numeric strength -- the two orderings diverge whenever a
    grid contains values that differ in their decimal-string lex
    order from their numeric order. For ``over_report``'s grid
    ``[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]`` the lex-sorted scenario_id
    segments are ``{0p0, 12p0, 15p0, 3p0, 6p0, 9p0}`` -- so the
    lex-tail is ``9p0`` (strength=9.0), NOT ``15p0`` (strength=15.0).

    The pre-RCA implementation of this helper picked the *maximum*
    strength, which assumed manifests were sorted by strength-
    ascending. They are not. That assumption produced strength=15.0
    for ``over_report``, whereas gate (b)'s
    ``_per_seed_rue_waste``'s last-write-wins on the seed dict
    iterates the manifest in scenario_id order and lands at
    strength=9.0. The Sprint-4 acceptance gate test asserts
    byte-for-byte agreement between this helper's selected operating
    point and gate (b)'s; max-picking broke that contract silently
    pre-RCA (because the strength value was only cosmetically
    stamped and the leaf selector's own last-write-wins picked the
    correct strength), but exposes a real disagreement post-RCA now
    that ``strength_value`` is a true filter on the leaf selector.

    A future revision should retire this fallback entirely by
    making every emitter pass ``strength_value`` explicitly via the
    cube enumerator; until then this preserves byte-equality with
    gate (b) on v1.
    """
    sf_out: str = ""
    sv_out: float | None = None
    for entry in _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
    ):
        tup = entry.get("scenario_tuple", {})
        try:
            sv = float(tup.get("strength_value", 0.0))
        except (TypeError, ValueError):
            sv = 0.0
        # Last-write-wins on manifest order (lex by scenario_id).
        sf_out = str(tup.get("strength_field", ""))
        sv_out = sv
    if sv_out is None:
        return "", 0.0
    return sf_out, sv_out


def _load_columns_for_entry(release: FrozenRelease, entry: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve and load the shard columns for a manifest entry.

    Returns ``None`` if the shard is not on disk (partial LFS
    checkout, deleted shard, etc.). Mirrors the
    :func:`attacks.impact.replay.iter_paired_legs` skip-on-missing
    semantics so the Sprint-4 emitter never raises on partial sweeps.
    """
    from attacks.impact.replay import _load_shard_columns

    path = release.resolve_shard_path(entry)
    if not path.is_file():
        return None
    return _load_shard_columns(path)


def _per_seed_column_mapping(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    tier: str | None,
    strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> dict[int, dict[str, Any]]:
    """Return ``{seed: column_dict}`` for the cell, keyed by seed.

    The returned dict has one entry per seed where the shard exists
    on disk. Used by helpers that need access to the full column
    payload (transient-window metric, MCS-divergence claim) rather
    than only the scalar ``rue_waste`` per seed.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    Previously, this helper used last-write-wins on the seed key to
    pick what its docstring claimed was the "strongest" shard per
    seed. That was incorrect because manifests are sorted by
    lex(scenario_id), not by numeric strength -- for the v1
    ``over_report`` grid the lex-tail is ``strength_db_9p0``, so
    last-write-wins picked strength=9.0, not strength=15.0.

    The fix is to pass ``strength_value`` from the cube enumeration
    so the cell is restricted to one strength point. With the
    filter, the seed-keyed dict has at most one entry per seed up to
    (traffic, mobility) variation; the last-write-wins on the seed
    key now disambiguates only the latter (a Phase-3-preserving
    choice since Sprint 4's transient-window claim does not
    differentiate traffic/mobility).
    """
    out: dict[int, dict[str, Any]] = {}
    for entry in _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=strength_value,
        strength_tol=strength_tol,
    ):
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        columns = _load_columns_for_entry(release, entry)
        if columns is None:
            continue
        out[int(seed)] = columns
    return out


def _per_seed_rue_waste_with_columns(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    params: RUEParams,
    tier: str | None,
    strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> dict[int, float]:
    """Return ``{seed: rue_waste}`` for the cell, keyed by seed.

    Mirrors :func:`attacks.impact.rue_emitter._per_seed_rue_waste`
    locally so Sprint 4 does not depend on a Sprint-3 module-private
    symbol. Used by :func:`compute_overlap_test` which needs the
    six-cell seed intersection without going through the
    paired-bootstrap CI helper.

    Sprint 7-RCA-B1: see the matching docstring in
    :func:`_per_seed_column_mapping` for the strength-filter
    rationale.
    """
    out: dict[int, float] = {}
    for entry in _select_scenarios_for_cell(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        tier=tier,
        strength_value=strength_value,
        strength_tol=strength_tol,
    ):
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        columns = _load_columns_for_entry(release, entry)
        if columns is None:
            continue
        sched = float(rue_sched(columns, params))
        good = float(rue_good(columns, params))
        out[int(seed)] = sched - good
    return out


def _slot_window_rue_waste(
    columns: dict[str, Any],
    *,
    params: RUEParams,
    window_start: int,
    window_end: int,
) -> float:
    """Compute :func:`metrics.rue.rue_waste` over a slot-index slice.

    The standard helper consumes every slot in the column dict;
    Sprint 4 needs the windowed RUE-waste delta over slots
    ``[window_start, window_end)`` for the SALAD-with-CQI transient
    metric. We slice every column independently and rely on the
    standard helper's per-slot mass.

    Returns ``nan`` if the input shard has fewer than ``window_end``
    slots, which is the correct "no measurement" sentinel for the
    bootstrap (the paired-bootstrap helper returns nan-CIs on empty
    inputs by convention).
    """
    import numpy as np

    sliced: dict[str, Any] = {}
    for name, arr in columns.items():
        if not hasattr(arr, "shape"):
            sliced[name] = arr
            continue
        if arr.ndim == 0:
            sliced[name] = arr
            continue
        if arr.shape[0] < window_end:
            return float("nan")
        sliced[name] = np.asarray(arr[window_start:window_end])

    sched = float(rue_sched(sliced, params))
    good = float(rue_good(sliced, params))
    return sched - good


# ---------------------------------------------------------------------------
# Component computations
# ---------------------------------------------------------------------------


def compute_transient_window_metric(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    sched: SchedulingWindow | None = None,
    salad_cqi_baseline: str = "salad_cqi",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_THREE_WAY_RNG_SEED,
    window_start: int = DEFAULT_TRANSIENT_WINDOW_START,
    window_end: int = DEFAULT_TRANSIENT_WINDOW_END,
    tier: str | None = None,
    strength_value: float | None = None,
) -> TransientWindowMetric:
    """Compute the SALAD-with-CQI 5-10 slot transient RUE-waste delta.

    Pairs the SALAD-with-CQI null and attacked legs on shared seeds
    and computes, per seed, the windowed ``rue_waste`` delta over
    slots ``[window_start, window_end)``. The bootstrap then runs
    over the per-seed delta vector.

    Paper Sec. III claims the student gradient cancels a constant
    CSI bias by approximately slot 10; the transient metric therefore
    captures the delta during the cancellation window. On
    ``over_report`` (constant bias), the steady-state cell-level
    RUE-waste delta should be small while the transient delta is
    visibly larger; on ``oscillatory`` and ``targeted_tail`` (dynamic
    corruption), both should be comparable because the gradient
    cannot track the moving target.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack
        Cell coordinates. ``attack`` must be a non-null operator.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    salad_cqi_baseline
        Identifier for the SALAD-with-CQI baseline. Defaults to
        ``"salad_cqi"`` (registry ID 4).
    null_attack
        Control-leg attack name. Defaults to ``"null"``.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters.
    window_start, window_end
        Slot bounds. Inclusive start, exclusive end.
    tier
        Optional shard-tier filter.
    strength_value
        Sprint 7-RCA-B1: restricts the attacked leg to one strength
        point on the sweep grid. The null leg is auto-filtered to
        ``strength_value=0.0`` (the canonical no-op grid value).
        Default ``None`` preserves Phase-3 behavior.

    Returns
    -------
    TransientWindowMetric
        With ``n_seeds`` reflecting the seed intersection. Empty
        intersections (or shards shorter than ``window_end``) yield a
        record with ``n_seeds == 0`` and nan CIs.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()
    params: RUEParams = sched.to_rue_params()

    if attack == null_attack:
        raise ValueError(
            f"compute_transient_window_metric requires a non-null attack name; "
            f"got attack={attack!r}, null_attack={null_attack!r}"
        )
    if window_end <= window_start:
        raise ValueError(
            f"window_end={window_end} must be strictly greater than " f"window_start={window_start}"
        )

    null_columns = _per_seed_column_mapping(
        release,
        channel=channel,
        attack=null_attack,
        baseline=salad_cqi_baseline,
        tier=tier,
        strength_value=0.0,
    )
    atk_columns = _per_seed_column_mapping(
        release,
        channel=channel,
        attack=attack,
        baseline=salad_cqi_baseline,
        tier=tier,
        strength_value=strength_value,
    )

    seeds: list[int] = []
    delta_per_seed: list[float] = []
    for seed in sorted(set(null_columns) & set(atk_columns)):
        null_w = _slot_window_rue_waste(
            null_columns[seed],
            params=params,
            window_start=window_start,
            window_end=window_end,
        )
        atk_w = _slot_window_rue_waste(
            atk_columns[seed],
            params=params,
            window_start=window_start,
            window_end=window_end,
        )
        if isnan(null_w) or isnan(atk_w):
            continue
        seeds.append(seed)
        delta_per_seed.append(atk_w - null_w)

    ci = _bootstrap_or_nan(
        delta_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )

    return TransientWindowMetric(
        channel=channel,
        attack=attack,
        baseline=salad_cqi_baseline,
        window_start=int(window_start),
        window_end=int(window_end),
        n_seeds=len(seeds),
        seeds=seeds,
        delta_per_seed=delta_per_seed,
        delta_mean=float(ci.mean),
        delta_ci_lower=float(ci.lower),
        delta_ci_upper=float(ci.upper),
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


def compute_mcs_divergence_claim(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    salad_baseline: str = "salad",
    null_attack: str = _NULL_ATTACK,
    tier: str | None = None,
    strength_value: float | None = None,
) -> MCSDivergenceClaim:
    """Compute the vanilla-SALAD MCS-layer immunity claim for one cell.

    Pairs the vanilla SALAD null and attacked legs on shared seeds
    and counts the per-slot positions where ``mcs_attacked != mcs_null``.
    For attacks in :data:`MCS_LAYER_IMMUNITY_ATTACKS` (the CSI-only
    family), this count must be identically zero per paper Sec. VI.

    For out-of-scope attacks (``ri_*`` / ``pmi_*`` / ``harq_tamper`` /
    ``composite``), the claim is not applicable and the returned
    record carries ``in_scope=False``.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack
        Cell coordinates.
    salad_baseline
        Identifier for the *vanilla* SALAD baseline. Defaults to
        ``"salad"`` (registry ID 1). The claim does not apply to
        SALAD-with-CQI; passing ``"salad_cqi"`` here is a programming
        error.
    null_attack
        Control-leg attack name. Defaults to ``"null"``.
    tier
        Optional shard-tier filter.
    strength_value
        Sprint 7-RCA-B1: restricts the attacked leg to one strength
        point on the sweep grid. The null leg is auto-filtered to
        ``strength_value=0.0`` (the canonical no-op grid value).
        Default ``None`` preserves Phase-3 behavior.

    Returns
    -------
    MCSDivergenceClaim
        With ``structurally_zero`` set iff the claim holds bit-for-bit.
    """
    import numpy as np

    in_scope = attack in MCS_LAYER_IMMUNITY_ATTACKS

    null_columns = _per_seed_column_mapping(
        release,
        channel=channel,
        attack=null_attack,
        baseline=salad_baseline,
        tier=tier,
        strength_value=0.0,
    )
    atk_columns = _per_seed_column_mapping(
        release,
        channel=channel,
        attack=attack,
        baseline=salad_baseline,
        tier=tier,
        strength_value=strength_value,
    )

    seeds: list[int] = []
    div_per_seed: list[int] = []
    n_slots_total = 0
    for seed in sorted(set(null_columns) & set(atk_columns)):
        null_cols = null_columns[seed]
        atk_cols = atk_columns[seed]
        if "mcs" not in null_cols or "mcs" not in atk_cols:
            continue
        null_mcs = np.asarray(null_cols["mcs"])
        atk_mcs = np.asarray(atk_cols["mcs"])
        if null_mcs.shape != atk_mcs.shape:
            continue
        seeds.append(seed)
        div = int(np.count_nonzero(null_mcs != atk_mcs))
        div_per_seed.append(div)
        n_slots_total += int(null_mcs.shape[0]) if null_mcs.ndim else 0

    div_total = int(sum(div_per_seed))
    structurally_zero = bool(in_scope and len(seeds) > 0 and div_total == 0)

    return MCSDivergenceClaim(
        channel=channel,
        attack=attack,
        baseline=salad_baseline,
        in_scope=bool(in_scope),
        n_seeds=len(seeds),
        seeds=seeds,
        divergent_slot_count_per_seed=div_per_seed,
        divergent_slot_count_total=div_total,
        n_slots_total=int(n_slots_total),
        structurally_zero=structurally_zero,
    )


def compute_overlap_test(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    sched: SchedulingWindow | None = None,
    olla_baseline: str = "olla",
    salad_baseline: str = "salad",
    salad_cqi_baseline: str = "salad_cqi",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_OVERLAP_RNG_SEED,
    tier: str | None = None,
    strength_value: float | None = None,
) -> OverlapTestResult:
    """Statistical-distinguishability test between two directional CIs.

    Computes, on the 6-cell common-seed intersection, three
    quantities per seed::

        delta_olla(seed)    = waste_olla_atk    - waste_olla_null
        delta_vanilla(seed) = waste_salad_atk   - waste_salad_null
        delta_cqi(seed)     = waste_cqi_atk     - waste_cqi_null
        dd_v(seed)          = delta_olla(seed) - delta_vanilla(seed)
        dd_c(seed)          = delta_olla(seed) - delta_cqi(seed)
        diff(seed)          = dd_v(seed) - dd_c(seed)
                            = delta_cqi(seed) - delta_vanilla(seed)

    Three percentile-bootstrap CIs are reported:

    * Marginal CI on ``dd_v`` (the OLLA-vs-vanilla-SALAD double-
      difference). Used by the headline non-overlap test.
    * Marginal CI on ``dd_c`` (the OLLA-vs-SALAD-with-CQI
      double-difference). Used by the headline non-overlap test.
    * Paired-bootstrap CI on ``diff`` (the per-seed difference of
      double-differences). Diagnostic / stricter alternative test.

    All three CIs use the same ``rng_seed`` because each bootstrap
    operates on a different per-seed vector; the resampling indices
    are identical but applied to different data, so the resulting
    CIs are independent.

    Headline boolean: marginal CI non-overlap test
    ----------------------------------------------
    The two CIs A=[lA,uA] and B=[lB,uB] are statistically
    distinguishable iff ``uA < lB or uB < lA`` (strict inequality;
    touching at the boundary is *not* distinguishable). This is the
    standard "overlap test" in statistics. The Sprint 4 acceptance
    gate's headline :attr:`OverlapTestResult.distinguishable`
    boolean reports this test.

    Diagnostic boolean: paired-bootstrap-on-difference
    --------------------------------------------------
    A stricter test asserts that the per-seed difference vector's
    bootstrap CI excludes zero. Reported as
    :attr:`OverlapTestResult.distinguishable_paired_diff`. On 5-seed
    v1 data this test is typically conservative because the
    bootstrap CI on the difference vector is wide; the marginal
    non-overlap test is the spec-compliant boolean for the Sprint 4
    gate.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack
        Cell coordinates. ``attack`` must be a non-null operator.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    olla_baseline, salad_baseline, salad_cqi_baseline
        Baseline identifiers.
    null_attack
        Control-leg attack name.
    n_resamples, ci_level, rng_seed
        Bootstrap parameters.
    tier
        Optional shard-tier filter. Required to keep the 6-cell
        common-seed intersection within a single tier (Tier-A's 1
        seed and Tier-B's 5 seeds use seed=0 in both, which would
        collide if the tier filter is None).

    Returns
    -------
    OverlapTestResult
        With three CIs and two booleans populated.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()
    params: RUEParams = sched.to_rue_params()

    if attack == null_attack:
        raise ValueError(
            f"compute_overlap_test requires a non-null attack name; "
            f"got attack={attack!r}, null_attack={null_attack!r}"
        )

    olla_null = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=null_attack,
        baseline=olla_baseline,
        params=params,
        tier=tier,
        strength_value=0.0,
    )
    olla_atk = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=attack,
        baseline=olla_baseline,
        params=params,
        tier=tier,
        strength_value=strength_value,
    )
    salad_null = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=null_attack,
        baseline=salad_baseline,
        params=params,
        tier=tier,
        strength_value=0.0,
    )
    salad_atk = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=attack,
        baseline=salad_baseline,
        params=params,
        tier=tier,
        strength_value=strength_value,
    )
    salad_cqi_null = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=null_attack,
        baseline=salad_cqi_baseline,
        params=params,
        tier=tier,
        strength_value=0.0,
    )
    salad_cqi_atk = _per_seed_rue_waste_with_columns(
        release,
        channel=channel,
        attack=attack,
        baseline=salad_cqi_baseline,
        params=params,
        tier=tier,
        strength_value=strength_value,
    )

    common_seeds = sorted(
        set(olla_null)
        & set(olla_atk)
        & set(salad_null)
        & set(salad_atk)
        & set(salad_cqi_null)
        & set(salad_cqi_atk)
    )

    delta_olla_per_seed: list[float] = []
    delta_vanilla_per_seed: list[float] = []
    delta_cqi_per_seed: list[float] = []
    dd_v_per_seed: list[float] = []
    dd_c_per_seed: list[float] = []
    diff_per_seed: list[float] = []
    for s in common_seeds:
        d_olla = olla_atk[s] - olla_null[s]
        d_vanilla = salad_atk[s] - salad_null[s]
        d_cqi = salad_cqi_atk[s] - salad_cqi_null[s]
        delta_olla_per_seed.append(d_olla)
        delta_vanilla_per_seed.append(d_vanilla)
        delta_cqi_per_seed.append(d_cqi)
        dd_v = d_olla - d_vanilla
        dd_c = d_olla - d_cqi
        dd_v_per_seed.append(dd_v)
        dd_c_per_seed.append(dd_c)
        diff_per_seed.append(dd_v - dd_c)

    dd_v_ci = _bootstrap_or_nan(
        dd_v_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    dd_c_ci = _bootstrap_or_nan(
        dd_c_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    diff_ci = _bootstrap_or_nan(
        diff_per_seed,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )

    # Marginal CI non-overlap test: distinguishable iff one CI's
    # upper bound is strictly less than the other CI's lower bound.
    distinguishable = False
    if not (
        isnan(dd_v_ci.lower) or isnan(dd_v_ci.upper) or isnan(dd_c_ci.lower) or isnan(dd_c_ci.upper)
    ):
        distinguishable = dd_v_ci.upper < dd_c_ci.lower or dd_c_ci.upper < dd_v_ci.lower

    # Stricter paired-bootstrap-on-difference test (diagnostic):
    # distinguishable iff the diff CI excludes zero.
    distinguishable_paired_diff = False
    if not (isnan(diff_ci.lower) or isnan(diff_ci.upper)):
        distinguishable_paired_diff = diff_ci.lower > 0.0 or diff_ci.upper < 0.0

    return OverlapTestResult(
        channel=channel,
        attack=attack,
        n_seeds=len(common_seeds),
        seeds=list(common_seeds),
        delta_olla_per_seed=delta_olla_per_seed,
        delta_vanilla_salad_per_seed=delta_vanilla_per_seed,
        delta_salad_cqi_per_seed=delta_cqi_per_seed,
        olla_vs_vanilla_dd_per_seed=dd_v_per_seed,
        olla_vs_vanilla_dd_mean=float(dd_v_ci.mean),
        olla_vs_vanilla_dd_ci_lower=float(dd_v_ci.lower),
        olla_vs_vanilla_dd_ci_upper=float(dd_v_ci.upper),
        olla_vs_salad_cqi_dd_per_seed=dd_c_per_seed,
        olla_vs_salad_cqi_dd_mean=float(dd_c_ci.mean),
        olla_vs_salad_cqi_dd_ci_lower=float(dd_c_ci.lower),
        olla_vs_salad_cqi_dd_ci_upper=float(dd_c_ci.upper),
        diff_per_seed=diff_per_seed,
        diff_mean=float(diff_ci.mean),
        diff_ci_lower=float(diff_ci.lower),
        diff_ci_upper=float(diff_ci.upper),
        distinguishable=bool(distinguishable),
        distinguishable_paired_diff=bool(distinguishable_paired_diff),
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


# ---------------------------------------------------------------------------
# Top-level per-cell composition
# ---------------------------------------------------------------------------


def compute_three_way_contrast(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    sched: SchedulingWindow | None = None,
    olla_baseline: str = "olla",
    salad_baseline: str = "salad",
    salad_cqi_baseline: str = "salad_cqi",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed_three_way: int = DEFAULT_THREE_WAY_RNG_SEED,
    rng_seed_overlap: int = DEFAULT_OVERLAP_RNG_SEED,
    rng_seed_olla_vs_salad: int | None = None,
    rng_seed_olla_vs_salad_cqi: int | None = None,
    transient_window_start: int = DEFAULT_TRANSIENT_WINDOW_START,
    transient_window_end: int = DEFAULT_TRANSIENT_WINDOW_END,
    strength_field: str | None = None,
    strength_value: float | None = None,
    tier: str | None = None,
) -> ThreeWayContrast:
    """Compute the full three-way separation record for one cell.

    Composes four sub-computations:

    1. :func:`compute_directional_contrast` with
       ``salad_baseline=salad_baseline`` (vanilla SALAD arm).
    2. :func:`compute_directional_contrast` with
       ``salad_baseline=salad_cqi_baseline`` (SALAD-with-CQI arm).
    3. :func:`compute_overlap_test` for the statistical-distinguishability
       check between the two arms.
    4. :func:`compute_transient_window_metric` for the SALAD-with-CQI
       5-10 slot transient.
    5. :func:`compute_mcs_divergence_claim` for vanilla SALAD's
       MCS-layer immunity claim.

    The two ``rng_seed_olla_vs_*`` overrides exist so the Sprint 4
    byte-equality test can pin the per-arm bootstrap to gate (b)'s
    seeds (1 for OLLA-vs-vanilla, 2 for SALAD-CQI-vs-SALAD); when
    ``None`` (the default), the production Sprint-4 seed
    :data:`DEFAULT_THREE_WAY_RNG_SEED` is used for both arms.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    channel, attack
        Cell coordinates. ``attack`` must be a non-null operator.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    olla_baseline, salad_baseline, salad_cqi_baseline
        Baseline identifiers.
    null_attack
        Control-leg attack name. Defaults to ``"null"``.
    n_resamples, ci_level
        Bootstrap parameters shared across the four sub-bootstraps.
    rng_seed_three_way, rng_seed_overlap
        Production Sprint-4 seeds for the three-way directional
        bootstrap and the overlap test.
    rng_seed_olla_vs_salad, rng_seed_olla_vs_salad_cqi
        Optional per-arm seed overrides. When ``None`` (the default),
        ``rng_seed_three_way`` is used for both arms. The Sprint-4
        byte-equality test sets these to gate (b)'s anchors (1 / 2).
    transient_window_start, transient_window_end
        Slot bounds for the SALAD-with-CQI transient metric.
    strength_field, strength_value
        Optional overrides; otherwise read from the manifest.
    tier
        Optional shard-tier filter.

    Returns
    -------
    ThreeWayContrast
        With both directional arms, the overlap test, the transient
        metric, and the MCS-divergence claim populated.
    """
    if attack == null_attack:
        raise ValueError(
            f"compute_three_way_contrast requires a non-null attack name; "
            f"got attack={attack!r}, null_attack={null_attack!r}"
        )

    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()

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

    seed_olla_vs_salad = (
        rng_seed_three_way if rng_seed_olla_vs_salad is None else rng_seed_olla_vs_salad
    )
    seed_olla_vs_salad_cqi = (
        rng_seed_three_way if rng_seed_olla_vs_salad_cqi is None else rng_seed_olla_vs_salad_cqi
    )

    olla_vs_vanilla = compute_directional_contrast(
        release,
        channel=channel,
        attack=attack,
        sched=sched,
        olla_baseline=olla_baseline,
        salad_baseline=salad_baseline,
        null_attack=null_attack,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=seed_olla_vs_salad,
        strength_field=strength_field,
        strength_value=strength_value,
        tier=tier,
    )
    olla_vs_cqi = compute_directional_contrast(
        release,
        channel=channel,
        attack=attack,
        sched=sched,
        olla_baseline=olla_baseline,
        salad_baseline=salad_cqi_baseline,
        null_attack=null_attack,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=seed_olla_vs_salad_cqi,
        strength_field=strength_field,
        strength_value=strength_value,
        tier=tier,
    )
    overlap = compute_overlap_test(
        release,
        channel=channel,
        attack=attack,
        sched=sched,
        olla_baseline=olla_baseline,
        salad_baseline=salad_baseline,
        salad_cqi_baseline=salad_cqi_baseline,
        null_attack=null_attack,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed_overlap,
        tier=tier,
        strength_value=strength_value,
    )
    transient = compute_transient_window_metric(
        release,
        channel=channel,
        attack=attack,
        sched=sched,
        salad_cqi_baseline=salad_cqi_baseline,
        null_attack=null_attack,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed_three_way,
        window_start=transient_window_start,
        window_end=transient_window_end,
        tier=tier,
        strength_value=strength_value,
    )
    mcs_immunity = compute_mcs_divergence_claim(
        release,
        channel=channel,
        attack=attack,
        salad_baseline=salad_baseline,
        null_attack=null_attack,
        tier=tier,
        strength_value=strength_value,
    )

    return ThreeWayContrast(
        channel=channel,
        attack=attack,
        strength_field=str(strength_field or ""),
        strength_value=float(strength_value if strength_value is not None else 0.0),
        olla_vs_vanilla_salad=olla_vs_vanilla,
        olla_vs_salad_with_cqi=olla_vs_cqi,
        overlap=overlap,
        salad_cqi_transient=transient,
        vanilla_salad_mcs_immunity=mcs_immunity,
    )


# ---------------------------------------------------------------------------
# Cube enumeration
# ---------------------------------------------------------------------------


def _enumerate_three_way_axes(
    release: FrozenRelease,
    *,
    channels: tuple[str, ...],
    attacks: tuple[str, ...],
    olla_baseline: str,
    salad_baseline: str,
    salad_cqi_baseline: str,
    null_attack: str,
    tier: str | None,
) -> list[tuple[str, str, str, float]]:
    """Return one ``(channel, attack, strength_field, strength_value)``
    per three-way contrast that the manifest can support.

    A contrast is supportable iff the manifest contains at least one
    scenario in each of the six cells the sub-computations consume
    (null + attacked across OLLA, vanilla SALAD, and SALAD-CQI).

    Cube shape: one row per (channel, attack), lex-tail strength
    ----------------------------------------------------------------
    Pre-RCA, this enumerator emitted one row per (channel, attack)
    with the *maximum* strength_value stamped on it. The cosmetic
    stamp didn't matter because (a) strength_value was unused by
    the leaf selector (B1 bug), and (b) the per-seed dict's
    last-write-wins on manifest order picked the lex-tail strength
    naturally. So the table reported strength=15.0 (max for
    ``over_report``) while the underlying data was at strength=9.0
    (lex-tail). The Sprint-4 byte-equality test passed by accident.

    Post-RCA, strength_value is a real filter on the leaf selector
    (Sprint 7-RCA-B1 fix). Three considerations now in tension:

    1. The Sprint-4 acceptance gate asserts byte-for-byte agreement
       with ``check_dataset.gate_b_directional_signatures``, which
       iterates the manifest in scenario_id (lex) order with
       last-write-wins per-seed semantics. Gate (b)'s effective
       operating point is therefore the *lex-tail* strength, NOT
       the numeric max -- and for ``over_report``'s grid
       ``[0.0, 3.0, 6.0, 9.0, 12.0, 15.0]`` the lex-sorted
       scenario_id segments are ``{0p0, 12p0, 15p0, 3p0, 6p0, 9p0}``
       so the lex-tail is ``9p0`` (strength=9.0), NOT ``15p0``
       (strength=15.0).

    2. Emitting one row per strength (as
       ``per_attack_metrics._enumerate_cube_axes`` already does)
       would be the more "correct" post-RCA shape but would change
       the output JSON's structure and break downstream consumers
       (paper figure scripts, three_way table inspectors). Deferred
       to a future sprint.

    3. The minimal-change fix is therefore: keep one row per
       (channel, attack), but stamp the *lex-tail* strength rather
       than the numeric max, by overwriting every match on manifest
       iteration. Manifests are sorted by scenario_id at write time,
       so iterating them in their stored order and overwriting on
       every match naturally lands on the lex-tail.

    The Sprint-4 byte-equality test then sees the emitter operate
    on the same (lex-tail) strength as gate (b) and the per-seed
    OLLA delta lists agree exactly.
    """
    by_channel_attack_baselines: dict[tuple[str, str], set[str]] = {}
    null_present: dict[tuple[str, str], set[str]] = {}
    by_channel_attack_strength: dict[tuple[str, str], tuple[str, float]] = {}

    relevant_baselines = {olla_baseline, salad_baseline, salad_cqi_baseline}

    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if tier is not None and entry.get("tier") != tier:
            continue
        tup = entry.get("scenario_tuple", {})
        ch = str(tup.get("channel", ""))
        atk = str(tup.get("attack", ""))
        bl = str(tup.get("baseline", ""))
        if ch not in channels:
            continue
        if bl not in relevant_baselines:
            continue
        if atk == null_attack:
            null_present.setdefault((ch, null_attack), set()).add(bl)
            continue
        if atk not in attacks:
            continue
        by_channel_attack_baselines.setdefault((ch, atk), set()).add(bl)

        # Sprint 7-RCA-B3: last-write-wins on manifest iteration
        # order (lex by scenario_id) so the stamped strength matches
        # gate (b)'s effective per-seed operating point. See
        # docstring for the lex-vs-numeric ordering discussion.
        strength_field = str(tup.get("strength_field", ""))
        try:
            strength_value = float(tup.get("strength_value", 0.0))
        except (TypeError, ValueError):
            strength_value = 0.0
        by_channel_attack_strength[(ch, atk)] = (strength_field, strength_value)

    out: list[tuple[str, str, str, float]] = []
    for (ch, atk), baselines in by_channel_attack_baselines.items():
        nulls = null_present.get((ch, null_attack), set())
        if not relevant_baselines.issubset(nulls):
            continue
        if not relevant_baselines.issubset(baselines):
            continue
        sf, sv = by_channel_attack_strength.get((ch, atk), ("", 0.0))
        out.append((ch, atk, sf, sv))
    return sorted(out)


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


def _contrast_to_jsonable(contrast: ThreeWayContrast) -> dict[str, Any]:
    """Convert a :class:`ThreeWayContrast` to a JSON-safe dict.

    ``asdict`` recurses through the four sub-records and produces a
    fully-serializable nested dict because every leaf field is a
    Python scalar or list of scalars.
    """
    return asdict(contrast)


def _summary_to_jsonable(summary: ThreeWaySeparationSummary) -> dict[str, Any]:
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
            "rng_seed_three_way": int(summary.bootstrap_rng_seed_three_way),
            "rng_seed_overlap": int(summary.bootstrap_rng_seed_overlap),
        },
        "scheduling_window": dict(summary.scheduling_window),
        "transient_window": {
            "start": int(summary.transient_window_start),
            "end": int(summary.transient_window_end),
        },
        "tier": summary.tier,
        "contrasts": [_contrast_to_jsonable(c) for c in summary.contrasts],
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


def emit_three_way_separation_table(
    release: FrozenRelease,
    *,
    output_dir: Path,
    sched: SchedulingWindow | None = None,
    channels: tuple[str, ...] = DEFAULT_THREE_WAY_CHANNELS,
    attacks: tuple[str, ...] = DEFAULT_THREE_WAY_ATTACKS,
    olla_baseline: str = "olla",
    salad_baseline: str = "salad",
    salad_cqi_baseline: str = "salad_cqi",
    null_attack: str = _NULL_ATTACK,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed_three_way: int = DEFAULT_THREE_WAY_RNG_SEED,
    rng_seed_overlap: int = DEFAULT_OVERLAP_RNG_SEED,
    rng_seed_olla_vs_salad: int | None = None,
    rng_seed_olla_vs_salad_cqi: int | None = None,
    transient_window_start: int = DEFAULT_TRANSIENT_WINDOW_START,
    transient_window_end: int = DEFAULT_TRANSIENT_WINDOW_END,
    tier: str | None = None,
) -> dict[str, Path]:
    """Walk the release once and emit
    ``<output_dir>/rq1/three_way_separation.json``.

    The emitted JSON carries every per-cell three-way contrast for
    which the manifest supplies all six required cells. A sibling
    ``index.json`` records the SHA-256 of the table file plus the
    release identity so a downstream consumer (Sprint 6 paper-figure
    pipeline, Sprint 7 Phase-4 gate runner) can pin against a stable
    digest without re-reading the table.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    output_dir
        Destination root. The function creates ``<output_dir>/rq1/``
        and writes ``three_way_separation.json`` plus ``index.json``
        there.
    sched
        :class:`SchedulingWindow` (defaults to Boccuzzi example).
    channels, attacks
        Cube-axis tuples. Default to
        :data:`DEFAULT_THREE_WAY_CHANNELS` and
        :data:`DEFAULT_THREE_WAY_ATTACKS`.
    olla_baseline, salad_baseline, salad_cqi_baseline, null_attack
        Identifier overrides.
    n_resamples, ci_level
        Bootstrap parameters.
    rng_seed_three_way, rng_seed_overlap
        Production Sprint-4 seeds.
    rng_seed_olla_vs_salad, rng_seed_olla_vs_salad_cqi
        Optional per-arm overrides for the byte-equality reproduction
        path. When ``None`` (the default), ``rng_seed_three_way`` is
        used for both arms. The Sprint-4 byte-equality test sets
        these to gate (b)'s anchors (1 / 2).
    transient_window_start, transient_window_end
        Slot bounds for the SALAD-with-CQI transient metric.
    tier
        Optional shard-tier filter.

    Returns
    -------
    dict[str, Path]
        ``{"three_way_separation": <path>, "index": <path>}`` so the
        caller can present the emitted files without re-walking the
        directory.
    """
    if sched is None:
        sched = SchedulingWindow.boccuzzi_example()

    out_root = Path(output_dir).resolve()
    table_dir = out_root / "rq1"
    table_dir.mkdir(parents=True, exist_ok=True)

    axes = _enumerate_three_way_axes(
        release,
        channels=channels,
        attacks=attacks,
        olla_baseline=olla_baseline,
        salad_baseline=salad_baseline,
        salad_cqi_baseline=salad_cqi_baseline,
        null_attack=null_attack,
        tier=tier,
    )

    contrasts: list[ThreeWayContrast] = []
    for channel, attack, strength_field, strength_value in axes:
        contrasts.append(
            compute_three_way_contrast(
                release,
                channel=channel,
                attack=attack,
                sched=sched,
                olla_baseline=olla_baseline,
                salad_baseline=salad_baseline,
                salad_cqi_baseline=salad_cqi_baseline,
                null_attack=null_attack,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed_three_way=rng_seed_three_way,
                rng_seed_overlap=rng_seed_overlap,
                rng_seed_olla_vs_salad=rng_seed_olla_vs_salad,
                rng_seed_olla_vs_salad_cqi=rng_seed_olla_vs_salad_cqi,
                transient_window_start=transient_window_start,
                transient_window_end=transient_window_end,
                strength_field=strength_field,
                strength_value=strength_value,
                tier=tier,
            )
        )

    summary = ThreeWaySeparationSummary(
        schema_version=_TABLE_SCHEMA_VERSION,
        release_manifest_sha256=release.manifest_sha256,
        release_short_sha=release.short_sha,
        release_sweep_name=release.sweep_name,
        release_schema_version=release.schema_version,
        release_n_scenarios=release.n_scenarios,
        release_frozen_at=release.frozen_at,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed_three_way=int(rng_seed_three_way),
        bootstrap_rng_seed_overlap=int(rng_seed_overlap),
        scheduling_window={
            "tdd_dl_slots": int(sched.tdd_dl_slots),
            "tdd_total_slots": int(sched.tdd_total_slots),
            "eta_BW": float(sched.eta_BW),
            "eta_CP": float(sched.eta_CP),
            "num_prb_max": int(sched.num_prb_max),
            "num_sym": int(sched.num_sym),
        },
        transient_window_start=int(transient_window_start),
        transient_window_end=int(transient_window_end),
        contrasts=contrasts,
        tier=tier,
    )

    table_path = table_dir / "three_way_separation.json"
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
            "rng_seed_three_way": int(rng_seed_three_way),
            "rng_seed_overlap": int(rng_seed_overlap),
        },
        "tier": tier,
        "files": [
            {
                "filename": "three_way_separation.json",
                "sha256": _sha256_of_file(table_path),
                "n_contrasts": len(contrasts),
            }
        ],
    }
    index_path = table_dir / "index.json"
    index_path.write_text(
        json.dumps(index_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    return {"three_way_separation": table_path, "index": index_path}
