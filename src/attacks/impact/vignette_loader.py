"""Phase ASR Analysis Sprint A -- vignette pair loader.

Replay-only loader that resolves one :class:`VignetteSpec` to a
:class:`VignettePair` -- the (null leg, attacked leg) HDF5 column
dicts the Sprint B emitter consumes. Built on top of
:mod:`attacks.impact.replay`'s ``FrozenRelease`` and
``iter_paired_legs`` machinery so the vignette path reuses the
Phase 4 Sprint 1 paired-leg contract (shared upstream RNG state;
``sinr_true_db`` byte-equal between legs).

Why this is its own module
--------------------------
The Phase 4 ``iter_paired_legs`` iterator is a *seed-set*
iterator: it returns every seed where both legs of a cell exist.
A vignette specifies one *exact* seed plus an optional
``selective_target_ue_id``; the vignette loader therefore needs
to filter the iterator's output down to a singleton. Pulling
this responsibility into its own loader keeps the iterator's
semantics unchanged for every other Phase 4 caller.

Selective-attacker convention
-----------------------------
``replay.iter_paired_legs`` does not currently filter by
``selective_target_ue_id``: it groups by ``(seed,)`` only. For
multi-UE selective-attacker scenarios in v1 (RI inflate / PMI
randomize on the rank-2 MIMO channel), several scenarios share
the same seed but differ in their target UE. The loader handles
this by performing the selective-UE match itself before yielding
the pair, mirroring the matching logic in
:func:`attacks.impact.vignette_registry.find_vignette_scenario_entry`.

For the null leg, the convention is: a selective-attacker
attacked leg pairs against the *lockstep* null leg of the same
channel/baseline/seed, because the null leg has no concept of a
target UE (it is the no-attack control). This matches the
selective-Jain analysis convention in
:mod:`attacks.impact.jain_fairness`.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint A -- deliverable spec.
* :mod:`attacks.impact.replay` -- Phase 4 Sprint 1 paired-leg
  iterator this composes with.
* :mod:`attacks.impact.vignette_registry` -- the
  :class:`VignetteSpec` this loader consumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from attacks.impact.replay import (
    FrozenRelease,
    PairedLegResult,
    iter_paired_legs,
)
from attacks.impact.vignette_registry import (
    VignetteRegistryCellError,
    VignetteSpec,
    find_vignette_scenario_entry,
)
from channel.numerology import (
    NumerologyContext,
    SchedulingAbstractionContext,
)
from metrics.deadline import PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import numpy as np

__all__ = [
    "VignetteLoadError",
    "VignettePair",
    "build_default_scheduling_abstraction",
    "load_vignette_pair",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VignetteLoadError(ValueError):
    """A vignette could not be loaded against the supplied release.

    Distinct from :class:`VignetteRegistryCellError` (the spec
    itself does not resolve in the manifest): this error fires
    when the spec resolves but the paired-leg machinery cannot
    materialize both legs (e.g. the null shard is missing on
    disk, or the null leg and attacked leg disagree on
    ``slot_count``).
    """


# ---------------------------------------------------------------------------
# VignettePair dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VignettePair:
    """One vignette resolved against the frozen v1 release.

    Carries both legs of the paired experiment plus the
    machine-readable metadata the Sprint B emitter will stamp
    into the artifact's ``metadata`` / ``numerology`` /
    ``scheduling_abstraction`` blocks. The columns are eagerly
    loaded from disk so a downstream emitter does not pay h5py
    cost twice.

    Attributes
    ----------
    spec
        The validated :class:`VignetteSpec` this pair resolves.
    paired_leg
        The :class:`PairedLegResult` carrying the null-leg and
        attacked-leg column dicts plus the shard paths.
    n_slots
        Trace length stamped into the manifest entry
        (``slot_count``). The loader asserts both legs carry
        ``slot_count == n_slots`` so the per-slot predicates in
        Sprint B do not have to handle ragged legs.
    numerology
        :class:`NumerologyContext` built from the
        module-level :data:`channel.numerology.DEFAULT_*`
        constants and the manifest's ``slot_count``. Stamped
        into the Sprint B artifact's ``numerology`` block.
    scheduling_abstraction
        :class:`SchedulingAbstractionContext` built from the
        default :class:`harness.offline_runner.SchedulingConfig`.
        Stamped into the Sprint B artifact's
        ``scheduling_abstraction`` block.
    """

    spec: VignetteSpec
    paired_leg: PairedLegResult
    n_slots: int
    numerology: NumerologyContext
    scheduling_abstraction: SchedulingAbstractionContext

    # Convenience views ------------------------------------------------

    @property
    def null_columns(self) -> dict[str, np.ndarray]:
        """The null-leg HDF5 column dict."""
        return self.paired_leg.null_columns

    @property
    def attacked_columns(self) -> dict[str, np.ndarray]:
        """The attacked-leg HDF5 column dict."""
        return self.paired_leg.attacked_columns

    @property
    def null_shard_path(self) -> Path:
        """Absolute path to the null-leg shard on disk."""
        return self.paired_leg.null_shard_path

    @property
    def attacked_shard_path(self) -> Path:
        """Absolute path to the attacked-leg shard on disk."""
        return self.paired_leg.attacked_shard_path


# ---------------------------------------------------------------------------
# Default-context factories
# ---------------------------------------------------------------------------


# Default SchedulingConfig values, mirrored from
# ``harness.offline_runner.SchedulingConfig`` so this module
# stays usable on hosts without the full runner stack imported.
# ASR-G1 asserts every v1 shard sees these exact values; if the
# runner's defaults ever change, the constant below must change
# in lockstep (Sprint B will assert the actual runner default
# against this once Sprint B imports the runner).

_DEFAULT_SCHED_TDD_PATTERN: tuple[str, ...] = ("D",) * 28 + ("S",) + ("U",) * 11
_DEFAULT_SCHED_NUM_DATA_SYMBOLS: int = 11
_DEFAULT_SCHED_NUM_SYM: int = 14
_DEFAULT_SCHED_NUM_PRB_MAX: int = 273


def build_default_scheduling_abstraction() -> SchedulingAbstractionContext:
    """Build a :class:`SchedulingAbstractionContext` from the
    default :class:`harness.offline_runner.SchedulingConfig` values.

    Single source of truth: the constants above mirror the
    runner's dataclass defaults. The reference comparison is
    encoded in Sprint A's
    :func:`tests.unit.test_numerology.test_3gpp_derivation_matches_reference_table`
    (cross-checks the SCS ladder) and Sprint B's emit-level
    integration test (cross-checks the runner default against
    the actual emitted context).
    """
    return SchedulingAbstractionContext.from_scheduling_config(
        tdd_pattern=_DEFAULT_SCHED_TDD_PATTERN,
        num_data_symbols=_DEFAULT_SCHED_NUM_DATA_SYMBOLS,
        num_sym=_DEFAULT_SCHED_NUM_SYM,
        num_prb_max=_DEFAULT_SCHED_NUM_PRB_MAX,
    )


# ---------------------------------------------------------------------------
# Public API: load_vignette_pair
# ---------------------------------------------------------------------------


def _resolve_n_slots(
    release: FrozenRelease,
    spec: VignetteSpec,
) -> int:
    """Read ``slot_count`` from the spec's resolved manifest entry.

    Defensive: the loader cross-checks the manifest's
    ``slot_count`` against the actual per-slot column lengths on
    both legs in :func:`load_vignette_pair`. If a shard's column
    length disagrees with the manifest, the loader raises rather
    than silently truncating; the per-slot predicates need a
    single authoritative n_slots.
    """
    entry = find_vignette_scenario_entry(release, spec)
    n_slots = entry.get("slot_count")
    if n_slots is None:
        # Some legacy manifest writers used n_records; fall back.
        n_slots = entry.get("n_records")
    if not isinstance(n_slots, int) or n_slots < 1:
        raise VignetteRegistryCellError(
            f"vignette {spec.vignette_id!r}: resolved manifest entry has "
            f"invalid slot_count {n_slots!r}"
        )
    return int(n_slots)


def _find_singleton_pair(
    release: FrozenRelease,
    spec: VignetteSpec,
) -> PairedLegResult:
    """Return the (null, attacked) :class:`PairedLegResult` whose
    seed matches the spec.

    Uses :func:`iter_paired_legs` to drive the lookup so the
    upstream RNG-shared paired-leg contract is preserved. The
    iterator returns every seed where both legs exist for the
    (channel, attack, baseline, strength) cell; this helper
    filters down to the spec's exact seed.

    Selective-attacker handling
    ---------------------------
    ``iter_paired_legs`` does not filter by
    ``selective_target_ue_id``. For multi-UE selective-attacker
    specs, the iterator may yield more than one entry per seed
    (one per target UE). This helper post-filters by re-reading
    the attacked-leg shard path and matching against the
    spec-resolved entry's path.
    """
    spec_entry = find_vignette_scenario_entry(release, spec)
    spec_path = release.resolve_shard_path(spec_entry)

    matches: list[PairedLegResult] = []
    for pair in iter_paired_legs(
        release,
        channel=spec.channel,
        attack=spec.attack,
        baseline=spec.baseline,
        strength_value=float(spec.strength_value),
    ):
        if int(pair.seed) != int(spec.seed):
            continue
        # Selective-attacker post-filter: only retain the pair
        # whose attacked-leg path matches the spec-resolved
        # manifest entry. For single-UE / lockstep specs the
        # spec-resolved entry is the only one with that seed,
        # so this is a no-op.
        if pair.attacked_shard_path != spec_path:
            continue
        matches.append(pair)

    if not matches:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: no paired-leg result for "
            f"seed={spec.seed!r} after resolving the manifest entry. "
            f"This usually means the null-leg shard is missing on "
            f"disk; check the v1 archive checkout."
        )
    if len(matches) > 1:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: ambiguous paired-leg result "
            f"({len(matches)} matches). The shard-path filter should "
            f"force a singleton; this indicates the iterator yielded "
            f"the same attacked path twice (manifest defect)."
        )
    return matches[0]


def _verify_leg_lengths(
    spec: VignetteSpec,
    pair: PairedLegResult,
    expected_n_slots: int,
) -> None:
    """Cross-check both legs' column lengths against the manifest's
    declared ``slot_count``.

    The per-slot vignette predicates in Sprint B assume the legs
    are the same length and that length matches the manifest's
    ``slot_count``. Ragged or short legs cause silent off-by-one
    errors downstream; we refuse them here.

    The check probes a handful of expected-present columns. We
    intentionally do not enumerate every schema-1.4 column: the
    schema may grow, but every shard at every version always
    carries ``mcs`` and ``sinr_true_db``.
    """
    probe_columns = ("mcs", "sinr_true_db")
    for leg_label, columns in (
        ("null", pair.null_columns),
        ("attacked", pair.attacked_columns),
    ):
        for col in probe_columns:
            if col not in columns:
                raise VignetteLoadError(
                    f"vignette {spec.vignette_id!r}: {leg_label} leg shard "
                    f"missing expected column {col!r} (path="
                    f"{pair.null_shard_path if leg_label == 'null' else pair.attacked_shard_path!s})"
                )
            actual = int(columns[col].shape[0])
            if actual != expected_n_slots:
                raise VignetteLoadError(
                    f"vignette {spec.vignette_id!r}: {leg_label} leg shard "
                    f"column {col!r} has length {actual}, expected "
                    f"{expected_n_slots} (from manifest slot_count)"
                )


def load_vignette_pair(
    release: FrozenRelease,
    spec: VignetteSpec,
    *,
    urllc_deadline_window_interpretation_s: float | None = None,
) -> VignettePair:
    """Load the (null leg, attacked leg) pair for one vignette.

    Five-step contract:

    1. Resolve the spec to a manifest entry via
       :func:`vignette_registry.find_vignette_scenario_entry`.
       Raises :class:`VignetteRegistryCellError` if the spec
       does not match any v1 scenario.
    2. Read ``slot_count`` from the resolved entry. The loader
       carries this as the authoritative n_slots.
    3. Drive :func:`attacks.impact.replay.iter_paired_legs` to
       find the (null, attacked) pair with the spec's seed.
       Raises :class:`VignetteLoadError` if no pair matches.
    4. Cross-check both legs' column lengths against the
       manifest's ``slot_count``. Raises
       :class:`VignetteLoadError` if the legs disagree or are
       short.
    5. Build the :class:`NumerologyContext` and
       :class:`SchedulingAbstractionContext`. Return the
       assembled :class:`VignettePair`.

    Parameters
    ----------
    release
        The :class:`FrozenRelease` to load against.
    spec
        The validated :class:`VignetteSpec` to load.
    urllc_deadline_window_interpretation_s
        Optional override of the paper's URLLC deadline-window
        interpretation. Defaults to
        :data:`metrics.deadline.PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S`
        (= 0.1 s). The Sprint B test suite uses this hook to
        cover the ASR-G2 negative-case (a misconfigured run
        whose n_slots * slot_duration_s disagrees with the
        paper interpretation) without rebuilding the v1 archive.

    Returns
    -------
    VignettePair
        The resolved, validated, eagerly-loaded vignette pair.

    Raises
    ------
    VignetteRegistryCellError
        If the spec does not resolve in the v1 manifest.
    VignetteLoadError
        If the spec resolves but the paired-leg machinery cannot
        materialize both legs.
    """
    n_slots = _resolve_n_slots(release, spec)
    pair = _find_singleton_pair(release, spec)
    _verify_leg_lengths(spec, pair, n_slots)

    if urllc_deadline_window_interpretation_s is None:
        urllc_window_s = float(PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S)
    else:
        urllc_window_s = float(urllc_deadline_window_interpretation_s)

    numerology = NumerologyContext.from_defaults(
        n_slots=n_slots,
        urllc_deadline_window_interpretation_s=urllc_window_s,
    )
    scheduling_abstraction = build_default_scheduling_abstraction()

    return VignettePair(
        spec=spec,
        paired_leg=pair,
        n_slots=n_slots,
        numerology=numerology,
        scheduling_abstraction=scheduling_abstraction,
    )
