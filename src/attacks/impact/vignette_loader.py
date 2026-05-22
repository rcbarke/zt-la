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

import numpy as np

from attacks.impact.replay import (
    FrozenRelease,
    PairedLegResult,
    _load_shard_columns,
)
from attacks.impact.vignette_registry import (
    _STRENGTH_TOL,
    VignetteRegistryCellError,
    VignetteSpec,
    find_vignette_scenario_entry,
)
from channel.numerology import (
    NumerologyContext,
    SchedulingAbstractionContext,
)
from metrics.deadline import PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S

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


def _scenario_matches_disambiguators(
    entry: dict,
    spec: VignetteSpec,
) -> bool:
    """Check that ``entry`` matches the spec's ``tier``,
    ``allocator``, ``traffic``, and ``mobility`` disambiguators.

    Each spec field is applied only when non-None; ``None`` means
    "do not filter on this field" (Phase ASR Analysis Sprint B
    contract).
    """
    if spec.tier is not None and entry.get("tier") != spec.tier:
        return False
    tup = entry.get("scenario_tuple", {})
    if spec.allocator is not None and tup.get("allocator") != spec.allocator:
        return False
    if spec.traffic is not None and tup.get("traffic") != spec.traffic:
        return False
    return not (spec.mobility is not None and tup.get("mobility") != spec.mobility)


def _filter_null_candidates(
    release: FrozenRelease,
    spec: VignetteSpec,
    *,
    target_attack: str,
    target_strength_value: float,
    target_selective_target_ue_id: int | None,
) -> list[dict]:
    """Return manifest entries that pair as the null leg for ``spec``.

    Two helpers from :func:`vignette_registry.find_vignette_scenario_entry`'s
    matcher are factored out here:

    * ``(channel, baseline, seed)`` from spec.
    * ``(attack, strength_value, selective_target_ue_id)`` come
      from the caller (the strategy override).
    * The strength_field is **not** constrained because the null
      leg can carry any strength_field (e.g. ``strength_db`` even
      when paired with an oscillatory attacked leg whose
      strength_field is ``amplitude_db``).
    * Disambiguators (tier, allocator, traffic, mobility) are
      inherited from the spec and applied via
      :func:`_scenario_matches_disambiguators`.

    Errored scenarios are skipped (mirrors
    :func:`attacks.impact.replay._select_scenarios`).
    """
    out: list[dict] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        if not _scenario_matches_disambiguators(entry, spec):
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != spec.channel:
            continue
        if tup.get("attack") != target_attack:
            continue
        if tup.get("baseline") != spec.baseline:
            continue
        try:
            sv = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(target_strength_value)) > _STRENGTH_TOL:
            continue
        if int(tup.get("seed", -1)) != int(spec.seed):
            continue
        sel = tup.get("selective_target_ue_id")
        sel_norm = None if sel is None else int(sel)
        target_sel = (
            None if target_selective_target_ue_id is None else int(target_selective_target_ue_id)
        )
        if sel_norm != target_sel:
            continue
        out.append(entry)
    return out


def _find_null_scenario_entry(
    release: FrozenRelease,
    spec: VignetteSpec,
) -> dict:
    """Resolve the null-leg manifest entry that pairs with the
    attacked entry for ``spec``.

    Two strategies, tried in order:

    1. **Lockstep null.** Same channel, ``attack="null"``,
       ``strength_value=0.0``, ``selective_target_ue_id=None``.
       Used by single-UE shards and by rank-1 multi-UE lockstep
       blocks where ``attack="null"`` shards exist.
    2. **Same-attack no-op anchor.** Same channel, same attack as
       the spec, ``strength_value=0.0``, same
       ``selective_target_ue_id`` as the spec. Used by the rank-2
       multi-UE-MIMO selective block (``urban_canyon_multiue_mimo``)
       which does not materialize ``attack="null"`` shards; the
       PEER_REVIEW.md note explains this as the
       ``no_op_strength_anchor`` convention from
       :mod:`attacks.impact.per_attack_metrics`.

    Strategy 1 is preferred because it is the canonical paired-RNG
    reference; strategy 2 is the fallback the MIMO block requires.
    """
    candidates = _filter_null_candidates(
        release,
        spec,
        target_attack="null",
        target_strength_value=0.0,
        target_selective_target_ue_id=None,
    )
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: lockstep null leg "
            f"(attack=null, strength=0, sel_ue=None) is ambiguous in "
            f"the v1 manifest -- {len(candidates)} candidates match "
            f"after applying tier/allocator/traffic/mobility "
            f"disambiguators. Pin more disambiguators on the spec."
        )
    # Strategy 2: same-attack no-op anchor (rank-2 MIMO block).
    candidates = _filter_null_candidates(
        release,
        spec,
        target_attack=spec.attack,
        target_strength_value=0.0,
        target_selective_target_ue_id=spec.selective_target_ue_id,
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: no null leg found. "
            f"Tried lockstep null (attack=null) and same-attack no-op "
            f"anchor (attack={spec.attack!r}, strength=0); neither "
            f"resolves. Verify the v1 release carries the expected "
            f"no-op anchor for this cell."
        )
    raise VignetteLoadError(
        f"vignette {spec.vignette_id!r}: same-attack no-op anchor "
        f"(attack={spec.attack!r}, strength=0, "
        f"sel_ue={spec.selective_target_ue_id!r}) is ambiguous in the "
        f"v1 manifest -- {len(candidates)} candidates match after "
        f"applying tier/allocator/traffic/mobility disambiguators. "
        f"Pin more disambiguators on the spec."
    )


def _maybe_filter_by_ue(
    columns: dict[str, np.ndarray],
    *,
    target_ue_id: int | None,
    expected_n_slots: int,
    spec: VignetteSpec,
    leg_label: str,
    shard_path: Path,
) -> dict[str, np.ndarray]:
    """Down-select a multi-UE-packed shard's rows to one target UE.

    The ``urban_canyon_multiue_mimo`` and ``urban_canyon_multiue``
    shards emit one HDF5 row per ``(slot, UE)`` tuple. The manifest's
    ``slot_count`` describes per-UE slots; the actual array length is
    ``slot_count * num_ues``. The Sprint B per-slot predicates demand
    one row per slot, so for multi-UE shards we filter rows by
    ``ue_id == spec.selective_target_ue_id`` here -- mirroring the
    convention in :mod:`attacks.impact.jain_fairness` (``mask =
    ue_id == u``).

    Single-UE shards (length already equals ``expected_n_slots``) are
    returned unchanged.

    Raises
    ------
    VignetteLoadError
        * Length disagrees with ``expected_n_slots`` and the spec
          has no ``selective_target_ue_id`` to disambiguate the
          per-UE slice (lockstep multi-UE; not in the v1 vignette
          set, so not expected to fire).
        * Length disagrees and the shard has no ``ue_id`` column.
        * No rows match ``ue_id == target_ue_id``.
        * After filtering, length still disagrees with
          ``expected_n_slots`` -- which would indicate a shard whose
          per-UE row count is not uniform.
    """
    if "mcs" not in columns:
        # Downstream length verification will produce a directed
        # error; do not synthesize a second one here.
        return columns
    actual_n = int(columns["mcs"].shape[0])
    if actual_n == expected_n_slots:
        return columns

    if target_ue_id is None:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: {leg_label} leg shard at "
            f"{shard_path!s} has {actual_n} rows but manifest "
            f"slot_count={expected_n_slots} and the spec has no "
            f"selective_target_ue_id to disambiguate the per-UE slice. "
            f"Lockstep multi-UE vignettes are not yet supported; pin a "
            f"selective_target_ue_id."
        )
    if "ue_id" not in columns:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: {leg_label} leg shard at "
            f"{shard_path!s} has {actual_n} rows (expected "
            f"{expected_n_slots}) but no 'ue_id' column. Cannot "
            f"filter to a per-UE slice."
        )

    ue_id_col = columns["ue_id"]
    mask = ue_id_col == int(target_ue_id)
    if not bool(np.any(mask)):
        available = sorted({int(x) for x in ue_id_col.tolist()})
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: {leg_label} leg shard at "
            f"{shard_path!s} has no rows for ue_id={target_ue_id!r}; "
            f"available ue_ids are {available!r}."
        )

    filtered = {name: arr[mask] for name, arr in columns.items()}
    filtered_n = int(filtered["mcs"].shape[0])
    if filtered_n != expected_n_slots:
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: {leg_label} leg shard at "
            f"{shard_path!s} after ue_id={target_ue_id} filtering has "
            f"{filtered_n} rows, expected {expected_n_slots}. Per-UE "
            f"row count is non-uniform; this indicates a shard defect."
        )
    return filtered


def _find_singleton_pair(
    release: FrozenRelease,
    spec: VignetteSpec,
    *,
    n_slots_expected: int,
) -> PairedLegResult:
    """Return the ``(null, attacked)`` :class:`PairedLegResult` for
    one vignette.

    Resolves both legs directly via
    :func:`vignette_registry.find_vignette_scenario_entry` (for the
    attacked leg) and :func:`_find_null_scenario_entry` (for the
    null leg). Disambiguators ``tier`` / ``allocator`` / ``traffic``
    / ``mobility`` are applied to both legs identically so the
    paired-RNG contract (Phase 2 Sprint 5) is preserved across the
    v1 cube's cross-cuts.

    For multi-UE-packed shards (one HDF5 row per ``(slot, UE)``
    tuple), :func:`_maybe_filter_by_ue` slices both legs' columns
    down to the spec's ``selective_target_ue_id`` so the per-slot
    predicates see one row per slot.

    This bypasses :func:`attacks.impact.replay.iter_paired_legs`,
    whose ``setdefault``-based seed bucketing collapses the v1
    tier/traffic/mobility cross-cut to a single arbitrary entry per
    seed and can therefore pair a Tier-A null leg with a Tier-B
    attacked leg.
    """
    attacked_entry = find_vignette_scenario_entry(release, spec)
    null_entry = _find_null_scenario_entry(release, spec)
    attacked_path = release.resolve_shard_path(attacked_entry)
    null_path = release.resolve_shard_path(null_entry)
    if not attacked_path.is_file():
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: attacked-leg shard not "
            f"found at {attacked_path!s}. The release index points to "
            f"a shard that is missing on disk; rerun 'git lfs pull'."
        )
    if not null_path.is_file():
        raise VignetteLoadError(
            f"vignette {spec.vignette_id!r}: null-leg shard not found "
            f"at {null_path!s}. The release index points to a shard "
            f"that is missing on disk; rerun 'git lfs pull'."
        )
    null_columns = _maybe_filter_by_ue(
        _load_shard_columns(null_path),
        target_ue_id=spec.selective_target_ue_id,
        expected_n_slots=n_slots_expected,
        spec=spec,
        leg_label="null",
        shard_path=null_path,
    )
    attacked_columns = _maybe_filter_by_ue(
        _load_shard_columns(attacked_path),
        target_ue_id=spec.selective_target_ue_id,
        expected_n_slots=n_slots_expected,
        spec=spec,
        leg_label="attacked",
        shard_path=attacked_path,
    )
    return PairedLegResult(
        channel=spec.channel,
        baseline=spec.baseline,
        seed=int(spec.seed),
        attack=spec.attack,
        null_columns=null_columns,
        attacked_columns=attacked_columns,
        null_shard_path=null_path,
        attacked_shard_path=attacked_path,
    )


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
    pair = _find_singleton_pair(release, spec, n_slots_expected=n_slots)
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
