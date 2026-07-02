"""Wheatley-CSI train/eval partitioning (Phase 5 Sprint 5.3).

The verifier is a supervised anomaly detector trained on per-slot
schema-1.4 records. Two leakage hazards make naive random splitting
unsound, and this module removes both:

1. **Correlated-slot leakage.** The 200 slots of one shard share a
   channel realization, a controller trajectory, and an attack schedule.
   Splitting *slots* across folds lets the detector memorize a scenario
   rather than learn a plausibility signal. We therefore split whole
   **blocks**, never slots (the same temporal-block discipline cuSense's
   split uses).

2. **Paired-leg leakage.** Every attacked leg shares upstream RNG with
   its honest (null) sibling by construction (the paired-bootstrap
   methodology of the ASR study, ``replay.iter_paired_legs``). If a null
   leg lands in train and its attacked sibling in test, the detector can
   exploit the shared channel/traffic initialization. The default
   ``pair_group`` block key excludes the ``attack`` and ``strength`` axes,
   so a null leg and every attacked leg it is paired with always co-locate
   in one fold.

Two split constructors are exposed:

* :func:`make_splits` -- blocked K-fold for the headline verifier training
  (Phase 5 DoD: "train deterministically on blocked folds").
* :func:`make_ood_attack_split` -- trains on a subset of the eight attack
  operator families and holds others out, so Phase 6 can report
  generalization to *unseen attack shapes* (the honest analog of cuSense's
  unseen-run evaluation, ``OFFLINE_DEFENSE.md`` Sprint 5.3).

Determinism
-----------
Every assignment is a seeded permutation of a canonically **sorted** block
list, so two runs at the same ``seed`` produce byte-identical
:meth:`SplitPlan.provenance` / :meth:`OODAttackSplit.provenance` output.
This is what lets the Sprint 5.3 training driver's byte-equality re-run
gate bind to the split as well as the checkpoint.

Purity
------
numpy + stdlib only. No torch, no h5py, no Sionna, and no ``src`` import:
the ``release`` argument is duck-typed (anything exposing a ``scenarios``
list of ``{"scenario_id", "scenario_tuple"}`` dicts, which
:class:`attacks.impact.replay.FrozenRelease` satisfies). This keeps the
module importable from the dataset wheel and unit-testable without the
frozen archive.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "ATTACK_FAMILIES",
    "BLOCK_POLICY_FIELDS",
    "DEFAULT_BLOCK_POLICY",
    "OODAttackSplit",
    "ReleaseLike",
    "SplitError",
    "SplitPlan",
    "attack_family",
    "block_key",
    "make_ood_attack_split",
    "make_splits",
]


# ---------------------------------------------------------------------------
# Attack-family table
# ---------------------------------------------------------------------------

#: Operator -> threat family. A superset of
#: :data:`attacks.impact.vignette_emit._ATTACK_TO_FAMILY` that additionally
#: maps ``null`` to ``"benign"`` and covers the ``ri_oscillatory`` /
#: ``composite`` operators the vignette table (which only enumerates the
#: nine mechanism vignettes) omits. Kept as a local literal rather than an
#: import so this module stays decoupled from ``src`` and importable from
#: the dataset wheel; a unit test asserts agreement with the vignette table
#: on the overlapping operators so the two never drift.
ATTACK_FAMILIES: dict[str, str] = {
    "null": "benign",
    "over_report": "cqi_sinr_bias",
    "under_report": "cqi_sinr_bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "harq_tamper": "harq_tamper",
    "ri_inflate": "spatial_ri",
    "ri_deflate": "spatial_ri",
    "ri_oscillatory": "spatial_ri",
    "pmi_randomize": "spatial_pmi",
    "composite": "composite",
}


class SplitError(ValueError):
    """A split could not be constructed (bad config or empty release)."""


def attack_family(attack: str) -> str:
    """Return the threat-family label for an attack operator.

    Raises
    ------
    SplitError
        If ``attack`` is not a registered Wheatley-CSI operator.
    """
    try:
        return ATTACK_FAMILIES[attack]
    except KeyError as exc:
        raise SplitError(
            f"unknown attack operator {attack!r}; known operators: {sorted(ATTACK_FAMILIES)!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Release duck type
# ---------------------------------------------------------------------------


@runtime_checkable
class ReleaseLike(Protocol):
    """Structural type for the loaded frozen release.

    :class:`attacks.impact.replay.FrozenRelease` satisfies this; a test can
    supply any object exposing a ``scenarios`` list of manifest entries.
    Each entry is a mapping carrying at least ``scenario_id`` (str) and
    ``scenario_tuple`` (the sweep-axis dict written by the generator).
    """

    @property
    def scenarios(self) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# Block keys
# ---------------------------------------------------------------------------

#: Block-policy name -> ordered scenario_tuple fields that define a block.
#: ``pair_group`` (default) excludes ``attack`` and ``strength_value`` so a
#: null leg and every attacked leg it is paired with share a block.
#: ``scenario`` is the literal "block on scenario" reading (adds the attack
#: axis); ``seed`` blocks only by seed (coarsest, for a leave-one-seed-out
#: style fold). Every policy includes ``seed`` so paired legs -- which share
#: a seed -- never straddle a fold boundary.
BLOCK_POLICY_FIELDS: dict[str, tuple[str, ...]] = {
    "pair_group": (
        "channel",
        "baseline",
        "traffic",
        "mobility",
        "num_ues",
        "allocator",
        "selective_target_ue_id",
        "seed",
    ),
    "scenario": (
        "channel",
        "baseline",
        "traffic",
        "mobility",
        "num_ues",
        "allocator",
        "selective_target_ue_id",
        "attack",
        "strength_field",
        "strength_value",
        "seed",
    ),
    "seed": (
        "channel",
        "baseline",
        "seed",
    ),
}

#: Default block policy: co-locate every paired leg-set.
DEFAULT_BLOCK_POLICY: str = "pair_group"


def _tuple_field(scenario_tuple: Mapping[str, Any], field: str) -> Any:
    """Return one scenario_tuple field, normalized to a hashable scalar.

    Absent fields resolve to ``None`` (older manifests may lack
    ``selective_target_ue_id`` / ``allocator``); floats are rounded to a
    fixed precision so ``yaml.safe_load`` binary-fraction quantization of a
    strength value cannot spuriously split one block into two.
    """
    value = scenario_tuple.get(field)
    if isinstance(value, float):
        return round(value, 9)
    return value


def block_key(
    scenario_tuple: Mapping[str, Any],
    *,
    policy: str = DEFAULT_BLOCK_POLICY,
) -> tuple[Any, ...]:
    """Return the block key for a scenario_tuple under ``policy``.

    Raises
    ------
    SplitError
        If ``policy`` is unknown.
    """
    if policy not in BLOCK_POLICY_FIELDS:
        raise SplitError(f"unknown block policy {policy!r}; known: {sorted(BLOCK_POLICY_FIELDS)!r}")
    return tuple(_tuple_field(scenario_tuple, f) for f in BLOCK_POLICY_FIELDS[policy])


def _block_key_str(key: tuple[Any, ...]) -> str:
    """Stable, sortable string form of a block key (JSON-safe map key)."""
    return "|".join("" if part is None else str(part) for part in key)


# ---------------------------------------------------------------------------
# Scenario indexing
# ---------------------------------------------------------------------------


def _iter_scenarios(release: ReleaseLike) -> list[dict[str, Any]]:
    scenarios = list(release.scenarios)
    if not scenarios:
        raise SplitError("release carries no scenarios; cannot build a split")
    return scenarios


def _scenario_id(entry: Mapping[str, Any]) -> str:
    sid = entry.get("scenario_id")
    if not isinstance(sid, str) or not sid:
        raise SplitError(f"scenario entry missing a string scenario_id: {entry!r}")
    return sid


def _scenario_tuple(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    tup = entry.get("scenario_tuple")
    if not isinstance(tup, Mapping):
        raise SplitError(f"scenario {entry.get('scenario_id')!r} missing a scenario_tuple mapping")
    return tup


def _group_blocks(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    include_errored: bool,
) -> dict[str, list[str]]:
    """Group scenario ids into blocks under ``policy``.

    Errored scenarios (``error != None``) are excluded unless
    ``include_errored`` -- the verifier trains only on legs that ran to
    completion, matching :func:`attacks.impact.replay._select_scenarios`.
    Block lists are sorted by scenario id for determinism.
    """
    blocks: dict[str, list[str]] = {}
    for entry in scenarios:
        if not include_errored and entry.get("error") is not None:
            continue
        sid = _scenario_id(entry)
        key = block_key(_scenario_tuple(entry), policy=policy)
        blocks.setdefault(_block_key_str(key), []).append(sid)
    if not blocks:
        raise SplitError("no completed scenarios remain after error filtering")
    for sid_list in blocks.values():
        sid_list.sort()
    return blocks


def _assign_blocks_to_bins(block_keys: Sequence[str], *, n_bins: int, seed: int) -> np.ndarray:
    """Deterministically assign sorted block keys to ``n_bins`` bins.

    Returns a ``(len(block_keys),)`` int array where entry ``i`` is the bin
    of ``sorted(block_keys)[i]``. A seeded permutation of the sorted order
    is round-robin-assigned (``rank % n_bins``) so bins are size-balanced
    and the assignment is byte-stable across runs at fixed ``seed``.
    """
    n = len(block_keys)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)  # perm[rank] -> sorted-index placed at that rank
    bin_of_sorted = np.empty(n, dtype=np.int64)
    bin_of_sorted[perm] = np.arange(n, dtype=np.int64) % n_bins
    return bin_of_sorted


# ---------------------------------------------------------------------------
# Blocked K-fold
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitPlan:
    """A deterministic blocked K-fold assignment over release scenarios.

    Attributes
    ----------
    kind
        Always ``"blocked_kfold"``.
    folds
        Number of folds ``K``.
    seed
        Assignment seed.
    block_policy
        The :data:`BLOCK_POLICY_FIELDS` policy used.
    block_key_fields
        The ordered scenario_tuple fields the block key was built from.
    scenario_fold
        ``scenario_id -> fold index`` (0-based).
    blocks
        ``block_key_str -> sorted list of scenario ids`` in that block.
    fold_of_block
        ``block_key_str -> fold index``.
    n_scenarios, n_blocks
        Cardinalities (post error-filtering).
    """

    kind: str
    folds: int
    seed: int
    block_policy: str
    block_key_fields: tuple[str, ...]
    scenario_fold: dict[str, int]
    blocks: dict[str, list[str]]
    fold_of_block: dict[str, int]
    n_scenarios: int
    n_blocks: int

    def fold_scenarios(self, fold: int) -> list[str]:
        """Sorted scenario ids assigned to ``fold``."""
        if not (0 <= fold < self.folds):
            raise SplitError(f"fold {fold} out of range [0, {self.folds})")
        return sorted(sid for sid, f in self.scenario_fold.items() if f == fold)

    def train_val_test(
        self, test_fold: int, *, val_fold: int | None = None
    ) -> tuple[list[str], list[str], list[str]]:
        """Return ``(train_ids, val_ids, test_ids)`` for one CV fold.

        ``test`` is ``test_fold``. ``val`` defaults to ``(test_fold + 1) %
        folds`` when ``folds >= 3`` (so train/val/test stay disjoint); with
        ``folds == 2`` there is no room for a distinct val fold and ``val``
        is empty unless one is named explicitly. ``train`` is every other
        fold.
        """
        if not (0 <= test_fold < self.folds):
            raise SplitError(f"test_fold {test_fold} out of range [0, {self.folds})")
        if val_fold is None and self.folds >= 3:
            val_fold = (test_fold + 1) % self.folds
        if val_fold is not None:
            if not (0 <= val_fold < self.folds):
                raise SplitError(f"val_fold {val_fold} out of range [0, {self.folds})")
            if val_fold == test_fold:
                raise SplitError("val_fold must differ from test_fold")
        test_ids = self.fold_scenarios(test_fold)
        val_ids = self.fold_scenarios(val_fold) if val_fold is not None else []
        excluded = {test_fold} | ({val_fold} if val_fold is not None else set())
        train_ids = sorted(sid for sid, f in self.scenario_fold.items() if f not in excluded)
        return train_ids, val_ids, test_ids

    def provenance(self) -> dict[str, Any]:
        """JSON- and sort-friendly provenance block."""
        fold_sizes = [len(self.fold_scenarios(f)) for f in range(self.folds)]
        return {
            "kind": self.kind,
            "folds": int(self.folds),
            "seed": int(self.seed),
            "block_policy": self.block_policy,
            "block_key_fields": list(self.block_key_fields),
            "n_scenarios": int(self.n_scenarios),
            "n_blocks": int(self.n_blocks),
            "fold_sizes": fold_sizes,
        }


def make_splits(
    release: ReleaseLike,
    *,
    folds: int = 5,
    seed: int = 0,
    block_policy: str = DEFAULT_BLOCK_POLICY,
    include_errored: bool = False,
) -> SplitPlan:
    """Build a deterministic blocked K-fold plan over ``release``.

    Parameters
    ----------
    release
        Loaded frozen release (duck-typed :class:`ReleaseLike`).
    folds
        Number of folds ``K`` (``>= 2`` and ``<= n_blocks``).
    seed
        Assignment seed; fixes the block->fold permutation.
    block_policy
        One of :data:`BLOCK_POLICY_FIELDS`. Default ``"pair_group"``
        co-locates every paired leg-set (no paired-leg leakage).
    include_errored
        Keep scenarios whose manifest ``error`` is set. Default drops them.

    Returns
    -------
    SplitPlan

    Raises
    ------
    SplitError
        On a bad ``folds``/``block_policy`` or an empty release.
    """
    if folds < 2:
        raise SplitError(f"folds must be >= 2, got {folds}")
    scenarios = _iter_scenarios(release)
    blocks = _group_blocks(scenarios, policy=block_policy, include_errored=include_errored)
    if folds > len(blocks):
        raise SplitError(
            f"folds={folds} exceeds n_blocks={len(blocks)} under policy "
            f"{block_policy!r}; use fewer folds or a finer block policy"
        )

    sorted_block_keys = sorted(blocks)
    bin_of_sorted = _assign_blocks_to_bins(sorted_block_keys, n_bins=folds, seed=seed)

    fold_of_block: dict[str, int] = {}
    scenario_fold: dict[str, int] = {}
    for i, bkey in enumerate(sorted_block_keys):
        fold = int(bin_of_sorted[i])
        fold_of_block[bkey] = fold
        for sid in blocks[bkey]:
            scenario_fold[sid] = fold

    return SplitPlan(
        kind="blocked_kfold",
        folds=int(folds),
        seed=int(seed),
        block_policy=block_policy,
        block_key_fields=BLOCK_POLICY_FIELDS[block_policy],
        scenario_fold=scenario_fold,
        blocks=blocks,
        fold_of_block=fold_of_block,
        n_scenarios=len(scenario_fold),
        n_blocks=len(blocks),
    )


# ---------------------------------------------------------------------------
# OOD by attack family
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OODAttackSplit:
    """Train-on-seen / test-on-unseen-attack-family partition.

    Held-out-family attacked scenarios go entirely to ``test``; seen-family
    attacked scenarios split ``train``/``val``. Benign (null) scenarios are
    partitioned disjointly across ``train``/``val``/``test`` by their block,
    so the eval set carries honest references while no honest leg straddles
    the train/test boundary.

    Attributes
    ----------
    kind
        Always ``"ood_by_attack_family"``.
    held_out_families
        Families reserved for the test set (unseen shapes).
    train_families
        Attack families present in the training set.
    seed, val_fraction, benign_test_fraction, block_policy
        Reproducibility knobs (see :func:`make_ood_attack_split`).
    train_ids, val_ids, test_ids
        Sorted, disjoint scenario-id lists.
    """

    kind: str
    held_out_families: tuple[str, ...]
    train_families: tuple[str, ...]
    seed: int
    val_fraction: float
    benign_test_fraction: float
    block_policy: str
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    def provenance(self) -> dict[str, Any]:
        """JSON- and sort-friendly provenance block."""
        return {
            "kind": self.kind,
            "held_out_families": list(self.held_out_families),
            "train_families": list(self.train_families),
            "seed": int(self.seed),
            "val_fraction": float(self.val_fraction),
            "benign_test_fraction": float(self.benign_test_fraction),
            "block_policy": self.block_policy,
            "n_train": len(self.train_ids),
            "n_val": len(self.val_ids),
            "n_test": len(self.test_ids),
        }


def _family_of_entry(entry: Mapping[str, Any]) -> str:
    return attack_family(str(_scenario_tuple(entry).get("attack")))


def make_ood_attack_split(
    release: ReleaseLike,
    held_out_families: Iterable[str],
    *,
    seed: int = 0,
    val_fraction: float = 0.2,
    benign_test_fraction: float = 0.2,
    block_policy: str = DEFAULT_BLOCK_POLICY,
    include_errored: bool = False,
) -> OODAttackSplit:
    """Build an OOD-by-attack-family split for generalization reporting.

    Parameters
    ----------
    release
        Loaded frozen release (duck-typed :class:`ReleaseLike`).
    held_out_families
        Attack families reserved for the test set (e.g.
        ``["oscillatory", "targeted_tail"]``). ``"benign"`` may not be held
        out -- honest legs must appear on both sides.
    seed
        Seed for the benign block partition and the seen-family train/val
        split.
    val_fraction
        Fraction of seen-family *blocks* routed to validation.
    benign_test_fraction
        Fraction of benign *blocks* routed to the test set (so the eval set
        has honest references). The remaining benign blocks split
        train/val by ``val_fraction``.
    block_policy
        Block policy for benign / seen-family partitioning (default
        ``"pair_group"``).
    include_errored
        Keep errored scenarios. Default drops them.

    Returns
    -------
    OODAttackSplit

    Raises
    ------
    SplitError
        On empty/degenerate configuration, an unknown family, or a
        held-out set that leaves no training family.
    """
    held = tuple(dict.fromkeys(held_out_families))  # dedupe, preserve order
    if not held:
        raise SplitError("held_out_families is empty; nothing to hold out")
    known_families = set(ATTACK_FAMILIES.values())
    unknown = [f for f in held if f not in known_families]
    if unknown:
        raise SplitError(
            f"unknown held-out families {unknown!r}; known: {sorted(known_families)!r}"
        )
    if "benign" in held:
        raise SplitError("cannot hold out the 'benign' family; honest legs must be on both sides")
    if not (0.0 <= val_fraction < 1.0):
        raise SplitError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if not (0.0 <= benign_test_fraction < 1.0):
        raise SplitError(f"benign_test_fraction must be in [0, 1), got {benign_test_fraction}")

    scenarios = _iter_scenarios(release)
    completed = [e for e in scenarios if include_errored or e.get("error") is None]
    if not completed:
        raise SplitError("no completed scenarios remain after error filtering")

    held_set = set(held)
    seen_families = {
        fam for e in completed if (fam := _family_of_entry(e)) not in held_set and fam != "benign"
    }
    if not seen_families:
        raise SplitError(
            "holding out these families leaves no seen attack family to train on: "
            f"{sorted(held_set)!r}"
        )

    # Partition benign blocks disjointly into test / (train|val).
    benign_entries = [e for e in completed if _family_of_entry(e) == "benign"]
    benign_blocks = _group_blocks(benign_entries, policy=block_policy, include_errored=True)
    benign_keys = sorted(benign_blocks)
    test_bins = _assign_blocks_to_bins(
        benign_keys, n_bins=_frac_bins(benign_test_fraction), seed=seed
    )
    benign_train_val_keys: list[str] = []
    benign_test_ids: list[str] = []
    for i, bkey in enumerate(benign_keys):
        if benign_test_fraction > 0.0 and test_bins[i] == 0:
            benign_test_ids.extend(benign_blocks[bkey])
        else:
            benign_train_val_keys.append(bkey)

    benign_train_ids, benign_val_ids = _split_train_val(
        {k: benign_blocks[k] for k in benign_train_val_keys},
        val_fraction=val_fraction,
        seed=seed + 1,
    )

    # Seen-family attacked blocks split train/val (never test).
    seen_entries = [
        e for e in completed if (fam := _family_of_entry(e)) not in held_set and fam != "benign"
    ]
    seen_blocks = _group_blocks(seen_entries, policy="scenario", include_errored=True)
    seen_train_ids, seen_val_ids = _split_train_val(
        seen_blocks, val_fraction=val_fraction, seed=seed + 2
    )

    # Held-out-family attacked scenarios -> test entirely.
    held_test_ids = sorted(_scenario_id(e) for e in completed if _family_of_entry(e) in held_set)

    train_ids = tuple(sorted(seen_train_ids + benign_train_ids))
    val_ids = tuple(sorted(seen_val_ids + benign_val_ids))
    test_ids = tuple(sorted(held_test_ids + benign_test_ids))

    _assert_disjoint(train_ids, val_ids, test_ids)

    return OODAttackSplit(
        kind="ood_by_attack_family",
        held_out_families=held,
        train_families=tuple(sorted(seen_families)),
        seed=int(seed),
        val_fraction=float(val_fraction),
        benign_test_fraction=float(benign_test_fraction),
        block_policy=block_policy,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
    )


def _frac_bins(fraction: float) -> int:
    """Bin count whose bin-0 share approximates ``fraction`` (>= 2 bins).

    ``benign_test_fraction=0.2`` -> 5 bins (bin 0 ~= 20%). ``0.0`` short-
    circuits at the call site, but we still return a valid ``>= 2`` here.
    """
    if fraction <= 0.0:
        return 2
    return max(2, round(1.0 / fraction))


def _split_train_val(
    blocks: Mapping[str, list[str]],
    *,
    val_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Split blocks into (train_ids, val_ids) by seeded bin-0 = val."""
    keys = sorted(blocks)
    if not keys:
        return [], []
    if val_fraction <= 0.0:
        return sorted(sid for k in keys for sid in blocks[k]), []
    bins = _assign_blocks_to_bins(keys, n_bins=_frac_bins(val_fraction), seed=seed)
    train_ids: list[str] = []
    val_ids: list[str] = []
    for i, k in enumerate(keys):
        (val_ids if bins[i] == 0 else train_ids).extend(blocks[k])
    return sorted(train_ids), sorted(val_ids)


def _assert_disjoint(*id_lists: Sequence[str]) -> None:
    seen: dict[str, int] = {}
    for part, ids in enumerate(id_lists):
        for sid in ids:
            if sid in seen and seen[sid] != part:
                raise SplitError(
                    f"scenario {sid!r} leaked across split partitions {seen[sid]} and {part}"
                )
            seen[sid] = part
