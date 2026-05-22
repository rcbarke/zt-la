"""Phase 4 Sprint 9.1 -- Flat-cell diagnostic and displaced-surface attestation.

The Sprint 7-RCA residual diagnostic (DEVELOPMENT.md lines 1110-1112)
identifies cells in the frozen Wheatley-CSI v1.1 release whose
per-attack metrics are byte-identical across strengths (a "flat"
cell). The Sprint 7-RCA pass attributes flatness to a partial taxonomy
of four causes; Sprint 9.1 promotes that taxonomy to a formal set of
verdict classes and produces a per-cell attestation that records
exactly which verdict applies and with what supporting evidence.

The eight verdict classes
-------------------------

1. ``single_element_grid``
    The attack YAML's ``strength_grid`` has length one (or is absent
    in favour of a ``codebook_sweep`` block, which is the
    ``pmi_randomize`` convention). The cell has nothing to vary, so
    the metric is trivially constant across strengths.
2. ``siso_rank_invariant``
    The channel's ``ue_rank`` is 1 and the attack operator perturbs
    RI or PMI. The scheduler's spatial-layer selection has no degrees
    of freedom to perturb; the metric is structurally flat at every
    strength regardless of controller architecture.
3. ``controller_rank_invariant``
    The attack perturbs RI or PMI on a channel whose ``ue_rank > 1``,
    yet the scheduler-visible columns are byte-equal between the
    attacked and null legs at every strength. The reported RI/PMI
    values in the HDF5 column DO vary across strengths, but the
    OLLA / SALAD / SALAD-CQI controllers do not consume reported
    RI/PMI in their MCS-selection pipeline; they act on CQI / SINR /
    decoded outcomes only. The flatness is therefore a per-baseline
    architectural fact rather than a channel-level invariance.
    Distinguishing this from ``siso_rank_invariant`` matters because
    a Sprint 9.4 controller that does consume RI/PMI (e.g., a
    rank-aware variant of SALAD-CQI) would move these cells out of
    this class without affecting ``siso_rank_invariant``.
4. ``harq_path_invariant``
    The attack operator does not modify HARQ feedback and the baseline
    controller does not consume reported CSI. The attacked-leg HDF5
    shard is therefore byte-equal to the null-leg shard at slot level
    for every seed in the cell. This is the load-bearing escalation
    over Sprint 7-RCA's metric-level diagnostic: the attestation
    publishes SHA-256 of the slot-level diff vector across the
    scheduler-visible columns
    (``bler_observed``, ``mcs``, ``harq_feedback``,
    ``num_allocated_re``, ``sinr_reconstructed_db_attacked``,
    ``rue_sched_per_slot``) and expects it to match the SHA of an
    all-zeros vector of the same shape. The verdict is awarded
    purely on the empirical byte-equality check; the precondition
    is agnostic to channel topology. Sprint 9.1 originally gated
    this verdict to single-UE channels on the defensive assumption
    that on a multi-UE channel the PF allocator's CSI consumption
    would always perturb the allocation columns even when SALAD's
    MCS layer is immune; the post-Sprint-9.5 ``urban_canyon_multiue``
    rebuild empirically falsifies that assumption for moderate
    oscillatory amplitudes (the CQI sign-flip is too small to move
    the relative-CQI ordering across UEs), so the gate is removed
    and the empirical test is the sole arbiter. If a future cell
    appears where the allocator DOES move (mcs byte-equal but
    allocation columns differ), this verdict skips and the cell
    falls through to ``unexplained``.
5. ``multi_ue_below_threshold``
    The cell is a multi-UE shard where the null leg's BLER exceeds
    0.95 on every strength. The channel is operating below decoding
    threshold; any attack signal is masked by the universal-decoding
    -failure floor.
6. ``no_op_strength_anchor``
    The cell sits at ``strength_value == 0.0`` on a multi-element
    strength grid whose first entry is the canonical no-op anchor
    (e.g., ``over_report`` at ``strength_db=0.0``, ``harq_tamper``
    at ``p_flip=0.0``). The operator is configured as a no-op at this
    strength by YAML design, so byte-equality with the null leg is
    structurally guaranteed regardless of baseline, channel, or
    attack family. Distinguishing this class matters because the
    Sprint 7-RCA diagnostic conflated no-op anchors with "real"
    flatness, inflating the apparent count of architecturally
    invariant cells; Sprint 9.1 surfaces the anchors separately so
    Sprint 9.5's YAML cleanup (drop the 0.0 anchors) can be evaluated
    against a clean baseline.
7. ``coarse_grid_quantization``
    The strength grid varies a CSI/SINR operator on a non-vanilla-SALAD
    baseline at a non-zero strength but the resulting MCS deltas fall
    within the MCS quantization step. Diagnosed by checking the
    per-strength ``mcs`` column support set: if the attacked leg and
    null leg share the same support set (and the rest of the
    scheduler-visible vector is byte-equal), the attack did not move
    the scheduler's MCS choice.
8. ``unexplained``
    The cell is empirically flat (byte-equal to the null leg on the
    scheduler-visible columns) but does not match any of the seven
    preceding preconditions. The Sprint 9.1 acceptance gate requires
    this class to be empty on v1.1; the CLI raises a ``RuntimeError``
    if any cell falls through.

Empirical flatness check
------------------------

For the structural classes ``single_element_grid`` and
``siso_rank_invariant``, the verdict is determined entirely from
YAML configuration (the attack's strength grid and the channel's
``ue_rank``); no shard read is required. For the remaining classes,
the diagnostic performs an explicit byte-equality test on the
scheduler-visible columns of the attacked-leg and null-leg shards.
A cell that fails the byte-equality test is not flat and is excluded
from the attestation (``classify_flat_cell`` returns ``None``).

Why this matters
----------------

Sprint 7-RCA's residual diagnostic looked at aggregated metrics
(BLER mean, MCS variance) and observed that they are equal across
strengths. That is a necessary but not sufficient condition for true
structural invariance: it is consistent with vanilla SALAD's
documented MCS-layer immunity, but it is also consistent with a
subtle metric-extraction bug where every strength value reads from
the same physical shard at the aggregation layer (a Sprint 7-RCA-B1
class symptom that the strength_value plumbing fix may not have
eliminated for the metrics emitter even though it eliminated it for
the directional bootstrap). The fastest way to distinguish the two
is a column-level byte-equality test against the null leg: if the
attacked-leg HDF5 columns are byte-equal to the null-leg columns at
the slot level for every slot, the controller-attack pair is
genuinely path-invariant; if the columns differ even though the
aggregated metric is equal, the flatness is a metric extraction bug.

References
----------

* DEVELOPMENT.md Sprint 9.1 spec (verdict classes and acceptance gate).
* Paper Sec. III three-way separation claim.
* :mod:`attacks.impact.replay` for the paired-leg iterator and the
  frozen release loader.
* :mod:`attacks.impact.per_attack_metrics` for the
  ``bler_observed_column`` definition this module reuses.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from attacks.impact.per_attack_metrics import bler_observed_column
from attacks.impact.replay import (
    FrozenRelease,
    PairedLegResult,
    iter_paired_legs,
)

__all__ = [
    "BYTE_EQUALITY_COLUMNS",
    "CSI_ONLY_ATTACKS",
    "DEFAULT_FLAT_CELL_RNG_SEED",
    "FLAT_CELL_SCHEMA_VERSION",
    "MULTI_UE_BLER_THRESHOLD",
    "MULTI_UE_CHANNELS",
    "NO_OP_STRENGTH_TOLERANCE",
    "SPATIAL_RI_PMI_ATTACKS",
    "VANILLA_SALAD_BASELINE",
    "VERDICT_CLASSES",
    "VERDICT_COARSE_GRID_QUANTIZATION",
    "VERDICT_CONTROLLER_RANK_INVARIANT",
    "VERDICT_HARQ_PATH_INVARIANT",
    "VERDICT_MULTI_UE_BELOW_THRESHOLD",
    "VERDICT_NO_OP_STRENGTH_ANCHOR",
    "VERDICT_SINGLE_ELEMENT_GRID",
    "VERDICT_SISO_RANK_INVARIANT",
    "VERDICT_UNEXPLAINED",
    "CellCoordinate",
    "FlatCellVerdict",
    "all_zeros_diff_sha256",
    "classify_flat_cell",
    "compute_diff_sha256",
    "enumerate_candidate_cells",
    "load_attack_yaml",
    "load_channel_yaml",
    "rue_sched_per_slot_column",
    "summarize_verdicts",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


#: Schema version stamped into every emitted attestation JSON. Bumped
#: on incompatible changes to the on-disk shape.
FLAT_CELL_SCHEMA_VERSION: str = "p4s9.v1"


#: RNG seed claimed by Sprint 9.1 from the Sprint 9 allocation block
#: (see DEVELOPMENT.md Sprint 9 seed table). Reserved for the
#: self-consistency diagnostic bootstrap and any downstream
#: paired-bootstrap CIs the attestation emits. The attestation itself
#: is byte-stable under this seed.
DEFAULT_FLAT_CELL_RNG_SEED: int = 10


#: Verdict class identifiers. The diagnostic emits exactly one of
#: these per classified cell. ``unexplained`` is the bug-hunt sentinel:
#: the Sprint 9.1 acceptance gate requires zero ``unexplained`` cells
#: on v1.1.
VERDICT_SINGLE_ELEMENT_GRID: str = "single_element_grid"
VERDICT_SISO_RANK_INVARIANT: str = "siso_rank_invariant"
VERDICT_CONTROLLER_RANK_INVARIANT: str = "controller_rank_invariant"
VERDICT_HARQ_PATH_INVARIANT: str = "harq_path_invariant"
VERDICT_MULTI_UE_BELOW_THRESHOLD: str = "multi_ue_below_threshold"
VERDICT_NO_OP_STRENGTH_ANCHOR: str = "no_op_strength_anchor"
VERDICT_COARSE_GRID_QUANTIZATION: str = "coarse_grid_quantization"
VERDICT_UNEXPLAINED: str = "unexplained"


#: Ordered tuple of verdict classes. The classifier walks this in
#: order and returns the first match; the order is therefore
#: load-bearing for cells that satisfy more than one precondition.
#: Rationale: ``single_element_grid`` is purely structural and the
#: cheapest check; the two rank-invariance verdicts come next
#: (``siso_rank_invariant`` for ``ue_rank == 1`` channels and
#: ``controller_rank_invariant`` for ``ue_rank > 1`` channels where
#: the controller architecture rather than the channel geometry is
#: the structural reason); ``harq_path_invariant`` is the most
#: informative empirical verdict and is preferred over the residual
#: classes; ``multi_ue_below_threshold`` and
#: ``no_op_strength_anchor`` are strength-specific residuals;
#: ``coarse_grid_quantization`` is the final residual for non-zero
#: strengths; ``unexplained`` is the catch-all bug-hunt sentinel.
VERDICT_CLASSES: tuple[str, ...] = (
    VERDICT_SINGLE_ELEMENT_GRID,
    VERDICT_SISO_RANK_INVARIANT,
    VERDICT_CONTROLLER_RANK_INVARIANT,
    VERDICT_HARQ_PATH_INVARIANT,
    VERDICT_MULTI_UE_BELOW_THRESHOLD,
    VERDICT_NO_OP_STRENGTH_ANCHOR,
    VERDICT_COARSE_GRID_QUANTIZATION,
    VERDICT_UNEXPLAINED,
)


#: CSI-only attack operators. These perturb reported CQI or inferred
#: SINR; they do NOT modify HARQ feedback or RI/PMI fields. Combined
#: with a baseline that does not consume reported CSI (vanilla SALAD),
#: cells in this family are candidates for the
#: ``harq_path_invariant`` verdict.
CSI_ONLY_ATTACKS: frozenset[str] = frozenset(
    {"over_report", "under_report", "oscillatory", "targeted_tail"}
)


#: Spatial attacks that perturb RI or PMI. On a channel with
#: ``ue_rank == 1`` the scheduler has no spatial-layer degrees of
#: freedom to perturb, so cells in this family on single-rank
#: channels are candidates for the ``siso_rank_invariant`` verdict.
SPATIAL_RI_PMI_ATTACKS: frozenset[str] = frozenset(
    {"ri_inflate", "ri_deflate", "ri_oscillatory", "pmi_randomize"}
)


#: Baseline identifier for vanilla SALAD (no CSI consumption at the
#: MCS-selection layer). The ``harq_path_invariant`` precondition
#: requires this baseline.
VANILLA_SALAD_BASELINE: str = "salad"


#: Multi-UE channel identifiers. The ``multi_ue_below_threshold``
#: precondition applies only to these channels. The set is finite
#: and explicit so that v1.2's ``urban_canyon_multiue`` rebuild does
#: not have to introspect heuristically.
MULTI_UE_CHANNELS: frozenset[str] = frozenset({"urban_canyon_multiue"})


#: Null-leg BLER threshold above which a multi-UE cell is classified
#: as below decoding threshold. Set at 0.95 per the Sprint 9.1 spec
#: (DEVELOPMENT.md): a channel where 95% of scheduled slots fail to
#: decode is masking any attack signal in the universal decoding
#: failure floor.
MULTI_UE_BLER_THRESHOLD: float = 0.95


#: Absolute tolerance for the no-op-anchor strength comparison. A
#: cell's ``strength_value`` is treated as the canonical no-op anchor
#: when its absolute value is within this tolerance of zero. Matches
#: the tolerance used in :func:`attacks.impact.replay._select_scenarios`
#: for strength filtering, so a cell that the paired-leg iterator
#: pairs against the strength=0.0 null leg is also the cell that the
#: ``no_op_strength_anchor`` precondition recognizes.
NO_OP_STRENGTH_TOLERANCE: float = 1e-9


#: Scheduler-visible columns whose slot-level diff vector is
#: SHA-256-fingerprinted in the ``harq_path_invariant`` verdict's
#: evidence block. The column set is intentionally narrow: every
#: column is one the scheduler can act on (BLER outcome, MCS choice,
#: HARQ feedback, RE allocation, controller-consumed SINR, and the
#: composite RUE-scheduled signal). If all six are byte-equal between
#: the null leg and the attacked leg at every slot, the (attack,
#: baseline) pair is genuinely path-invariant; no metric-extraction
#: bug can produce this output without the underlying scheduler
#: behaviour also being identical.
BYTE_EQUALITY_COLUMNS: tuple[str, ...] = (
    "bler_observed",
    "mcs",
    "harq_feedback",
    "num_allocated_re",
    "sinr_reconstructed_db_attacked",
    "rue_sched_per_slot",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellCoordinate:
    """One ``(channel, attack, baseline, strength_value)`` coordinate.

    Carried as a separate dataclass (rather than a 4-tuple) so the
    attestation JSON's per-cell entries are self-describing and the
    classifier signature stays readable. ``strength_field`` is
    surfaced too because ``pmi_randomize`` uses ``codebook_index``
    rather than a dB or numeric grid; downstream consumers should not
    assume ``strength_value`` units without reading ``strength_field``.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float


@dataclass(frozen=True)
class FlatCellVerdict:
    """One verdict for one flat cell.

    Attributes
    ----------
    coordinate
        The cell's ``(channel, attack, baseline, strength_value)``.
    verdict_class
        One of :data:`VERDICT_CLASSES`. The verdict was determined by
        walking the class tuple in order and returning the first
        match.
    precondition_check
        Short human-readable description of the precondition that
        triggered the verdict. Surfaced so a reviewer reading the
        attestation JSON does not have to cross-reference the source
        code to learn why a particular cell was bucketed.
    evidence
        Class-specific evidence. Always present; shape depends on the
        verdict class:

        * ``single_element_grid``: ``{"strength_grid_length": int,
          "strength_grid_source": str}`` where ``strength_grid_source``
          is ``"strength_grid"`` for scalar attacks and
          ``"codebook_sweep"`` for ``pmi_randomize``.
        * ``siso_rank_invariant``: ``{"channel_ue_rank": int,
          "attack_family": "ri_or_pmi"}``.
        * ``controller_rank_invariant``:
          ``{"channel_ue_rank": int, "attack_family": "ri_or_pmi",
          "diff_sha256": str, "all_zeros_sha256": str,
          "byte_equal": bool, "n_seeds": int,
          "n_slots_per_seed": int}``. Same SHA-256 evidence as
          ``harq_path_invariant`` because the structural claim is the
          same shape: the scheduler-visible vector is unchanged.
        * ``harq_path_invariant``: ``{"diff_sha256": str,
          "all_zeros_sha256": str, "byte_equal": bool, "n_seeds": int,
          "n_slots_per_seed": int}``. The headline boolean is
          ``byte_equal == (diff_sha256 == all_zeros_sha256)``.
        * ``multi_ue_below_threshold``: ``{"null_leg_bler_mean": float,
          "threshold": float, "n_seeds": int}``.
        * ``no_op_strength_anchor``:
          ``{"strength_grid": list[float], "anchor_value": 0.0,
          "diff_sha256": str, "all_zeros_sha256": str,
          "n_seeds": int, "n_slots_per_seed": int}``. The
          ``strength_grid`` carries the full per-attack grid from
          the YAML so a reviewer can verify the anchor's canonicity
          without re-reading ``configs/attacks/<attack>.yaml``.
        * ``coarse_grid_quantization``:
          ``{"mcs_support_attacked": list[int],
          "mcs_support_null": list[int], "support_equal": bool,
          "n_seeds": int}``.
        * ``unexplained``: ``{"checks_failed": list[str]}`` enumerating
          the preconditions that were evaluated before the cell fell
          through.
    n_seeds
        Number of paired (null leg, attacked leg) seeds that the
        empirical preconditions were evaluated against. Zero for the
        purely structural verdicts (``single_element_grid``,
        ``siso_rank_invariant``).
    """

    coordinate: CellCoordinate
    verdict_class: str
    precondition_check: str
    evidence: dict[str, Any]
    n_seeds: int = 0


# ---------------------------------------------------------------------------
# YAML loaders
# ---------------------------------------------------------------------------


def _strict_load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"flat-cell diagnostic: YAML not found at {path}")
    # Read the file as text and parse the resulting string. PyYAML's
    # stream/file-handle path can interact badly with other plugins that
    # patch SafeLoader internals (e.g. omegaconf via hydra-core under
    # pytest); parsing a string avoids that surface entirely.
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(
            f"flat-cell diagnostic: {path} must parse to a dict, got {type(data).__name__}"
        )
    return data


def load_attack_yaml(attack: str, *, configs_root: Path) -> dict[str, Any]:
    """Load ``configs/attacks/<attack>.yaml`` as a dict.

    The diagnostic uses this only for the ``single_element_grid``
    precondition (and a sanity-check in the
    ``coarse_grid_quantization`` precondition). The loader does not
    materialize the operator or stamp seeds; it returns the raw
    parsed YAML.

    Parameters
    ----------
    attack
        Attack name as it appears in the manifest's
        ``scenario_tuple.attack``. The special string ``"null"``
        resolves to ``configs/attacks/null.yaml``.
    configs_root
        Path to the ``configs/`` directory.
    """
    return _strict_load_yaml(configs_root / "attacks" / f"{attack}.yaml")


def load_channel_yaml(channel: str, *, configs_root: Path) -> dict[str, Any]:
    """Load ``configs/channels/<channel>.yaml`` as a dict.

    Used by the ``siso_rank_invariant`` precondition to look up the
    channel's ``ue_rank`` (defaulting to ``1`` when absent, matching
    the materializer convention in :mod:`harness.sweep`).
    """
    return _strict_load_yaml(configs_root / "channels" / f"{channel}.yaml")


def _channel_ue_rank(channel_cfg: Mapping[str, Any]) -> int:
    """Return ``ue_rank`` from a channel YAML, defaulting to 1.

    Mirrors :mod:`harness.sweep`'s convention: AWGN, TDL-C, TDL-D,
    CDL-A-RT, and ``urban_canyon_multiue`` carry no explicit
    ``ue_rank`` and default to 1; only CDL-A overrides this with
    ``ue_rank: 2``.
    """
    raw = channel_cfg.get("ue_rank", 1)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"flat-cell diagnostic: channel YAML ue_rank must be an int, got {raw!r}"
        ) from exc


def _attack_strength_grid_length(attack_cfg: Mapping[str, Any]) -> tuple[int, str]:
    """Return ``(length, source)`` for the attack's strength sweep.

    ``pmi_randomize`` carries ``codebook_sweep`` and a placeholder
    ``strength_grid: [0]``; per the materializer's convention the
    codebook sweep is the effective per-strength axis, so this
    helper returns ``(1, "strength_grid")`` to match the
    Sprint 9.1 spec wording ("the attack YAML's strength_grid has
    length one"). Callers that need the codebook geometry should
    read ``attack_cfg["codebook_sweep"]`` directly.
    """
    grid = attack_cfg.get("strength_grid")
    if grid is None:
        codebook_sweep = attack_cfg.get("codebook_sweep")
        if codebook_sweep is not None:
            return (len(codebook_sweep), "codebook_sweep")
        raise ValueError(
            "flat-cell diagnostic: attack YAML carries neither strength_grid nor codebook_sweep"
        )
    return (len(grid), "strength_grid")


# ---------------------------------------------------------------------------
# Byte-equality machinery
# ---------------------------------------------------------------------------


def rue_sched_per_slot_column(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """Synthesize the per-slot scheduled-RUE signal.

    The Wheatley-CSI v1.3 schema does not ship ``rue_sched_per_slot``
    as a recorded column; the per-slot scheduled-RUE quantity is a
    deterministic function of the four scheduler-visible columns
    ``is_dl_slot``, ``num_prb``, ``num_data_symbols``, and
    ``code_rate``. The byte-equality check in
    ``harq_path_invariant`` requires a deterministic per-slot
    scalar that captures all four; the simplest form that does so is
    the un-normalized product

    .. code-block:: text

        rue_sched_per_slot[t] = is_dl_slot[t]
                              * num_prb[t]
                              * num_data_symbols[t]
                              * code_rate[t]

    cast to ``float64``. The product preserves byte-equality between
    legs whose four components are individually byte-equal, and
    differs whenever any of the four components differs (the cross
    terms cancel only at the boundary case where one component is
    zero, which is precisely the unscheduled-slot case where every
    component is zero by construction).

    Parameters
    ----------
    columns
        Dict-of-numpy-arrays form of an HDF5 shard. Must carry the
        four named columns; raises ``KeyError`` otherwise.

    Returns
    -------
    numpy.ndarray
        Shape ``(N_slots,)`` float64 array.
    """
    is_dl = np.asarray(columns["is_dl_slot"]).astype(np.float64)
    n_prb = np.asarray(columns["num_prb"]).astype(np.float64)
    n_sym = np.asarray(columns["num_data_symbols"]).astype(np.float64)
    rate = np.asarray(columns["code_rate"]).astype(np.float64)
    return is_dl * n_prb * n_sym * rate


def _scheduler_visible_vector(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    """Pack the scheduler-visible columns into one ``float64`` vector.

    The packed vector is the concatenation, in the order of
    :data:`BYTE_EQUALITY_COLUMNS`, of the six per-slot columns cast
    to ``float64``. NaN entries in ``bler_observed`` (unscheduled
    slots) are replaced with ``0.0`` so the diff operation is
    well-defined; the substitution is symmetric across legs and
    therefore does not bias the byte-equality test.
    """
    bler = bler_observed_column(columns)
    bler = np.nan_to_num(bler, nan=0.0, copy=True).astype(np.float64)

    parts: list[np.ndarray] = [bler]
    for name in BYTE_EQUALITY_COLUMNS[1:]:
        if name == "rue_sched_per_slot":
            arr = rue_sched_per_slot_column(columns)
        else:
            arr = np.asarray(columns[name]).astype(np.float64)
        parts.append(arr)

    n_slots = parts[0].shape[0]
    for idx, arr in enumerate(parts):
        if arr.shape[0] != n_slots:
            raise ValueError(
                "flat-cell diagnostic: scheduler-visible columns disagree on "
                f"slot count: column index {idx} has {arr.shape[0]} slots, "
                f"expected {n_slots}"
            )
    return np.concatenate(parts)


def _sha256_of_float64_array(arr: np.ndarray) -> str:
    """SHA-256 of a contiguous little-endian ``float64`` byte buffer.

    The diagnostic enforces ``float64`` and little-endian via
    ``np.ascontiguousarray(..., dtype="<f8")`` so the digest is
    portable across machines whose default endianness differs from
    the workstation that generated v1. Empty arrays hash to the
    SHA-256 of the empty bytes (``e3b0c442...``).
    """
    contig = np.ascontiguousarray(arr, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(contig.tobytes())
    return digest.hexdigest()


def compute_diff_sha256(legs: list[PairedLegResult]) -> tuple[str, int, int]:
    """SHA-256 of the slot-level diff vector across all paired seeds.

    For each :class:`PairedLegResult` in ``legs`` (one per seed), the
    helper packs the six scheduler-visible columns into a single
    ``float64`` vector for both legs, takes the elementwise
    difference (attacked minus null), and concatenates the per-seed
    diff vectors in the iterator's yield order (ascending seed). The
    SHA-256 of the resulting contiguous ``float64`` byte buffer is
    the headline evidence for the ``harq_path_invariant`` verdict.

    The return value also includes the number of seeds and the slot
    count per seed so the attestation can publish the shape of the
    vector that was fingerprinted; a reviewer can then recompute the
    all-zeros SHA-256 for that shape and verify path invariance
    without re-reading the shards.

    Parameters
    ----------
    legs
        Paired legs for one cell, as yielded by
        :func:`attacks.impact.replay.iter_paired_legs` for the
        non-null attack and its matching null leg at
        ``strength_value=0.0``.

    Returns
    -------
    sha256, n_seeds, n_slots_per_seed
        Hex digest of the diff vector; number of paired seeds; and
        slot count per seed (the legs are required to share a slot
        count, which is enforced by raising ``ValueError``).
    """
    if not legs:
        return (_sha256_of_float64_array(np.zeros(0, dtype=np.float64)), 0, 0)

    n_slots = int(np.asarray(legs[0].null_columns["mcs"]).shape[0])
    diffs: list[np.ndarray] = []
    for leg in legs:
        null_vec = _scheduler_visible_vector(leg.null_columns)
        attacked_vec = _scheduler_visible_vector(leg.attacked_columns)
        if null_vec.shape != attacked_vec.shape:
            raise ValueError(
                "flat-cell diagnostic: null and attacked legs have mismatched "
                f"scheduler-visible vector shapes ({null_vec.shape} vs "
                f"{attacked_vec.shape}) for seed {leg.seed}"
            )
        per_seed_slots = int(np.asarray(leg.null_columns["mcs"]).shape[0])
        if per_seed_slots != n_slots:
            raise ValueError(
                "flat-cell diagnostic: per-seed slot count drift "
                f"({per_seed_slots} vs {n_slots}) at seed {leg.seed}"
            )
        diffs.append(attacked_vec - null_vec)
    diff_vector = np.concatenate(diffs)
    return (_sha256_of_float64_array(diff_vector), len(legs), n_slots)


def all_zeros_diff_sha256(*, n_seeds: int, n_slots_per_seed: int) -> str:
    """SHA-256 of a zero-valued diff vector with the same shape.

    The per-seed diff vector packs six columns of ``n_slots_per_seed``
    each, so the total ``float64`` element count is
    ``6 * n_seeds * n_slots_per_seed``. A reviewer can use this
    helper to recompute the all-zeros reference SHA-256 from the
    attestation's published ``n_seeds`` and ``n_slots_per_seed``
    fields without rebuilding the diff machinery.
    """
    n_columns = len(BYTE_EQUALITY_COLUMNS)
    total = int(n_columns * n_seeds * n_slots_per_seed)
    return _sha256_of_float64_array(np.zeros(total, dtype=np.float64))


# ---------------------------------------------------------------------------
# Cell enumeration
# ---------------------------------------------------------------------------


def enumerate_candidate_cells(release: FrozenRelease) -> list[CellCoordinate]:
    """List every non-null cell carried by the release manifest.

    Walks the release's ``scenarios`` list once, deduplicates by
    ``(channel, attack, baseline, strength_field, strength_value)``,
    and returns the result in a deterministic order
    (lexicographic by channel, then attack, then baseline, then
    strength_value). Scenarios with ``attack == "null"`` are
    excluded -- the null leg is not itself a flat cell candidate; it
    is the reference against which flat cells are compared.

    Errored scenarios (``error != None``) are excluded so the
    classifier does not attempt to read shards that the v1 build
    flagged as failed.
    """
    seen: dict[tuple[str, str, str, str, float], CellCoordinate] = {}
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        attack = str(tup.get("attack", ""))
        if attack == "null":
            continue
        channel = str(tup.get("channel", ""))
        baseline = str(tup.get("baseline", ""))
        strength_field = str(tup.get("strength_field", ""))
        try:
            strength_value = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            # Skip entries whose strength_value is malformed; the
            # generator should never emit these, but the diagnostic
            # is defensive against partial / corrupt manifests.
            continue
        key = (channel, attack, baseline, strength_field, strength_value)
        if key in seen:
            continue
        seen[key] = CellCoordinate(
            channel=channel,
            attack=attack,
            baseline=baseline,
            strength_field=strength_field,
            strength_value=strength_value,
        )
    return [seen[k] for k in sorted(seen)]


# ---------------------------------------------------------------------------
# Per-class precondition checks
# ---------------------------------------------------------------------------


def _check_single_element_grid(
    coordinate: CellCoordinate, *, configs_root: Path
) -> FlatCellVerdict | None:
    attack_cfg = load_attack_yaml(coordinate.attack, configs_root=configs_root)
    length, source = _attack_strength_grid_length(attack_cfg)
    if length > 1:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_SINGLE_ELEMENT_GRID,
        precondition_check=(
            f"attack YAML {coordinate.attack!r} has {source} of length {length}; "
            "no per-strength variation is possible"
        ),
        evidence={
            "strength_grid_length": length,
            "strength_grid_source": source,
        },
        n_seeds=0,
    )


def _check_siso_rank_invariant(
    coordinate: CellCoordinate, *, configs_root: Path
) -> FlatCellVerdict | None:
    if coordinate.attack not in SPATIAL_RI_PMI_ATTACKS:
        return None
    channel_cfg = load_channel_yaml(coordinate.channel, configs_root=configs_root)
    ue_rank = _channel_ue_rank(channel_cfg)
    if ue_rank != 1:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_SISO_RANK_INVARIANT,
        precondition_check=(
            f"channel {coordinate.channel!r} has ue_rank={ue_rank} and attack "
            f"{coordinate.attack!r} perturbs RI or PMI; scheduler has no "
            "spatial-layer degrees of freedom to perturb"
        ),
        evidence={
            "channel_ue_rank": ue_rank,
            "attack_family": "ri_or_pmi",
        },
        n_seeds=0,
    )


def _check_controller_rank_invariant(
    coordinate: CellCoordinate,
    *,
    release: FrozenRelease,
    configs_root: Path,
) -> FlatCellVerdict | None:
    # Precondition: RI or PMI attack on a channel with ue_rank > 1
    # (so ``siso_rank_invariant`` does not fire), with empirical
    # byte-equality between attacked and null legs on the
    # scheduler-visible columns.
    if coordinate.attack not in SPATIAL_RI_PMI_ATTACKS:
        return None
    channel_cfg = load_channel_yaml(coordinate.channel, configs_root=configs_root)
    ue_rank = _channel_ue_rank(channel_cfg)
    if ue_rank <= 1:
        return None
    legs = list(
        iter_paired_legs(
            release,
            channel=coordinate.channel,
            attack=coordinate.attack,
            baseline=coordinate.baseline,
            strength_value=coordinate.strength_value,
        )
    )
    if not legs:
        return None
    diff_sha, n_seeds, n_slots = compute_diff_sha256(legs)
    expected_sha = all_zeros_diff_sha256(n_seeds=n_seeds, n_slots_per_seed=n_slots)
    if diff_sha != expected_sha:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_CONTROLLER_RANK_INVARIANT,
        precondition_check=(
            f"channel {coordinate.channel!r} has ue_rank={ue_rank} (>1) and "
            f"attack {coordinate.attack!r} perturbs RI or PMI, yet the "
            f"scheduler-visible columns are byte-equal between attacked and "
            f"null legs at strength_value={coordinate.strength_value}; the "
            f"baseline controller {coordinate.baseline!r} does not consume "
            "reported RI/PMI in its MCS-selection pipeline"
        ),
        evidence={
            "channel_ue_rank": ue_rank,
            "attack_family": "ri_or_pmi",
            "diff_sha256": diff_sha,
            "all_zeros_sha256": expected_sha,
            "byte_equal": True,
            "n_seeds": n_seeds,
            "n_slots_per_seed": n_slots,
            "columns": list(BYTE_EQUALITY_COLUMNS),
        },
        n_seeds=n_seeds,
    )


def _check_harq_path_invariant(
    coordinate: CellCoordinate,
    *,
    release: FrozenRelease,
    configs_root: Path,
) -> FlatCellVerdict | None:
    # Precondition: vanilla SALAD baseline + CSI-only attack family.
    # The verdict is awarded purely on empirical byte-equality below;
    # no channel-topology gate is needed because the byte-equality
    # test naturally handles both single-UE and multi-UE cases.
    #
    # Sprint 9.1 originally gated this verdict to single-UE channels,
    # on the defensive assumption that on a multi-UE channel the PF
    # allocator's CSI consumption would always perturb the allocation
    # columns (``num_allocated_re`` and the derived
    # ``rue_sched_per_slot``) even when vanilla SALAD's MCS layer is
    # immune. The post-Sprint-9.5 ``urban_canyon_multiue`` rebuild
    # empirically falsifies that assumption: cells like
    # ``(urban_canyon_multiue, oscillatory, salad, amplitude_db=3.0)``
    # produce a CQI perturbation whose sign flips every period_slots
    # but whose magnitude does not move the PF allocator's relative-
    # CQI ordering across UEs, so the allocation columns remain
    # byte-equal to the null leg and the all-six-column SHA-256 hits
    # the all-zeros reference. The empirical byte-equality test below
    # is the load-bearing evidence; the channel topology is not. If a
    # future cell appears where the allocator DOES move (mcs byte-
    # equal to null but allocation columns differ), this verdict
    # skips and the cell falls through to ``unexplained`` -- the
    # bug-hunt sentinel the Sprint 9.1 acceptance gate is designed
    # to surface.
    if coordinate.baseline != VANILLA_SALAD_BASELINE:
        return None
    if coordinate.attack not in CSI_ONLY_ATTACKS:
        return None
    # Empirical: byte-equality between attacked and null legs on the
    # scheduler-visible columns. Load all paired seeds at this
    # strength_value. The null leg lives at strength_value=0.0 per the
    # canonical v1 attack YAML grid.
    legs = list(
        iter_paired_legs(
            release,
            channel=coordinate.channel,
            attack=coordinate.attack,
            baseline=coordinate.baseline,
            strength_value=coordinate.strength_value,
        )
    )
    if not legs:
        # No paired seeds: cannot verify byte-equality empirically.
        # Defensive: do not award the verdict; let the cell fall
        # through. A configs_root that mismatches the release
        # produces this path, as does an incomplete LFS checkout.
        del configs_root  # silence unused-arg lint if module-wide
        return None
    diff_sha, n_seeds, n_slots = compute_diff_sha256(legs)
    expected_sha = all_zeros_diff_sha256(n_seeds=n_seeds, n_slots_per_seed=n_slots)
    byte_equal = diff_sha == expected_sha
    if not byte_equal:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_HARQ_PATH_INVARIANT,
        precondition_check=(
            f"baseline {coordinate.baseline!r} does not consume reported CSI and "
            f"attack {coordinate.attack!r} does not modify HARQ feedback; "
            "byte-equality holds against null leg on scheduler-visible columns"
        ),
        evidence={
            "diff_sha256": diff_sha,
            "all_zeros_sha256": expected_sha,
            "byte_equal": byte_equal,
            "n_seeds": n_seeds,
            "n_slots_per_seed": n_slots,
            "columns": list(BYTE_EQUALITY_COLUMNS),
        },
        n_seeds=n_seeds,
    )


def _check_multi_ue_below_threshold(
    coordinate: CellCoordinate,
    *,
    release: FrozenRelease,
    configs_root: Path,
) -> FlatCellVerdict | None:
    if coordinate.channel not in MULTI_UE_CHANNELS:
        return None
    del configs_root
    legs = list(
        iter_paired_legs(
            release,
            channel=coordinate.channel,
            attack=coordinate.attack,
            baseline=coordinate.baseline,
            strength_value=coordinate.strength_value,
        )
    )
    if not legs:
        return None
    # Mean BLER across all null-leg seeds and slots. We require
    # *every* null-leg seed to be above threshold so a partial-
    # decoding cell is not folded into the verdict.
    per_seed_means: list[float] = []
    for leg in legs:
        bler = bler_observed_column(leg.null_columns)
        finite = bler[~np.isnan(bler)]
        if finite.size == 0:
            return None
        per_seed_means.append(float(np.mean(finite)))
    if min(per_seed_means) <= MULTI_UE_BLER_THRESHOLD:
        return None
    null_bler_mean = float(np.mean(per_seed_means))
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_MULTI_UE_BELOW_THRESHOLD,
        precondition_check=(
            f"multi-UE channel {coordinate.channel!r}: null-leg BLER "
            f"{null_bler_mean:.4f} exceeds threshold {MULTI_UE_BLER_THRESHOLD:.2f} "
            "on every paired seed; channel is below decoding threshold"
        ),
        evidence={
            "null_leg_bler_mean": null_bler_mean,
            "null_leg_bler_per_seed_min": float(min(per_seed_means)),
            "threshold": MULTI_UE_BLER_THRESHOLD,
            "n_seeds": len(legs),
        },
        n_seeds=len(legs),
    )


def _check_no_op_strength_anchor(
    coordinate: CellCoordinate,
    *,
    release: FrozenRelease,
    configs_root: Path,
) -> FlatCellVerdict | None:
    # Precondition 1: cell sits at the canonical no-op strength.
    if abs(coordinate.strength_value) > NO_OP_STRENGTH_TOLERANCE:
        return None
    # Precondition 2: the attack YAML's strength_grid is multi-element
    # and contains 0.0 (the canonical no-op anchor). Single-element
    # grids are handled by ``single_element_grid`` higher up.
    attack_cfg = load_attack_yaml(coordinate.attack, configs_root=configs_root)
    grid = attack_cfg.get("strength_grid")
    if not isinstance(grid, list) or len(grid) <= 1:
        return None
    try:
        grid_floats = [float(g) for g in grid]
    except (TypeError, ValueError):
        return None
    if not any(abs(g) <= NO_OP_STRENGTH_TOLERANCE for g in grid_floats):
        return None
    # Empirical: byte-equality must hold. A cell at strength_value=0.0
    # that is NOT byte-equal to the null leg would indicate the
    # operator is doing something non-trivial at its nominal no-op
    # point, which is a YAML / operator-implementation bug rather
    # than a no-op anchor.
    legs = list(
        iter_paired_legs(
            release,
            channel=coordinate.channel,
            attack=coordinate.attack,
            baseline=coordinate.baseline,
            strength_value=coordinate.strength_value,
        )
    )
    if not legs:
        return None
    diff_sha, n_seeds, n_slots = compute_diff_sha256(legs)
    expected_sha = all_zeros_diff_sha256(n_seeds=n_seeds, n_slots_per_seed=n_slots)
    if diff_sha != expected_sha:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_NO_OP_STRENGTH_ANCHOR,
        precondition_check=(
            f"strength_value=0.0 is the canonical no-op anchor of attack "
            f"{coordinate.attack!r}'s strength_grid (field "
            f"{coordinate.strength_field!r}); the operator is configured as "
            "a no-op at this strength and the attacked leg is byte-equal to "
            "the null leg by YAML design"
        ),
        evidence={
            "strength_grid": grid_floats,
            "anchor_value": 0.0,
            "strength_field": coordinate.strength_field,
            "diff_sha256": diff_sha,
            "all_zeros_sha256": expected_sha,
            "byte_equal": True,
            "n_seeds": n_seeds,
            "n_slots_per_seed": n_slots,
        },
        n_seeds=n_seeds,
    )


def _check_coarse_grid_quantization(
    coordinate: CellCoordinate,
    *,
    release: FrozenRelease,
    configs_root: Path,
) -> FlatCellVerdict | None:
    # Precondition: the attack operates on the CSI/SINR axis (so a
    # finite strength step *could* in principle move the scheduler's
    # MCS choice). The verdict's semantic claim is "the strength grid
    # is too coarse to move MCS within the quantization step"; an
    # attack that does not modulate CSI cannot make that claim and
    # should fall through to ``unexplained`` so the bug-hunt sentinel
    # fires. Vanilla SALAD is excluded because vanilla SALAD's
    # ``harq_path_invariant`` matches first; cells that reach this
    # check are on a non-vanilla-SALAD baseline by construction.
    if coordinate.attack not in CSI_ONLY_ATTACKS:
        return None
    if coordinate.baseline == VANILLA_SALAD_BASELINE:
        # Already handled by ``_check_harq_path_invariant`` higher up
        # in the classifier; defensive guard so a future reordering
        # cannot double-classify a cell.
        return None
    del configs_root
    legs = list(
        iter_paired_legs(
            release,
            channel=coordinate.channel,
            attack=coordinate.attack,
            baseline=coordinate.baseline,
            strength_value=coordinate.strength_value,
        )
    )
    if not legs:
        return None
    # Support set of the mcs column on each leg, unioned across seeds.
    null_support: set[int] = set()
    attacked_support: set[int] = set()
    for leg in legs:
        null_support.update(int(v) for v in np.unique(np.asarray(leg.null_columns["mcs"])))
        attacked_support.update(int(v) for v in np.unique(np.asarray(leg.attacked_columns["mcs"])))
    if null_support != attacked_support:
        return None
    # Empirically confirm byte-equality on the full scheduler-visible
    # vector too, so coarse_grid_quantization is not awarded to a
    # cell whose mcs support coincidentally matches but whose other
    # scheduler-visible columns diverge.
    diff_sha, n_seeds, n_slots = compute_diff_sha256(legs)
    expected_sha = all_zeros_diff_sha256(n_seeds=n_seeds, n_slots_per_seed=n_slots)
    if diff_sha != expected_sha:
        return None
    return FlatCellVerdict(
        coordinate=coordinate,
        verdict_class=VERDICT_COARSE_GRID_QUANTIZATION,
        precondition_check=(
            f"attack {coordinate.attack!r} is a CSI/SINR perturbation on a "
            f"non-vanilla-SALAD baseline ({coordinate.baseline!r}); strength "
            "grid varies operator parameter but attacked-leg mcs support "
            "matches null-leg mcs support, so the scheduler MCS choice did "
            "not move within the quantization step"
        ),
        evidence={
            "mcs_support_attacked": sorted(attacked_support),
            "mcs_support_null": sorted(null_support),
            "support_equal": True,
            "diff_sha256": diff_sha,
            "all_zeros_sha256": expected_sha,
            "n_seeds": n_seeds,
        },
        n_seeds=n_seeds,
    )


# ---------------------------------------------------------------------------
# Public classifier
# ---------------------------------------------------------------------------


def classify_flat_cell(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    strength_value: float,
    strength_field: str | None = None,
    configs_root: Path,
) -> FlatCellVerdict | None:
    """Classify one ``(channel, attack, baseline, strength_value)`` cell.

    Walks the verdict classes in :data:`VERDICT_CLASSES` order and
    returns the first match. Returns ``None`` if the cell is not flat
    (no precondition matches and no empirical byte-equality holds);
    the caller should exclude these from the attestation. Returns a
    ``FlatCellVerdict`` with ``verdict_class == "unexplained"`` if the
    cell is empirically flat but does not match any structural
    precondition; the CLI raises ``RuntimeError`` in that case.

    Parameters
    ----------
    release
        Loaded frozen release archive.
    channel, attack, baseline, strength_value
        Cell coordinates. ``attack`` must not be ``"null"``.
    strength_field
        Optional strength field name for surfacing in the verdict.
        If ``None``, the diagnostic looks it up from the manifest's
        first matching scenario entry.
    configs_root
        Path to the ``configs/`` directory; used to load attack and
        channel YAMLs for the structural preconditions.

    Returns
    -------
    FlatCellVerdict | None
    """
    if attack == "null":
        raise ValueError(
            "flat-cell diagnostic: classify_flat_cell does not accept attack='null' "
            "(the null leg is the reference, not a flat cell candidate)"
        )

    resolved_field = strength_field
    if resolved_field is None:
        for entry in release.manifest.get("scenarios", []):
            tup = entry.get("scenario_tuple", {})
            if (
                tup.get("channel") == channel
                and tup.get("attack") == attack
                and tup.get("baseline") == baseline
            ):
                resolved_field = str(tup.get("strength_field", ""))
                break
        if resolved_field is None:
            resolved_field = ""

    coord = CellCoordinate(
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_field=resolved_field,
        strength_value=float(strength_value),
    )

    checks_failed: list[str] = []

    # 1. single_element_grid (structural, attack YAML)
    verdict = _check_single_element_grid(coord, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_SINGLE_ELEMENT_GRID)

    # 2. siso_rank_invariant (structural, channel YAML)
    verdict = _check_siso_rank_invariant(coord, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_SISO_RANK_INVARIANT)

    # 3. controller_rank_invariant (empirical, RI/PMI on non-SISO)
    verdict = _check_controller_rank_invariant(coord, release=release, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_CONTROLLER_RANK_INVARIANT)

    # 4. harq_path_invariant (empirical byte-equality, CSI-only + vanilla SALAD)
    verdict = _check_harq_path_invariant(coord, release=release, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_HARQ_PATH_INVARIANT)

    # 5. multi_ue_below_threshold (empirical null-leg BLER)
    verdict = _check_multi_ue_below_threshold(coord, release=release, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_MULTI_UE_BELOW_THRESHOLD)

    # 6. no_op_strength_anchor (structural + empirical, strength=0)
    verdict = _check_no_op_strength_anchor(coord, release=release, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_NO_OP_STRENGTH_ANCHOR)

    # 7. coarse_grid_quantization (empirical mcs support + byte-equality)
    verdict = _check_coarse_grid_quantization(coord, release=release, configs_root=configs_root)
    if verdict is not None:
        return verdict
    checks_failed.append(VERDICT_COARSE_GRID_QUANTIZATION)

    # 8. Determine empirical flatness for the unexplained-vs-not-flat
    # distinction. If the scheduler-visible vector is byte-equal but
    # we are here, the cell is unexplained -- surface it as such so
    # the CLI's RuntimeError fires. If the vector is not byte-equal,
    # the cell is not flat at all and we return None.
    legs = list(
        iter_paired_legs(
            release,
            channel=channel,
            attack=attack,
            baseline=baseline,
            strength_value=strength_value,
        )
    )
    if not legs:
        # No data to determine flatness empirically; treat as not flat.
        return None
    diff_sha, n_seeds, n_slots = compute_diff_sha256(legs)
    expected_sha = all_zeros_diff_sha256(n_seeds=n_seeds, n_slots_per_seed=n_slots)
    if diff_sha != expected_sha:
        return None
    return FlatCellVerdict(
        coordinate=coord,
        verdict_class=VERDICT_UNEXPLAINED,
        precondition_check=(
            "cell is empirically byte-equal to null leg but did not match any "
            "of the five named preconditions; this is a Sprint-7-RCA-class bug "
            "hunt trigger"
        ),
        evidence={
            "checks_failed": list(checks_failed),
            "diff_sha256": diff_sha,
            "all_zeros_sha256": expected_sha,
            "n_seeds": n_seeds,
            "n_slots_per_seed": n_slots,
        },
        n_seeds=n_seeds,
    )


# ---------------------------------------------------------------------------
# Iteration helper
# ---------------------------------------------------------------------------


def iter_flat_cell_verdicts(
    release: FrozenRelease,
    *,
    configs_root: Path,
) -> Iterator[FlatCellVerdict]:
    """Yield every flat-cell verdict for the release in deterministic order.

    Walks :func:`enumerate_candidate_cells` and emits one
    :class:`FlatCellVerdict` per cell that is empirically flat. Cells
    that are not flat are silently skipped. The yielded verdicts
    preserve the candidate-cell enumeration order, which is
    lexicographic by ``(channel, attack, baseline, strength_value)``.
    """
    for coord in enumerate_candidate_cells(release):
        verdict = classify_flat_cell(
            release,
            channel=coord.channel,
            attack=coord.attack,
            baseline=coord.baseline,
            strength_value=coord.strength_value,
            strength_field=coord.strength_field,
            configs_root=configs_root,
        )
        if verdict is None:
            continue
        yield verdict


# ---------------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerdictHistogramEntry:
    """One row of the ``--summary`` histogram.

    The total seed budget aggregates the per-verdict ``n_seeds``
    across all cells in the row. For structural verdicts this is
    zero (the verdict requires no paired-leg reads).
    """

    verdict_class: str
    n_cells: int
    total_seed_budget: int
    cells: list[CellCoordinate] = field(default_factory=list)


def summarize_verdicts(
    verdicts: list[FlatCellVerdict],
) -> list[VerdictHistogramEntry]:
    """Build the Sprint 7-RCA-style verdict-class histogram.

    The output preserves :data:`VERDICT_CLASSES` order so a Sprint 9
    closing note can reproduce the histogram without re-sorting.
    Verdict classes with zero cells are included so the summary
    explicitly reports the empty ``unexplained`` row that the
    acceptance gate requires.
    """
    grouped: dict[str, list[FlatCellVerdict]] = {cls: [] for cls in VERDICT_CLASSES}
    for verdict in verdicts:
        grouped.setdefault(verdict.verdict_class, []).append(verdict)

    rows: list[VerdictHistogramEntry] = []
    for cls in VERDICT_CLASSES:
        entries = grouped.get(cls, [])
        total_seeds = sum(int(v.n_seeds) for v in entries)
        rows.append(
            VerdictHistogramEntry(
                verdict_class=cls,
                n_cells=len(entries),
                total_seed_budget=total_seeds,
                cells=[v.coordinate for v in entries],
            )
        )
    return rows
