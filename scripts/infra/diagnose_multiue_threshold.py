"""Phase 4 Sprint 9.5 Phase A -- urban_canyon_multiue null-leg BLER threshold diagnostic.

The v1.1 urban_canyon_multiue cells all report BLER=1.0 on the null leg.
That single-number signature does not distinguish among four candidate
root causes:

* ``snr_too_low`` -- the EESM-reduced per-slot SINR distribution lies
  below the MCS-table decoding threshold by a margin that no controller
  can recover from. The expected fingerprint is a tight per-slot SINR
  distribution at a mean well below the SISO TDL-C+null operating
  point (which produces BLER 0.04). The fix is a YAML-level
  ``mean_snr_db_grid`` bump or a Sionna RT scene geometry change.
* ``mcs_dynamic_range_mismatch`` -- the controller's MCS support set
  has collapsed to a single value, indicating the OLLA / SALAD search
  never explored the table. The fingerprint is ``mcs.std() == 0``.
  The fix is a controller-side investigation (out of scope here; the
  diagnostic only labels the cell).
* ``pathloss_scale_mismatch`` -- the SINR distribution has reasonable
  variance but its mean sits in a band where small bias is amplified
  by the MCS step. Distinguished from ``snr_too_low`` by a
  Sionna-side variance signature. The fix is a Sionna RT pathloss
  export-scale calibration step.
* ``eta_doubled`` -- the RUE accounting applies the bandwidth / cyclic-
  prefix overhead factor twice, depressing every per-slot delivered
  bit by a constant factor without altering the BLER pipeline. The
  fingerprint is the inverse: BLER appears low but ``rue_good`` and
  ``rue_sched`` diverge by ~2x. This class would NOT show up as a
  BLER=1.0 cell -- but the diagnostic is conservative and still
  records the per-cell RUE_sched/RUE_good ratio so a future variant
  of this failure mode can be flagged.

The diagnostic is read-only on the v1.1 release archive: it does not
modify the manifest, does not regenerate shards, and emits one JSON
artifact at ``<output_dir>/rq1/multiue_threshold_diagnostic.json``
plus a sibling ``index.json`` carrying the SHA-256 of the payload.
The output is byte-stable under fixed seed=13 (the Sprint 9.5 Phase A
diagnostic RNG seed allocated in ``configs/sweep/v1.yaml``).

CLI usage::

    # Recommended: target the current on-disk manifest directly.
    python scripts/infra/diagnose_multiue_threshold.py \\
        --manifest dataset/wheatley_csi/manifests/v1/manifest.json \\
        --output-dir results

    # Alternative: target the current Phase-4 anchor release archive.
    # The recorded manifest_sha256 must match the on-disk manifest;
    # historical archives (024cef5d5033, 024cef5d5033, 024cef5d5033)
    # whose SHA no longer matches are rejected with a remediation hint.
    python scripts/infra/diagnose_multiue_threshold.py \\
        --release dataset/wheatley_csi/manifests/v1/release/wheatley_csi_v1__024cef5d5033.json \\
        --output-dir results

A historical release archive whose recorded ``manifest_sha256`` no
longer matches the current on-disk manifest is **not** a valid
diagnostic target -- the underlying shards have moved on. The CLI
catches this case via :class:`attacks.impact.replay.FrozenReleaseIntegrityError`
and prints a remediation hint pointing the operator at the current
manifest. The decision rule (diagnose current state, not historical)
matches the Phase A intent: the diagnostic exists to identify the
*current* root cause so the fix is targeted; historical archives
are useful for audit but not for actionable diagnosis.

The acceptance contract for the Sprint 9.5 Phase A fix (gate (k)):
post-fix, every (urban_canyon_multiue, baseline, null) cell's
mean BLER must drop below ``GATE_K_BLER_THRESHOLD`` = 0.15. This
script does NOT enforce that contract -- the gate in
``scripts/infra/check_dataset.py::gate_k_urban_canyon_multiue_null_threshold``
does. This script's role is to *diagnose* the pre-fix dataset so the
Phase A fix is targeted rather than parameter-hunting.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 9.5 Phase A.
* ``configs/channels/urban_canyon_multiue.yaml`` -- the YAML the
  Phase A fix lands in.
* ``scripts/infra/attest_flat_cells.py`` -- the Sprint 9.1 sibling
  CLI; this script follows the same diagnostic-emitter pattern.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# -- Diagnostic-side constants --------------------------------------------------

DEFAULT_DIAGNOSTIC_RNG_SEED: int = 13
"""Sprint 9.5 Phase A diagnostic RNG seed.

Distinct from every other Phase-4 sprint seed:
10 (Sprint 9.1), 11 (Sprint 9.3), 12 (Sprint 9.4),
14 (Sprint 9 closing gate G4), 15 (Sprint 9.6 figure rebuild),
16 (Sprint 9.2 MILCOM calibration). Seed 13 is reserved for this
diagnostic so a downstream consumer can re-run it without bootstrap
collisions.
"""


GATE_K_BLER_THRESHOLD: float = 0.15
"""Sprint 9.5 Phase A acceptance threshold for the null leg.

Post-fix, every (urban_canyon_multiue, baseline, null) cell's mean
BLER must fall below this value. The SISO TDL-C+OLLA+null v1.1
result is BLER 0.04; the SISO AWGN result is 0.06; mid-0.10s is a
realistic target for an urban scene with non-trivial multipath.
This constant is the single source of truth; gate (k) in
``check_dataset.py`` imports it from here.
"""


URBAN_CANYON_MULTIUE_CHANNEL: str = "urban_canyon_multiue"
"""The channel name under diagnosis."""


NULL_ATTACK: str = "null"
"""The attack label of the null leg under diagnosis."""


_DIAGNOSTIC_SCHEMA_VERSION: str = "p4s9_5.v1"
"""Diagnostic JSON schema version. Bumped on incompatible payload changes."""


# -- Verdict class enumeration --------------------------------------------------

VERDICT_SNR_TOO_LOW: str = "snr_too_low"
VERDICT_MCS_DYNAMIC_RANGE_MISMATCH: str = "mcs_dynamic_range_mismatch"
VERDICT_PATHLOSS_SCALE_MISMATCH: str = "pathloss_scale_mismatch"
VERDICT_ETA_DOUBLED: str = "eta_doubled"
VERDICT_WITHIN_THRESHOLD: str = "within_threshold"
VERDICT_UNEXPLAINED: str = "unexplained"


VERDICT_CLASSES: tuple[str, ...] = (
    VERDICT_SNR_TOO_LOW,
    VERDICT_MCS_DYNAMIC_RANGE_MISMATCH,
    VERDICT_PATHLOSS_SCALE_MISMATCH,
    VERDICT_ETA_DOUBLED,
    VERDICT_WITHIN_THRESHOLD,
    VERDICT_UNEXPLAINED,
)


# Heuristic boundaries used by ``_classify_cell``. Documented inline so
# a future diagnostic refinement only has to touch these tuneables.
_SNR_LOW_DB_MARGIN: float = -3.0
"""SINR mean (dB) below this margin from the reference operating point
gets classified ``snr_too_low``. The SISO TDL-C+OLLA+null operating
point is ~12 dB; values below 9 dB trip this verdict."""

_SNR_VARIANCE_NARROW_DB: float = 1.5
"""SINR std (dB) below this threshold is "tight", supporting the
``snr_too_low`` verdict rather than ``pathloss_scale_mismatch``."""

_SNR_EXTREME_OFFSET_DB: float = -20.0
"""SINR mean offset (dB) below this trips ``snr_too_low`` regardless
of distribution std.

The Sprint 9.5 Phase A first-pass diagnostic on the
``urban_canyon_multiue`` v1.1 cells revealed operating SINR ~ -59 dB
with std ~ 1.8 dB. The 1.8 dB std exceeds
:data:`_SNR_VARIANCE_NARROW_DB`, so the ``snr_floor_check`` rule
which requires both an offset AND a tight distribution would
not fire -- the cells fell through to ``unexplained`` even
though their root cause is obviously ``snr_too_low`` (the
SINR is 71 dB below the reference). The tight-distribution
heuristic was meant to discriminate ``snr_too_low`` from a
noisy real channel near the decoding threshold; at this offset
magnitude that discrimination is meaningless. The new rule
fires on offset magnitude alone past -20 dB, and it precedes
:data:`_SNR_LOW_DB_MARGIN` (which still handles the marginal
case).

The same rule reorder also makes ``snr_too_low`` precede
``mcs_dynamic_range_mismatch``: the v1.1 SALAD-CQI cells in the
first-pass diagnostic showed ``mcs.std() == 0`` (controller
pinned to floor MCS) but that is a *symptom* of ``snr_too_low``,
not an independent root cause. With the reordering, those cells
correctly classify as ``snr_too_low`` and the MCS collapse is
recorded as evidence.
"""

_RUE_RATIO_DOUBLED_TOLERANCE: float = 1.7
"""``rue_sched / rue_good`` ratios above this trip the
``eta_doubled`` advisory verdict."""

_REFERENCE_OPERATING_POINT_DB: float = 12.0
"""The SISO TDL-C / cdl_a_rt v1.1 mean SINR; the reference the urban-
canyon-multiue should match."""


# -- Dataclasses ----------------------------------------------------------------


@dataclass(frozen=True)
class PerCellBlerStats:
    """Per-(channel, baseline, allocator, attack) cell BLER statistics
    for one (channel, baseline, allocator) tuple under the null leg.
    """

    channel: str
    baseline: str
    allocator: str | None
    attack: str
    n_shards: int
    n_shards_skipped: int = 0
    mean_bler: float = float("nan")
    std_bler: float = float("nan")
    min_bler: float = float("nan")
    max_bler: float = float("nan")
    mean_sinr_db: float = float("nan")
    std_sinr_db: float = float("nan")
    mean_mcs: float = float("nan")
    std_mcs: float = float("nan")
    mean_rue_sched: float = float("nan")
    mean_rue_good: float = float("nan")
    verdict: str = VERDICT_UNEXPLAINED
    verdict_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiagnosticSummary:
    """Top-level diagnostic payload.

    Records the release identity (so a downstream consumer can pin
    the diagnostic to a specific frozen v1 snapshot), the diagnostic
    parameters, and the per-cell verdict list.
    """

    schema_version: str
    release_manifest_sha256: str
    release_short_sha: str
    release_sweep_name: str
    release_schema_version: str
    release_n_scenarios: int
    release_frozen_at: str
    diagnostic_rng_seed: int
    gate_k_bler_threshold: float
    cells: list[PerCellBlerStats]
    verdict_histogram: dict[str, int]
    overall_verdict: str
    overall_message: str


# -- Helpers --------------------------------------------------------------------


def _load_shard_columns(shard_path: Path) -> dict[str, Any]:
    """Read an HDF5 shard into a column dict.

    Lazy h5py / numpy imports so this module is importable on hosts
    without those packages. Mirrors
    ``attacks.impact.jain_fairness._load_shard_columns``.
    """
    import h5py
    import numpy as np

    columns: dict[str, Any] = {}
    with h5py.File(shard_path, "r") as f:
        for name in f:
            dset = f[name]
            if hasattr(dset, "shape"):
                columns[name] = np.array(dset[:], copy=True)
    return columns


def _select_urban_canyon_null_shards(release: Any) -> list[dict[str, Any]]:
    """Walk the release for ``urban_canyon_multiue`` + ``null`` shards.

    Errored scenarios (``error != None``) are excluded; the result is
    sorted by ``scenario_id`` so per-cell aggregation is deterministic.
    """
    out: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != URBAN_CANYON_MULTIUE_CHANNEL:
            continue
        if tup.get("attack") != NULL_ATTACK:
            continue
        out.append(entry)
    out.sort(key=lambda e: str(e.get("scenario_id", "")))
    return out


def _aggregate_cell(
    cell_entries: list[dict[str, Any]],
    *,
    channel: str,
    baseline: str,
    allocator: str | None,
    manifest_dir: Path,
) -> PerCellBlerStats:
    """Compute per-cell statistics over a list of shards.

    Per-shard statistics are computed via shard-level aggregation
    (one mean per shard, then cell-mean across shards). This gives a
    bias-free cell estimate even when shards have different slot
    counts. Missing or malformed shards are silently counted in
    ``n_shards_skipped`` so the diagnostic survives a partial
    release.
    """
    import numpy as np

    per_shard_bler: list[float] = []
    per_shard_sinr_db: list[float] = []
    per_shard_sinr_std: list[float] = []
    per_shard_mcs_mean: list[float] = []
    per_shard_mcs_std: list[float] = []
    per_shard_rue_sched: list[float] = []
    per_shard_rue_good: list[float] = []

    n_skipped = 0
    for entry in cell_entries:
        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = manifest_dir / shard_path.name
        if not shard_path.is_file():
            n_skipped += 1
            continue
        try:
            columns = _load_shard_columns(shard_path)
        except Exception:
            n_skipped += 1
            continue

        # BLER is recorded as a per-record float in ``bler_observed``
        # (post-Sprint-9.2) or a Bernoulli outcome in ``decoded``
        # (pre-Sprint-9.2). Both are supported; if ``bler_observed``
        # is present we use it directly; otherwise we fall back to
        # the Bernoulli mean ``1 - mean(decoded)`` on DL slots only.
        #
        # Multi-UE PF winner-take-all dilution fix: in a 4-UE PF
        # shard, exactly 1 of 4 records per slot has
        # ``num_allocated_re > 0`` (the PF winner); the other 3
        # records report ``num_allocated_re == 0`` and
        # ``bler_observed == 0`` (no decode attempted because no
        # data was scheduled). A naive mean over the full record
        # array dilutes the real winner-side BLER by 4x: a 100%-
        # BLER winner side reads as ``(1/4)*1.0 + (3/4)*0.0 = 0.25``.
        # The first iteration of this diagnostic had that bug and
        # produced a misleading ``mean_bler = 0.25`` on every cell
        # under the v1 4-UE PF operating point. We now restrict
        # the BLER aggregation to records where the UE actually
        # got PRB allocation -- the records whose ``bler_observed``
        # value reflects an actual decode attempt. Mirrored verbatim
        # in ``check_dataset.py::gate_k_urban_canyon_multiue_null_threshold``
        # so the gate evaluates against the same statistic.
        re_col = (
            np.asarray(columns["num_allocated_re"], dtype=np.float64)
            if "num_allocated_re" in columns
            else None
        )
        if "bler_observed" in columns:
            bler_col = np.asarray(columns["bler_observed"], dtype=np.float64)
            if re_col is not None and re_col.shape == bler_col.shape:
                bler_col = bler_col[re_col > 0.0]
        elif "decoded" in columns:
            decoded = np.asarray(columns["decoded"], dtype=np.float64)
            # Mean over decoded slots only (ignore non-DL slots whose
            # decoded value is 0 by convention but does not mean a
            # decode failure).
            is_dl = np.asarray(columns.get("is_dl_slot", np.ones_like(decoded)), dtype=np.float64)
            dl_mask = is_dl > 0.0
            if not dl_mask.any():
                n_skipped += 1
                continue
            # Apply the same PRB-winner filter on the decoded
            # branch: a UE with ``num_allocated_re == 0`` has
            # ``decoded == 0`` by convention but did not actually
            # fail to decode (no decode was attempted).
            if re_col is not None and re_col.shape == decoded.shape:
                winner_mask = dl_mask & (re_col > 0.0)
            else:
                winner_mask = dl_mask
            if not winner_mask.any():
                n_skipped += 1
                continue
            bler_col = 1.0 - decoded[winner_mask]
        else:
            n_skipped += 1
            continue

        if bler_col.size == 0:
            n_skipped += 1
            continue
        per_shard_bler.append(float(bler_col.mean()))

        # SINR ground truth from the channel side, if present. Schema
        # 1.3+ stamps this onto every shard. We probe both column
        # names explicitly because using ``columns.get(a) or
        # columns.get(b)`` triggers numpy's "truth value of an array
        # is ambiguous" error -- numpy arrays have no implicit
        # boolean coercion.
        if "sinr_eff_db" in columns:
            sinr_col = columns["sinr_eff_db"]
        elif "sinr_true_db" in columns:
            sinr_col = columns["sinr_true_db"]
        else:
            sinr_col = None
        if sinr_col is not None:
            sinr_arr = np.asarray(sinr_col, dtype=np.float64)
            if sinr_arr.size > 0:
                per_shard_sinr_db.append(float(sinr_arr.mean()))
                per_shard_sinr_std.append(float(sinr_arr.std()))

        if "mcs" in columns:
            mcs_arr = np.asarray(columns["mcs"], dtype=np.float64)
            if mcs_arr.size > 0:
                per_shard_mcs_mean.append(float(mcs_arr.mean()))
                per_shard_mcs_std.append(float(mcs_arr.std()))

        if "rue_sched_per_slot" in columns:
            rs_arr = np.asarray(columns["rue_sched_per_slot"], dtype=np.float64)
            if rs_arr.size > 0:
                per_shard_rue_sched.append(float(rs_arr.mean()))
        if "rue_good_per_slot" in columns:
            rg_arr = np.asarray(columns["rue_good_per_slot"], dtype=np.float64)
            if rg_arr.size > 0:
                per_shard_rue_good.append(float(rg_arr.mean()))

    if not per_shard_bler:
        return PerCellBlerStats(
            channel=channel,
            baseline=baseline,
            allocator=allocator,
            attack=NULL_ATTACK,
            n_shards=0,
            n_shards_skipped=n_skipped,
            verdict=VERDICT_UNEXPLAINED,
            verdict_evidence={"reason": "no_readable_shards"},
        )

    cell = PerCellBlerStats(
        channel=channel,
        baseline=baseline,
        allocator=allocator,
        attack=NULL_ATTACK,
        n_shards=len(per_shard_bler),
        n_shards_skipped=n_skipped,
        mean_bler=float(np.mean(per_shard_bler)),
        std_bler=float(np.std(per_shard_bler)),
        min_bler=float(np.min(per_shard_bler)),
        max_bler=float(np.max(per_shard_bler)),
        mean_sinr_db=(float(np.mean(per_shard_sinr_db)) if per_shard_sinr_db else float("nan")),
        std_sinr_db=(float(np.mean(per_shard_sinr_std)) if per_shard_sinr_std else float("nan")),
        mean_mcs=(float(np.mean(per_shard_mcs_mean)) if per_shard_mcs_mean else float("nan")),
        std_mcs=(float(np.mean(per_shard_mcs_std)) if per_shard_mcs_std else float("nan")),
        mean_rue_sched=(
            float(np.mean(per_shard_rue_sched)) if per_shard_rue_sched else float("nan")
        ),
        mean_rue_good=(float(np.mean(per_shard_rue_good)) if per_shard_rue_good else float("nan")),
    )
    return _classify_cell(cell)


def _classify_cell(cell: PerCellBlerStats) -> PerCellBlerStats:
    """Assign a verdict class based on the per-cell statistics.

    The classification rule is layered so the first matching branch
    wins:

    1. ``within_threshold`` -- the cell already passes gate (k) and
       does not need a fix. This case is the post-Phase-A success
       signature.
    2. ``snr_too_low`` (extreme-offset branch, Sprint 9.5 first-pass
       revision) -- SINR mean lies more than
       :data:`_SNR_EXTREME_OFFSET_DB` (-20 dB) below the reference
       operating point. At that magnitude no controller can recover
       and the distribution std is irrelevant. This branch precedes
       the MCS check because a pinned-MCS signature at extreme SNR
       offset is a *symptom* of ``snr_too_low``, not an independent
       root cause.
    3. ``mcs_dynamic_range_mismatch`` -- MCS std is zero AND BLER is
       elevated AND the SINR offset is moderate (not extreme).
       The controller never explored the table for a non-SNR
       reason.
    4. ``snr_too_low`` (marginal branch) -- SINR mean lies more than
       :data:`_SNR_LOW_DB_MARGIN` below the reference AND the SINR
       distribution is tight (std < :data:`_SNR_VARIANCE_NARROW_DB`).
       Handles the just-below-decoding-threshold case the extreme
       branch would miss.
    5. ``pathloss_scale_mismatch`` -- SINR mean within tolerance of the
       reference but BLER is elevated. This is the "Sionna RT path-
       loss export scale is off by an integer factor" signature.
    6. ``eta_doubled`` -- rue_sched / rue_good > ``_RUE_RATIO_DOUBLED_TOLERANCE``
       in a cell where BLER appears low. Advisory; does NOT supersede
       BLER-based classifications.
    7. ``unexplained`` -- fall-through. Sprint 9.5 Phase A's contract
       is that this class be empty on the v1.1 archive; if any cell
       lands here the operator must investigate before Phase B/C
       proceeds.
    """
    import math

    evidence: dict[str, Any] = {
        "rule_chain": [],
        "thresholds": {
            "bler_target_max": GATE_K_BLER_THRESHOLD,
            "snr_low_db_margin": _SNR_LOW_DB_MARGIN,
            "snr_extreme_offset_db": _SNR_EXTREME_OFFSET_DB,
            "snr_variance_narrow_db": _SNR_VARIANCE_NARROW_DB,
            "rue_ratio_doubled_tolerance": _RUE_RATIO_DOUBLED_TOLERANCE,
            "reference_operating_point_db": _REFERENCE_OPERATING_POINT_DB,
        },
    }

    bler = cell.mean_bler
    sinr_mean = cell.mean_sinr_db
    sinr_std = cell.std_sinr_db
    mcs_std = cell.std_mcs
    rue_sched = cell.mean_rue_sched
    rue_good = cell.mean_rue_good

    # Rule 1: already passes gate (k).
    evidence["rule_chain"].append("within_threshold_check")
    if bler == bler and bler < GATE_K_BLER_THRESHOLD:  # bler == bler -> not nan
        evidence["passing"] = True
        return _with_verdict(cell, VERDICT_WITHIN_THRESHOLD, evidence)

    # Rule 2: extreme SNR offset (Sprint 9.5 first-pass revision).
    # No controller can recover from a 20+ dB deficit; distribution
    # std and MCS-collapse evidence are downstream symptoms, not
    # independent classifications. This branch fires before the
    # MCS check so SALAD-CQI's "floor MCS pinned" signature
    # correctly attributes to its real cause.
    evidence["rule_chain"].append("snr_extreme_offset_check")
    if not math.isnan(sinr_mean):
        offset_db = sinr_mean - _REFERENCE_OPERATING_POINT_DB
        evidence["sinr_offset_db"] = offset_db
        if offset_db < _SNR_EXTREME_OFFSET_DB:
            # Record the MCS-collapse symptom alongside the
            # extreme-offset verdict so the operator sees the
            # downstream effect without it being miscategorized.
            if not math.isnan(mcs_std):
                evidence["mcs_std"] = mcs_std
                evidence["mcs_collapse_present"] = bool(mcs_std == 0.0)
            return _with_verdict(cell, VERDICT_SNR_TOO_LOW, evidence)

    # Rule 3: MCS dynamic-range collapse, fired only when the SNR
    # is not extreme (the extreme case already returned above).
    evidence["rule_chain"].append("mcs_range_check")
    if not math.isnan(mcs_std) and mcs_std == 0.0:
        evidence["mcs_std"] = mcs_std
        return _with_verdict(cell, VERDICT_MCS_DYNAMIC_RANGE_MISMATCH, evidence)

    # Rule 4: marginal SNR (tight distribution, modest offset below
    # reference). Picks up the just-below-decoding-threshold case
    # the extreme branch would miss.
    evidence["rule_chain"].append("snr_floor_check")
    if not math.isnan(sinr_mean):
        offset_db = sinr_mean - _REFERENCE_OPERATING_POINT_DB
        evidence["sinr_offset_db"] = offset_db
        tight = math.isnan(sinr_std) or sinr_std < _SNR_VARIANCE_NARROW_DB
        evidence["sinr_distribution_tight"] = bool(tight)
        if offset_db < _SNR_LOW_DB_MARGIN and tight:
            return _with_verdict(cell, VERDICT_SNR_TOO_LOW, evidence)

    # Rule 5: pathloss scale mismatch (SINR near reference but BLER bad).
    evidence["rule_chain"].append("pathloss_scale_check")
    if not math.isnan(sinr_mean) and abs(sinr_mean - _REFERENCE_OPERATING_POINT_DB) <= abs(
        _SNR_LOW_DB_MARGIN
    ):
        return _with_verdict(cell, VERDICT_PATHLOSS_SCALE_MISMATCH, evidence)

    # Rule 6: eta_doubled advisory (only fires if BLER is low; the
    # urban-canyon v1.1 cells all fail rule 1, so this rule is
    # near-vacuous on the v1.1 archive but recorded for completeness).
    evidence["rule_chain"].append("eta_doubled_check")
    if not math.isnan(rue_sched) and not math.isnan(rue_good) and rue_good > 0.0:
        ratio = rue_sched / rue_good
        evidence["rue_ratio"] = ratio
        if ratio > _RUE_RATIO_DOUBLED_TOLERANCE and bler == bler and bler < GATE_K_BLER_THRESHOLD:
            return _with_verdict(cell, VERDICT_ETA_DOUBLED, evidence)

    # Rule 7: fall through.
    evidence["fall_through"] = True
    return _with_verdict(cell, VERDICT_UNEXPLAINED, evidence)


def _with_verdict(
    cell: PerCellBlerStats, verdict: str, evidence: dict[str, Any]
) -> PerCellBlerStats:
    """Return a copy of ``cell`` with the verdict + evidence stamped on."""
    # The dataclass is frozen; we rebuild it with the verdict + evidence.
    payload = asdict(cell)
    payload["verdict"] = verdict
    payload["verdict_evidence"] = dict(evidence)
    return PerCellBlerStats(**payload)


def _enumerate_cells(release: Any) -> list[tuple[str, str | None]]:
    """Return the sorted (baseline, allocator) cells present in the
    release for urban_canyon_multiue + null.

    Walks the manifest once and deduplicates. Sorted output is
    required for byte-stable JSON.
    """
    seen: set[tuple[str, str | None]] = set()
    for entry in _select_urban_canyon_null_shards(release):
        tup = entry.get("scenario_tuple", {})
        baseline = tup.get("baseline", "<unknown>")
        allocator = tup.get("allocator")
        seen.add((str(baseline), allocator if allocator is None else str(allocator)))
    out = sorted(seen, key=lambda x: (x[0], x[1] or ""))
    return out


def diagnose(
    release: Any,
    *,
    rng_seed: int = DEFAULT_DIAGNOSTIC_RNG_SEED,
    manifest_dir: Path | None = None,
) -> DiagnosticSummary:
    """Compute the per-cell diagnostic summary.

    Parameters
    ----------
    release
        Loaded frozen v1 release (a ``FrozenRelease`` instance).
    rng_seed
        Diagnostic RNG seed. Currently unused by the classification
        rules (the diagnostic is deterministic over the release), but
        carried in the output payload for reproducibility audit.
    manifest_dir
        Directory of the manifest. Optional; defaults to
        ``release.manifest_dir`` when None.

    Returns
    -------
    DiagnosticSummary
        Per-cell verdicts + verdict histogram + overall pass/fail
        signal for the Phase A acceptance contract.
    """
    if manifest_dir is None:
        manifest_dir = release.manifest_dir
    null_shards = _select_urban_canyon_null_shards(release)
    cells_to_process = _enumerate_cells(release)

    per_cell_results: list[PerCellBlerStats] = []
    for baseline, allocator in cells_to_process:
        cell_entries = [
            e
            for e in null_shards
            if e.get("scenario_tuple", {}).get("baseline") == baseline
            and e.get("scenario_tuple", {}).get("allocator") == allocator
        ]
        if not cell_entries:
            continue
        stats = _aggregate_cell(
            cell_entries,
            channel=URBAN_CANYON_MULTIUE_CHANNEL,
            baseline=baseline,
            allocator=allocator,
            manifest_dir=manifest_dir,
        )
        per_cell_results.append(stats)

    histogram: dict[str, int] = {v: 0 for v in VERDICT_CLASSES}
    for cell in per_cell_results:
        histogram[cell.verdict] = histogram.get(cell.verdict, 0) + 1

    overall_verdict, overall_message = _overall_verdict(per_cell_results)

    return DiagnosticSummary(
        schema_version=_DIAGNOSTIC_SCHEMA_VERSION,
        release_manifest_sha256=release.manifest_sha256,
        release_short_sha=release.short_sha,
        release_sweep_name=release.sweep_name,
        release_schema_version=release.schema_version,
        release_n_scenarios=release.n_scenarios,
        release_frozen_at=release.frozen_at,
        diagnostic_rng_seed=int(rng_seed),
        gate_k_bler_threshold=float(GATE_K_BLER_THRESHOLD),
        cells=per_cell_results,
        verdict_histogram=histogram,
        overall_verdict=overall_verdict,
        overall_message=overall_message,
    )


def _overall_verdict(cells: list[PerCellBlerStats]) -> tuple[str, str]:
    """Reduce per-cell verdicts to a single overall signal.

    Priority:
    1. ``unexplained`` cells -> overall ``unexplained`` (block Phase B/C).
    2. Otherwise the modal verdict among non-``within_threshold`` cells
       identifies the fix the operator should apply.
    3. All cells ``within_threshold`` -> overall ``within_threshold``
       (the post-fix success signature).
    """
    if not cells:
        return VERDICT_UNEXPLAINED, "no cells found in release"

    for cell in cells:
        if cell.verdict == VERDICT_UNEXPLAINED:
            return (
                VERDICT_UNEXPLAINED,
                f"cell ({cell.baseline}, {cell.allocator}) fell through; "
                "Phase A regen is blocked until the unexplained class is empty",
            )

    non_passing = [c for c in cells if c.verdict != VERDICT_WITHIN_THRESHOLD]
    if not non_passing:
        return (
            VERDICT_WITHIN_THRESHOLD,
            "every cell passes gate (k); Phase A is structurally green",
        )

    # Modal verdict among non-passing cells.
    counts: dict[str, int] = {}
    for c in non_passing:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    modal = max(counts.keys(), key=lambda v: (counts[v], v))
    return modal, (
        f"{counts[modal]} of {len(non_passing)} non-passing cells classified as "
        f"{modal!r}; apply the corresponding fix and re-run validate_v1.sh"
    )


# -- JSON serialization ---------------------------------------------------------


def _cell_to_jsonable(cell: PerCellBlerStats) -> dict[str, Any]:
    """Render a :class:`PerCellBlerStats` as a JSON-safe dict."""
    payload = asdict(cell)
    # asdict already produces plain types, but verdict_evidence may
    # contain numpy scalars from the rule chain; coerce them.
    payload["verdict_evidence"] = _sanitize_nested(cell.verdict_evidence)
    return payload


def _sanitize_nested(obj: Any) -> Any:
    """Recursively coerce numpy scalars / ndarrays into Python types.

    Required for ``json.dumps`` to accept the verdict evidence dict
    without TypeErrors on numpy float / int types that may sneak in
    via the classification rules.
    """
    if isinstance(obj, dict):
        return {k: _sanitize_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nested(v) for v in obj]
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    if hasattr(obj, "item"):  # numpy scalar
        try:
            return obj.item()
        except Exception:
            return str(obj)
    if hasattr(obj, "tolist"):  # numpy ndarray
        try:
            return obj.tolist()
        except Exception:
            return str(obj)
    return obj


def _summary_to_jsonable(summary: DiagnosticSummary) -> dict[str, Any]:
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
        "diagnostic": {
            "rng_seed": int(summary.diagnostic_rng_seed),
            "gate_k_bler_threshold": float(summary.gate_k_bler_threshold),
        },
        "verdict_histogram": dict(summary.verdict_histogram),
        "overall_verdict": summary.overall_verdict,
        "overall_message": summary.overall_message,
        "cells": [_cell_to_jsonable(c) for c in summary.cells],
    }


def _sha256_of_file(path: Path) -> str:
    """SHA-256 of the file at ``path``. Streamed in 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def emit_diagnostic(
    summary: DiagnosticSummary,
    *,
    output_dir: Path,
) -> dict[str, Path]:
    """Write the diagnostic JSON payload + sibling index.

    Returns ``{"diagnostic": <path>, "index": <path>}`` so the
    caller can present the emitted files without re-walking the
    directory.
    """
    out_root = Path(output_dir).resolve()
    rq1_dir = out_root / "rq1"
    rq1_dir.mkdir(parents=True, exist_ok=True)

    payload = _summary_to_jsonable(summary)
    diagnostic_path = rq1_dir / "multiue_threshold_diagnostic.json"
    diagnostic_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    index_payload = {
        "schema_version": summary.schema_version,
        "release": {
            "manifest_sha256": summary.release_manifest_sha256,
            "short_sha": summary.release_short_sha,
        },
        "diagnostic_rng_seed": int(summary.diagnostic_rng_seed),
        "files": [
            {
                "filename": "multiue_threshold_diagnostic.json",
                "sha256": _sha256_of_file(diagnostic_path),
                "n_cells": len(summary.cells),
                "overall_verdict": summary.overall_verdict,
            }
        ],
    }
    index_path = rq1_dir / "multiue_threshold_diagnostic_index.json"
    index_path.write_text(
        json.dumps(index_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"diagnostic": diagnostic_path, "index": index_path}


# -- CLI ------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sprint 9.5 Phase A: diagnose the urban_canyon_multiue null-leg "
            "BLER=1.0 signature against the current on-disk manifest or a "
            "matching frozen release archive."
        )
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Path to the on-disk manifest (e.g. "
            "dataset/wheatley_csi/manifests/v1/manifest.json). Preferred: the "
            "diagnostic reads scenarios directly from this file and the shard "
            "paths it references; no release-archive integrity check is run."
        ),
    )
    target_group.add_argument(
        "--release",
        type=Path,
        default=None,
        help=(
            "Path to a frozen release archive (release/wheatley_csi_v1__<sha>.json). "
            "The archive's recorded manifest_sha256 must match the current on-disk "
            "manifest; historical archives that no longer match will be rejected "
            "with a helpful remediation message."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory root; the diagnostic emits to <output-dir>/rq1/.",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=DEFAULT_DIAGNOSTIC_RNG_SEED,
        help=f"Diagnostic RNG seed (default {DEFAULT_DIAGNOSTIC_RNG_SEED}).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print the verdict histogram to stdout after emitting the JSON.",
    )
    return parser.parse_args(argv)


def _print_summary(summary: DiagnosticSummary) -> None:
    """Pretty-print the verdict histogram to stdout.

    Mirrors ``scripts/infra/attest_flat_cells.py``'s ``--summary``
    mode. Used by the Sprint 9 closing notes section to capture the
    diagnostic verdict as a paste-able table.
    """
    print("Sprint 9.5 Phase A diagnostic summary")
    print(f"  release manifest_sha256 : {summary.release_manifest_sha256}")
    print(f"  release n_scenarios     : {summary.release_n_scenarios}")
    print(f"  diagnostic rng_seed     : {summary.diagnostic_rng_seed}")
    print(f"  gate_k bler threshold   : {summary.gate_k_bler_threshold}")
    print(f"  overall verdict         : {summary.overall_verdict}")
    print(f"  overall message         : {summary.overall_message}")
    print("  verdict histogram:")
    for verdict in VERDICT_CLASSES:
        count = summary.verdict_histogram.get(verdict, 0)
        print(f"    {verdict:35s} : {count}")
    print(f"  total cells             : {len(summary.cells)}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Lazy import so the CLI's --help works without the attacks
    # subpackage being importable (e.g. on a host that lacks numpy).
    repo_root = Path(__file__).resolve().parents[2]
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from attacks.impact.replay import (
        FrozenReleaseIntegrityError,
        load_frozen_release,
    )

    target_path: Path = args.manifest if args.manifest is not None else args.release
    try:
        release = load_frozen_release(target_path)
    except FrozenReleaseIntegrityError as exc:
        # The on-disk manifest no longer matches the archive's
        # recorded sha; the operator is probably looking at a
        # historical archive while the current anchor has moved on.
        # Print the remediation message to stderr and exit non-
        # zero so a wrapping ``validate_v1.sh`` invocation fails
        # loudly rather than silently emitting a stale diagnostic.
        print(
            f"error: {exc}\n"
            "\n"
            "The release archive you passed records a manifest_sha256 that no "
            "longer matches the manifest at\n"
            "  dataset/wheatley_csi/manifests/v1/manifest.json\n"
            "on disk. The on-disk manifest has been advanced past the archive's "
            "recorded SHA.\n"
            "\n"
            "Resolution: point --release at the most recent release archive in\n"
            "  dataset/wheatley_csi/manifests/v1/release/\n"
            "(whose filename's 8-char prefix matches the current manifest's\n"
            "manifest_sha256), or pass --manifest pointing directly at\n"
            "manifest.json to diagnose the current on-disk state.",
            file=sys.stderr,
        )
        return 3

    summary = diagnose(release, rng_seed=int(args.rng_seed))
    paths = emit_diagnostic(summary, output_dir=args.output_dir)

    if args.summary:
        _print_summary(summary)
    else:
        print(f"wrote {paths['diagnostic']}")
        print(f"wrote {paths['index']}")

    # Exit code communicates the overall verdict: 0 if the diagnostic
    # ran cleanly (regardless of pass/fail; the gate enforces the
    # acceptance contract), 2 if the diagnostic itself failed to load
    # any cells.
    if not summary.cells:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
