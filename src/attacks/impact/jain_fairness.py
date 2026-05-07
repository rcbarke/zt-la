"""Phase 4 Sprint 5 -- Multi-UE Jain fairness analysis.

Computes and reports the per-(allocator, attack) Jain fairness CI table
that paper Sec. VI calls out as the multi-UE scheduler-fairness slice
of the RQ1 attack-impact analysis. Phase 3 acceptance gate (e) covers
the PF allocator on the 4-UE Tier-A urban-canyon null-attack shards
with a structural PRB-allocation fallback when the v1 controller's
MCS pick produces zero decoded slots; Phase 4 Sprint 5 packages that
contract for the paper and additionally reports the Jain-vs-attack
curve under the 136 Tier-A multi-UE shards (PF / RR allocators across
null / over_report / ri_inflate / harq_tamper attacks).

Why a separate module instead of extending Sprint 3's directional path
---------------------------------------------------------------------
:func:`attacks.impact.rue_emitter.emit_rue_table` operates on the
single-UE per-cell RUE family and on the OLLA-vs-vanilla-SALAD
directional double-difference. Sprint 5 owns three concerns it does
not:

* **Multi-UE only.** Selection is restricted to manifest entries
  with ``num_ues > 1`` and a populated ``allocator`` field. Single-UE
  shards are excluded structurally; the RUE table covers them.
* **Per-shard Jain rather than per-slot RUE.** Each shard contributes
  one Jain index per form (throughput / PRB), not one RUE-waste delta
  per slot. The bootstrap CI is therefore over the per-shard sample
  vector.
* **Two-form reporting with Phase-3-gate-(e)-aligned fallback.** The
  throughput-Jain headline (per-UE delivered bits) is what the paper
  cares about; when every shard in a cell has zero decoded slots
  (the v1 4-UE shared-cell operating point), throughput-Jain
  collapses to the all-zero degenerate case and the PRB-Jain CI is
  reported as the headline instead. This matches Phase 3 gate (e)'s
  degraded-mode contract verbatim.

Output format
-------------
:func:`emit_jain_fairness_table` walks the cube
``{pf, round_robin} x {null, over_report, ri_inflate, harq_tamper}``
and writes a single ``<output_dir>/rq1/jain_fairness.json`` file plus
a sibling ``index.json`` carrying the SHA-256 of the emitted payload.
Cells that the manifest does not support (e.g., a partial sweep
without RR shards) are emitted with ``n_shards == 0`` and nan CIs so
the table shape stays stable across partial sweeps.

The output JSON is sorted by ``(allocator, attack)`` for deterministic
file ordering; every per-shard list is sorted by ``scenario_id`` for
the same reason. Both properties are required for the bit-equality
gate (G3) in Sprint 7.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 5 -- the deliverable specification.
* ``DEVELOPMENT.md`` Phase 3 Sprint 8 / 8.2 -- the gate (e) two-stage
  contract this module mirrors for the degraded-mode fallback.
* :mod:`metrics.fairness` -- ``per_ue_delivered_bits``,
  ``per_ue_jain_index``, ``jains_index``. Sprint 5 reuses these
  helpers verbatim and adds a PRB-allocation sibling
  (``per_ue_allocated_re``) for the fallback path.
* :func:`scripts.infra.check_dataset.gate_e_jain_fairness` -- the
  Phase 3 byte-stable anchor for the structural PRB-allocation pass
  Sprint 5 reproduces in its acceptance test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from math import isnan
from pathlib import Path
from typing import TYPE_CHECKING, Any

from attacks.impact.replay import FrozenRelease
from metrics.fairness import jains_index, per_ue_jain_index
from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
    paired_bootstrap_ci,
)

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import numpy as np

__all__ = [
    "DEFAULT_JAIN_ALLOCATORS",
    "DEFAULT_JAIN_ATTACKS",
    "DEFAULT_JAIN_RNG_SEED",
    "JainFairnessSummary",
    "PerCellJain",
    "compute_per_cell_jain",
    "emit_jain_fairness_table",
    "per_ue_allocated_re",
    "prb_jain_index",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


DEFAULT_JAIN_RNG_SEED: int = 9
"""Bootstrap RNG seed for the per-cell Jain CI.

Distinct from every other Phase-3 gate seed (0/1/2/3) and every other
Phase-4 sprint seed (4/5/6/7/8) so the bootstrap streams are
independent and a downstream consumer can re-run any single sprint's
table without collisions. Sprint 4 took 7 (three-way directional) and
8 (overlap test); Sprint 5 takes 9.
"""


DEFAULT_JAIN_ALLOCATORS: tuple[str, ...] = ("pf", "round_robin")
"""Multi-UE allocator labels the v1 sweep emits.

Mirrors the ``allocator`` axis values the Sprint 8 multi-UE
plumbing stamps onto manifest entries. ``pf`` is the
proportional-fair winner-take-all allocator; ``round_robin`` is
the slot-rotating fallback.
"""


DEFAULT_JAIN_ATTACKS: tuple[str, ...] = (
    "null",
    "over_report",
    "ri_inflate",
    "harq_tamper",
)
"""Multi-UE attack axis from ``configs/sweep/v1.yaml``'s
``tier_a_multiue`` block.

The four attacks span all three threat surfaces the v1 multi-UE
block exercises: null (control reference), CQI/SINR bias
(over_report), spatial (ri_inflate), and HARQ-coupled (harq_tamper).
The lockstep-tampering convention from paper Sec. V applies: every
UE in a multi-UE shard carries the same attack operator.
"""


_TABLE_SCHEMA_VERSION: str = "p4s5.v1"
"""Sprint-5 schema version stamped into every emitted JSON. Bumped
on incompatible changes to :class:`JainFairnessSummary`'s on-disk
shape.
"""


_HEADLINE_FORM_THROUGHPUT: str = "throughput"
"""Headline-form discriminator: per-shard delivered-bits Jain
indexed at least one shard with ``decoded.sum() > 0``.
"""


_HEADLINE_FORM_PRB: str = "prb"
"""Headline-form discriminator: every shard in the cell collapsed
to all-zero delivered-bits Jain (the v1 4-UE shared-cell operating
point), so the headline falls back to the PRB-allocation Jain CI.
This mirrors Phase 3 gate (e)'s degraded-mode contract.
"""


# ---------------------------------------------------------------------------
# Helpers on column dicts
# ---------------------------------------------------------------------------


def _column(window: Any, name: str) -> np.ndarray:
    """Extract a column as a 1-D numpy array.

    Mirrors :func:`metrics.fairness._column` so the dual-input
    contract (record list / column dict) is identical between the
    two modules. Numpy is imported lazily so the module is callable
    in argparse-only paths without numpy installed.
    """
    import numpy as np

    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        "attacks.impact.jain_fairness input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def per_ue_allocated_re(window: Any) -> dict[int, float]:
    """Aggregate per-UE allocated REs over a multi-UE trace.

    Companion to :func:`metrics.fairness.per_ue_delivered_bits`,
    but does *not* mask by ``decoded``. The value is the raw sum
    of ``num_allocated_re`` per UE -- i.e., what the scheduler
    granted, regardless of whether the transmission decoded.

    This is the structural-fairness signal the Phase 3 gate (e)
    degraded-mode branch falls back to: the PF allocator's
    winner-take-all behavior should still rotate across UEs over
    a window of slots, even when the controller's MCS pick fails
    to decode at the multi-UE shared-cell SINR.

    Returns
    -------
    dict[int, float]
        ``{ue_id: allocated_re}`` for every UE that appears in the
        trace at least once. The dict is dense over the UE ID set
        actually present (no zero-filled entries for absent IDs).

    Notes
    -----
    The returned values are floats (per-UE RE counts). The Jain
    index is invariant to a positive multiplicative scaling, so
    the linear-scaled proxy is fine for fairness analysis even
    though the absolute RE count is configuration-dependent.
    """
    import numpy as np

    ue_id = _column(window, "ue_id")
    re_alloc = _column(window, "num_allocated_re").astype(np.float64)

    out: dict[int, float] = {}
    if ue_id.size == 0:
        return out
    unique_ues = np.unique(ue_id)
    for u in unique_ues:
        mask = ue_id == u
        out[int(u)] = float(re_alloc[mask].sum())
    return out


def prb_jain_index(window: Any) -> float:
    """Jain's index over per-UE allocated REs.

    Composition convenience wrapper that runs
    :func:`per_ue_allocated_re` then
    :func:`metrics.fairness.jains_index`. Mirrors the API of
    :func:`metrics.fairness.per_ue_jain_index` but on the PRB-
    allocation form rather than the delivered-bits form.

    Returns 0.0 when the trace contains no UEs (empty window) and
    1.0 when only one UE appears (single-UE degenerate case;
    matches :func:`metrics.fairness.jains_index`'s n=1 convention).

    Parameters
    ----------
    window
        Multi-UE trace as a record list or column dict. Must
        contain at least one record per UE ID present.

    Returns
    -------
    float
        Jain's fairness index over the per-UE allocated-RE vector.
    """
    re_by_ue = per_ue_allocated_re(window)
    if not re_by_ue:
        return 0.0
    re_vec = [re_by_ue[k] for k in sorted(re_by_ue.keys())]
    return jains_index(re_vec)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerCellJain:
    """One ``(allocator, attack)`` Jain cell.

    The cell carries both forms (throughput / PRB) plus the
    headline-form discriminator that mirrors Phase 3 gate (e)'s
    two-stage contract: the throughput form is the headline when
    at least one shard delivered non-zero bits, otherwise the
    PRB form is the headline (the degraded-mode fallback).

    Per-shard vectors are sorted by ``shard_id`` so the JSON
    serialization is deterministic across runs.

    Attributes
    ----------
    allocator
        ``"pf"`` or ``"round_robin"``. Cell coordinate.
    attack
        Attack identifier (``"null"``, ``"over_report"``,
        ``"ri_inflate"``, ``"harq_tamper"``). Cell coordinate.
    n_shards
        Number of shards that contributed to the cell. A shard
        contributes if it carries the multi-UE columns (``ue_id``,
        ``num_allocated_re``) and PF actually exercised its
        allocator (sum of ``num_allocated_re`` is strictly
        positive). Shards that pass selection but lack columns
        are silently skipped (logged in ``n_shards_skipped``).
    n_shards_skipped
        Count of selected shards that were skipped due to
        missing columns or zero PRB allocation.
    n_shards_no_decoded
        Count of contributing shards with ``decoded.sum() == 0``.
        When this equals ``n_shards`` the headline form falls
        back to PRB.
    shard_ids
        Sorted scenario IDs of contributing shards. Surfaced for
        provenance.
    throughput_jain_per_shard
        Per-shard delivered-bits Jain (Eq. (7) over per-UE
        delivered bits, same statistic as
        :func:`metrics.fairness.per_ue_jain_index`). Aligned
        with ``shard_ids``.
    throughput_jain_ci
        Bootstrap CI on the mean per-shard delivered-bits Jain.
    prb_jain_per_shard
        Per-shard allocated-RE Jain (Eq. (7) over per-UE
        allocated REs, no decoded mask). Aligned with
        ``shard_ids``.
    prb_jain_ci
        Bootstrap CI on the mean per-shard allocated-RE Jain.
    headline_form
        ``"throughput"`` when at least one shard had
        ``decoded.sum() > 0``; ``"prb"`` otherwise (degraded-mode
        fallback). The headline CI is whichever form's CI is
        named here.
    headline_ci
        Convenience copy of the CI corresponding to
        :attr:`headline_form`. The on-disk JSON also reports
        :attr:`throughput_jain_ci` and :attr:`prb_jain_ci`
        independently so a downstream consumer that wants both
        forms does not have to re-walk the table.
    bootstrap_*
        Bootstrap parameters carried for reproducibility.
    """

    allocator: str
    attack: str
    n_shards: int
    n_shards_skipped: int = 0
    n_shards_no_decoded: int = 0
    shard_ids: list[str] = field(default_factory=list)

    throughput_jain_per_shard: list[float] = field(default_factory=list)
    throughput_jain_ci: BootstrapCI | None = None

    prb_jain_per_shard: list[float] = field(default_factory=list)
    prb_jain_ci: BootstrapCI | None = None

    headline_form: str = _HEADLINE_FORM_THROUGHPUT
    headline_ci: BootstrapCI | None = None

    bootstrap_n_resamples: int = DEFAULT_BOOTSTRAP_N
    bootstrap_ci_level: float = DEFAULT_CI_LEVEL
    bootstrap_rng_seed: int = DEFAULT_JAIN_RNG_SEED


@dataclass(frozen=True)
class JainFairnessSummary:
    """Top-level container for a single emitted ``jain_fairness.json``.

    Carries the release identity (so a downstream consumer can pin
    the table to a specific frozen v1 snapshot), the bootstrap
    parameters, the optional tier scope, and the per-cell payload.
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
    bootstrap_rng_seed: int
    cells: list[PerCellJain]
    tier: str | None = None


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _select_multiue_shards(
    release: FrozenRelease,
    *,
    allocator: str,
    attack: str,
    tier: str | None,
) -> list[dict[str, Any]]:
    """Filter the release's scenarios for one ``(allocator, attack)``
    multi-UE cell.

    Selection mirrors :func:`scripts.infra.check_dataset.gate_e_jain_fairness`:
    ``num_ues > 1``, ``allocator == <allocator>``, ``attack == <attack>``.
    The ``baseline`` axis is ignored because in the multi-UE harness
    the ``baseline`` slot carries the inner controller (OLLA / SALAD)
    while ``allocator`` carries the PRB-distribution mode; gate (e)'s
    Sprint 8 selection contract documents this in detail.

    Errored scenarios (``error != None``) are excluded. ``tier`` is
    an optional filter; the v1 multi-UE block lives in Tier-A so
    callers typically pass ``tier="A"`` to avoid a future single-UE
    multi-UE manifest entry leaking into the result.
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
        if tup.get("allocator") != allocator:
            continue
        if tup.get("attack") != attack:
            continue
        out.append(entry)
    # Sort by scenario_id so per-shard lists are deterministic.
    out.sort(key=lambda e: str(e.get("scenario_id", "")))
    return out


def _load_shard_columns(shard_path: Path) -> dict[str, np.ndarray]:
    """Read an HDF5 shard into a dict-of-columns. Mirrors
    :func:`attacks.impact.replay._load_shard_columns` so this module
    does not have to reach into ``replay``'s private surface.
    """
    import h5py
    import numpy as np

    columns: dict[str, np.ndarray] = {}
    with h5py.File(shard_path, "r") as f:
        for name in f:
            dset = f[name]
            if hasattr(dset, "shape"):
                columns[name] = np.array(dset[:], copy=True)
    return columns


# ---------------------------------------------------------------------------
# Per-cell computation
# ---------------------------------------------------------------------------


def compute_per_cell_jain(
    release: FrozenRelease,
    *,
    allocator: str,
    attack: str,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_JAIN_RNG_SEED,
    tier: str | None = "A",
) -> PerCellJain:
    """Compute the Jain CI for one ``(allocator, attack)`` cell.

    For each shard matching the cell, this loads the HDF5 columns,
    computes the throughput-Jain (per-UE delivered bits) and the
    PRB-Jain (per-UE allocated REs), and aggregates the per-shard
    sample vectors into a percentile bootstrap CI on the mean.

    Selection is restricted by ``tier`` (defaulting to ``"A"`` to
    match the v1 multi-UE block's location). Pass ``tier=None`` to
    accept any tier; pass an explicit tier to restrict.

    A shard is considered "no-decoded" when its ``decoded`` column
    sums to zero. When *every* contributing shard is no-decoded,
    the headline form falls back to PRB-Jain (Phase 3 gate (e)
    degraded-mode contract). Otherwise the headline is the
    throughput form.

    Empty cells (``n_shards == 0``) are emitted with nan CIs and
    headline_form == ``"throughput"`` so the JSON shape stays
    stable across partial sweeps.

    Parameters
    ----------
    release
        Loaded frozen v1 release.
    allocator
        ``"pf"`` or ``"round_robin"``. Cell coordinate.
    attack
        Attack identifier. Cell coordinate.
    n_resamples
        Bootstrap resample count. Defaults to
        :data:`DEFAULT_BOOTSTRAP_N`.
    ci_level
        Percentile CI level. Defaults to :data:`DEFAULT_CI_LEVEL`.
    rng_seed
        Bootstrap RNG seed. Defaults to
        :data:`DEFAULT_JAIN_RNG_SEED` (9). The same seed is reused
        for both the throughput and PRB sample vectors; this is
        safe because ``paired_bootstrap_ci`` re-derives a fresh
        ``np.random.default_rng(rng_seed)`` per call.
    tier
        Optional tier scope. Defaults to ``"A"`` (the v1 multi-UE
        block's tier). Pass ``None`` to disable.

    Returns
    -------
    PerCellJain
        With ``n_shards == 0`` and nan CIs when no shard matches
        the cell.
    """
    candidates = _select_multiue_shards(
        release,
        allocator=allocator,
        attack=attack,
        tier=tier,
    )

    if not candidates:
        nan_ci = BootstrapCI(
            mean=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            n_resamples=int(n_resamples),
            ci_level=float(ci_level),
        )
        return PerCellJain(
            allocator=allocator,
            attack=attack,
            n_shards=0,
            n_shards_skipped=0,
            n_shards_no_decoded=0,
            shard_ids=[],
            throughput_jain_per_shard=[],
            throughput_jain_ci=nan_ci,
            prb_jain_per_shard=[],
            prb_jain_ci=nan_ci,
            headline_form=_HEADLINE_FORM_THROUGHPUT,
            headline_ci=nan_ci,
            bootstrap_n_resamples=int(n_resamples),
            bootstrap_ci_level=float(ci_level),
            bootstrap_rng_seed=int(rng_seed),
        )

    shard_ids: list[str] = []
    throughput_per_shard: list[float] = []
    prb_per_shard: list[float] = []
    n_skipped = 0
    n_no_decoded = 0

    for entry in candidates:
        shard_path = Path(entry["shard_path"])
        if not shard_path.is_absolute():
            shard_path = release.manifest_dir / shard_path.name
        if not shard_path.is_file():
            n_skipped += 1
            continue

        columns = _load_shard_columns(shard_path)
        # The cell requires the multi-UE columns. A manifest entry
        # that claims num_ues > 1 but lacks ue_id is malformed; we
        # log it as skipped rather than erroring so a partial v1
        # release still produces useful output for the well-formed
        # shards.
        if "ue_id" not in columns or "num_allocated_re" not in columns:
            n_skipped += 1
            continue

        # Structural PRB-allocation check (gate (e) degraded-mode
        # contract): the allocator must have actually exercised its
        # behavior. Sum of num_allocated_re must be strictly
        # positive; an all-zeros shard is a real allocator
        # regression and should be skipped, not pass through with
        # a degenerate Jain.
        import numpy as np

        re_total = float(np.asarray(columns["num_allocated_re"]).sum())
        if re_total == 0.0:
            n_skipped += 1
            continue

        # Throughput-Jain on per-UE delivered bits. Requires
        # ``decoded`` and ``code_rate`` columns; if either is
        # missing we report throughput=0 for this shard rather
        # than skipping it entirely. The PRB form still provides
        # a meaningful Jain.
        decoded = columns.get("decoded")
        code_rate = columns.get("code_rate")
        decoded_sum = int(np.asarray(decoded).sum()) if decoded is not None else 0
        if decoded is not None and code_rate is not None:
            t_jain = float(per_ue_jain_index(columns))
        else:
            t_jain = 0.0
        # PRB-Jain on per-UE allocated REs. Always well-defined
        # because we already passed the ``re_total > 0`` guard.
        p_jain = float(prb_jain_index(columns))

        if decoded_sum == 0:
            n_no_decoded += 1

        shard_ids.append(str(entry.get("scenario_id", "")))
        throughput_per_shard.append(t_jain)
        prb_per_shard.append(p_jain)

    n_shards = len(shard_ids)

    # Headline-form decision: if every contributing shard had
    # zero decoded slots, fall back to PRB (gate (e) degraded mode).
    # Empty cells default to throughput-form for shape stability;
    # they never reach this branch because the early return above
    # handled them.
    if n_shards > 0 and n_no_decoded == n_shards:
        headline_form = _HEADLINE_FORM_PRB
    else:
        headline_form = _HEADLINE_FORM_THROUGHPUT

    throughput_ci = paired_bootstrap_ci(
        throughput_per_shard,
        n_resamples=int(n_resamples),
        ci_level=float(ci_level),
        rng_seed=int(rng_seed),
    )
    prb_ci = paired_bootstrap_ci(
        prb_per_shard,
        n_resamples=int(n_resamples),
        ci_level=float(ci_level),
        rng_seed=int(rng_seed),
    )
    headline_ci = prb_ci if headline_form == _HEADLINE_FORM_PRB else throughput_ci

    return PerCellJain(
        allocator=allocator,
        attack=attack,
        n_shards=n_shards,
        n_shards_skipped=n_skipped,
        n_shards_no_decoded=n_no_decoded,
        shard_ids=shard_ids,
        throughput_jain_per_shard=throughput_per_shard,
        throughput_jain_ci=throughput_ci,
        prb_jain_per_shard=prb_per_shard,
        prb_jain_ci=prb_ci,
        headline_form=headline_form,
        headline_ci=headline_ci,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
    )


# ---------------------------------------------------------------------------
# JSON serialization helpers
# ---------------------------------------------------------------------------


def _ci_to_jsonable(ci: BootstrapCI | None) -> dict[str, Any]:
    """Render a :class:`BootstrapCI` as a JSON-safe dict.

    ``None`` is rendered as a fully-nan record so the on-disk JSON
    shape is stable regardless of whether the cell carries a CI.
    Floating-point ``nan`` becomes the JSON value ``null`` after
    ``json.dumps`` (with default settings); the dict still has all
    keys present.
    """
    if ci is None:
        return {
            "mean": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "n_resamples": int(DEFAULT_BOOTSTRAP_N),
            "ci_level": float(DEFAULT_CI_LEVEL),
        }
    return {
        "mean": float(ci.mean),
        "lower": float(ci.lower),
        "upper": float(ci.upper),
        "n_resamples": int(ci.n_resamples),
        "ci_level": float(ci.ci_level),
    }


def _sanitize_float_list(xs: list[float]) -> list[float]:
    """Coerce every entry to a Python float so ``asdict`` over the
    dataclass produces a JSON-safe payload regardless of whether the
    caller passed in numpy scalars.
    """
    return [float(x) for x in xs]


def _cell_to_jsonable(cell: PerCellJain) -> dict[str, Any]:
    """Render a :class:`PerCellJain` as a JSON-safe nested dict.

    ``asdict`` recurses through the :class:`BootstrapCI` sub-records
    cleanly because every BootstrapCI field is a scalar; we still
    re-coerce the per-shard float lists through
    :func:`_sanitize_float_list` so a numpy-scalar sneaking in does
    not blow up ``json.dumps``.
    """
    base = asdict(cell)
    base["shard_ids"] = list(map(str, cell.shard_ids))
    base["throughput_jain_per_shard"] = _sanitize_float_list(cell.throughput_jain_per_shard)
    base["prb_jain_per_shard"] = _sanitize_float_list(cell.prb_jain_per_shard)
    base["throughput_jain_ci"] = _ci_to_jsonable(cell.throughput_jain_ci)
    base["prb_jain_ci"] = _ci_to_jsonable(cell.prb_jain_ci)
    base["headline_ci"] = _ci_to_jsonable(cell.headline_ci)
    return base


def _summary_to_jsonable(summary: JainFairnessSummary) -> dict[str, Any]:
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
            "rng_seed": int(summary.bootstrap_rng_seed),
        },
        "tier": summary.tier,
        "cells": [_cell_to_jsonable(c) for c in summary.cells],
    }


def _sha256_of_file(path: Path) -> str:
    """SHA-256 of the file at ``path``. Streamed in 64 KiB chunks
    so the digest is constant-memory regardless of file size.
    """
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Cube enumeration
# ---------------------------------------------------------------------------


def _enumerate_jain_axes(
    *,
    allocators: tuple[str, ...],
    attacks: tuple[str, ...],
) -> list[tuple[str, str]]:
    """Return one ``(allocator, attack)`` per cell to emit.

    Sprint 5 emits the full Cartesian product so the JSON shape is
    stable across partial sweeps; cells with no contributing shards
    emit ``n_shards == 0`` and nan CIs. The order is sorted by
    ``(allocator, attack)`` for byte-stable JSON output.
    """
    out: list[tuple[str, str]] = [
        (allocator, attack) for allocator in allocators for attack in attacks
    ]
    return sorted(out)


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


def emit_jain_fairness_table(
    release: FrozenRelease,
    *,
    output_dir: Path,
    allocators: tuple[str, ...] = DEFAULT_JAIN_ALLOCATORS,
    attacks: tuple[str, ...] = DEFAULT_JAIN_ATTACKS,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = DEFAULT_JAIN_RNG_SEED,
    tier: str | None = "A",
) -> dict[str, Path]:
    """Walk the release once and emit
    ``<output_dir>/rq1/jain_fairness.json``.

    The emitted JSON carries every per-(allocator, attack) cell
    in the Cartesian product of the configured axes. A sibling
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
        and writes ``jain_fairness.json`` plus ``index.json`` there.
    allocators, attacks
        Cube-axis tuples. Default to :data:`DEFAULT_JAIN_ALLOCATORS`
        and :data:`DEFAULT_JAIN_ATTACKS`.
    n_resamples, ci_level
        Bootstrap parameters.
    rng_seed
        Bootstrap RNG seed (defaults to
        :data:`DEFAULT_JAIN_RNG_SEED`).
    tier
        Optional shard-tier filter. Defaults to ``"A"`` (v1
        multi-UE block's tier). Pass ``None`` to accept any tier.

    Returns
    -------
    dict[str, Path]
        ``{"jain_fairness": <path>, "index": <path>}`` so the
        caller can present the emitted files without re-walking
        the directory.
    """
    out_root = Path(output_dir).resolve()
    table_dir = out_root / "rq1"
    table_dir.mkdir(parents=True, exist_ok=True)

    axes = _enumerate_jain_axes(allocators=allocators, attacks=attacks)
    cells: list[PerCellJain] = []
    for allocator, attack in axes:
        cells.append(
            compute_per_cell_jain(
                release,
                allocator=allocator,
                attack=attack,
                n_resamples=n_resamples,
                ci_level=ci_level,
                rng_seed=rng_seed,
                tier=tier,
            )
        )

    summary = JainFairnessSummary(
        schema_version=_TABLE_SCHEMA_VERSION,
        release_manifest_sha256=release.manifest_sha256,
        release_short_sha=release.short_sha,
        release_sweep_name=release.sweep_name,
        release_schema_version=release.schema_version,
        release_n_scenarios=release.n_scenarios,
        release_frozen_at=release.frozen_at,
        bootstrap_n_resamples=int(n_resamples),
        bootstrap_ci_level=float(ci_level),
        bootstrap_rng_seed=int(rng_seed),
        cells=cells,
        tier=tier,
    )

    table_path = table_dir / "jain_fairness.json"
    table_path.write_text(
        json.dumps(_summary_to_jsonable(summary), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    n_with_shards = sum(1 for c in cells if c.n_shards > 0)
    n_fallback = sum(1 for c in cells if c.n_shards > 0 and c.headline_form == _HEADLINE_FORM_PRB)

    index_payload: dict[str, Any] = {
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
        "tier": tier,
        "axes": {
            "allocators": list(allocators),
            "attacks": list(attacks),
        },
        "files": [
            {
                "filename": "jain_fairness.json",
                "sha256": _sha256_of_file(table_path),
                "n_cells": len(cells),
                "n_cells_with_shards": int(n_with_shards),
                "n_cells_in_prb_fallback": int(n_fallback),
            }
        ],
    }
    index_path = table_dir / "index.json"
    index_path.write_text(
        json.dumps(index_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    return {"jain_fairness": table_path, "index": index_path}


# ---------------------------------------------------------------------------
# Re-exports for downstream debuggers
# ---------------------------------------------------------------------------

# nan-comparison-safe re-export so a debugger that imports
# isnan from this module's namespace gets the math.isnan we use
# in the dataclass init paths. Kept private (no leading underscore
# would be imported by ``from attacks.impact.jain_fairness import *``
# but isnan is not in __all__).
isnan  # noqa: B018 (re-export anchor for downstream debuggers)
