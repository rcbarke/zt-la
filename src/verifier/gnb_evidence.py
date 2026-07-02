"""gNB-observable evidence extraction (Phase 5 Sprint 5.1).

This module isolates every verifier-input feature that is derived from
the *channel-grounded* truth ``sinr_true_db`` and from the four-stage
scheduler's truth outputs (``scheduled_rank``, ``n_useful_layers``,
``precoder_mismatch_db``, ``per_layer_sinr_db_str``). It is the single
seam that ``FORESIGHT_ACAR_ONLINE.md`` rewrites: the offline MVP stands
the deployed SRS-reciprocity / DMRS-delay-Doppler estimate in for the
oracle ``sinr_true_db``, and Foresight swaps *only this module* to feed
cuSense evidence to the same verifier.

Why a separate module
---------------------
The manuscript (Sec. III) is explicit that the verifier's channel-side
evidence ``x_t^gNB`` is oracle-mediated in v1 and that this limitation
is stated in every eval artifact, never hidden. Keeping the oracle path
in one module makes the provenance mechanical: :func:`gnb_evidence_features`
tags its output block ``evidence_source="oracle_sinr_true"`` and sets
``oracle_mediated=True``, and any downstream metric that consumes this
block therefore records ``oracle_mediated: true`` in its JSON. That flag
is precisely the field the Foresight online run diffs against when real
DMRS-derived evidence replaces the oracle.

Oracle-mediated vs. gNB-observable
----------------------------------
Not every field returned here is oracle-mediated in the strict sense:

* ``gnb_inferred_sinr_db``   -- **oracle** (stands in for the SRS/DMRS
  reciprocity estimate; equals ``sinr_true_db`` in v1).
* ``n_useful_layers``        -- **oracle** (``min(scheduled_rank,
  true_rank)`` depends on the channel's true rank).
* ``precoder_mismatch_db``   -- **oracle** (depends on the true channel
  and the reported PMI).
* ``per_layer_sinr_mean_db`` / ``per_layer_sinr_min_db`` -- **oracle**
  (per-layer SINR is a function of the true channel).
* ``scheduled_rank``         -- genuinely gNB-observable (the rank the
  scheduler applied; under the ``trust`` policy it echoes the attacked
  RI, so it is *not* a leak of channel truth).

Because the block as a whole carries oracle-mediated evidence, the whole
block is flagged ``oracle_mediated=True``; downstream code does not need
to reason field-by-field.

Purity
------
Torch-free and Sionna-free. Consumes only schema-1.4 per-slot columns
(:class:`harness.schema.WheatleyCSIRecord` fields) supplied as a mapping
of 1-D arrays (or JSON-preview lists). Import-cheap so ``import verifier``
stays light per ``OFFLINE_DEFENSE.md`` Sec. 0.5.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

__all__ = [
    "EVIDENCE_SOURCE",
    "GNB_EVIDENCE_KEYS",
    "GnbEvidenceError",
    "gnb_evidence_features",
    "parse_per_layer_sinr",
]


#: Provenance tag stamped into the evidence block. Foresight overwrites
#: this module and therefore this tag (e.g. ``"cusense_dmrs_delay_doppler"``)
#: so the online run's JSON is diff-able against the offline oracle run.
EVIDENCE_SOURCE: str = "oracle_sinr_true"


#: The array-valued keys :func:`gnb_evidence_features` always returns.
#: Kept as a module constant so :mod:`verifier.features` and the Sprint
#: 5.2 experts can reference the contract without re-deriving it.
GNB_EVIDENCE_KEYS: tuple[str, ...] = (
    "gnb_inferred_sinr_db",
    "scheduled_rank",
    "n_useful_layers",
    "precoder_mismatch_db",
    "per_layer_sinr_mean_db",
    "per_layer_sinr_min_db",
)


#: Columns this module requires on the input record. Missing any of them
#: raises :class:`GnbEvidenceError` with a directed message (mirrors the
#: vignette emitter's fail-loud discipline rather than silently zero-
#: filling evidence, which would corrupt the residual features
#: downstream).
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "scheduled_rank",
    "n_useful_layers",
    "precoder_mismatch_db",
    "per_layer_sinr_db_str",
)


class GnbEvidenceError(ValueError):
    """A gNB-evidence column was missing or malformed.

    Distinct from :class:`verifier.features.FeatureExtractionError` so a
    caller can tell "the oracle evidence seam is broken" apart from "a
    reported-feature column is broken".
    """


def _as_float_array(record: Mapping[str, Any], name: str) -> np.ndarray:
    """Coerce column ``name`` to a contiguous 1-D float64 array.

    Accepts numpy arrays (HDF5 / column-dict path) and plain Python
    lists (vignette-JSON preview path) uniformly.
    """
    arr = np.asarray(record[name], dtype=np.float64)
    if arr.ndim != 1:
        raise GnbEvidenceError(f"column {name!r}: expected 1-D, got shape {arr.shape!r}")
    return np.ascontiguousarray(arr)


def _as_int_array(record: Mapping[str, Any], name: str) -> np.ndarray:
    """Coerce column ``name`` to a contiguous 1-D int64 array."""
    arr = np.asarray(record[name])
    if arr.ndim != 1:
        raise GnbEvidenceError(f"column {name!r}: expected 1-D, got shape {arr.shape!r}")
    return np.ascontiguousarray(arr.astype(np.int64))


def parse_per_layer_sinr(entry: Any) -> np.ndarray:
    """Parse one ``per_layer_sinr_db_str`` cell into a float64 array.

    The schema stores the per-layer SINR vector as a comma-separated
    string (HDF5 cannot cleanly hold variable-length numeric arrays).
    The SISO sentinel is ``"0.0"`` (one element). HDF5 vlen round-trips
    may surface the value as ``bytes``; both decode the same way.

    Empty / whitespace-only cells map to a single ``0.0`` element so the
    caller always gets a non-empty array and ``mean`` / ``min`` are well
    defined.
    """
    if isinstance(entry, bytes):
        entry = entry.decode("utf-8")
    text = str(entry).strip()
    if not text:
        return np.zeros(1, dtype=np.float64)
    parts = [p for p in text.split(",") if p.strip()]
    if not parts:
        return np.zeros(1, dtype=np.float64)
    return np.asarray([float(p) for p in parts], dtype=np.float64)


def gnb_evidence_features(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the oracle-mediated gNB-side reference evidence block.

    Parameters
    ----------
    record
        Mapping of schema-1.4 column name -> 1-D array (numpy array or
        JSON-preview list). Must contain :data:`_REQUIRED_COLUMNS`.

    Returns
    -------
    dict
        The evidence block. Array values are float64 / int64 numpy
        arrays of length ``N_slots``. The block also carries the two
        scalar provenance keys:

        * ``evidence_source`` : :data:`EVIDENCE_SOURCE`.
        * ``oracle_mediated`` : ``True`` in v1.

        Array keys are exactly :data:`GNB_EVIDENCE_KEYS`.

    Raises
    ------
    GnbEvidenceError
        If a required column is missing or non-1-D, or the per-layer
        SINR strings disagree in length with the other columns.

    Notes
    -----
    ``gnb_inferred_sinr_db`` equals ``sinr_true_db`` in the offline MVP.
    This is the deliberate oracle stand-in for the SRS-reciprocity /
    DMRS estimate a deployed gNB computes; it is the *only* line
    Foresight rewrites to feed cuSense delay-Doppler evidence.
    """
    missing = [c for c in _REQUIRED_COLUMNS if c not in record]
    if missing:
        raise GnbEvidenceError(
            f"gnb_evidence_features: required columns {missing!r} missing from record; "
            f"present columns: {sorted(record.keys())!r}"
        )

    sinr_true = _as_float_array(record, "sinr_true_db")
    n_slots = int(sinr_true.shape[0])

    scheduled_rank = _as_int_array(record, "scheduled_rank")
    n_useful_layers = _as_int_array(record, "n_useful_layers")
    precoder_mismatch = _as_float_array(record, "precoder_mismatch_db")

    per_layer_raw = list(np.asarray(record["per_layer_sinr_db_str"], dtype=object).tolist())
    if len(per_layer_raw) != n_slots:
        raise GnbEvidenceError(
            f"per_layer_sinr_db_str has length {len(per_layer_raw)}, expected {n_slots}"
        )

    per_layer_mean = np.empty(n_slots, dtype=np.float64)
    per_layer_min = np.empty(n_slots, dtype=np.float64)
    for i, cell in enumerate(per_layer_raw):
        layers = parse_per_layer_sinr(cell)
        per_layer_mean[i] = float(np.mean(layers))
        per_layer_min[i] = float(np.min(layers))

    for name, arr in (
        ("scheduled_rank", scheduled_rank),
        ("n_useful_layers", n_useful_layers),
        ("precoder_mismatch_db", precoder_mismatch),
    ):
        if int(arr.shape[0]) != n_slots:
            raise GnbEvidenceError(f"column {name!r} has length {arr.shape[0]}, expected {n_slots}")

    return {
        "evidence_source": EVIDENCE_SOURCE,
        "oracle_mediated": True,
        # Oracle stand-in for the deployed SRS/DMRS reciprocity estimate.
        "gnb_inferred_sinr_db": sinr_true,
        "scheduled_rank": scheduled_rank,
        "n_useful_layers": n_useful_layers,
        "precoder_mismatch_db": precoder_mismatch,
        "per_layer_sinr_mean_db": per_layer_mean,
        "per_layer_sinr_min_db": per_layer_min,
    }
