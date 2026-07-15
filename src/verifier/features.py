"""Cross-layer verifier feature extraction (Phase 5 Sprint 5.1).

Implements :func:`build_verifier_features`, the pure, torch-free front
end of the Zero-Trust CSI Verifier ``z_t = V_phi(x_hat_t, x_t^gNB,
h_t, o_t)`` (manuscript Sec. III). It turns a per-slot schema-1.4 trace
into the scheduler-proximal feature families the manuscript names, so
the Sprint 5.2 Mixture-of-Experts detector trains and evaluates against
a stable feature contract.

Threat-model discipline
-----------------------
The verifier is a **gNB-side** detector. It sees only the *attacked*
report ``x_hat_t`` (what the scheduler consumed) and gNB-observable
evidence ``x_t^gNB`` (via :mod:`verifier.gnb_evidence`). It never sees
the attacker's honest report ``f_rep(x_t)`` -- that is the adversary's
private ground truth. Consequently **no honest-column** (``cqi_honest``,
``ri_honest``, ``pmi_honest``, ``sinr_reconstructed_db_honest``) is ever
consumed here. "Reported-vs-inferred" residuals compare the attacked
report against the gNB oracle evidence, not against the honest report.

Causality
---------
Every temporal feature (first differences, rolling means, window nets,
window maxima, RUE-waste growth) is **trailing / causal**: the value at
slot ``t`` uses only slots ``<= t``. The verifier runs online at
scheduling time, so a feature that peeked at a future slot would not be
computable in deployment. Slot 0 first-differences are 0 by convention.

Feature families (manuscript Sec. III)
--------------------------------------
1. Reported-vs-inferred SINR residual   -> ``channel_ref`` stream
2. RI plausibility                       -> ``four_stage_spatial`` stream
3. PMI / precoder mismatch               -> ``four_stage_spatial`` stream
4. Temporal CQI jumps                    -> ``reported`` stream
5. ACK/NACK surprise                     -> ``harq_bler`` stream
6. Rolling BLER mismatch                 -> ``harq_bler`` stream
7. OLLA offset drift                     -> ``controller_state`` stream
8. SALAD effective-SINR drift            -> ``controller_state`` stream
9. RUE-waste growth                      -> ``harq_bler`` stream

The five streams are the disjoint evidence partitions the Sprint 5.2
MoE experts consume (``ReportedExpert`` / ``HarqBlerExpert`` /
``ChannelRefExpert`` / ``SpatialPlausibilityExpert`` /
``ControllerStateExpert``) and the axes of the Sprint 5.2 / Phase 6
feature ablation grid.

Graceful degradation
--------------------
The always-on features need only the schema-1.4 ``verifier_features``
preview columns, so unit tests run on the vignette-preview JSON without
the LFS archive. The RUE-waste-growth family additionally needs the
resource-accounting columns (``num_prb``, ``num_data_symbols``,
``code_rate``, ``is_dl_slot``, ``decoded``, ``urllc_packet_present``,
``urllc_deadline_met``), which the preview does not carry. When those
are absent the two RUE features are emitted as ``0.0`` and their names
are recorded in :attr:`FeatureVector.degraded_features`, so a caller can
tell "neutral by absence" apart from "genuinely zero growth".

Labels (Sprint 6.3 label-integrity fix)
---------------------------------------
The binary authority-gating label is ``is_attacked OR harq_tampered``.
``is_attacked`` tracks report-content perturbation only and is False by
construction on every ``harq_tamper`` slot (the operator is a CSI-side
no-op); the per-slot ``harq_tampered`` schema column carries the
displaced-surface truth. When the ``harq_tampered`` column is absent
(e.g. the vignette previews) the label falls back to ``is_attacked``
alone and ``labels_harq_tampered`` is recorded in
:attr:`FeatureVector.degraded_features`.

HARQ/BLER history-window ablation (Revision Sprint R1.4, item 5b)
-----------------------------------------------------------------
``build_verifier_features(..., harq_history=x)`` with ``x in
HARQ_HISTORY_WINDOWS`` (5, 10, 20) is the opt-in SALAD-style
sliding-window ablation: it REPLACES the three scalar causal summaries
consumed by the HARQ/BLER expert (``acknack_surprise_causal_mean``,
``rolling_bler_mismatch``, ``rue_waste_growth``) with an explicit
last-``x``-slot history vector over the raw per-slot series those
summaries were computed from (``observed_nack``, ``bler_predicted``,
``rue_waste_causal``), fed into the same shallow MLP expert. The
history is causal: lag ``k`` at slot ``t`` is the series value at slot
``t - k``, zero-padded for ``t - k < 0``. For ``x >= window`` the
history strictly supersets the summarized evidence on slots
``t >= x - 1`` (the trailing means and the waste first-difference are
piecewise-linear in the lags), so the R3.3 null-or-win comparison is
information-monotone by construction. No RNN is introduced here.

The flag is DEFAULT OFF, and the frozen v1 module-level contract
(:data:`FEATURE_NAMES`, :data:`FEATURE_STREAMS`,
:data:`ORACLE_MEDIATED_STREAMS`) is never mutated: the variant contract
is produced by :func:`feature_names_for` / :func:`feature_streams_for`
so the R0.4 verifier-surface-frozen gate keeps holding byte-exactly.

Purity
------
Reuses :mod:`metrics.rue` (Eqs. 5-7) for the RUE-waste feature rather
than reimplementing the resource accounting -- the ``OFFLINE_DEFENSE.md``
Sec. 1 "do not create parallel infrastructure" mandate. Torch-free and
Sionna-free; numpy only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from link_adaptation import ACK, MISSING_HARQ, NACK
from metrics.rue import RUEParams, rue_waste
from verifier.gnb_evidence import gnb_evidence_features

__all__ = [
    "DEFAULT_WINDOW",
    "FEATURE_NAMES",
    "FEATURE_STREAMS",
    "HARQ_HISTORY_REPLACED_FEATURES",
    "HARQ_HISTORY_SERIES",
    "HARQ_HISTORY_WINDOWS",
    "ORACLE_MEDIATED_STREAMS",
    "RUE_FEATURE_NAMES",
    "FeatureExtractionError",
    "FeatureVector",
    "build_verifier_features",
    "feature_names_for",
    "feature_streams_for",
    "harq_history_feature_names",
]


#: Default causal window (slots) for the rolling features. Ten slots is
#: the manuscript Sec. III window and the SALAD-with-CQI 5-10 slot
#: cancellation horizon the oscillatory/targeted-tail signatures live in.
DEFAULT_WINDOW: int = 10


#: Ordered feature names. This tuple defines the column order of
#: :attr:`FeatureVector.matrix`; downstream code binds to positions by
#: name via :meth:`FeatureVector.feature_index`, never by hard-coded
#: index. Append-only: never reorder or delete without bumping the
#: verifier feature-schema contract.
FEATURE_NAMES: tuple[str, ...] = (
    # Family 1 -- Reported-vs-inferred SINR residual
    "reported_vs_inferred_sinr_residual_db",
    "reported_vs_inferred_sinr_residual_causal_mean_db",
    # Family 2 -- RI plausibility
    "ri_report_gap",
    "ri_scheduled_overclaim",
    # Family 3 -- PMI / precoder mismatch
    "precoder_mismatch_db",
    "pmi_temporal_jump",
    # Family 4 -- Temporal CQI jumps
    "cqi_temporal_jump",
    "cqi_temporal_jump_window_max",
    # Family 5 -- ACK/NACK surprise
    "acknack_surprise",
    "acknack_surprise_causal_mean",
    # Family 6 -- Rolling BLER mismatch
    "rolling_bler_mismatch",
    # Family 7 -- OLLA offset drift
    "olla_offset_drift",
    "olla_offset_window_net",
    # Family 8 -- SALAD effective-SINR drift
    "salad_sinr_drift",
    "salad_sinr_window_net",
    # Family 9 -- RUE-waste growth
    "rue_waste_causal",
    "rue_waste_growth",
)


#: Feature -> evidence-stream partition. The five streams are disjoint
#: and cover :data:`FEATURE_NAMES` exactly; the Sprint 5.2 MoE experts
#: and the feature-ablation masks index into this mapping.
FEATURE_STREAMS: dict[str, tuple[str, ...]] = {
    "channel_ref": (
        "reported_vs_inferred_sinr_residual_db",
        "reported_vs_inferred_sinr_residual_causal_mean_db",
    ),
    "four_stage_spatial": (
        "ri_report_gap",
        "ri_scheduled_overclaim",
        "precoder_mismatch_db",
    ),
    "reported": (
        "pmi_temporal_jump",
        "cqi_temporal_jump",
        "cqi_temporal_jump_window_max",
    ),
    "harq_bler": (
        "acknack_surprise",
        "acknack_surprise_causal_mean",
        "rolling_bler_mismatch",
        "rue_waste_causal",
        "rue_waste_growth",
    ),
    "controller_state": (
        "olla_offset_drift",
        "olla_offset_window_net",
        "salad_sinr_drift",
        "salad_sinr_window_net",
    ),
}


#: Streams whose features consume oracle-mediated evidence (the SINR
#: oracle and the four-stage-scheduler truth). Any FeatureVector that
#: includes these streams is oracle-mediated and its downstream metrics
#: carry ``oracle_mediated: true``. Foresight's cuSense swap removes the
#: oracle mediation from exactly these two streams.
ORACLE_MEDIATED_STREAMS: tuple[str, ...] = ("channel_ref", "four_stage_spatial")


#: The two features that require the resource-accounting columns and
#: degrade to 0.0 when those columns are absent (e.g. on the vignette
#: preview). Recorded so callers can distinguish neutral-by-absence.
RUE_FEATURE_NAMES: tuple[str, ...] = ("rue_waste_causal", "rue_waste_growth")


#: Allowed HARQ/BLER history-window lengths for the Sprint R1.4 item-5b
#: ablation. The R3.3 sibling detection runs sweep exactly this set.
HARQ_HISTORY_WINDOWS: tuple[int, ...] = (5, 10, 20)


#: The three scalar causal summaries the history vector REPLACES when
#: ``harq_history`` is enabled. All three live in the ``harq_bler``
#: stream; no other stream is touched by the ablation.
HARQ_HISTORY_REPLACED_FEATURES: tuple[str, ...] = (
    "acknack_surprise_causal_mean",
    "rolling_bler_mismatch",
    "rue_waste_growth",
)


#: Raw per-slot series the history vector exposes, in feature order.
#: ``observed_nack`` and ``bler_predicted`` are the two inputs of the
#: ACK/NACK-surprise and rolling-BLER-mismatch summaries (the SALAD-style
#: sliding HARQ/BLER window); ``rue_waste`` is the trailing-window
#: RUE-waste series whose first difference was ``rue_waste_growth``.
HARQ_HISTORY_SERIES: tuple[str, ...] = ("observed_nack", "bler_predicted", "rue_waste")


def _validate_harq_history(harq_history: int | None) -> None:
    """Fail loud on a history length outside :data:`HARQ_HISTORY_WINDOWS`."""
    if harq_history is not None and harq_history not in HARQ_HISTORY_WINDOWS:
        raise FeatureExtractionError(
            f"harq_history must be None or one of {HARQ_HISTORY_WINDOWS!r}, got {harq_history!r}"
        )


def harq_history_feature_names(harq_history: int) -> tuple[str, ...]:
    """Ordered history-feature names for one history length.

    Series-major, lag-minor: for each series in
    :data:`HARQ_HISTORY_SERIES`, lags ``0 .. harq_history - 1`` (lag
    ``k`` at slot ``t`` reads slot ``t - k``; ``t - k < 0`` is
    zero-padded). Two-digit lag suffix keeps the names sortable up to
    the maximum allowed window of 20.
    """
    if harq_history not in HARQ_HISTORY_WINDOWS:
        raise FeatureExtractionError(
            f"harq_history must be one of {HARQ_HISTORY_WINDOWS!r}, got {harq_history!r}"
        )
    return tuple(
        f"harq_hist_{series}_lag{k:02d}"
        for series in HARQ_HISTORY_SERIES
        for k in range(harq_history)
    )


def feature_names_for(harq_history: int | None = None) -> tuple[str, ...]:
    """Ordered feature names for a given ``harq_history`` setting.

    ``None`` returns the frozen v1 :data:`FEATURE_NAMES` object itself
    (identity, so the R0.4 frozen-surface invariant is trivially
    preserved). An allowed history length returns the variant contract:
    the fourteen retained v1 features in their frozen relative order,
    followed by the appended history block.
    """
    _validate_harq_history(harq_history)
    if harq_history is None:
        return FEATURE_NAMES
    retained = tuple(n for n in FEATURE_NAMES if n not in HARQ_HISTORY_REPLACED_FEATURES)
    return retained + harq_history_feature_names(harq_history)


def feature_streams_for(harq_history: int | None = None) -> dict[str, tuple[str, ...]]:
    """Feature -> evidence-stream partition for a ``harq_history`` setting.

    ``None`` returns the frozen v1 :data:`FEATURE_STREAMS` object itself.
    An allowed history length returns a variant partition in which only
    the ``harq_bler`` stream changes: the two retained per-slot features
    (``acknack_surprise``, ``rue_waste_causal``) followed by the history
    block. The five stream keys, their order, and the other four streams
    are identical to v1, so :data:`verifier.ablations.STREAM_ORDER` and
    the ablation masks apply unchanged.
    """
    _validate_harq_history(harq_history)
    if harq_history is None:
        return FEATURE_STREAMS
    variant = dict(FEATURE_STREAMS)
    variant["harq_bler"] = (
        "acknack_surprise",
        "rue_waste_causal",
        *harq_history_feature_names(harq_history),
    )
    return variant


#: Columns needed for the always-on (non-RUE) features. Missing any of
#: these raises :class:`FeatureExtractionError`.
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sinr_reconstructed_db_attacked",
    "cqi_attacked",
    "ri_attacked",
    "pmi_attacked",
    "harq_feedback",
    "bler_predicted",
    "olla_offset_db",
    "salad_sinr_estimate_db",
)


#: Columns metrics.rue needs for the RUE-waste family. All present ->
#: real growth signal; any missing -> degrade the two RUE features.
_RUE_INPUT_COLUMNS: tuple[str, ...] = (
    "is_dl_slot",
    "num_prb",
    "num_data_symbols",
    "code_rate",
    "decoded",
    "urllc_packet_present",
    "urllc_deadline_met",
)


class FeatureExtractionError(ValueError):
    """A reported-feature column was missing, non-1-D, or length-mismatched.

    Distinct from :class:`verifier.gnb_evidence.GnbEvidenceError`, which
    signals a break in the oracle-evidence seam.
    """


# ---------------------------------------------------------------------------
# FeatureVector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureVector:
    """A per-slot feature matrix plus labels and provenance.

    Attributes
    ----------
    names
        Feature names in column order (== :data:`FEATURE_NAMES`).
    matrix
        ``(N_slots, N_features)`` float64 array. Row ``t`` is the causal
        feature vector the verifier consumes at slot ``t``.
    labels
        ``(N_slots,)`` int64 array of the per-slot ``is_attacked`` ground
        truth (the binary authority-gating label). All zeros if the
        record carried no ``is_attacked`` column.
    attack_label_id
        ``(N_slots,)`` int64 array indexing
        :data:`harness.schema.ATTACK_LABEL_REGISTRY`. Carried for
        stratified eval; the verifier is *not* trained as an attack
        classifier.
    streams
        Feature -> stream partition (== :data:`FEATURE_STREAMS`).
    oracle_mediated_streams
        Streams that consumed oracle-mediated evidence in this vector.
    degraded_features
        Feature names emitted as 0.0 because their input columns were
        absent (e.g. RUE features on the vignette preview) plus a
        ``labels_is_attacked`` / ``attack_label_id`` sentinel when those
        columns were absent.
    window
        Causal window (slots) used for the rolling features.
    n_slots
        Number of slots (matrix rows).
    harq_history
        Sprint R1.4 item-5b flag: ``None`` for the frozen v1 feature
        set; an entry of :data:`HARQ_HISTORY_WINDOWS` when the
        HARQ/BLER history-window variant produced this vector.
    """

    names: tuple[str, ...]
    matrix: np.ndarray
    labels: np.ndarray
    attack_label_id: np.ndarray
    streams: dict[str, tuple[str, ...]]
    oracle_mediated_streams: tuple[str, ...]
    degraded_features: tuple[str, ...]
    window: int
    n_slots: int
    harq_history: int | None = None

    def feature_index(self, name: str) -> int:
        """Return the matrix column index of feature ``name``."""
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown feature {name!r}; known: {self.names!r}") from exc

    def column(self, name: str) -> np.ndarray:
        """Return the ``(N_slots,)`` column for feature ``name``."""
        return self.matrix[:, self.feature_index(name)]

    def stream_matrix(self, stream: str) -> np.ndarray:
        """Return the ``(N_slots, k)`` submatrix for one evidence stream.

        Used by the Sprint 5.2 experts and the feature-ablation masks to
        route disjoint evidence to disjoint expert heads.
        """
        if stream not in self.streams:
            raise KeyError(f"unknown stream {stream!r}; known: {sorted(self.streams)!r}")
        idx = [self.feature_index(n) for n in self.streams[stream]]
        return self.matrix[:, idx]

    @property
    def oracle_mediated(self) -> bool:
        """Whether this vector consumed any oracle-mediated evidence.

        ``True`` in the v1 offline MVP (the ``channel_ref`` stream is
        always present). Propagated into every downstream metric's JSON
        as ``oracle_mediated: true`` per ``OFFLINE_DEFENSE.md`` Sec. 0.2.
        """
        return len(self.oracle_mediated_streams) > 0

    def provenance(self) -> dict[str, Any]:
        """JSON-serializable feature-schema provenance block.

        Kept sort-friendly (plain ``str`` / ``int`` / ``bool`` / list)
        so the caller can dump it with ``sort_keys=True`` for the
        byte-stable training-provenance JSON.
        """
        return {
            "feature_names": list(self.names),
            "feature_streams": {k: list(v) for k, v in sorted(self.streams.items())},
            "oracle_mediated": bool(self.oracle_mediated),
            "oracle_mediated_streams": list(self.oracle_mediated_streams),
            "degraded_features": list(self.degraded_features),
            "window": int(self.window),
            "harq_history": None if self.harq_history is None else int(self.harq_history),
            "n_slots": int(self.n_slots),
            "n_features": len(self.names),
        }


# ---------------------------------------------------------------------------
# Column coercion helpers
# ---------------------------------------------------------------------------


def _float_col(record: Mapping[str, Any], name: str) -> np.ndarray:
    arr = np.asarray(record[name], dtype=np.float64)
    if arr.ndim != 1:
        raise FeatureExtractionError(f"column {name!r}: expected 1-D, got shape {arr.shape!r}")
    return np.ascontiguousarray(arr)


def _int_col(record: Mapping[str, Any], name: str) -> np.ndarray:
    arr = np.asarray(record[name])
    if arr.ndim != 1:
        raise FeatureExtractionError(f"column {name!r}: expected 1-D, got shape {arr.shape!r}")
    return np.ascontiguousarray(arr.astype(np.int64))


# ---------------------------------------------------------------------------
# Causal temporal primitives (no future leakage)
# ---------------------------------------------------------------------------


def _causal_first_diff(x: np.ndarray) -> np.ndarray:
    """First difference with a leading 0 (``out[t] = x[t] - x[t-1]``)."""
    if x.shape[0] == 0:
        return x.astype(np.float64, copy=True)
    return np.diff(x.astype(np.float64), prepend=x[:1].astype(np.float64))


def _causal_trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over ``[max(0, t - window + 1), t]`` (inclusive)."""
    n = int(x.shape[0])
    if n == 0:
        return x.astype(np.float64, copy=True)
    xf = x.astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(xf)))
    idx = np.arange(n)
    start = np.maximum(0, idx - window + 1)
    counts = (idx + 1 - start).astype(np.float64)
    return (csum[idx + 1] - csum[start]) / counts


def _causal_window_net(x: np.ndarray, window: int) -> np.ndarray:
    """Net change over the trailing window (``x[t] - x[max(0,t-w+1)]``)."""
    n = int(x.shape[0])
    if n == 0:
        return x.astype(np.float64, copy=True)
    xf = x.astype(np.float64)
    idx = np.arange(n)
    start = np.maximum(0, idx - window + 1)
    return xf[idx] - xf[start]


def _causal_lag_history(x: np.ndarray, history: int) -> np.ndarray:
    """Causal ``(n, history)`` lag matrix: ``out[t, k] = x[t - k]``.

    Lag 0 is the current slot; ``t - k < 0`` is zero-padded, mirroring
    the slot-0 first-difference convention. Column ``k`` is exactly the
    series delayed by ``k`` slots, so the matrix is computable online at
    scheduling time (no future leakage).
    """
    n = int(x.shape[0])
    xf = x.astype(np.float64)
    out = np.zeros((n, history), dtype=np.float64)
    for k in range(history):
        if k < n:
            out[k:, k] = xf[: n - k]
    return out


def _causal_trailing_max(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing maximum over ``[max(0, t - window + 1), t]`` (inclusive).

    A short explicit loop -- ``n_slots`` is 200 per shard, so the O(n)
    passes are negligible, and a monotone-deque optimization would only
    obscure the intent.
    """
    n = int(x.shape[0])
    out = np.empty(n, dtype=np.float64)
    xf = x.astype(np.float64)
    for t in range(n):
        start = max(0, t - window + 1)
        out[t] = float(np.max(xf[start : t + 1]))
    return out


# ---------------------------------------------------------------------------
# ACK/NACK helpers
# ---------------------------------------------------------------------------


def _observed_nack_series(harq: np.ndarray, bler_predicted: np.ndarray) -> np.ndarray:
    """Per-slot observed NACK indicator from the HARQ stream.

    ``NACK -> 1.0``, ``ACK -> 0.0``. A ``MISSING`` slot carries no
    observation, so it is filled with ``bler_predicted`` -- which makes
    its surprise (observed - predicted) exactly 0 and keeps the
    trailing-window rates unbiased by feedback gaps.
    """
    observed = np.where(harq == NACK, 1.0, np.where(harq == ACK, 0.0, bler_predicted))
    # Guard: any HARQ value outside {MISSING, NACK, ACK} is treated as
    # missing (defensive; the schema constrains harq_feedback to these).
    unknown = ~np.isin(harq, (MISSING_HARQ, NACK, ACK))
    if bool(np.any(unknown)):
        observed = np.where(unknown, bler_predicted, observed)
    return observed.astype(np.float64)


# ---------------------------------------------------------------------------
# RUE-waste growth (reuses metrics.rue Eqs. 5-7)
# ---------------------------------------------------------------------------


def _rue_waste_causal_series(record: Mapping[str, Any], window: int) -> np.ndarray:
    """Trailing-window ``RUE_waste`` per slot via :func:`metrics.rue.rue_waste`.

    The windowed scheduled/good RUE is a simple mean of per-slot
    contributions (the ``|W|`` in Eq. 5 is the window length), so calling
    :func:`rue_waste` on each trailing slice reproduces the windowed
    ``RUE_sched - RUE_good`` exactly while reusing the vetted resource
    accounting rather than duplicating Eqs. 5-7. ``N_slots`` is small
    (200/shard), so the O(n * window) slicing cost is immaterial.
    """
    n = int(np.asarray(record["is_dl_slot"]).shape[0])
    params = RUEParams.boccuzzi_example()
    # Materialize only the columns metrics.rue reads, once.
    rue_cols = {c: np.asarray(record[c]) for c in _RUE_INPUT_COLUMNS}
    out = np.empty(n, dtype=np.float64)
    for t in range(n):
        start = max(0, t - window + 1)
        window_slice = {c: rue_cols[c][start : t + 1] for c in _RUE_INPUT_COLUMNS}
        out[t] = float(rue_waste(window_slice, params))
    return out


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_verifier_features(
    record: Mapping[str, Any],
    *,
    window: int = DEFAULT_WINDOW,
    harq_history: int | None = None,
) -> FeatureVector:
    """Build the per-slot verifier feature matrix from a schema-1.4 trace.

    Parameters
    ----------
    record
        Mapping of schema-1.4 column name -> 1-D array (numpy array, or
        JSON-preview list). Must contain :data:`_REQUIRED_COLUMNS` and
        the columns :func:`verifier.gnb_evidence.gnb_evidence_features`
        requires. The RUE-input columns (:data:`_RUE_INPUT_COLUMNS`) are
        optional; the two RUE features degrade to 0.0 without them.
    window
        Causal window (slots) for the rolling features. Must be >= 1.
    harq_history
        ``None`` (default) emits the frozen v1 feature set, byte-for-byte
        identical to the pre-R1.4 behavior. An entry of
        :data:`HARQ_HISTORY_WINDOWS` enables the item-5b ablation:
        the three :data:`HARQ_HISTORY_REPLACED_FEATURES` summaries are
        replaced by the causal last-``harq_history``-slot history block
        over :data:`HARQ_HISTORY_SERIES` (see the module docstring).

    Returns
    -------
    FeatureVector
        Immutable feature matrix + labels + provenance.

    Raises
    ------
    FeatureExtractionError
        On ``window < 1``, an invalid ``harq_history``, a
        missing/non-1-D required column, or a column-length
        disagreement.
    verifier.gnb_evidence.GnbEvidenceError
        On a broken oracle-evidence column.
    """
    if window < 1:
        raise FeatureExtractionError(f"window must be >= 1, got {window}")
    _validate_harq_history(harq_history)

    missing = [c for c in _REQUIRED_COLUMNS if c not in record]
    if missing:
        raise FeatureExtractionError(
            f"build_verifier_features: required columns {missing!r} missing; "
            f"present columns: {sorted(record.keys())!r}"
        )

    # Oracle-mediated gNB evidence (SINR reference + four-stage truth).
    evidence = gnb_evidence_features(record)

    # Reported (attacked) columns -- the only report state the gNB sees.
    sinr_rep = _float_col(record, "sinr_reconstructed_db_attacked")
    cqi_att = _float_col(record, "cqi_attacked")
    ri_att = _int_col(record, "ri_attacked")
    pmi_att = _float_col(record, "pmi_attacked")
    harq = _int_col(record, "harq_feedback")
    bler_pred = _float_col(record, "bler_predicted")
    olla_offset = _float_col(record, "olla_offset_db")
    salad_sinr = _float_col(record, "salad_sinr_estimate_db")

    n_slots = int(sinr_rep.shape[0])

    # Length-agreement guard across every consumed reported column.
    for name, arr in (
        ("cqi_attacked", cqi_att),
        ("ri_attacked", ri_att),
        ("pmi_attacked", pmi_att),
        ("harq_feedback", harq),
        ("bler_predicted", bler_pred),
        ("olla_offset_db", olla_offset),
        ("salad_sinr_estimate_db", salad_sinr),
    ):
        if int(arr.shape[0]) != n_slots:
            raise FeatureExtractionError(
                f"column {name!r} has length {arr.shape[0]}, expected {n_slots}"
            )

    gnb_sinr = np.asarray(evidence["gnb_inferred_sinr_db"], dtype=np.float64)
    n_useful = np.asarray(evidence["n_useful_layers"], dtype=np.float64)
    scheduled_rank = np.asarray(evidence["scheduled_rank"], dtype=np.float64)
    precoder_mismatch = np.asarray(evidence["precoder_mismatch_db"], dtype=np.float64)

    degraded: list[str] = []

    # -- Family 1: reported-vs-inferred SINR residual --------------------
    sinr_residual = sinr_rep - gnb_sinr
    sinr_residual_mean = _causal_trailing_mean(sinr_residual, window)

    # -- Family 2: RI plausibility --------------------------------------
    ri_report_gap = ri_att.astype(np.float64) - n_useful
    ri_scheduled_overclaim = scheduled_rank - n_useful

    # -- Family 3: PMI / precoder mismatch ------------------------------
    pmi_jump = np.abs(_causal_first_diff(pmi_att))

    # -- Family 4: temporal CQI jumps -----------------------------------
    cqi_jump = np.abs(_causal_first_diff(cqi_att))
    cqi_jump_window_max = _causal_trailing_max(cqi_jump, window)

    # -- Family 5: ACK/NACK surprise ------------------------------------
    observed_nack = _observed_nack_series(harq, bler_pred)
    acknack_surprise = observed_nack - bler_pred

    # -- Family 7: OLLA offset drift ------------------------------------
    olla_drift = _causal_first_diff(olla_offset)
    olla_window_net = _causal_window_net(olla_offset, window)

    # -- Family 8: SALAD effective-SINR drift ---------------------------
    salad_drift = _causal_first_diff(salad_sinr)
    salad_window_net = _causal_window_net(salad_sinr, window)

    # -- Family 9: RUE-waste series (degrades without resource columns) --
    rue_missing = [c for c in _RUE_INPUT_COLUMNS if c not in record]
    rue_degraded = bool(rue_missing)
    if rue_degraded:
        rue_waste_causal = np.zeros(n_slots, dtype=np.float64)
    else:
        rue_waste_causal = _rue_waste_causal_series(record, window)

    # -- Assemble matrix in contract order -------------------------------
    names = feature_names_for(harq_history)
    streams = feature_streams_for(harq_history)
    columns: dict[str, np.ndarray] = {
        "reported_vs_inferred_sinr_residual_db": sinr_residual,
        "reported_vs_inferred_sinr_residual_causal_mean_db": sinr_residual_mean,
        "ri_report_gap": ri_report_gap,
        "ri_scheduled_overclaim": ri_scheduled_overclaim,
        "precoder_mismatch_db": precoder_mismatch,
        "pmi_temporal_jump": pmi_jump,
        "cqi_temporal_jump": cqi_jump,
        "cqi_temporal_jump_window_max": cqi_jump_window_max,
        "acknack_surprise": acknack_surprise,
        "olla_offset_drift": olla_drift,
        "olla_offset_window_net": olla_window_net,
        "salad_sinr_drift": salad_drift,
        "salad_sinr_window_net": salad_window_net,
        "rue_waste_causal": rue_waste_causal,
    }

    if harq_history is None:
        # Frozen v1 scalar summaries (Families 5/6/9 summary terms).
        columns["acknack_surprise_causal_mean"] = _causal_trailing_mean(
            np.abs(acknack_surprise), window
        )
        windowed_observed_bler = _causal_trailing_mean(observed_nack, window)
        windowed_pred_bler = _causal_trailing_mean(bler_pred, window)
        columns["rolling_bler_mismatch"] = windowed_observed_bler - windowed_pred_bler
        if rue_degraded:
            columns["rue_waste_growth"] = np.zeros(n_slots, dtype=np.float64)
            degraded.extend(RUE_FEATURE_NAMES)
        else:
            columns["rue_waste_growth"] = _causal_first_diff(rue_waste_causal)
    else:
        # Sprint R1.4 item-5b variant: the raw causal sliding window over
        # the series the replaced summaries were computed from.
        series_map: dict[str, np.ndarray] = {
            "observed_nack": observed_nack,
            "bler_predicted": bler_pred,
            "rue_waste": rue_waste_causal,
        }
        for series in HARQ_HISTORY_SERIES:
            hist = _causal_lag_history(series_map[series], harq_history)
            for k in range(harq_history):
                columns[f"harq_hist_{series}_lag{k:02d}"] = hist[:, k]
        if rue_degraded:
            degraded.append("rue_waste_causal")
            degraded.extend(f"harq_hist_rue_waste_lag{k:02d}" for k in range(harq_history))
    matrix = np.column_stack([columns[name] for name in names]).astype(np.float64)

    # -- Labels ---------------------------------------------------------
    # The binary authority-gating label is the union of the two
    # scheduler-visible corruption flags (Sprint 6.3 label-integrity fix):
    #
    # * ``is_attacked`` -- the injector's report-perturbation flag. It is
    #   False by construction on every ``harq_tamper`` slot because
    #   :meth:`attacks.harq_tamper.HARQTamperAttack.apply` is a CSI-side
    #   no-op (the lie rides the ACK/NACK stream, not the report).
    # * ``harq_tampered`` -- the per-slot HARQ flip flag the schema
    #   records from :meth:`~attacks.harq_tamper.HARQTamperAttack.apply_harq`.
    #
    # Labeling from ``is_attacked`` alone silently drops the manuscript's
    # displaced-feedback surface (Sec. II: "HARQ-adjacent corruption as a
    # displaced feedback surface"): every harq_tamper slot becomes a
    # negative, so a verifier alarm on a genuinely tampered slot is
    # scored as a false reject. The RQ2-G1b label-coverage gate
    # (:mod:`validation.detection_gates`) machine-enforces that every
    # attacked family contributes positives at nonzero strength.
    if "is_attacked" in record:
        labels = np.asarray(record["is_attacked"]).astype(np.int64)
    else:
        labels = np.zeros(n_slots, dtype=np.int64)
        degraded.append("labels_is_attacked")
    if "harq_tampered" in record:
        harq_tampered = np.asarray(record["harq_tampered"]).astype(np.int64)
        if int(harq_tampered.shape[0]) != n_slots:
            raise FeatureExtractionError(
                f"harq_tampered length {harq_tampered.shape[0]} disagrees with n_slots={n_slots}"
            )
        labels = np.maximum(labels, (harq_tampered != 0).astype(np.int64))
    else:
        degraded.append("labels_harq_tampered")
    if "attack_label_id" in record:
        attack_label_id = np.asarray(record["attack_label_id"]).astype(np.int64)
    else:
        attack_label_id = np.zeros(n_slots, dtype=np.int64)
        degraded.append("attack_label_id")

    if int(labels.shape[0]) != n_slots or int(attack_label_id.shape[0]) != n_slots:
        raise FeatureExtractionError(
            f"label columns disagree with n_slots={n_slots}: "
            f"is_attacked={labels.shape[0]}, attack_label_id={attack_label_id.shape[0]}"
        )

    return FeatureVector(
        names=names,
        matrix=matrix,
        labels=labels,
        attack_label_id=attack_label_id,
        streams=streams,
        oracle_mediated_streams=ORACLE_MEDIATED_STREAMS,
        degraded_features=tuple(degraded),
        window=int(window),
        n_slots=n_slots,
        harq_history=harq_history,
    )
