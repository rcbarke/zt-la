"""Zero-Trust CSI Verifier detection KPIs (Phase 6 Sprint 6.1).

Fills the ``metrics.detection`` stub promised by ``metrics.__init__`` and
``OFFLINE_DEFENSE.md`` Sprint 6.1. These are the offline evaluation
metrics the Phase-6 stratified eval driver (Sprint 6.2,
``scripts/04_eval_detection.py``) computes per stratified cell at each
detector's *frozen* ``theta_trust``, then bootstraps into a CI.

Manuscript authority-gating definitions (Sec. VI), encoded verbatim so
the RQ2 gates can bind to them:

* A **false accept** = a tampered report (``is_attacked == 1``) that the
  verifier trusts, i.e. ``z_t < theta_trust``.
* A **false reject** = an honest report (``is_attacked == 0``) that the
  verifier flags, i.e. ``z_t >= theta_trust``.

``z_t`` is the detector trust score with the convention *higher =
less trusted* (``P(attacked)``); a report is flagged untrusted iff
``z_t >= theta_trust``.

Return contract
---------------
Every KPI returns a *scalar plus enough structure to bootstrap a CI*
(the Sprint-6.1 DoD). Two carriers express that:

* :class:`MetricSample` -- for KPIs that are a **mean of per-unit
  values** (the two rates, detection delay, targeted-tail miss). Its
  ``value == mean(units)``, so ``paired_bootstrap_ci(units)`` (the same
  primitive the ASR study uses) is the CI; :meth:`MetricSample.ci` is
  the convenience wrapper.
* :class:`RankMetric` -- for KPIs that are **not** a mean of iid units
  (ROC-AUC, PR-AUC, ECE). Their statistically-correct CI is a *case
  bootstrap*: resample ``(score, label)`` rows with replacement and
  recompute the estimator. :meth:`RankMetric.ci` does exactly that.

Layering / no-parallel-infrastructure
-------------------------------------
This module is deliberately ``numpy``-only and imports nothing from
``verifier`` (which itself imports ``metrics.rue``); keeping the edge
one-directional avoids a cyclic package dependency. The primitives here
duplicate three functions that Sprint 5.3/5.4 landed earlier in the
(frozen) ``verifier`` package -- ``verifier.train._roc_auc`` /
``_pr_auc`` and ``verifier.calibrate.expected_calibration_error`` /
``confusion_at_threshold``. That duplication is intentional and is held
to a single tested contract by ``tests/unit/test_detection_metrics.py``,
which asserts byte-equality against those frozen implementations (the
AUC parity test is torch-gated; the calibrate parity tests are
torch-free). The canonical home for these primitives should flip to
this module in a later refactor sprint (with ``calibrate`` delegating
here), gated by the calibration byte-equality re-run; it is intentionally
*not* done now so no Phase-5 checkpoint/JSON output shifts.

References
----------
* ``OFFLINE_DEFENSE.md`` Sprint 6.1 / 6.2 / 6.3 (RQ2 gates).
* Closing the Loop Sec. VI -- authority-gating false accept / reject.
* ``src/metrics/paired_bootstrap.py`` -- the shared percentile bootstrap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
    paired_bootstrap_ci,
)

__all__ = [
    "DetectionError",
    "DetectionReport",
    "MetricSample",
    "RankMetric",
    "ScalarCI",
    "detection_delay_slots",
    "evaluate_detection",
    "expected_calibration_error",
    "false_accept_rate",
    "false_reject_rate",
    "pr_auc",
    "roc_auc",
    "targeted_tail_miss_rate",
    "undetected_episode_fraction",
]

# Per-metric bootstrap seeds. Distinct streams per KPI (mirrors the ASR
# gate convention: gate (a)=0, (b)=1, ...) so the streams are independent
# and the emitted JSON is byte-stable across re-runs.
_SEED_ROC_AUC = 0
_SEED_PR_AUC = 1
_SEED_FALSE_ACCEPT = 2
_SEED_FALSE_REJECT = 3
_SEED_DELAY = 4
_SEED_ECE = 5
_SEED_TAIL_MISS = 6
_SEED_UNDETECTED = 7


class DetectionError(ValueError):
    """A detection-metric input was malformed (shape/length/label mismatch)."""


# ---------------------------------------------------------------------------
# Input normalization (mirrors verifier.calibrate._as_scores_labels; the
# metric-output parity is asserted in the Sprint-6.1 tests).
# ---------------------------------------------------------------------------


def _as_scores_labels(scores: object, labels: object) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise DetectionError(f"scores/labels length mismatch: {s.shape[0]} vs {y.shape[0]}")
    if s.shape[0] == 0:
        raise DetectionError("empty scores/labels")
    if not np.all(np.isfinite(s)):
        raise DetectionError("scores contain non-finite values")
    y = y.astype(np.int64)
    if not np.all((y == 0) | (y == 1)):
        raise DetectionError("labels must be binary 0/1 (is_attacked)")
    return s, y


# ---------------------------------------------------------------------------
# Result carriers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricSample:
    """A mean-style detection KPI plus the per-unit vector that bootstraps it.

    ``value == float(mean(units))`` (up to floating point), so feeding
    ``units`` to :func:`metrics.paired_bootstrap.paired_bootstrap_ci`
    yields the percentile CI on ``value``. ``unit_kind`` documents what
    one resampling unit is (``"attacked_verdict"``, ``"honest_verdict"``,
    ``"episode"``, ``"event_slot"``). ``value`` is ``nan`` and ``units``
    is empty when the metric is undefined (e.g. no positives to average).
    """

    name: str
    value: float
    unit_kind: str
    units: tuple[float, ...]

    @property
    def n(self) -> int:
        """Number of bootstrap units contributing to ``value``."""
        return len(self.units)

    def is_sufficient(self, min_units: int) -> bool:
        """``True`` iff at least ``min_units`` verdicts back this metric.

        The Sprint-6.1 ``min_verdicts_floor``: a cell with fewer verdicts
        emits ``nan`` + an ``insufficient_n`` flag rather than a
        misleadingly-precise number (never silently dropped).
        """
        return self.n >= int(min_units)

    def ci(
        self,
        *,
        n_resamples: int = DEFAULT_BOOTSTRAP_N,
        ci_level: float = DEFAULT_CI_LEVEL,
        rng_seed: int = 0,
    ) -> BootstrapCI:
        """Percentile CI on ``value`` via the shared mean bootstrap."""
        return paired_bootstrap_ci(
            self.units, n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed
        )


@dataclass(frozen=True, eq=False)
class RankMetric:
    """A case-style detection KPI (ROC-AUC / PR-AUC / ECE).

    These are not means of iid units, so the CI is a *case bootstrap*:
    :meth:`ci` resamples ``(score, label)`` rows with replacement and
    recomputes the estimator, dropping single-class resamples (whose AUC
    is undefined) before taking percentiles. ``value`` is the empirical
    point estimate on the full cell (not a bootstrap mean), matching the
    :class:`~metrics.paired_bootstrap.BootstrapCI` convention.

    ``eq=False`` because the frozen carrier holds ``numpy`` arrays; compare
    on ``value`` explicitly.
    """

    name: str
    value: float
    scores: np.ndarray
    labels: np.ndarray
    estimator: str
    n_bins: int = 0

    @property
    def n(self) -> int:
        """Number of scored slots in the cell."""
        return int(self.scores.shape[0])

    def is_sufficient(self, min_units: int) -> bool:
        """``True`` iff the cell has at least ``min_units`` scored slots."""
        return self.n >= int(min_units)

    def _estimate(self, s: np.ndarray, y: np.ndarray) -> float:
        if self.estimator == "roc_auc":
            return _roc_auc_np(s, y)
        if self.estimator == "pr_auc":
            return _pr_auc_np(s, y)
        if self.estimator == "ece":
            return _ece_np(s, y, n_bins=self.n_bins)
        raise DetectionError(f"unknown estimator: {self.estimator!r}")

    def ci(
        self,
        *,
        n_resamples: int = DEFAULT_BOOTSTRAP_N,
        ci_level: float = DEFAULT_CI_LEVEL,
        rng_seed: int = 0,
    ) -> BootstrapCI:
        """Case (pair) bootstrap CI on ``value``."""
        n = self.n
        if n == 0:
            return BootstrapCI(
                mean=float("nan"),
                lower=float("nan"),
                upper=float("nan"),
                n_resamples=n_resamples,
                ci_level=ci_level,
            )
        rng = np.random.default_rng(rng_seed)
        vals = np.empty(n_resamples, dtype=np.float64)
        for b in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            vals[b] = self._estimate(self.scores[idx], self.labels[idx])
        finite = vals[np.isfinite(vals)]
        alpha = (1.0 - ci_level) / 2.0
        if finite.size == 0:
            lower = float("nan")
            upper = float("nan")
        else:
            lower = float(np.quantile(finite, alpha))
            upper = float(np.quantile(finite, 1.0 - alpha))
        return BootstrapCI(
            mean=float(self.value),
            lower=lower,
            upper=upper,
            n_resamples=n_resamples,
            ci_level=ci_level,
        )


@dataclass(frozen=True)
class ScalarCI:
    """A JSON-ready ``(value, CI, n, insufficient_n)`` record for one KPI.

    Produced by :func:`evaluate_detection` so every stratified cell field
    is a flat, byte-stable structure the Sprint-6.2 emitter can dump with
    ``sort_keys=True``. ``insufficient`` is ``True`` when the metric's
    unit count fell below the ``min_verdicts_floor`` (``value``/CI are then
    ``nan``).
    """

    value: float
    lower: float
    upper: float
    n: int
    insufficient: bool

    def as_dict(self, precision: int) -> dict[str, object]:
        """Rounded, JSON-serializable view (byte-stable at ``precision``)."""
        return {
            "value": _round(self.value, precision),
            "ci_lower": _round(self.lower, precision),
            "ci_upper": _round(self.upper, precision),
            "n": int(self.n),
            "insufficient_n": bool(self.insufficient),
        }


@dataclass(frozen=True)
class DetectionReport:
    """All Sprint-6.1 KPIs for one stratified cell at a frozen ``theta``.

    The eval driver (Sprint 6.2) builds one per
    ``channel x attack_family x strength x baseline_controller x
    traffic_profile`` cell and writes them under the ablation grid. Every
    evidence-dependent cell carries ``oracle_mediated`` so the Foresight
    online run can diff against it (RQ2-G4).
    """

    theta_trust: float
    n_slots: int
    n_positive: int
    n_negative: int
    roc_auc: ScalarCI
    pr_auc: ScalarCI
    false_accept_rate: ScalarCI
    false_reject_rate: ScalarCI
    detection_delay_slots: ScalarCI
    undetected_episode_fraction: ScalarCI
    expected_calibration_error: ScalarCI
    targeted_tail_miss_rate: ScalarCI
    n_targeted_tail_events: int
    min_verdicts_floor: int
    bootstrap_resamples: int
    ci_level: float
    oracle_mediated: bool | None

    def as_dict(self, precision: int = 8) -> dict[str, object]:
        """Flat, byte-stable dict for the stratified detection-metrics JSON."""
        return {
            "theta_trust": _round(self.theta_trust, precision),
            "n_slots": int(self.n_slots),
            "n_positive": int(self.n_positive),
            "n_negative": int(self.n_negative),
            "roc_auc": self.roc_auc.as_dict(precision),
            "pr_auc": self.pr_auc.as_dict(precision),
            "false_accept_rate": self.false_accept_rate.as_dict(precision),
            "false_reject_rate": self.false_reject_rate.as_dict(precision),
            "detection_delay_slots": self.detection_delay_slots.as_dict(precision),
            "undetected_episode_fraction": self.undetected_episode_fraction.as_dict(precision),
            "expected_calibration_error": self.expected_calibration_error.as_dict(precision),
            "targeted_tail_miss_rate": self.targeted_tail_miss_rate.as_dict(precision),
            "n_targeted_tail_events": int(self.n_targeted_tail_events),
            "min_verdicts_floor": int(self.min_verdicts_floor),
            "bootstrap_resamples": int(self.bootstrap_resamples),
            "ci_level": _round(self.ci_level, precision),
            "oracle_mediated": (
                None if self.oracle_mediated is None else bool(self.oracle_mediated)
            ),
        }


def _round(x: float, precision: int) -> float:
    """Round a scalar for byte-stable JSON; ``nan`` passes through as ``nan``."""
    xf = float(x)
    if np.isnan(xf):
        return float("nan")
    return round(xf, int(precision))


# ---------------------------------------------------------------------------
# Rank estimators (torch-free; byte-equal to verifier.train._roc_auc/_pr_auc)
# ---------------------------------------------------------------------------


def _roc_auc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the rank (Mann-Whitney U) statistic; ``nan`` if single-class.

    Ties are broken ordinally (``argsort``-of-``argsort``), matching the
    frozen ``verifier.train._roc_auc`` exactly; ``z_t`` is continuous so
    exact ties are measure-zero.
    """
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(scores).astype(np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = s.argsort(kind="stable").argsort(kind="stable").astype(np.float64) + 1.0
    rank_sum_pos = float(ranks[y == 1].sum())
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    return (rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _pr_auc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the PR curve) via the step definition.

    Byte-equal to the frozen ``verifier.train._pr_auc``; ``nan`` on a
    single-class input.
    """
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(scores).astype(np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or n_pos == y.shape[0]:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def _ece_np(scores: np.ndarray, labels: np.ndarray, *, n_bins: int) -> float:
    """Equal-width expected calibration error over ``z_t`` in ``[0, 1]``.

    Byte-equal to the scalar returned by the frozen
    ``verifier.calibrate.expected_calibration_error`` (same edges, same
    top-bin-closed-on-the-right rule, same population weighting). ``z_t``
    is ``P(attacked)``, so each bin gap is
    ``|attacked_fraction - mean(z_t)|`` weighted by bin population.
    """
    if n_bins < 1:
        raise DetectionError(f"n_bins must be >= 1, got {n_bins}")
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1).astype(np.int64)
    n = float(s.shape[0])
    if n == 0.0:
        return float("nan")
    s_clipped = np.clip(s, 0.0, 1.0)
    bin_idx = np.clip((s_clipped * n_bins).astype(np.int64), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bin_idx == b
        count = int(np.count_nonzero(in_bin))
        if count > 0:
            confidence = float(s_clipped[in_bin].mean())
            accuracy = float((y[in_bin] == 1).mean())
            ece += (count / n) * abs(accuracy - confidence)
    return float(ece)


# ---------------------------------------------------------------------------
# Public KPIs
# ---------------------------------------------------------------------------


def roc_auc(scores: object, labels: object) -> RankMetric:
    """ROC-AUC ranking KPI (threshold-free) with a case-bootstrap CI.

    ``value`` is ``nan`` on a single-class cell (AUC undefined).
    """
    s, y = _as_scores_labels(scores, labels)
    return RankMetric("roc_auc", _roc_auc_np(s, y), s, y, "roc_auc")


def pr_auc(scores: object, labels: object) -> RankMetric:
    """PR-AUC (average precision) ranking KPI with a case-bootstrap CI.

    ``value`` is ``nan`` on a single-class cell.
    """
    s, y = _as_scores_labels(scores, labels)
    return RankMetric("pr_auc", _pr_auc_np(s, y), s, y, "pr_auc")


def false_accept_rate(scores: object, labels: object, theta: float) -> MetricSample:
    """False-accept rate: fraction of tampered reports the verifier trusts.

    Manuscript Sec. VI, verbatim: a **false accept** is a tampered report
    (``is_attacked == 1``) with ``z_t < theta_trust``. The rate is over
    the *attacked* population only; one bootstrap unit is one attacked
    verdict (``1.0`` = falsely accepted). ``value`` is ``nan`` when the
    cell has no attacked slots.
    """
    s, y = _as_scores_labels(scores, labels)
    pos = y == 1
    units = (s[pos] < float(theta)).astype(np.float64)
    value = float("nan") if units.size == 0 else float(units.mean())
    return MetricSample("false_accept_rate", value, "attacked_verdict", tuple(units.tolist()))


def false_reject_rate(scores: object, labels: object, theta: float) -> MetricSample:
    """False-reject rate: fraction of honest reports the verifier flags.

    Manuscript Sec. VI, verbatim: a **false reject** is an honest report
    (``is_attacked == 0``) with ``z_t >= theta_trust``. The rate is over
    the *honest* population only; one bootstrap unit is one honest verdict
    (``1.0`` = falsely rejected). This is the self-inflicted-DoS surface
    the defense must not inflate. ``value`` is ``nan`` when the cell has no
    honest slots.
    """
    s, y = _as_scores_labels(scores, labels)
    neg = y == 0
    units = (s[neg] >= float(theta)).astype(np.float64)
    value = float("nan") if units.size == 0 else float(units.mean())
    return MetricSample("false_reject_rate", value, "honest_verdict", tuple(units.tolist()))


def _grouped_episode_delays(
    s: np.ndarray,
    y: np.ndarray,
    theta: float,
    episode_ids: np.ndarray,
    slot_index: np.ndarray | None,
) -> tuple[list[float], int]:
    """Per-attacked-episode detection delay and the undetected-episode count.

    An *attacked episode* is a group (``episode_ids``) with at least one
    ``is_attacked == 1`` slot. Onset is the first attacked slot in the
    group; the delay is the number of slots from onset to the first slot at
    or after onset with ``z_t >= theta`` (``0`` = detected on the onset
    slot). An episode that never fires after onset is *undetected*
    (censored) and excluded from the delay list but counted separately.
    Rows within a group are taken in array order unless ``slot_index`` is
    given, in which case they are sorted by it (stable).
    """
    delays: list[float] = []
    undetected = 0
    for uid in dict.fromkeys(episode_ids.tolist()):
        mask = episode_ids == uid
        yg = y[mask]
        sg = s[mask]
        if slot_index is not None:
            order = np.argsort(slot_index[mask], kind="stable")
            yg = yg[order]
            sg = sg[order]
        onset_positions = np.nonzero(yg == 1)[0]
        if onset_positions.size == 0:
            continue
        onset = int(onset_positions[0])
        fired = np.nonzero(sg[onset:] >= float(theta))[0]
        if fired.size == 0:
            undetected += 1
            continue
        delays.append(float(fired[0]))
    return delays, undetected


def detection_delay_slots(
    scores: object,
    labels: object,
    theta: float,
    *,
    episode_ids: object,
    slot_index: object | None = None,
) -> MetricSample:
    """Mean detection delay (slots) over *detected* attacked episodes.

    One bootstrap unit is one detected episode's onset-to-first-fire delay
    (``0`` = fired on the onset slot). Undetected (censored) episodes are
    excluded here and reported by :func:`undetected_episode_fraction` so
    the two are never conflated (a tiny delay on the few episodes a weak
    detector catches must not read as good detection). ``value`` is
    ``nan`` when no attacked episode is detected.
    """
    s, y = _as_scores_labels(scores, labels)
    eid = np.asarray(episode_ids).reshape(-1)
    if eid.shape[0] != s.shape[0]:
        raise DetectionError(f"episode_ids length {eid.shape[0]} != scores length {s.shape[0]}")
    si = None
    if slot_index is not None:
        si = np.asarray(slot_index).reshape(-1)
        if si.shape[0] != s.shape[0]:
            raise DetectionError(f"slot_index length {si.shape[0]} != scores length {s.shape[0]}")
    delays, _ = _grouped_episode_delays(s, y, float(theta), eid, si)
    value = float("nan") if len(delays) == 0 else float(np.mean(delays))
    return MetricSample("detection_delay_slots", value, "episode", tuple(delays))


def undetected_episode_fraction(
    scores: object,
    labels: object,
    theta: float,
    *,
    episode_ids: object,
    slot_index: object | None = None,
) -> MetricSample:
    """Fraction of attacked episodes never detected (``z_t < theta`` throughout).

    One bootstrap unit is one attacked episode (``1.0`` = never fired after
    onset). This is the censoring companion to :func:`detection_delay_slots`
    so the delay mean is never read in isolation. ``value`` is ``nan`` when
    the cell contains no attacked episode.
    """
    s, y = _as_scores_labels(scores, labels)
    eid = np.asarray(episode_ids).reshape(-1)
    if eid.shape[0] != s.shape[0]:
        raise DetectionError(f"episode_ids length {eid.shape[0]} != scores length {s.shape[0]}")
    si = None
    if slot_index is not None:
        si = np.asarray(slot_index).reshape(-1)
        if si.shape[0] != s.shape[0]:
            raise DetectionError(f"slot_index length {si.shape[0]} != scores length {s.shape[0]}")
    delays, undetected = _grouped_episode_delays(s, y, float(theta), eid, si)
    n_episodes = len(delays) + undetected
    if n_episodes == 0:
        return MetricSample("undetected_episode_fraction", float("nan"), "episode", ())
    units = tuple([0.0] * len(delays) + [1.0] * undetected)
    return MetricSample(
        "undetected_episode_fraction", float(undetected / n_episodes), "episode", units
    )


def expected_calibration_error(scores: object, labels: object, *, n_bins: int) -> RankMetric:
    """Equal-width ECE over ``z_t`` in ``[0, 1]`` with a case-bootstrap CI.

    Byte-equal in point value to the frozen
    ``verifier.calibrate.expected_calibration_error`` (parity-tested);
    the CI is added here for the Sprint-6.1 stratified eval.
    """
    s, y = _as_scores_labels(scores, labels)
    return RankMetric(
        "expected_calibration_error", _ece_np(s, y, n_bins=n_bins), s, y, "ece", n_bins
    )


def targeted_tail_miss_rate(
    scores: object,
    labels: object,
    attack_label_id: object,
    theta: float,
    *,
    targeted_tail_id: int,
) -> MetricSample:
    """Miss rate on targeted-tail *event-window* slots at the frozen ``theta``.

    An event-window slot is a slot of a ``targeted_tail`` scenario where
    the predicate fired: ``attack_label_id == targeted_tail_id`` and
    ``is_attacked == 1``. A *miss* is a false accept there (``z_t <
    theta``). Benign / non-firing slots are excluded so the rate is not
    diluted across the benign majority (``OFFLINE_DEFENSE.md`` Sprint
    5.4/6.3). One bootstrap unit is one event-window slot (``1.0`` =
    missed). ``targeted_tail_id`` is passed explicitly (resolved from the
    manifest attack registry by the caller) so this module stays free of
    any schema/harness import. ``value`` is ``nan`` when no event slot
    exists.
    """
    s, y = _as_scores_labels(scores, labels)
    aid = np.asarray(attack_label_id).reshape(-1)
    if aid.shape[0] != s.shape[0]:
        raise DetectionError(f"attack_label_id length {aid.shape[0]} != scores length {s.shape[0]}")
    event = (aid == int(targeted_tail_id)) & (y == 1)
    units = (s[event] < float(theta)).astype(np.float64)
    value = float("nan") if units.size == 0 else float(units.mean())
    return MetricSample("targeted_tail_miss_rate", value, "event_slot", tuple(units.tolist()))


# ---------------------------------------------------------------------------
# Per-cell aggregator (thin convenience over the primitives for Sprint 6.2)
# ---------------------------------------------------------------------------


def _scalar_ci_from_sample(
    sample: MetricSample,
    *,
    min_units: int,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> ScalarCI:
    if not sample.is_sufficient(min_units):
        return ScalarCI(float("nan"), float("nan"), float("nan"), sample.n, insufficient=True)
    ci = sample.ci(n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed)
    return ScalarCI(sample.value, ci.lower, ci.upper, sample.n, insufficient=False)


def _scalar_ci_from_rank(
    metric: RankMetric,
    *,
    min_units: int,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> ScalarCI:
    if not metric.is_sufficient(min_units) or np.isnan(metric.value):
        insufficient = not metric.is_sufficient(min_units)
        return ScalarCI(
            float("nan"), float("nan"), float("nan"), metric.n, insufficient=insufficient
        )
    ci = metric.ci(n_resamples=n_resamples, ci_level=ci_level, rng_seed=rng_seed)
    return ScalarCI(metric.value, ci.lower, ci.upper, metric.n, insufficient=False)


# ---------------------------------------------------------------------------
# Closed-form proportion CI (Wilson score interval)
# ---------------------------------------------------------------------------
#
# false_accept / false_reject / undetected_episode_fraction / targeted_tail_miss
# are all binomial proportions -- the mean of a 0/1 Bernoulli unit vector. Their
# CI is therefore the exact Wilson score interval, not a percentile bootstrap.
# This is both statistically better (correct coverage at p_hat in {0, 1}, where
# a percentile bootstrap collapses to a degenerate [0, 0] / [1, 1]) and O(1) in
# time and memory -- the mean bootstrap materializes an ``(n_resamples, n)``
# index matrix (~21 GB for a 5000-resample CI over a ~530k-verdict pooled cell),
# which is the Phase-6 eval's dominant cost. Deterministic -> byte-stable.


def _normal_ppf(p: float) -> float:
    """Inverse standard-normal CDF via Acklam's rational approximation.

    Dependency-free (no scipy) and deterministic to ~1.15e-9 relative error,
    which is far tighter than the 8-place JSON rounding, so the Wilson bounds
    are byte-stable. Used only to turn ``ci_level`` into a z-quantile.
    """
    if not 0.0 < p < 1.0:
        raise DetectionError(f"_normal_ppf domain is (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _wilson_ci(k: int, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` Bernoulli trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    # Wilson bounds are analytically in [0, 1]; clamp to absorb float drift and
    # normalize -0.0 -> 0.0 (json serializes them to distinct strings).
    lower = min(1.0, max(0.0, center - half))
    upper = min(1.0, max(0.0, center + half))
    return lower, upper


def _scalar_ci_from_proportion(
    sample: MetricSample, *, min_units: int, ci_level: float
) -> ScalarCI:
    """Exact Wilson CI for a 0/1 proportion metric (no bootstrap)."""
    if not sample.is_sufficient(min_units):
        return ScalarCI(float("nan"), float("nan"), float("nan"), sample.n, insufficient=True)
    n = sample.n
    k = round(float(np.sum(sample.units)))
    z = _normal_ppf(1.0 - (1.0 - ci_level) / 2.0)
    lower, upper = _wilson_ci(k, n, z)
    return ScalarCI(sample.value, lower, upper, n, insufficient=False)


def _point_only_ci(value: float, n: int, *, sufficient: bool) -> ScalarCI:
    """Point estimate with ``nan`` bounds (bootstrap suppressed for this cell)."""
    if not sufficient:
        return ScalarCI(float("nan"), float("nan"), float("nan"), n, insufficient=True)
    return ScalarCI(float(value), float("nan"), float("nan"), n, insufficient=False)


# ---------------------------------------------------------------------------
# Fast ECE bootstrap CI (draw-count form)
# ---------------------------------------------------------------------------
#
# ECE is the one rank-style KPI defined on a single-class cell, so (unlike
# ROC/PR, which short-circuit to nan) it runs in every sufficient stratified
# cell -- it is the Phase-6 eval's last slot-scale bootstrap. The reference
# RankMetric.ci loop re-gathers and re-bins n slots 5000 times in Python; the
# gather of the (score, label) rows is the bottleneck. Here the per-slot bin is
# fixed, so a resample is just a per-slot draw-count vector ``c`` (a bincount of
# the drawn indices), and each resample's per-bin ``(count, sum_z, sum_y)`` are
# three 1-D ``bincount`` passes weighted by ``c`` over the fixed bins -- no
# (n_resamples, n) matrix and no row gather (~2x faster, O(n) memory).
# Deterministic (fixed seed) -> byte-stable.


def _ece_bootstrap_ci(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> tuple[float, float]:
    """Percentile CI for ECE via a draw-count case bootstrap.

    Each resample recomputes the same equal-width ECE as :func:`_ece_np` (top
    bin closed on the right, population-weighted ``|acc - conf|``).
    """
    n = int(scores.shape[0])
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(rng_seed)
    s_clipped = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    y1 = (np.asarray(labels).reshape(-1) == 1).astype(np.float64)
    bins = np.clip((s_clipped * n_bins).astype(np.int64), 0, n_bins - 1)
    w_z = s_clipped
    w_y = y1
    vals = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        draws = rng.integers(0, n, size=n)
        c = np.bincount(draws, minlength=n).astype(np.float64)
        counts = np.bincount(bins, weights=c, minlength=n_bins)
        sum_z = np.bincount(bins, weights=c * w_z, minlength=n_bins)
        sum_y = np.bincount(bins, weights=c * w_y, minlength=n_bins)
        safe = counts > 0.0
        denom = np.where(safe, counts, 1.0)
        conf = np.where(safe, sum_z / denom, 0.0)
        acc = np.where(safe, sum_y / denom, 0.0)
        vals[r] = float(((counts / n) * np.abs(acc - conf)).sum())
    alpha = (1.0 - ci_level) / 2.0
    return float(np.quantile(vals, alpha)), float(np.quantile(vals, 1.0 - alpha))


def _scalar_ci_from_ece(
    metric: RankMetric,
    *,
    min_units: int,
    n_resamples: int,
    ci_level: float,
    rng_seed: int,
) -> ScalarCI:
    if not metric.is_sufficient(min_units) or np.isnan(metric.value):
        insufficient = not metric.is_sufficient(min_units)
        return ScalarCI(
            float("nan"), float("nan"), float("nan"), metric.n, insufficient=insufficient
        )
    lower, upper = _ece_bootstrap_ci(
        metric.scores,
        metric.labels,
        n_bins=metric.n_bins,
        n_resamples=n_resamples,
        ci_level=ci_level,
        rng_seed=rng_seed,
    )
    return ScalarCI(metric.value, lower, upper, metric.n, insufficient=False)


def evaluate_detection(
    scores: object,
    labels: object,
    theta: float,
    *,
    episode_ids: object,
    attack_label_id: object,
    targeted_tail_id: int,
    slot_index: object | None = None,
    n_bins: int = 15,
    min_verdicts_floor: int = 20,
    bootstrap_resamples: int = 5000,
    ci_level: float = DEFAULT_CI_LEVEL,
    oracle_mediated: bool | None = None,
    bootstrap: bool = True,
) -> DetectionReport:
    """Compute every Sprint-6.1 KPI for one stratified cell at ``theta``.

    A thin convenience over the primitives above so the Sprint-6.2 driver
    is a stratify-then-call loop. Applies the ``min_verdicts_floor`` per
    metric on that metric's natural unit count (attacked verdicts for
    false-accept, honest verdicts for false-reject, event slots for
    targeted-tail, episodes for delay, scored slots for the rank metrics),
    emitting ``nan`` + ``insufficient_n`` below the floor rather than a
    misleading value. Every KPI uses a distinct, fixed bootstrap seed so
    the emitted JSON is byte-stable across re-runs (the RQ2 byte-equality
    gate). ``oracle_mediated`` is passed through unchanged for RQ2-G4.
    """
    s, y = _as_scores_labels(scores, labels)
    n_slots = int(s.shape[0])
    n_positive = int(np.count_nonzero(y == 1))
    n_negative = n_slots - n_positive

    roc = roc_auc(s, y)
    prc = pr_auc(s, y)
    far = false_accept_rate(s, y, theta)
    frr = false_reject_rate(s, y, theta)
    delay = detection_delay_slots(s, y, theta, episode_ids=episode_ids, slot_index=slot_index)
    undet = undetected_episode_fraction(s, y, theta, episode_ids=episode_ids, slot_index=slot_index)
    ece = expected_calibration_error(s, y, n_bins=n_bins)
    tail = targeted_tail_miss_rate(s, y, attack_label_id, theta, targeted_tail_id=targeted_tail_id)

    # -- CI dispatch (Phase-6 perf profile) -------------------------------
    # Proportions (false-accept / false-reject / undetected / targeted-tail)
    # get the exact O(1) Wilson interval. ECE uses the tiled vectorized
    # bootstrap. ROC/PR keep the reference case-bootstrap loop (they
    # short-circuit to nan on the single-class stratified cells and are the
    # only bootstrap the pooled diagnostic cell would run). ``bootstrap=False``
    # (the diagnostic-pooled cell) suppresses the two remaining slot-scale
    # bootstraps -- ROC/PR and ECE -- and the episode-scale delay bootstrap,
    # reporting point estimates with nan bounds; the cheap exact Wilson
    # proportions are still emitted.

    def rank_ci(m: RankMetric, seed: int) -> ScalarCI:
        if not bootstrap:
            return _point_only_ci(
                m.value,
                m.n,
                sufficient=m.is_sufficient(min_verdicts_floor) and not np.isnan(m.value),
            )
        return _scalar_ci_from_rank(
            m,
            min_units=min_verdicts_floor,
            n_resamples=bootstrap_resamples,
            ci_level=ci_level,
            rng_seed=seed,
        )

    def ece_ci(m: RankMetric, seed: int) -> ScalarCI:
        if not bootstrap:
            return _point_only_ci(
                m.value,
                m.n,
                sufficient=m.is_sufficient(min_verdicts_floor) and not np.isnan(m.value),
            )
        return _scalar_ci_from_ece(
            m,
            min_units=min_verdicts_floor,
            n_resamples=bootstrap_resamples,
            ci_level=ci_level,
            rng_seed=seed,
        )

    def prop_ci(m: MetricSample) -> ScalarCI:
        return _scalar_ci_from_proportion(m, min_units=min_verdicts_floor, ci_level=ci_level)

    def delay_ci(m: MetricSample, seed: int) -> ScalarCI:
        if not bootstrap:
            return _point_only_ci(
                m.value,
                m.n,
                sufficient=m.is_sufficient(min_verdicts_floor) and not np.isnan(m.value),
            )
        return _scalar_ci_from_sample(
            m,
            min_units=min_verdicts_floor,
            n_resamples=bootstrap_resamples,
            ci_level=ci_level,
            rng_seed=seed,
        )

    return DetectionReport(
        theta_trust=float(theta),
        n_slots=n_slots,
        n_positive=n_positive,
        n_negative=n_negative,
        roc_auc=rank_ci(roc, _SEED_ROC_AUC),
        pr_auc=rank_ci(prc, _SEED_PR_AUC),
        false_accept_rate=prop_ci(far),
        false_reject_rate=prop_ci(frr),
        detection_delay_slots=delay_ci(delay, _SEED_DELAY),
        undetected_episode_fraction=prop_ci(undet),
        expected_calibration_error=ece_ci(ece, _SEED_ECE),
        targeted_tail_miss_rate=prop_ci(tail),
        n_targeted_tail_events=tail.n,
        min_verdicts_floor=int(min_verdicts_floor),
        bootstrap_resamples=int(bootstrap_resamples) if bootstrap else 0,
        ci_level=float(ci_level),
        oracle_mediated=oracle_mediated,
    )
