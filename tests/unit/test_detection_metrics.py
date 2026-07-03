"""Unit tests for the Phase-6 Sprint-6.1 detection KPIs (metrics/detection.py).

Covers, without the LFS archive (all inputs are hand-built numpy arrays):

1. Metric correctness on inputs with closed-form answers (ROC/PR-AUC,
   false-accept / false-reject rates against the verbatim Sec. VI
   definitions, detection delay + undetected fraction, ECE, targeted-tail
   miss on event-window slots only).
2. Bootstrap-structure invariants: ``MetricSample.value == mean(units)``
   and ``.ci()`` brackets the point value; ``RankMetric.ci()`` is a finite
   case bootstrap.
3. The ``min_verdicts_floor`` insufficient-n contract and byte-stable
   determinism of ``evaluate_detection().as_dict()``.
4. **No-parallel-infrastructure parity** against the frozen Phase-5
   duplicates: ECE + confusion vs ``verifier.calibrate`` (torch-free,
   always runs), and ROC/PR-AUC vs ``verifier.train`` (torch-gated).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from metrics import detection as det
from metrics.paired_bootstrap import BootstrapCI


def _isnan(x: float) -> bool:
    return bool(np.isnan(float(x)))


# ---------------------------------------------------------------------------
# Rank metrics
# ---------------------------------------------------------------------------


def test_roc_auc_perfect_and_inverted_and_single_class() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    assert det.roc_auc(scores, labels).value == pytest.approx(1.0)
    # Fully inverted ranking -> AUC 0.0.
    assert det.roc_auc(scores, 1 - labels).value == pytest.approx(0.0)
    # Single-class -> undefined -> nan.
    assert _isnan(det.roc_auc(scores, np.zeros(4, dtype=int)).value)


def test_roc_auc_half_for_tied_ranking() -> None:
    # One positive, one negative with an interleaved score set: AUC = P(z_pos > z_neg).
    scores = np.array([0.4, 0.6])
    labels = np.array([0, 1])
    assert det.roc_auc(scores, labels).value == pytest.approx(1.0)
    scores2 = np.array([0.6, 0.4])
    assert det.roc_auc(scores2, labels).value == pytest.approx(0.0)


def test_pr_auc_perfect_separation() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    # Perfectly separated -> every recall step taken at precision 1.0 -> AP == 1.
    assert det.pr_auc(scores, labels).value == pytest.approx(1.0)
    assert _isnan(det.pr_auc(scores, np.ones(4, dtype=int)).value)


# ---------------------------------------------------------------------------
# Threshold rates (verbatim Sec. VI definitions)
# ---------------------------------------------------------------------------


def test_false_accept_rate_definition() -> None:
    # false accept = tampered (y==1) with z < theta. theta = 0.5.
    # attacked scores: [0.9 trusted->no, 0.1 accepted, 0.2 accepted, 0.8 no]
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.05])
    labels = np.array([1, 1, 1, 1, 0])  # last is honest, must be ignored
    m = det.false_accept_rate(scores, labels, theta=0.5)
    # Attacked with z<0.5: 0.1, 0.2 -> 2 of 4 attacked.
    assert m.value == pytest.approx(0.5)
    assert m.n == 4  # honest slot excluded from the attacked-verdict population
    assert m.value == pytest.approx(float(np.mean(m.units)))


def test_false_reject_rate_definition() -> None:
    # false reject = honest (y==0) with z >= theta. theta = 0.5.
    scores = np.array([0.6, 0.4, 0.9, 0.1, 0.99])
    labels = np.array([0, 0, 0, 0, 1])  # last is attacked, must be ignored
    m = det.false_reject_rate(scores, labels, theta=0.5)
    # Honest with z>=0.5: 0.6, 0.9 -> 2 of 4 honest.
    assert m.value == pytest.approx(0.5)
    assert m.n == 4
    assert m.value == pytest.approx(float(np.mean(m.units)))


def test_rates_nan_when_population_empty() -> None:
    scores = np.array([0.2, 0.3])
    assert _isnan(det.false_accept_rate(scores, np.array([0, 0]), theta=0.5).value)
    assert _isnan(det.false_reject_rate(scores, np.array([1, 1]), theta=0.5).value)


# ---------------------------------------------------------------------------
# Detection delay + undetected fraction
# ---------------------------------------------------------------------------


def test_detection_delay_and_undetected_fraction() -> None:
    # Episode A: honest(0.1), attacked-onset(0.2 below theta), attacked(0.9 fires) -> delay 1.
    # Episode B: attacked-onset(0.95 fires immediately) -> delay 0.
    # Episode C: attacked-onset(0.1), attacked(0.2) never fires -> undetected.
    # Episode D: two honest slots, no attacked slot -> skipped entirely.
    scores = np.array([0.1, 0.2, 0.9, 0.95, 0.1, 0.2, 0.1, 0.15])
    labels = np.array([0, 1, 1, 1, 1, 1, 0, 0])
    episodes = np.array(["A", "A", "A", "B", "C", "C", "D", "D"])
    theta = 0.5

    delay = det.detection_delay_slots(scores, labels, theta, episode_ids=episodes)
    undet = det.undetected_episode_fraction(scores, labels, theta, episode_ids=episodes)

    assert sorted(delay.units) == [0.0, 1.0]
    assert delay.value == pytest.approx(0.5)
    assert undet.value == pytest.approx(1.0 / 3.0)  # 1 undetected of 3 attacked episodes
    assert undet.n == 3


def test_detection_delay_respects_slot_index_ordering() -> None:
    # Same episode, rows delivered out of temporal order; slot_index restores it.
    # temporal order: onset attacked below theta at t0, fires at t1.
    scores = np.array([0.9, 0.2])  # array order is reversed vs time
    labels = np.array([1, 1])
    episodes = np.array(["A", "A"])
    slot_index = np.array([1, 0])  # row0 is t1, row1 is t0
    delay = det.detection_delay_slots(
        scores, labels, 0.5, episode_ids=episodes, slot_index=slot_index
    )
    # onset t0 (z=0.2, no fire), fires t1 (z=0.9) -> delay 1.
    assert delay.units == (1.0,)


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------


def test_ece_zero_for_perfectly_calibrated() -> None:
    # Bin populated at confidence c should have attacked-fraction c.
    # Construct two bins: z=0.1 with 10% attacked, z=0.9 with 90% attacked.
    lo_scores = np.full(10, 0.1)
    lo_labels = np.array([1] + [0] * 9)  # 10% attacked
    hi_scores = np.full(10, 0.9)
    hi_labels = np.array([1] * 9 + [0])  # 90% attacked
    scores = np.concatenate([lo_scores, hi_scores])
    labels = np.concatenate([lo_labels, hi_labels])
    ece = det.expected_calibration_error(scores, labels, n_bins=10)
    assert ece.value == pytest.approx(0.0, abs=1e-9)


def test_ece_positive_for_miscalibrated() -> None:
    # Confident-but-wrong: z=0.9 but nothing is attacked -> gap 0.9.
    scores = np.full(20, 0.9)
    labels = np.zeros(20, dtype=int)
    ece = det.expected_calibration_error(scores, labels, n_bins=10)
    assert ece.value == pytest.approx(0.9, abs=1e-9)


# ---------------------------------------------------------------------------
# Targeted-tail miss (event-window slots only)
# ---------------------------------------------------------------------------


def test_targeted_tail_miss_rate_scopes_to_event_slots() -> None:
    tt_id = 4
    # Rows: two targeted-tail event slots (y==1, id==4), one of which is missed;
    # plus a non-firing targeted-tail slot (y==0) and an over_report slot (id==0)
    # that must both be excluded from the denominator.
    scores = np.array([0.1, 0.9, 0.2, 0.05])
    labels = np.array([1, 1, 0, 1])
    attack_id = np.array([4, 4, 4, 0])
    m = det.targeted_tail_miss_rate(scores, labels, attack_id, theta=0.5, targeted_tail_id=tt_id)
    # Event slots: rows 0,1 (id 4, y 1). Miss (z<0.5): row0 only -> 1/2.
    assert m.n == 2
    assert m.value == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Bootstrap-structure invariants
# ---------------------------------------------------------------------------


def test_metric_sample_ci_brackets_value() -> None:
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=400)
    labels = (rng.uniform(size=400) < 0.3).astype(int)
    m = det.false_accept_rate(scores, labels, theta=0.5)
    ci = m.ci(n_resamples=2000, ci_level=0.95, rng_seed=2)
    assert isinstance(ci, BootstrapCI)
    assert ci.mean == pytest.approx(m.value)
    assert ci.lower <= m.value <= ci.upper


def test_rank_metric_case_bootstrap_is_finite() -> None:
    rng = np.random.default_rng(1)
    scores = rng.uniform(size=300)
    labels = (scores + rng.normal(scale=0.1, size=300) > 0.5).astype(int)
    roc = det.roc_auc(scores, labels)
    ci = roc.ci(n_resamples=1000, rng_seed=0)
    assert ci.is_well_defined()
    assert ci.mean == pytest.approx(roc.value)
    assert 0.0 <= ci.lower <= ci.upper <= 1.0


# ---------------------------------------------------------------------------
# evaluate_detection: floor + determinism
# ---------------------------------------------------------------------------


def _synthetic_cell(n: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=n) < 0.4).astype(int)
    # Informative score: attacked slots skew high, honest low, with overlap.
    scores = np.clip(0.5 * labels + rng.normal(scale=0.2, size=n) + 0.25, 0.0, 1.0)
    episodes = np.repeat(np.arange(n // 4), 4)[:n]
    attack_id = np.where(labels == 1, 4, 8)  # some attacked slots are targeted_tail (id 4)
    return scores, labels, episodes, attack_id


def test_evaluate_detection_determinism_byte_stable() -> None:
    scores, labels, episodes, attack_id = _synthetic_cell()
    kwargs = dict(
        episode_ids=episodes,
        attack_label_id=attack_id,
        targeted_tail_id=4,
        n_bins=15,
        min_verdicts_floor=20,
        bootstrap_resamples=500,
        oracle_mediated=True,
    )
    r1 = det.evaluate_detection(scores, labels, 0.5, **kwargs)
    r2 = det.evaluate_detection(scores, labels, 0.5, **kwargs)
    j1 = json.dumps(r1.as_dict(), sort_keys=True, indent=2)
    j2 = json.dumps(r2.as_dict(), sort_keys=True, indent=2)
    assert j1 == j2
    assert r1.as_dict()["oracle_mediated"] is True


def test_evaluate_detection_insufficient_n_flag() -> None:
    # Tiny cell: only a handful of attacked verdicts -> below the floor.
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    labels = np.array([1, 1, 0, 0, 1, 0])
    episodes = np.array([0, 0, 1, 1, 2, 2])
    attack_id = np.array([4, 4, 8, 8, 4, 8])
    r = det.evaluate_detection(
        scores,
        labels,
        0.5,
        episode_ids=episodes,
        attack_label_id=attack_id,
        targeted_tail_id=4,
        min_verdicts_floor=20,
        bootstrap_resamples=200,
    )
    assert r.false_accept_rate.insufficient is True
    assert _isnan(r.false_accept_rate.value)
    d = r.as_dict()
    assert d["false_accept_rate"]["insufficient_n"] is True


# ---------------------------------------------------------------------------
# No-parallel-infrastructure parity vs frozen Phase-5 duplicates
# ---------------------------------------------------------------------------


def test_ece_parity_with_calibrate() -> None:
    # verifier.calibrate is torch-free, so this parity check always runs.
    calibrate = pytest.importorskip("verifier.calibrate")
    rng = np.random.default_rng(3)
    scores = rng.uniform(size=500)
    labels = (rng.uniform(size=500) < 0.35).astype(int)
    for n_bins in (5, 15, 32):
        theirs, _ = calibrate.expected_calibration_error(scores, labels, n_bins=n_bins)
        ours = det.expected_calibration_error(scores, labels, n_bins=n_bins).value
        assert ours == pytest.approx(theirs, rel=0, abs=0.0)


def test_confusion_rate_parity_with_calibrate() -> None:
    calibrate = pytest.importorskip("verifier.calibrate")
    rng = np.random.default_rng(4)
    scores = rng.uniform(size=500)
    labels = (rng.uniform(size=500) < 0.35).astype(int)
    for theta in (0.1, 0.5, 0.9):
        conf = calibrate.confusion_at_threshold(scores, labels, theta)
        far = det.false_accept_rate(scores, labels, theta).value
        frr = det.false_reject_rate(scores, labels, theta).value
        assert far == pytest.approx(conf["false_accept_rate"], abs=0.0)
        assert frr == pytest.approx(conf["false_reject_rate"], abs=0.0)


def test_auc_parity_with_train() -> None:
    # verifier.train pulls torch; skip cleanly where torch is absent.
    pytest.importorskip("torch")
    train = pytest.importorskip("verifier.train")
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=500)
    labels = (rng.uniform(size=500) < 0.4).astype(int)
    assert det.roc_auc(scores, labels).value == pytest.approx(
        train._roc_auc(scores, labels), abs=0.0
    )
    assert det.pr_auc(scores, labels).value == pytest.approx(train._pr_auc(scores, labels), abs=0.0)


# ---------------------------------------------------------------------------
# Phase-6 CI performance path: Wilson proportions, fast ECE bootstrap,
# bootstrap-suppressed (diagnostic pooled) cell
# ---------------------------------------------------------------------------


def test_normal_ppf_matches_reference() -> None:
    assert det._normal_ppf(0.975) == pytest.approx(1.959963985, abs=1e-7)
    assert det._normal_ppf(0.995) == pytest.approx(2.575829304, abs=1e-7)
    assert det._normal_ppf(0.5) == pytest.approx(0.0, abs=1e-9)


def test_normal_ppf_domain_guard() -> None:
    for bad in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(det.DetectionError):
            det._normal_ppf(bad)


def test_wilson_interval_reference_and_edges() -> None:
    z = det._normal_ppf(0.975)
    # Known: 53/100 successes, 95% Wilson is approx [0.432, 0.626].
    lo, hi = det._wilson_ci(53, 100, z)
    assert lo == pytest.approx(0.4325, abs=1e-3)
    assert hi == pytest.approx(0.6257, abs=1e-3)
    # p_hat == 0 gives a non-degenerate upper bound (bootstrap would give [0, 0]).
    lo0, hi0 = det._wilson_ci(0, 200, z)
    assert lo0 == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < hi0 < 0.05
    # p_hat == 1 is symmetric: non-degenerate lower bound.
    lo1, hi1 = det._wilson_ci(200, 200, z)
    assert hi1 == pytest.approx(1.0, abs=1e-9)
    assert 0.95 < lo1 < 1.0
    # n == 0 -> nan.
    assert _isnan(det._wilson_ci(0, 0, z)[0])


def test_proportion_metrics_use_wilson_not_bootstrap() -> None:
    # A perfectly-detecting attacked cell has FA point == 0 but a *non-zero*
    # upper CI (Wilson), where the old percentile bootstrap collapsed to [0, 0].
    scores = np.full(200, 0.9)  # all trusted-high
    labels = np.ones(200, dtype=int)  # all attacked -> FA population = 200
    report = det.evaluate_detection(
        scores,
        labels,
        theta=0.5,
        episode_ids=np.arange(200) // 20,
        attack_label_id=np.zeros(200, dtype=int),
        targeted_tail_id=4,
        min_verdicts_floor=20,
    )
    fa = report.false_accept_rate
    assert fa.value == pytest.approx(0.0)
    assert fa.lower == pytest.approx(0.0, abs=1e-9)
    assert fa.upper > 0.0  # Wilson gives a real upper bound at p_hat == 0
    assert fa.insufficient is False


def test_ece_bootstrap_ci_deterministic_and_brackets() -> None:
    rng = np.random.default_rng(3)
    scores = rng.uniform(size=5000)
    labels = (rng.uniform(size=5000) < 0.4).astype(int)
    point = det._ece_np(scores, labels, n_bins=15)
    a = det._ece_bootstrap_ci(scores, labels, n_bins=15, n_resamples=800, ci_level=0.95, rng_seed=5)
    b = det._ece_bootstrap_ci(scores, labels, n_bins=15, n_resamples=800, ci_level=0.95, rng_seed=5)
    assert a == b  # deterministic (byte-stable)
    assert a[0] <= point <= a[1]  # brackets the point estimate
    assert _isnan(
        det._ece_bootstrap_ci(
            np.array([]), np.array([]), n_bins=15, n_resamples=10, ci_level=0.95, rng_seed=0
        )[0]
    )


def test_bootstrap_false_suppresses_rank_ci_keeps_wilson() -> None:
    rng = np.random.default_rng(7)
    n = 2000
    scores = np.concatenate([rng.uniform(0.6, 0.95, n), rng.uniform(0.02, 0.3, n)])
    labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    eid = np.repeat(np.arange(40), (2 * n) // 40)
    aid = np.zeros(2 * n, dtype=int)
    report = det.evaluate_detection(
        scores,
        labels,
        theta=0.5,
        episode_ids=eid,
        attack_label_id=aid,
        targeted_tail_id=4,
        bootstrap=False,
    )
    d = report.as_dict()
    # Rank + ECE CIs are suppressed (point kept, bounds nan); resample count 0.
    assert d["roc_auc"]["value"] == pytest.approx(1.0)
    assert _isnan(d["roc_auc"]["ci_lower"]) and _isnan(d["roc_auc"]["ci_upper"])
    assert _isnan(d["expected_calibration_error"]["ci_lower"])
    assert d["bootstrap_resamples"] == 0
    # Proportion CIs still come through (Wilson is O(1), always on).
    assert not _isnan(d["false_accept_rate"]["ci_lower"])
    assert not _isnan(d["false_reject_rate"]["ci_upper"])
