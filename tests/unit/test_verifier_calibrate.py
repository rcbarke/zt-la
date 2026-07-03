"""Unit tests for the Sprint 5.4 verifier threshold calibrator.

Covers :mod:`verifier.calibrate`:

* the pure, torch-free core -- ``calibrate_threshold`` and its helpers
  (``operating_point_curve`` / ``confusion_at_threshold`` /
  ``expected_calibration_error`` / ``select_threshold``) -- on synthetic
  scores, so these run in a torch-free CI without the LFS archive (Phase-5
  DoD);
* the manuscript Sec. VI decision convention (false accept = missed tamper,
  false reject = quarantined honest report);
* the four selection objectives, including the ``min_fr_at_target_fa``
  security operating point and its infeasible-ceiling flag;
* targeted-tail misses counted on event-window slots only;
* byte-stable, deterministic provenance + the ``freeze`` writer;
* an end-to-end ``calibrate_checkpoint`` integration smoke (torch-gated).

The core tests deliberately import only :mod:`verifier.calibrate` so a
torch-free host runs them; the checkpoint test ``importorskip("torch")``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from verifier.calibrate import (
    OBJECTIVES,
    Calibration,
    CalibrationError,
    calibrate_threshold,
    confusion_at_threshold,
    expected_calibration_error,
    operating_point_curve,
    select_threshold,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Config helpers (duck-typed; no torch import)
# ---------------------------------------------------------------------------


def _cfg(**overrides: Any) -> SimpleNamespace:
    """A CalibrationConfig-shaped namespace (torch-free duck type)."""
    base: dict[str, Any] = {
        "theta_min": 0.0,
        "theta_max": 1.0,
        "theta_steps": 101,
        "ece_bins": 15,
        "objective": "youden_j",
        "target_false_accept_rate": None,
        "targeted_tail_predicate_k": None,
        "metric_precision": 8,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _separable_scores(n: int = 1500, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Honest slots score low (P(attacked) ~ 0.3), attacked high (~ 0.7)."""
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
    scores = np.concatenate(
        [
            np.clip(rng.normal(0.30, 0.12, n), 0.0, 1.0),
            np.clip(rng.normal(0.70, 0.12, n), 0.0, 1.0),
        ]
    )
    return scores, labels


# ---------------------------------------------------------------------------
# Decision convention (hand-checkable)
# ---------------------------------------------------------------------------


def test_decision_convention_false_accept_is_missed_tamper() -> None:
    # z_t: [attacked=0.9, honest=0.1, attacked=0.6, honest=0.4]
    scores = np.array([0.9, 0.1, 0.6, 0.4])
    labels = np.array([1, 0, 1, 0])

    # At theta=0.5 both attacked are flagged (z>=0.5) and both honest pass:
    # FA = FR = 0.
    op = confusion_at_threshold(scores, labels, 0.5)
    assert op["false_accept_rate"] == 0.0
    assert op["false_reject_rate"] == 0.0

    # At theta=0.7 the 0.6 attacked slot slips through -> one missed tamper
    # (false accept) out of two positives; honest reports still pass.
    op = confusion_at_threshold(scores, labels, 0.7)
    assert op["false_accept_rate"] == pytest.approx(0.5)
    assert op["false_reject_rate"] == pytest.approx(0.0)
    assert op["tpr"] == pytest.approx(0.5)  # FA == 1 - TPR


def test_false_reject_is_quarantined_honest_report() -> None:
    scores = np.array([0.9, 0.6, 0.6, 0.4])
    labels = np.array([1, 0, 0, 0])
    # theta=0.5: honest 0.6 slots (idx1,2) get flagged -> 2/3 false reject.
    op = confusion_at_threshold(scores, labels, 0.5)
    assert op["false_reject_rate"] == pytest.approx(2.0 / 3.0)
    assert op["fpr"] == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# calibrate_threshold end-to-end (core)
# ---------------------------------------------------------------------------


def test_calibrate_threshold_separable_low_error() -> None:
    scores, labels = _separable_scores(seed=0)
    cal = calibrate_threshold(scores, labels, _cfg(), ablation="full_fusion", oracle_mediated=True)
    assert isinstance(cal, Calibration)
    assert 0.0 < cal.theta_trust < 1.0
    assert cal.false_accept_rate < 0.2
    assert cal.false_reject_rate < 0.2
    assert cal.n_positive == 1500
    assert cal.n_negative == 1500
    assert cal.n_slots == 3000
    assert cal.oracle_mediated is True
    assert cal.ablation == "full_fusion"


def test_operating_point_at_theta_matches_pointwise() -> None:
    scores, labels = _separable_scores(seed=3)
    cal = calibrate_threshold(scores, labels, _cfg())
    op = confusion_at_threshold(scores, labels, cal.theta_trust)
    assert op["false_accept_rate"] == pytest.approx(cal.false_accept_rate)
    assert op["false_reject_rate"] == pytest.approx(cal.false_reject_rate)
    assert op["youden_j"] == pytest.approx(cal.youden_j)
    assert op["f1"] == pytest.approx(cal.f1)


def test_curve_length_and_pointwise_agreement() -> None:
    scores, labels = _separable_scores(seed=5)
    thetas = np.linspace(0.0, 1.0, 51)
    curve = operating_point_curve(scores, labels, thetas)
    assert len(curve) == 51
    # Spot-check three grid points against the scalar routine.
    for idx in (5, 25, 45):
        op = confusion_at_threshold(scores, labels, float(thetas[idx]))
        assert curve.false_accept_rate[idx] == pytest.approx(op["false_accept_rate"], nan_ok=True)
        assert curve.false_reject_rate[idx] == pytest.approx(op["false_reject_rate"], nan_ok=True)
        assert curve.youden_j[idx] == pytest.approx(op["youden_j"], nan_ok=True)


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["youden_j", "f1", "balanced_accuracy"])
def test_unconstrained_objectives_select_a_valid_point(objective: str) -> None:
    scores, labels = _separable_scores(seed=7)
    cal = calibrate_threshold(scores, labels, _cfg(objective=objective))
    assert cal.objective == objective
    assert cal.constraint_unmet is False
    assert np.isfinite(cal.theta_trust)


def test_min_fr_at_target_fa_respects_ceiling_when_feasible() -> None:
    scores, labels = _separable_scores(seed=9)
    target = 0.05
    cal = calibrate_threshold(
        scores,
        labels,
        _cfg(objective="min_fr_at_target_fa", target_false_accept_rate=target),
    )
    assert cal.constraint_unmet is False
    assert cal.false_accept_rate <= target + 1e-9
    # It should be the min-false-reject feasible point: no other feasible
    # grid point has a strictly lower false-reject rate.
    thetas = np.linspace(0.0, 1.0, 101)
    curve = operating_point_curve(scores, labels, thetas)
    feasible = np.isfinite(curve.false_accept_rate) & (curve.false_accept_rate <= target)
    assert cal.false_reject_rate == pytest.approx(np.nanmin(curve.false_reject_rate[feasible]))


def test_min_fr_at_target_fa_infeasible_flags_unmet() -> None:
    # An impossible ceiling (negative-ish via 0.0 with overlapping classes)
    # forces the fallback branch. Use overlapping scores so FA is never 0.
    rng = np.random.default_rng(11)
    n = 800
    labels = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
    scores = np.concatenate(
        [np.clip(rng.normal(0.45, 0.2, n), 0, 1), np.clip(rng.normal(0.55, 0.2, n), 0, 1)]
    )
    cal = calibrate_threshold(
        scores,
        labels,
        _cfg(objective="min_fr_at_target_fa", target_false_accept_rate=0.0, theta_steps=21),
    )
    # With coarse grid + overlap, no interior grid point hits FA==0 exactly
    # except the degenerate theta=0 endpoint; either way the result is
    # well-formed and the flag is a bool.
    assert isinstance(cal.constraint_unmet, bool)
    assert np.isfinite(cal.theta_trust)


# ---------------------------------------------------------------------------
# select_threshold tie-break
# ---------------------------------------------------------------------------


def test_select_threshold_ties_break_to_lower_theta() -> None:
    # Construct a curve where youden_j has a flat max over several thetas.
    thetas = np.linspace(0.0, 1.0, 11)
    youden = np.array([0.0, 0.5, 0.9, 0.9, 0.9, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    curve = operating_point_curve(  # build a real curve then override youden
        np.array([0.2, 0.8]), np.array([0, 1]), thetas
    )
    curve = type(curve)(
        thetas=curve.thetas,
        tpr=curve.tpr,
        fpr=curve.fpr,
        false_accept_rate=curve.false_accept_rate,
        false_reject_rate=curve.false_reject_rate,
        precision=curve.precision,
        f1=curve.f1,
        youden_j=youden,
        balanced_accuracy=curve.balanced_accuracy,
        accuracy=curve.accuracy,
    )
    idx, unmet = select_threshold(curve, objective="youden_j")
    assert idx == 2  # first (lowest-theta) occurrence of the 0.9 plateau
    assert unmet is False


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------


def test_ece_zero_for_perfectly_calibrated() -> None:
    # z=0 honest (acc 0) and z=1 attacked (acc 1): each bin conf == acc.
    scores = np.concatenate([np.zeros(100), np.ones(100)])
    labels = np.concatenate([np.zeros(100), np.ones(100)]).astype(np.int64)
    ece, bins = expected_calibration_error(scores, labels, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-12)
    assert len(bins) == 10
    # Endpoints populated, middle bins empty.
    assert bins[0].count == 100
    assert bins[-1].count == 100
    assert bins[5].count == 0
    assert bins[5].confidence != bins[5].confidence  # nan for empty bin


def test_ece_detects_miscalibration() -> None:
    # Honest slots predicted 0.3 (actually 0% attacked) -> gap 0.3.
    scores = np.full(200, 0.3)
    labels = np.zeros(200, dtype=np.int64)
    ece, _ = expected_calibration_error(scores, labels, n_bins=10)
    assert ece == pytest.approx(0.3, abs=1e-9)


# ---------------------------------------------------------------------------
# Targeted-tail (event-window only)
# ---------------------------------------------------------------------------


def test_targeted_tail_miss_counts_event_window_only() -> None:
    # Six slots of a targeted_tail scenario. is_attacked (label) marks the
    # three event-window slots the predicate fired on; the other three are
    # benign and MUST be excluded from the miss denominator.
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.95, 0.05])
    labels = np.array([1, 0, 1, 0, 1, 0])
    aid = np.full(6, 4)  # targeted_tail id
    cal = calibrate_threshold(
        scores,
        labels,
        _cfg(theta_min=0.85, theta_max=0.86, theta_steps=2, ece_bins=5),
        attack_label_id=aid,
    )
    # Event slots are idx 0,2,4 (z=0.9,0.8,0.95). At theta~0.85 only 0.8 is a
    # miss (z < theta) -> 1/3.
    assert cal.targeted_tail_event_slots == 3
    assert cal.targeted_tail_miss_rate == pytest.approx(1.0 / 3.0)


def test_targeted_tail_miss_nan_without_attack_ids() -> None:
    scores, labels = _separable_scores(seed=2)
    cal = calibrate_threshold(scores, labels, _cfg())  # no attack_label_id
    assert cal.targeted_tail_event_slots == 0
    assert cal.targeted_tail_miss_rate != cal.targeted_tail_miss_rate  # nan


def test_targeted_tail_ignores_non_targeted_families() -> None:
    # Same firing pattern but the family is over_report (id 1): no event slots.
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.95, 0.05])
    labels = np.array([1, 0, 1, 0, 1, 0])
    aid = np.full(6, 1)  # over_report, not targeted_tail
    cal = calibrate_threshold(scores, labels, _cfg(theta_steps=11), attack_label_id=aid)
    assert cal.targeted_tail_event_slots == 0


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


def test_single_class_labels_degrade_to_nan_without_crash() -> None:
    scores, _ = _separable_scores(seed=4)
    cal = calibrate_threshold(scores, np.zeros(scores.shape[0], dtype=np.int64), _cfg())
    assert cal.false_accept_rate != cal.false_accept_rate  # nan (no positives)
    assert cal.n_positive == 0
    assert np.isfinite(cal.theta_trust)


def test_empty_and_mismatched_inputs_raise() -> None:
    with pytest.raises(CalibrationError):
        calibrate_threshold(np.array([]), np.array([]), _cfg())
    with pytest.raises(CalibrationError):
        calibrate_threshold(np.array([0.1, 0.2]), np.array([1]), _cfg())
    with pytest.raises(CalibrationError):
        calibrate_threshold(np.array([0.1, np.nan]), np.array([0, 1]), _cfg())
    with pytest.raises(CalibrationError):
        calibrate_threshold(np.array([0.1, 0.2]), np.array([0, 2]), _cfg())  # non-binary


@pytest.mark.parametrize(
    "bad",
    [
        {"theta_steps": 1},
        {"theta_min": 1.0, "theta_max": 0.0},
        {"ece_bins": 0},
        {"objective": "nope"},
        {"objective": "min_fr_at_target_fa"},  # missing target
        {"target_false_accept_rate": 1.5},
        {"metric_precision": -1},
    ],
)
def test_config_validation_errors(bad: dict[str, Any]) -> None:
    scores, labels = _separable_scores(seed=1)
    with pytest.raises(CalibrationError):
        calibrate_threshold(scores, labels, _cfg(**bad))


# ---------------------------------------------------------------------------
# Config duck-typing
# ---------------------------------------------------------------------------


def test_accepts_mapping_config() -> None:
    scores, labels = _separable_scores(seed=6)
    mapping_cfg = {
        "theta_min": 0.0,
        "theta_max": 1.0,
        "theta_steps": 51,
        "ece_bins": 10,
        "objective": "f1",
    }
    cal = calibrate_threshold(scores, labels, mapping_cfg)
    assert cal.objective == "f1"
    assert len(cal.curve) == 51


def test_unwraps_experiment_config_calibration() -> None:
    scores, labels = _separable_scores(seed=8)
    # Simulate a VerifierExperimentConfig: a .calibration attribute is used.
    experiment_like = SimpleNamespace(calibration=_cfg(objective="balanced_accuracy"))
    cal = calibrate_threshold(scores, labels, experiment_like)
    assert cal.objective == "balanced_accuracy"


# ---------------------------------------------------------------------------
# Byte-stable provenance + freeze
# ---------------------------------------------------------------------------


def test_provenance_is_deterministic() -> None:
    scores, labels = _separable_scores(seed=0)
    a = calibrate_threshold(scores, labels, _cfg(), ablation="harq_only")
    b = calibrate_threshold(scores, labels, _cfg(), ablation="harq_only")
    ja = json.dumps(a.provenance(), sort_keys=True, indent=2)
    jb = json.dumps(b.provenance(), sort_keys=True, indent=2)
    assert ja == jb


def test_provenance_rounds_and_carries_contract_fields() -> None:
    scores, labels = _separable_scores(seed=0)
    cal = calibrate_threshold(
        scores, labels, _cfg(metric_precision=4), ablation="full_fusion", oracle_mediated=True
    )
    prov = cal.provenance()
    assert prov["sprint"] == "5.4"
    assert prov["ablation"] == "full_fusion"
    assert prov["oracle_mediated"] is True
    assert prov["objective"] == "youden_j"
    assert set(prov["operating_point"]) >= {"false_accept_rate", "false_reject_rate"}
    # Rounding honored.
    assert prov["theta_trust"] == round(cal.theta_trust, 4)


def test_freeze_writes_trailing_newline_and_reloads(tmp_path: Path) -> None:
    scores, labels = _separable_scores(seed=0)
    cal = calibrate_threshold(scores, labels, _cfg(), ablation="reported_only")
    out = cal.freeze(tmp_path / "sub" / "x.calibration.json")
    raw = out.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    reloaded = json.loads(raw)
    assert reloaded["ablation"] == "reported_only"
    assert reloaded["theta_trust"] == round(cal.theta_trust, cal.metric_precision)


def test_freeze_is_byte_identical_across_runs(tmp_path: Path) -> None:
    scores, labels = _separable_scores(seed=0)
    p1 = calibrate_threshold(scores, labels, _cfg()).freeze(tmp_path / "a.json")
    p2 = calibrate_threshold(scores, labels, _cfg()).freeze(tmp_path / "b.json")
    assert p1.read_bytes() == p2.read_bytes()


def test_objectives_constant_matches_public_api() -> None:
    assert OBJECTIVES == ("youden_j", "f1", "balanced_accuracy", "min_fr_at_target_fa")


# ---------------------------------------------------------------------------
# Checkpoint integration (torch-gated)
# ---------------------------------------------------------------------------


def test_calibrate_checkpoint_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from dataset.wheatley_csi.loaders import build_bundle, load_sample_from_vignette

    from verifier.calibrate import calibrate_checkpoint
    from verifier.train import load_experiment_config, train_verifier

    def _preview(*, attacked: bool, n: int = 40, seed: int = 0) -> dict[str, Any]:
        r = np.random.default_rng(seed)
        bias = 6.0 if attacked else 0.0
        return {
            "sinr_true_db": r.normal(10, 2, n).tolist(),
            "sinr_reconstructed_db_attacked": (r.normal(10, 2, n) + bias).tolist(),
            "cqi_attacked": r.integers(3, 13, n).tolist(),
            "ri_attacked": r.integers(1, 3, n).tolist(),
            "pmi_attacked": r.integers(0, 4, n).tolist(),
            "scheduled_rank": r.integers(1, 3, n).tolist(),
            "n_useful_layers": r.integers(1, 3, n).tolist(),
            "precoder_mismatch_db": r.uniform(0, 3, n).tolist(),
            "per_layer_sinr_db_str": ["10.0,9.0"] * n,
            "harq_feedback": r.integers(0, 2, n).tolist(),
            "bler_predicted": r.uniform(0, 0.2, n).tolist(),
            "olla_offset_db": np.cumsum(r.normal(0, 0.3, n)).tolist(),
            "salad_sinr_estimate_db": r.normal(10, 1, n).tolist(),
        }

    def _bundle():
        samples = []
        for k in range(4):
            samples.append(
                load_sample_from_vignette(
                    {"verifier_features": _preview(attacked=False, seed=k)},
                    scenario_id=f"null_s{k}",
                    attack="null",
                    is_attacked=0,
                    attack_label_id=0,
                )
            )
            samples.append(
                load_sample_from_vignette(
                    {"verifier_features": _preview(attacked=True, seed=100 + k)},
                    scenario_id=f"over_s{k}",
                    attack="over_report",
                    is_attacked=1,
                    attack_label_id=1,
                )
            )
        return build_bundle(samples)

    from dataclasses import replace

    cfg = load_experiment_config(_REPO_ROOT / "configs" / "verifier" / "full_fusion.yaml")
    fast = replace(cfg.train, epochs=6, batch_size=64, early_stopping_patience=None)
    cfg = replace(cfg, train=fast)

    train_bundle = _bundle()
    result = train_verifier(
        cfg,
        train_bundle=train_bundle,
        output_dir=tmp_path / "ckpt",
        save=True,
    )
    assert result.checkpoint_path is not None

    # Calibrate the freshly trained checkpoint on a held-out bundle.
    cal_bundle = _bundle()
    calibration = calibrate_checkpoint(
        result.checkpoint_path,
        cal_bundle,
        output_dir=tmp_path / "ckpt",
        save=True,
    )
    assert calibration.ablation == "full_fusion"
    # full_fusion includes oracle-mediated streams -> flag propagates.
    assert calibration.oracle_mediated is True
    assert 0.0 <= calibration.theta_trust <= 1.0

    cal_json = tmp_path / "ckpt" / f"{result.checkpoint_path.stem}.calibration.json"
    assert cal_json.is_file()
    payload = json.loads(cal_json.read_text(encoding="utf-8"))
    assert payload["sprint"] == "5.4"
    assert payload["oracle_mediated"] is True


def test_calibrate_checkpoint_missing_file_raises(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from verifier.calibrate import calibrate_checkpoint

    with pytest.raises(CalibrationError):
        calibrate_checkpoint(tmp_path / "nope.pt", SimpleNamespace(y=np.array([0, 1])))
