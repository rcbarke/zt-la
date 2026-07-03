"""Zero-Trust CSI Verifier -- threshold calibration (Phase 5 Sprint 5.4).

Implements ``calibrate_threshold(scores, labels, cfg) -> Calibration``: the
``theta_trust`` sweep that turns a trained detector's per-slot fused trust
``z_t`` into a frozen authority-gating operating point for the Phase-6
replay (manuscript Sec. VI; ``OFFLINE_DEFENSE.md`` Sprint 5.4).

Decision convention
-------------------
The verifier emits ``z_t`` in ``[0, 1]`` where **larger ``z_t`` == lower
trust** (the BCE target is ``is_attacked``, so ``z_t`` is the detector's
``P(attacked)``). The authority gate flags a report as *untrusted* iff
``z_t >= theta``. With the positive class = attacked:

* **False accept** = a tampered report the gate lets through:
  ``is_attacked == 1`` and ``z_t < theta`` (a missed tamper). Encoded as
  ``false_accept_rate = FN / n_positive == 1 - TPR``.
* **False reject** = an honest report the gate quarantines:
  ``is_attacked == 0`` and ``z_t >= theta`` (a self-inflicted DoS risk).
  Encoded as ``false_reject_rate = FP / n_negative == FPR``.

These two definitions are the manuscript Sec. VI verbatim contract that
the Phase-6 RQ2 gate binds to; they are stated here so the gate's docstring
and this module cannot drift.

Threshold-selection objectives
------------------------------
``cfg.objective`` (a :class:`verifier.train.CalibrationConfig` field, so
tuning is a YAML edit -- ``OFFLINE_DEFENSE.md`` "hyperparameter tuning is
YAML, not code"):

* ``youden_j``          -- argmax ``TPR - FPR`` (the default balanced point).
* ``f1``                -- argmax ``F1`` on the attacked class.
* ``balanced_accuracy`` -- argmax ``(TPR + TNR) / 2``.
* ``min_fr_at_target_fa`` -- the **security** operating point: minimize
  false-reject (self-inflicted DoS) subject to ``false_accept_rate <=
  cfg.target_false_accept_rate``. When no grid point meets the ceiling,
  the closest-by-false-accept point is chosen and ``constraint_unmet`` is
  flagged.

Ties are broken toward the lower ``theta`` (``np.nanargmax`` /
lexicographic order) so the frozen threshold is deterministic and the
byte-equality re-run gate holds.

Targeted-tail integrity
-----------------------
Targeted-tail misses are counted **only on event-window slots** where the
predicate-gated attack actually fired -- the per-slot ``is_attacked == 1``
slots of a ``targeted_tail`` scenario -- never diluted across the benign
slots the operator skipped (``OFFLINE_DEFENSE.md`` Sprint 5.4 / RQ2-G3).
Computing it needs the per-slot ``attack_label_id`` alongside the binary
labels; without it the miss rate is ``nan`` and flagged, honestly, rather
than silently pooled.

Import discipline
-----------------
This module is torch-free at import (``OFFLINE_DEFENSE.md`` Sec. 0.5): the
pure core (:func:`calibrate_threshold` and its helpers) is numpy-only and
duck-types the config, so the Phase-5 DoD unit tests run on synthetic /
vignette-preview scores without torch or the LFS archive. Only
:func:`calibrate_checkpoint` -- which must load a ``state_dict`` and run a
forward pass -- imports torch, lazily, inside the function.

Byte-stability
--------------
:meth:`Calibration.provenance` rounds every float to
``cfg.metric_precision`` and emits sorted plain-Python containers;
:meth:`Calibration.freeze` writes ``sort_keys=True, indent=2`` with a
trailing newline, so two calibrations of the same frozen scores produce a
byte-identical ``*.calibration.json`` (the Sprint 5.4 re-run hook).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "OBJECTIVES",
    "Calibration",
    "CalibrationError",
    "OperatingPointCurve",
    "ReliabilityBin",
    "calibrate_checkpoint",
    "calibrate_threshold",
    "confusion_at_threshold",
    "expected_calibration_error",
    "operating_point_curve",
    "select_threshold",
]


#: Threshold-selection objectives. Mirrors
#: :attr:`verifier.train.CalibrationConfig._OBJECTIVES`; duplicated here so
#: the torch-free calibrator validates without importing the (torch-pulling)
#: training module.
OBJECTIVES: tuple[str, ...] = (
    "youden_j",
    "f1",
    "balanced_accuracy",
    "min_fr_at_target_fa",
)


class CalibrationError(ValueError):
    """A calibration input was malformed (shape/length/label mismatch)."""


# ---------------------------------------------------------------------------
# targeted_tail attack-label id (lazy, cached)
# ---------------------------------------------------------------------------

_TARGETED_TAIL_ID: int | None = None


def _targeted_tail_id() -> int:
    """Return the ``targeted_tail`` id from the schema attack registry.

    Resolved lazily and cached so this module's import stays minimal (no
    top-level ``harness`` coupling). Falls back to the stable v1 id ``4``
    if the registry cannot be imported (e.g. a trimmed unit-test env).
    """
    global _TARGETED_TAIL_ID
    if _TARGETED_TAIL_ID is None:
        try:
            from harness.schema import ATTACK_LABEL_REGISTRY

            inverse = {name: idx for idx, name in ATTACK_LABEL_REGISTRY.items()}
            _TARGETED_TAIL_ID = int(inverse["targeted_tail"])
        except Exception:
            # Registry import is optional in a trimmed unit-test env; fall
            # back to the stable v1 targeted_tail id.
            _TARGETED_TAIL_ID = 4
    return _TARGETED_TAIL_ID


# ---------------------------------------------------------------------------
# Config normalization (duck-typed so import stays torch-free)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CalKnobs:
    """The calibration knobs the core needs, extracted from any config.

    Duck-typed out of a :class:`verifier.train.CalibrationConfig` (or a
    :class:`verifier.train.VerifierExperimentConfig`, or a plain mapping) so
    :func:`calibrate_threshold` never imports the torch-pulling training
    module just to read six numbers.
    """

    theta_min: float
    theta_max: float
    theta_steps: int
    ece_bins: int
    objective: str
    target_false_accept_rate: float | None
    targeted_tail_predicate_k: int | None
    metric_precision: int


def _get(cfg: Any, name: str, default: Any) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _resolve_knobs(cfg: Any) -> _CalKnobs:
    """Extract :class:`_CalKnobs` from a calibration-config-like object.

    Accepts the nested ``VerifierExperimentConfig`` (unwraps ``.calibration``),
    a bare ``CalibrationConfig``, or a mapping. Validates the same
    invariants ``CalibrationConfig.__post_init__`` does, so a hand-built
    config or mapping cannot smuggle an invalid operating point past the
    core.
    """
    calib = _get(cfg, "calibration", None)
    src = calib if calib is not None else cfg

    knobs = _CalKnobs(
        theta_min=float(_get(src, "theta_min", 0.0)),
        theta_max=float(_get(src, "theta_max", 1.0)),
        theta_steps=int(_get(src, "theta_steps", 101)),
        ece_bins=int(_get(src, "ece_bins", 15)),
        objective=str(_get(src, "objective", "youden_j")),
        target_false_accept_rate=_opt_float(_get(src, "target_false_accept_rate", None)),
        targeted_tail_predicate_k=_opt_int(_get(src, "targeted_tail_predicate_k", None)),
        metric_precision=int(_get(src, "metric_precision", 8)),
    )
    _validate_knobs(knobs)
    return knobs


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _validate_knobs(k: _CalKnobs) -> None:
    if k.theta_steps < 2:
        raise CalibrationError(f"theta_steps must be >= 2, got {k.theta_steps}")
    if not (k.theta_min < k.theta_max):
        raise CalibrationError(f"theta_min ({k.theta_min}) must be < theta_max ({k.theta_max})")
    if k.ece_bins < 1:
        raise CalibrationError(f"ece_bins must be >= 1, got {k.ece_bins}")
    if k.objective not in OBJECTIVES:
        raise CalibrationError(
            f"objective must be one of {list(OBJECTIVES)!r}, got {k.objective!r}"
        )
    if k.objective == "min_fr_at_target_fa" and k.target_false_accept_rate is None:
        raise CalibrationError("objective 'min_fr_at_target_fa' requires target_false_accept_rate")
    if k.target_false_accept_rate is not None and not (0.0 <= k.target_false_accept_rate <= 1.0):
        raise CalibrationError(
            f"target_false_accept_rate must be in [0, 1], got {k.target_false_accept_rate}"
        )
    if k.metric_precision < 0:
        raise CalibrationError(f"metric_precision must be >= 0, got {k.metric_precision}")


# ---------------------------------------------------------------------------
# Operating-point curve + reliability bins
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatingPointCurve:
    """Per-``theta`` confusion-derived rates over the sweep grid.

    Every array is ``(theta_steps,)`` aligned to :attr:`thetas`. ``tpr`` /
    ``fpr`` are ``nan`` where the corresponding class is empty (single-class
    input); ``precision`` / ``f1`` are ``0.0`` where no report is flagged
    (no predicted positives), following the common no-positive convention so
    the selection objectives stay well defined.
    """

    thetas: np.ndarray
    tpr: np.ndarray
    fpr: np.ndarray
    false_accept_rate: np.ndarray
    false_reject_rate: np.ndarray
    precision: np.ndarray
    f1: np.ndarray
    youden_j: np.ndarray
    balanced_accuracy: np.ndarray
    accuracy: np.ndarray

    def __len__(self) -> int:
        return int(self.thetas.shape[0])


@dataclass(frozen=True)
class ReliabilityBin:
    """One equal-width confidence bin of the ECE reliability diagram.

    Attributes
    ----------
    lower, upper
        Bin edges over the trust score ``z_t in [0, 1]``.
    count
        Number of slots whose ``z_t`` fell in ``[lower, upper)`` (the top
        bin is closed on the right).
    confidence
        Mean predicted ``z_t`` in the bin (``nan`` if empty).
    accuracy
        Empirical attacked-fraction in the bin (``nan`` if empty). ``z_t``
        is ``P(attacked)``, so a well-calibrated detector has
        ``accuracy == confidence``.
    """

    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


def _as_scores_labels(scores: Any, labels: Any) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if s.shape[0] != y.shape[0]:
        raise CalibrationError(f"scores/labels length mismatch: {s.shape[0]} vs {y.shape[0]}")
    if s.shape[0] == 0:
        raise CalibrationError("empty scores/labels")
    if not np.all(np.isfinite(s)):
        raise CalibrationError("scores contain non-finite values")
    y = y.astype(np.int64)
    if not np.all((y == 0) | (y == 1)):
        raise CalibrationError("labels must be binary 0/1 (is_attacked)")
    return s, y


def _safe_divide(num: np.ndarray, den: np.ndarray, *, fill: float) -> np.ndarray:
    """Elementwise ``num/den`` with ``fill`` where ``den == 0`` (no warning)."""
    out = np.full(np.broadcast(num, den).shape, fill, dtype=np.float64)
    return np.divide(num, den, out=out, where=den != 0)


def confusion_at_threshold(scores: Any, labels: Any, theta: float) -> dict[str, float]:
    """Return the confusion counts + derived rates at a single ``theta``.

    A report is flagged untrusted (predicted positive) iff ``z_t >= theta``.
    Returns ``tp/fp/fn/tn`` (counts) and ``false_accept_rate`` /
    ``false_reject_rate`` / ``tpr`` / ``fpr`` / ``precision`` / ``recall`` /
    ``f1`` / ``youden_j`` / ``balanced_accuracy`` / ``accuracy``.
    """
    s, y = _as_scores_labels(scores, labels)
    pred = s >= float(theta)
    pos = y == 1
    neg = ~pos
    tp = float(np.count_nonzero(pred & pos))
    fp = float(np.count_nonzero(pred & neg))
    fn = float(np.count_nonzero((~pred) & pos))
    tn = float(np.count_nonzero((~pred) & neg))
    n_pos = tp + fn
    n_neg = fp + tn

    tpr = tp / n_pos if n_pos > 0 else float("nan")
    fpr = fp / n_neg if n_neg > 0 else float("nan")
    far = fn / n_pos if n_pos > 0 else float("nan")
    frr = fp / n_neg if n_neg > 0 else float("nan")
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr if n_pos > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    youden = (tpr - fpr) if (n_pos > 0 and n_neg > 0) else float("nan")
    bal_acc = ((tpr + (1.0 - fpr)) / 2.0) if (n_pos > 0 and n_neg > 0) else float("nan")
    accuracy = (tp + tn) / (n_pos + n_neg) if (n_pos + n_neg) > 0 else float("nan")

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tpr": tpr,
        "fpr": fpr,
        "false_accept_rate": far,
        "false_reject_rate": frr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "youden_j": youden,
        "balanced_accuracy": bal_acc,
        "accuracy": accuracy,
    }


def operating_point_curve(scores: Any, labels: Any, thetas: Any) -> OperatingPointCurve:
    """Vectorized confusion-derived rates across the ``theta`` grid.

    Equivalent to :func:`confusion_at_threshold` at every grid point but
    computed in one pass; used by :func:`select_threshold` and released for
    the Phase-6 ROC/PR bootstrap and the reliability plot.
    """
    s, y = _as_scores_labels(scores, labels)
    th = np.asarray(thetas, dtype=np.float64).reshape(-1)
    pos = y == 1
    neg = ~pos
    n_pos = float(np.count_nonzero(pos))
    n_neg = float(np.count_nonzero(neg))

    # (T, N) prediction matrix: flagged untrusted iff z >= theta.
    pred = s[None, :] >= th[:, None]
    tp = np.count_nonzero(pred & pos[None, :], axis=1).astype(np.float64)
    fp = np.count_nonzero(pred & neg[None, :], axis=1).astype(np.float64)
    tn = n_neg - fp

    nan = float("nan")
    tpr = (
        _safe_divide(tp, np.full_like(tp, n_pos), fill=nan) if n_pos > 0 else np.full_like(tp, nan)
    )
    fpr = (
        _safe_divide(fp, np.full_like(fp, n_neg), fill=nan) if n_neg > 0 else np.full_like(fp, nan)
    )
    far = (1.0 - tpr) if n_pos > 0 else np.full_like(tp, nan)
    frr = fpr.copy()
    precision = _safe_divide(tp, tp + fp, fill=0.0)
    recall = tpr if n_pos > 0 else np.zeros_like(tp)
    denom = precision + recall
    f1 = _safe_divide(2.0 * precision * recall, denom, fill=0.0)
    if n_pos > 0 and n_neg > 0:
        youden = tpr - fpr
        bal_acc = (tpr + (1.0 - fpr)) / 2.0
    else:
        youden = np.full_like(tp, nan)
        bal_acc = np.full_like(tp, nan)
    total = n_pos + n_neg
    accuracy = (tp + tn) / total if total > 0 else np.full_like(tp, nan)

    return OperatingPointCurve(
        thetas=th,
        tpr=tpr,
        fpr=fpr,
        false_accept_rate=far,
        false_reject_rate=frr,
        precision=precision,
        f1=f1,
        youden_j=youden,
        balanced_accuracy=bal_acc,
        accuracy=accuracy,
    )


def expected_calibration_error(
    scores: Any, labels: Any, *, n_bins: int
) -> tuple[float, tuple[ReliabilityBin, ...]]:
    """Equal-width expected calibration error over ``z_t in [0, 1]``.

    ``z_t`` is the detector's ``P(attacked)``, so each bin's calibration gap
    is ``|attacked_fraction - mean(z_t)|`` weighted by bin population. Scores
    are clipped to ``[0, 1]`` for binning (a sigmoid head should already be
    in range; the clip guards a numerically-nudged endpoint). Returns the
    scalar ECE plus the per-bin reliability diagram.
    """
    s, y = _as_scores_labels(scores, labels)
    if n_bins < 1:
        raise CalibrationError(f"n_bins must be >= 1, got {n_bins}")
    n = float(s.shape[0])
    s_clipped = np.clip(s, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Equal-width bin index in [0, n_bins-1]; z == 1.0 lands in the top bin.
    bin_idx = np.clip((s_clipped * n_bins).astype(np.int64), 0, n_bins - 1)

    ece = 0.0
    bins: list[ReliabilityBin] = []
    for b in range(n_bins):
        in_bin = bin_idx == b
        count = int(np.count_nonzero(in_bin))
        if count > 0:
            confidence = float(s_clipped[in_bin].mean())
            accuracy = float((y[in_bin] == 1).mean())
            ece += (count / n) * abs(accuracy - confidence)
        else:
            confidence = float("nan")
            accuracy = float("nan")
        bins.append(
            ReliabilityBin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=count,
                confidence=confidence,
                accuracy=accuracy,
            )
        )
    return ece, tuple(bins)


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def _nanargmax_low_theta(values: np.ndarray) -> int:
    """``argmax`` over ``values`` ignoring ``nan``; ties -> lowest index.

    ``np.nanargmax`` already returns the first occurrence of the max, which
    (since :attr:`OperatingPointCurve.thetas` is ascending) is the lowest
    ``theta``. Falls back to the mid grid point if every value is ``nan``
    (single-class input), keeping selection deterministic.
    """
    finite = np.isfinite(values)
    if not finite.any():
        return values.shape[0] // 2
    return int(np.nanargmax(values))


def select_threshold(
    curve: OperatingPointCurve,
    *,
    objective: str,
    target_false_accept_rate: float | None = None,
) -> tuple[int, bool]:
    """Pick the grid index of the frozen operating point.

    Returns ``(index, constraint_unmet)``. ``constraint_unmet`` is only ever
    ``True`` for ``min_fr_at_target_fa`` when no grid point satisfies the
    false-accept ceiling; the other objectives always return ``False``.
    """
    if objective not in OBJECTIVES:
        raise CalibrationError(f"objective must be one of {list(OBJECTIVES)!r}, got {objective!r}")

    if objective == "youden_j":
        return _nanargmax_low_theta(curve.youden_j), False
    if objective == "f1":
        return _nanargmax_low_theta(curve.f1), False
    if objective == "balanced_accuracy":
        return _nanargmax_low_theta(curve.balanced_accuracy), False

    # min_fr_at_target_fa: minimize false-reject subject to a false-accept
    # ceiling. Tie-break lexicographically by (frr, far, theta) ascending so
    # the frozen index is deterministic for the re-run gate.
    if target_false_accept_rate is None:
        raise CalibrationError("min_fr_at_target_fa requires target_false_accept_rate")
    far = curve.false_accept_rate
    frr = curve.false_reject_rate
    feasible = np.isfinite(far) & np.isfinite(frr) & (far <= float(target_false_accept_rate))
    if feasible.any():
        cand = np.flatnonzero(feasible)
        order = np.lexsort((curve.thetas[cand], far[cand], frr[cand]))
        return int(cand[order[0]]), False
    # No grid point meets the ceiling: fall back to the closest-by-far point
    # (smallest achievable false-accept), and flag the miss.
    far_finite = np.where(np.isfinite(far), far, np.inf)
    if not np.isfinite(far_finite).any():
        return curve.thetas.shape[0] // 2, True
    order = np.lexsort((curve.thetas, far_finite))
    return int(order[0]), True


# ---------------------------------------------------------------------------
# Calibration result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    """A frozen authority-gating operating point for one detector/ablation.

    The scalar operating-point fields are evaluated at :attr:`theta_trust`
    (the selected threshold). :attr:`curve` and :attr:`reliability` carry
    the full sweep / reliability diagram for the Phase-6 stratified eval and
    the paper's ROC/PR/reliability figure inputs.
    """

    ablation: str
    objective: str
    theta_trust: float
    false_accept_rate: float
    false_reject_rate: float
    tpr: float
    fpr: float
    precision: float
    recall: float
    f1: float
    youden_j: float
    balanced_accuracy: float
    accuracy: float
    ece: float
    ece_bins: int
    reliability: tuple[ReliabilityBin, ...]
    targeted_tail_miss_rate: float
    targeted_tail_event_slots: int
    targeted_tail_predicate_k: int | None
    constraint_unmet: bool
    oracle_mediated: bool | None
    n_slots: int
    n_positive: int
    n_negative: int
    curve: OperatingPointCurve
    metric_precision: int

    # -- byte-stable provenance ---------------------------------------------

    def _r(self, x: float) -> float:
        """Round a float to ``metric_precision`` (``nan`` passes through)."""
        return float(x) if x != x else round(float(x), self.metric_precision)

    def provenance(self) -> dict[str, Any]:
        """JSON- and sort-friendly calibration provenance block.

        Every float is rounded to :attr:`metric_precision`; ``nan`` is
        preserved (serialized by :func:`json.dumps` as ``NaN``) so a
        degenerate single-class or missing-evidence cell is visible rather
        than silently zeroed. The block is the Phase-6 replay contract: the
        frozen ``theta_trust`` plus the operating-point rates the RQ2 gate
        binds to.
        """
        r = self._r
        return {
            "phase": 5,
            "sprint": "5.4",
            "task": "verifier_calibration",
            "ablation": self.ablation,
            "objective": self.objective,
            "theta_trust": r(self.theta_trust),
            "operating_point": {
                "false_accept_rate": r(self.false_accept_rate),
                "false_reject_rate": r(self.false_reject_rate),
                "tpr": r(self.tpr),
                "fpr": r(self.fpr),
                "precision": r(self.precision),
                "recall": r(self.recall),
                "f1": r(self.f1),
                "youden_j": r(self.youden_j),
                "balanced_accuracy": r(self.balanced_accuracy),
                "accuracy": r(self.accuracy),
            },
            "ece": r(self.ece),
            "ece_bins": int(self.ece_bins),
            "reliability": [
                {
                    "lower": r(b.lower),
                    "upper": r(b.upper),
                    "count": int(b.count),
                    "confidence": r(b.confidence),
                    "accuracy": r(b.accuracy),
                }
                for b in self.reliability
            ],
            "targeted_tail": {
                "miss_rate": r(self.targeted_tail_miss_rate),
                "event_slots": int(self.targeted_tail_event_slots),
                "predicate_k": self.targeted_tail_predicate_k,
            },
            "constraint_unmet": bool(self.constraint_unmet),
            "oracle_mediated": self.oracle_mediated,
            "counts": {
                "n_slots": int(self.n_slots),
                "n_positive": int(self.n_positive),
                "n_negative": int(self.n_negative),
            },
            "curve": {
                "thetas": [r(v) for v in self.curve.thetas.tolist()],
                "false_accept_rate": [r(v) for v in self.curve.false_accept_rate.tolist()],
                "false_reject_rate": [r(v) for v in self.curve.false_reject_rate.tolist()],
                "tpr": [r(v) for v in self.curve.tpr.tolist()],
                "fpr": [r(v) for v in self.curve.fpr.tolist()],
                "precision": [r(v) for v in self.curve.precision.tolist()],
                "f1": [r(v) for v in self.curve.f1.tolist()],
                "youden_j": [r(v) for v in self.curve.youden_j.tolist()],
                "balanced_accuracy": [r(v) for v in self.curve.balanced_accuracy.tolist()],
                "accuracy": [r(v) for v in self.curve.accuracy.tolist()],
            },
            "metric_precision": int(self.metric_precision),
        }

    def freeze(self, path: Path | str) -> Path:
        """Write the byte-stable calibration JSON and return the path.

        ``sort_keys=True, indent=2`` with a trailing newline, matching the
        repo's byte-stable-JSON discipline so two runs of the same frozen
        scores yield a byte-identical file (Sprint 5.4 re-run hook).
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.provenance(), sort_keys=True, indent=2) + "\n", "utf-8")
        return out


# ---------------------------------------------------------------------------
# Targeted-tail miss rate (event-window slots only)
# ---------------------------------------------------------------------------


def _targeted_tail_miss(
    scores: np.ndarray,
    labels: np.ndarray,
    attack_label_id: np.ndarray | None,
    theta: float,
) -> tuple[float, int]:
    """Miss rate on targeted-tail event-window slots at the frozen ``theta``.

    An event-window slot is a slot of a ``targeted_tail`` scenario where the
    predicate actually fired: ``attack_label_id == targeted_tail`` and
    ``is_attacked == 1``. A *miss* is a false accept there (``z_t < theta``).
    Benign / non-firing slots are excluded so the rate is not diluted
    (``OFFLINE_DEFENSE.md`` Sprint 5.4). Returns ``(miss_rate, n_event)``;
    ``(nan, 0)`` when the labels are absent or no event slot exists.
    """
    if attack_label_id is None:
        return float("nan"), 0
    aid = np.asarray(attack_label_id).reshape(-1)
    if aid.shape[0] != scores.shape[0]:
        raise CalibrationError(
            f"attack_label_id length {aid.shape[0]} != scores length {scores.shape[0]}"
        )
    event = (aid == _targeted_tail_id()) & (labels == 1)
    n_event = int(np.count_nonzero(event))
    if n_event == 0:
        return float("nan"), 0
    misses = int(np.count_nonzero(scores[event] < float(theta)))
    return misses / n_event, n_event


# ---------------------------------------------------------------------------
# Public core: calibrate_threshold
# ---------------------------------------------------------------------------


def calibrate_threshold(
    scores: Any,
    labels: Any,
    cfg: Any,
    *,
    attack_label_id: Any = None,
    ablation: str = "unknown",
    oracle_mediated: bool | None = None,
) -> Calibration:
    """Sweep ``theta_trust`` and freeze one authority-gating operating point.

    Parameters
    ----------
    scores
        ``(N,)`` per-slot fused trust ``z_t in [0, 1]`` (``P(attacked)``;
        higher == lower trust). Typically :func:`verifier.train.score_bundle`
        output on the calibration bundle.
    labels
        ``(N,)`` binary ``is_attacked`` ground truth.
    cfg
        A :class:`verifier.train.CalibrationConfig`,
        :class:`verifier.train.VerifierExperimentConfig` (its
        ``.calibration`` is unwrapped), or a mapping carrying the same
        keys. Duck-typed so this stays torch-free.
    attack_label_id
        Optional ``(N,)`` per-slot attack ids (``bundle.attack_label_id``).
        Required for the targeted-tail miss rate; ``None`` -> that metric is
        ``nan`` and flagged.
    ablation
        Ablation name stamped into the result (for the Phase-6 grid).
    oracle_mediated
        Whether the scored detector consumed oracle-mediated evidence
        (propagated verbatim into the frozen JSON, RQ2-G4). ``None`` leaves
        it unset for the checkpoint wrapper to fill from provenance.

    Returns
    -------
    Calibration
    """
    knobs = _resolve_knobs(cfg)
    s, y = _as_scores_labels(scores, labels)

    thetas = np.linspace(knobs.theta_min, knobs.theta_max, knobs.theta_steps)
    curve = operating_point_curve(s, y, thetas)
    idx, constraint_unmet = select_threshold(
        curve,
        objective=knobs.objective,
        target_false_accept_rate=knobs.target_false_accept_rate,
    )
    theta_star = float(curve.thetas[idx])

    op = confusion_at_threshold(s, y, theta_star)
    ece, reliability = expected_calibration_error(s, y, n_bins=knobs.ece_bins)

    aid = None if attack_label_id is None else np.asarray(attack_label_id).reshape(-1)
    tt_miss, tt_event = _targeted_tail_miss(s, y, aid, theta_star)

    return Calibration(
        ablation=ablation,
        objective=knobs.objective,
        theta_trust=theta_star,
        false_accept_rate=op["false_accept_rate"],
        false_reject_rate=op["false_reject_rate"],
        tpr=op["tpr"],
        fpr=op["fpr"],
        precision=op["precision"],
        recall=op["recall"],
        f1=op["f1"],
        youden_j=op["youden_j"],
        balanced_accuracy=op["balanced_accuracy"],
        accuracy=op["accuracy"],
        ece=ece,
        ece_bins=knobs.ece_bins,
        reliability=reliability,
        targeted_tail_miss_rate=tt_miss,
        targeted_tail_event_slots=tt_event,
        targeted_tail_predicate_k=knobs.targeted_tail_predicate_k,
        constraint_unmet=constraint_unmet,
        oracle_mediated=oracle_mediated,
        n_slots=int(s.shape[0]),
        n_positive=int(np.count_nonzero(y == 1)),
        n_negative=int(np.count_nonzero(y == 0)),
        curve=curve,
        metric_precision=knobs.metric_precision,
    )


# ---------------------------------------------------------------------------
# Checkpoint wrapper (lazy torch)
# ---------------------------------------------------------------------------


def calibrate_checkpoint(
    checkpoint_path: Path | str,
    calibration_bundle: Any,
    *,
    cfg: Any = None,
    ablation: str | None = None,
    attack_label_id: Any = None,
    output_dir: Path | str | None = None,
    save: bool = True,
) -> Calibration:
    """Score a trained checkpoint on a bundle and freeze its operating point.

    Loads the ``state_dict`` + training provenance written by
    :func:`verifier.train.train_verifier`, rebuilds the MoE from the recorded
    model config, scores ``calibration_bundle`` through the ablation's stream
    mask, and calibrates. The verifier is **frozen** (eval mode, no grad).

    Torch is imported here, lazily, so the pure core above stays torch-free.

    Parameters
    ----------
    checkpoint_path
        A ``results/checkpoints/verifier/<ablation>/<stem>.pt`` file.
    calibration_bundle
        A :class:`dataset.wheatley_csi.loaders.FeatureBundle` -- the held-out
        calibration fold. Dependency-injected so a unit test can pass a
        synthetic / vignette bundle without the LFS archive.
    cfg
        Optional calibration config. When ``None``, the knobs are read from
        the checkpoint provenance if present, else the calibrator defaults.
    ablation
        Optional override; defaults to the checkpoint provenance ablation.
    attack_label_id
        Optional per-slot attack ids. Defaults to
        ``calibration_bundle.attack_label_id`` when the bundle carries it.
    output_dir
        Where to write ``<stem>.calibration.json`` (defaults next to the
        checkpoint). Only used when ``save`` is ``True``.
    save
        When ``False``, calibrate in memory and skip the disk write.

    Returns
    -------
    Calibration
    """
    import torch

    from verifier.models import VerifierConfig, ZTCSIVerifier

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise CalibrationError(f"checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or "state_dict" not in payload:
        raise CalibrationError(
            f"{ckpt_path}: expected a dict with a 'state_dict' key (train_verifier output)"
        )
    provenance = payload.get("provenance", {}) or {}
    model_cfg_dict = provenance.get("config", {}).get("model", {})
    resolved_ablation = ablation or provenance.get("ablation") or "unknown"

    model = ZTCSIVerifier(VerifierConfig(**model_cfg_dict) if model_cfg_dict else VerifierConfig())
    model.load_state_dict(payload["state_dict"])
    model.eval()

    stream_mask = model.stream_mask_for(resolved_ablation)
    oracle_mediated = bool(model.oracle_mediated(stream_mask))

    # Reuse the trainer's scorer so the forward-pass contract is single-sourced.
    from verifier.train import score_bundle

    scores = score_bundle(model, calibration_bundle, stream_mask=stream_mask)
    labels = np.asarray(calibration_bundle.y).reshape(-1)

    if attack_label_id is None:
        attack_label_id = getattr(calibration_bundle, "attack_label_id", None)

    calib_cfg = cfg if cfg is not None else provenance.get("config", {}).get("calibration", {})

    calibration = calibrate_threshold(
        scores,
        labels,
        calib_cfg,
        attack_label_id=attack_label_id,
        ablation=resolved_ablation,
        oracle_mediated=oracle_mediated,
    )

    if save:
        out_dir = Path(output_dir) if output_dir is not None else ckpt_path.parent
        out_path = out_dir / f"{ckpt_path.stem}.calibration.json"
        calibration.freeze(out_path)

    return calibration
