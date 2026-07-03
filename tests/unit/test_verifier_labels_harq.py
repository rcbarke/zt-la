"""Sprint 6.3 -- authority-gating label union tests (torch-free).

The binary label must be ``is_attacked OR harq_tampered``: HARQ tampering
is a CSI-side no-op (``is_attacked`` never fires), so labeling from
``is_attacked`` alone silently drops the manuscript's displaced feedback
surface. These tests pin the union, the graceful fallback when the
``harq_tampered`` column is absent (vignette previews), and the shape
fail-loud.
"""

from __future__ import annotations

import numpy as np
import pytest

from verifier.features import (
    FeatureExtractionError,
    build_verifier_features,
)

_N = 40


def _base_record(n: int = _N) -> dict[str, np.ndarray]:
    """A benign schema-1.4 preview-column record (mirrors
    ``tests/unit/test_verifier_features.py::_honest_record``)."""
    rng = np.random.default_rng(0)
    sinr_true = 8.0 + 0.05 * np.arange(n) + rng.normal(0.0, 0.2, n)
    return {
        "sinr_true_db": sinr_true.astype(np.float64),
        "sinr_reconstructed_db_attacked": sinr_true.astype(np.float64),
        "cqi_attacked": np.full(n, 9, dtype=np.int64),
        "ri_attacked": np.ones(n, dtype=np.int64),
        "pmi_attacked": np.zeros(n, dtype=np.int64),
        "scheduled_rank": np.ones(n, dtype=np.int64),
        "n_useful_layers": np.ones(n, dtype=np.int64),
        "precoder_mismatch_db": np.zeros(n, dtype=np.float64),
        "per_layer_sinr_db_str": np.array(["0.0"] * n, dtype=object),
        "harq_feedback": np.ones(n, dtype=np.int64),
        "bler_predicted": np.full(n, 0.08, dtype=np.float64),
        "olla_offset_db": np.zeros(n, dtype=np.float64),
        "salad_sinr_estimate_db": sinr_true.astype(np.float64),
        "is_attacked": np.zeros(n, dtype=np.int64),
        "attack_label_id": np.zeros(n, dtype=np.int64),
    }


class TestHarqLabelUnion:
    def test_union_promotes_harq_tampered_slots(self) -> None:
        rec = _base_record()
        tampered = np.zeros(_N, dtype=bool)
        tampered[::5] = True
        rec["harq_tampered"] = tampered
        fv = build_verifier_features(rec)
        assert fv.labels.sum() == int(tampered.sum())
        np.testing.assert_array_equal(fv.labels.astype(bool), tampered)
        assert "labels_harq_tampered" not in fv.degraded_features

    def test_union_is_or_not_overwrite(self) -> None:
        rec = _base_record()
        rec["is_attacked"] = np.ones(_N, dtype=np.int64)
        rec["harq_tampered"] = np.zeros(_N, dtype=bool)
        fv = build_verifier_features(rec)
        # Report-perturbed slots stay positive even when HARQ is clean.
        assert fv.labels.sum() == _N

    def test_all_false_stays_benign(self) -> None:
        rec = _base_record()
        rec["harq_tampered"] = np.zeros(_N, dtype=bool)
        fv = build_verifier_features(rec)
        assert fv.labels.sum() == 0

    def test_absent_column_falls_back_with_degraded_flag(self) -> None:
        rec = _base_record()
        assert "harq_tampered" not in rec
        fv = build_verifier_features(rec)
        assert fv.labels.sum() == 0
        assert "labels_harq_tampered" in fv.degraded_features

    def test_shape_mismatch_fails_loud(self) -> None:
        rec = _base_record()
        rec["harq_tampered"] = np.zeros(_N - 3, dtype=bool)
        with pytest.raises(FeatureExtractionError):
            build_verifier_features(rec)

    def test_labels_remain_int64(self) -> None:
        rec = _base_record()
        rec["harq_tampered"] = np.ones(_N, dtype=bool)
        fv = build_verifier_features(rec)
        assert fv.labels.dtype == np.int64
