"""Stage 5 -- ZT-LA intrusion detection (Sec. III).

Cross-layer feature extraction (reported-vs-inferred SINR residual, RI
plausibility, ACK/NACK surprise, OLLA/SALAD drift), gNB-evidence
features (oracle SINR reference / four-stage-scheduler truth / HARQ /
BLER history), the supervised Mixture-of-Experts anomaly detector,
calibration, and the feature-ablation grid (reported-only / HARQ-only /
channel-ref-only / four-stage-spatial-only / controller-state-only /
fused).

Import discipline
-----------------
``import verifier`` must stay torch-free / Sionna-free / gymnasium-free
(``OFFLINE_DEFENSE.md`` Sec. 0.5). Sprint 5.1 exports the pure feature
front end only; the torch-backed detector (:mod:`verifier.models`),
trainer, and calibration are imported lazily by their own drivers so
this package init loads on a CPU-only host.
"""

from __future__ import annotations

from verifier.features import (
    DEFAULT_WINDOW,
    FEATURE_NAMES,
    FEATURE_STREAMS,
    ORACLE_MEDIATED_STREAMS,
    RUE_FEATURE_NAMES,
    FeatureExtractionError,
    FeatureVector,
    build_verifier_features,
)
from verifier.gnb_evidence import (
    EVIDENCE_SOURCE,
    GNB_EVIDENCE_KEYS,
    GnbEvidenceError,
    gnb_evidence_features,
    parse_per_layer_sinr,
)

__all__ = [
    "DEFAULT_WINDOW",
    "EVIDENCE_SOURCE",
    "FEATURE_NAMES",
    "FEATURE_STREAMS",
    "GNB_EVIDENCE_KEYS",
    "ORACLE_MEDIATED_STREAMS",
    "RUE_FEATURE_NAMES",
    "FeatureExtractionError",
    "FeatureVector",
    "GnbEvidenceError",
    "build_verifier_features",
    "gnb_evidence_features",
    "parse_per_layer_sinr",
]
