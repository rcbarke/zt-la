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

from verifier.ablations import (
    ABLATION_ALIASES,
    ABLATION_NAMES,
    FEATURE_ABLATIONS,
    STREAM_ORDER,
    ablation_provenance,
    active_streams,
    apply_feature_mask,
    feature_mask,
    is_oracle_mediated,
    resolve_ablation,
    stream_active_mask,
)
from verifier.features import (
    DEFAULT_WINDOW,
    FEATURE_NAMES,
    FEATURE_STREAMS,
    HARQ_HISTORY_REPLACED_FEATURES,
    HARQ_HISTORY_SERIES,
    HARQ_HISTORY_WINDOWS,
    ORACLE_MEDIATED_STREAMS,
    RUE_FEATURE_NAMES,
    FeatureExtractionError,
    FeatureVector,
    build_verifier_features,
    feature_names_for,
    feature_streams_for,
    harq_history_feature_names,
)
from verifier.gnb_evidence import (
    EVIDENCE_SOURCE,
    GNB_EVIDENCE_KEYS,
    GnbEvidenceError,
    gnb_evidence_features,
    parse_per_layer_sinr,
)

__all__ = [
    "ABLATION_ALIASES",
    "ABLATION_NAMES",
    "DEFAULT_WINDOW",
    "EVIDENCE_SOURCE",
    "FEATURE_ABLATIONS",
    "FEATURE_NAMES",
    "FEATURE_STREAMS",
    "GNB_EVIDENCE_KEYS",
    "HARQ_HISTORY_REPLACED_FEATURES",
    "HARQ_HISTORY_SERIES",
    "HARQ_HISTORY_WINDOWS",
    "ORACLE_MEDIATED_STREAMS",
    "RUE_FEATURE_NAMES",
    "STREAM_ORDER",
    "FeatureExtractionError",
    "FeatureVector",
    "GnbEvidenceError",
    "ablation_provenance",
    "active_streams",
    "apply_feature_mask",
    "build_verifier_features",
    "feature_mask",
    "feature_names_for",
    "feature_streams_for",
    "gnb_evidence_features",
    "harq_history_feature_names",
    "is_oracle_mediated",
    "parse_per_layer_sinr",
    "resolve_ablation",
    "stream_active_mask",
]
