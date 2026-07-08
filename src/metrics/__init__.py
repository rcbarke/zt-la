"""Stage 7 -- Telemetry & KPIs (Sec. VI).

BLER / outage / deadline-miss accounting, MCS/rank stability,
windowed RUE family from Eqs. 5-7, detection metrics (FA/FR, ROC,
PR, detection delay), and runtime / compute timing. Populated
incrementally alongside the stages it instruments.

Phase 2 Sprint 5 wires the four metric modules used by the offline
runner's smoke test:

* :mod:`metrics.bler_outage` -- empirical BLER, sliding-window BLER,
  worst-window BLER, BLER cliff events, outage probability.
* :mod:`metrics.stability`   -- MCS variance, MCS oscillation rate,
  rank oscillation rate, recovery time.
* :mod:`metrics.rue`         -- :class:`RUEParams`, ``rue_sched``,
  ``rue_good``, ``rue_waste``, ``delta_rue_good`` (Eqs. 5-7).
* :mod:`metrics.deadline`    -- mean deadline-miss rate, per-bin
  distribution, percentile reporting.

Phase 5 will add :mod:`metrics.detection` (verifier ROC/PR/calibration)
and Phase 7 will add :mod:`metrics.timing` (verifier+PPO inference
overhead).

Phase 4 Sprint 1 promotes the percentile bootstrap CI helper from
``scripts/infra/check_dataset.py`` into :mod:`metrics.paired_bootstrap`
so the same primitive can be reused across the Phase-4 attack-impact
result tables, the Phase-3 acceptance gates, and the paper figure
pipeline.
"""

from __future__ import annotations

from metrics.bler_outage import (
    bler_cliff_events,
    bler_target_deviation,
    empirical_bler,
    outage_probability,
    sliding_window_bler,
    worst_window_bler,
)
from metrics.deadline import (
    deadline_miss_distribution,
    deadline_miss_percentile,
    deadline_miss_rate,
)
from metrics.detection import (
    DetectionError,
    DetectionReport,
    MetricSample,
    RankMetric,
    ScalarCI,
    detection_delay_slots,
    evaluate_detection,
    expected_calibration_error,
    false_accept_rate,
    false_reject_rate,
    pr_auc,
    roc_auc,
    targeted_tail_miss_rate,
    undetected_episode_fraction,
)
from metrics.paired_bootstrap import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    BootstrapCI,
    paired_bootstrap_ci,
)
from metrics.rue import (
    RUEParams,
    RUEWindowResult,
    SchedulingWindow,
    compute_rue_window,
    delta_rue_good,
    rue_good,
    rue_sched,
    rue_waste,
)
from metrics.stability import (
    mcs_oscillation_rate,
    mcs_variance,
    rank_oscillation_rate,
    recovery_time_slots,
)
from metrics.timing import (
    STAGE_NAMES,
    TimingError,
    compute_envelope_disclaimers,
    feature_extraction_latency,
    per_slot_amortized_ns,
    policy_latency,
    summarize_latency,
    time_call,
    verifier_latency,
)

__all__ = [
    "DEFAULT_BOOTSTRAP_N",
    "DEFAULT_CI_LEVEL",
    "STAGE_NAMES",
    "BootstrapCI",
    "DetectionError",
    "DetectionReport",
    "MetricSample",
    "RUEParams",
    "RUEWindowResult",
    "RankMetric",
    "ScalarCI",
    "SchedulingWindow",
    "TimingError",
    "bler_cliff_events",
    "bler_target_deviation",
    "compute_envelope_disclaimers",
    "compute_rue_window",
    "deadline_miss_distribution",
    "deadline_miss_percentile",
    "deadline_miss_rate",
    "delta_rue_good",
    "detection_delay_slots",
    "empirical_bler",
    "evaluate_detection",
    "expected_calibration_error",
    "false_accept_rate",
    "false_reject_rate",
    "feature_extraction_latency",
    "mcs_oscillation_rate",
    "mcs_variance",
    "outage_probability",
    "paired_bootstrap_ci",
    "per_slot_amortized_ns",
    "policy_latency",
    "pr_auc",
    "rank_oscillation_rate",
    "recovery_time_slots",
    "roc_auc",
    "rue_good",
    "rue_sched",
    "rue_waste",
    "sliding_window_bler",
    "summarize_latency",
    "targeted_tail_miss_rate",
    "time_call",
    "undetected_episode_fraction",
    "verifier_latency",
    "worst_window_bler",
]
