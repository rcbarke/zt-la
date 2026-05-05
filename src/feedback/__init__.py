"""Stage 2 -- Reported state ``x_hat_t`` (Sec. II, III.A).

Honest CQI / RI / PMI / LI construction from CSI-RS measurements,
plus PUCCH/PUSCH UCI packing helpers.

Phase 2 Sprint 3 lands the honest CSI reporter -- the boundary
where ``x_t`` (channel-grounded state) becomes ``x_hat_t``
(reported state) via measurement noise plus 4-bit CQI quantization
plus a Shannon-bound inverse-of-spectral-efficiency reconstruction.
The output is a :class:`~feedback.csi_report.CSIReport` dataclass
that the Sprint 4 attack injectors perturb and the Sprint 2
link-adaptation adapters consume.

Sub-modules
-----------
* :mod:`feedback.csi_report`     -- :class:`HonestCSIReport`,
  :class:`CSIReport`, and the four-step UE pipeline.
* :mod:`feedback.sinr_estimator` -- gNB-side CQI -> SINR inverse,
  plus the canonical 3GPP TS 38.214 CQI tables (5.2.2.1-1, -2, -3).
* :mod:`feedback.uci_format`     -- Phase 9 stub for the
  PUCCH/PUSCH bit-level UCI format. Empty by design until the
  online SRK runner needs it.
"""

from __future__ import annotations

from feedback.csi_report import (
    CQI_OUT_OF_RANGE,
    CSIReport,
    HonestCSIReport,
    HonestCSIReportConfig,
    effective_sinr_average_db,
    quantize_sinr_db_to_cqi,
)
from feedback.sinr_estimator import (
    CQI_TABLES,
    DEFAULT_CQI_TABLE,
    CQIEntry,
    cqi_to_sinr_db,
    cqi_to_spectral_efficiency,
    get_cqi_table,
    shannon_sinr_db_for_efficiency,
    sinr_db_thresholds_for_table,
)

__all__ = [
    "CQI_OUT_OF_RANGE",
    "CQI_TABLES",
    "DEFAULT_CQI_TABLE",
    "CQIEntry",
    "CSIReport",
    "HonestCSIReport",
    "HonestCSIReportConfig",
    "cqi_to_sinr_db",
    "cqi_to_spectral_efficiency",
    "effective_sinr_average_db",
    "get_cqi_table",
    "quantize_sinr_db_to_cqi",
    "shannon_sinr_db_for_efficiency",
    "sinr_db_thresholds_for_table",
]
