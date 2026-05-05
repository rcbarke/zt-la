"""PUCCH/PUSCH UCI packing helpers (Phase 9 stub).

Phase 2's offline harness consumes :class:`~feedback.csi_report.CSIReport`
dataclasses directly without serializing them to / from the actual
3GPP NR Uplink Control Information (UCI) bit fields. The MAC-layer
injection seam in Sprint 5 takes the same dataclass.

Phase 9 (online SRK / OAI) needs to round-trip through real UCI bit
strings to interoperate with the OpenAirInterface PUCCH/PUSCH paths
and to study PUCCH-path attack injection (the harder injection
surface that Sprint 5's MAC injection avoids -- see paper Sec. V).
At that point this module will gain:

* CQI packing per 3GPP TS 38.212 Section 6.3.1 (UCI types and
  formats).
* RI / PMI / LI subfield encoders.
* PUCCH Format-2 / Format-3 / Format-4 framing helpers.
* PUSCH-piggyback UCI multiplexing.

For now the module is intentionally empty so Phase 2 callers do not
take an accidental dependency on the deferred bit-level format.
"""

from __future__ import annotations

__all__: tuple[str, ...] = ()
