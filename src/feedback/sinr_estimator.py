"""gNB-side CQI -> SINR estimator (Phase 2 Sprint 3).

This module owns two things:

1. The canonical 4-bit CQI tables from 3GPP TS 38.214 Section 5.2.2.1.
   Closing the Loop's Phase 2 default is **Table 5.2.2.1-2** (256-QAM,
   16 entries indexed 0..15). The other two tables -- 5.2.2.1-1 (64-QAM)
   and 5.2.2.1-3 (low-rate, used for URLLC profile sweeps in Phase 3+)
   are also exposed as opt-ins.

2. The gNB-side inverse mapping: given a reported CQI, return the
   continuous SINR estimate the scheduler should consume. This is the
   "what the gNB scheduler sees" wrapper that the harness's OLLA /
   SALAD adapters receive *after* an attack has (potentially) perturbed
   the reported CQI.

The UE-side counterpart -- quantizing a true effective SINR to a CQI
plus measurement noise -- lives in :mod:`feedback.csi_report`. The two
modules are deliberately separated so attack operators in Sprint 4 can
target either side cleanly:

* Tampering with the **reported CQI** (UE-side adversary) means the
  attacker hands the gNB a different ``cqi`` integer; the gNB's
  inverse mapping in this module then yields a different SINR even
  though the channel is unchanged.
* Tampering with the **reported SINR directly** (more abstract; useful
  for ablations) means the attacker bypasses the CQI quantization
  step and writes a chosen ``sinr_reconstructed_db`` into the report.

References
----------
* 3GPP TS 38.214 v18.4.0 Section 5.2.2.1 -- "Channel Quality Indicator
  (CQI)". The (modulation, target code rate, efficiency) tuples
  reproduced here are taken verbatim from Tables 5.2.2.1-1, -2, and -3
  of that release.
* Closing the Loop architecture.md Section 8: Stage 2 ``x_hat_t`` is
  built by ``src/feedback/``, with the gNB-side inverse used by the
  scheduler and the verifier alike.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "CQI_TABLES",
    "CQI_TABLE_5_2_2_1_1",
    "CQI_TABLE_5_2_2_1_2",
    "CQI_TABLE_5_2_2_1_3",
    "DEFAULT_CQI_TABLE",
    "CQIEntry",
    "cqi_to_sinr_db",
    "cqi_to_spectral_efficiency",
    "get_cqi_table",
    "shannon_sinr_db_for_efficiency",
    "sinr_db_thresholds_for_table",
]

#: Default CQI-table identifier across the project. Matches the paper's
#: PDSCH downlink target (256-QAM extended) and pairs with MCS table 1
#: (TS 38.214 Table 5.1.3.1-2) used in the Sprint 2 link-adaptation
#: adapters.
DEFAULT_CQI_TABLE: str = "5.2.2.1-2"


@dataclass(frozen=True)
class CQIEntry:
    """One row of a 3GPP TS 38.214 4-bit CQI table.

    The fields follow the column order used in the standard:

    * ``cqi`` -- CQI index, ``0..15``. ``0`` is the "out-of-range"
      sentinel meaning "channel cannot support any of the listed
      (modulation, code rate) combinations at the BLER target."
      ``1..15`` correspond to the 15 usable rows.
    * ``modulation`` -- string label for the modulation order. One of
      ``"QPSK"``, ``"16QAM"``, ``"64QAM"``, ``"256QAM"``. ``""`` for
      the CQI=0 row.
    * ``code_rate_x1024`` -- target code rate scaled by 1024, exactly
      as the standard tables print it. ``0`` for the CQI=0 row.
    * ``spectral_efficiency`` -- bits per RE that this (modulation,
      rate) combination achieves. ``0.0`` for the CQI=0 row. The
      spectral efficiency at the BLER target is what 3GPP rounds to
      four decimal places in the standard table.
    """

    cqi: int
    modulation: str
    code_rate_x1024: int
    spectral_efficiency: float


# ---------------------------------------------------------------------------
# Canonical CQI tables from 3GPP TS 38.214 v18.4.0
# ---------------------------------------------------------------------------
#
# Three 4-bit CQI tables are defined in TS 38.214 Section 5.2.2.1:
#
# * Table 5.2.2.1-1 -- "CQI Table 1": up to 64-QAM, the original 5G NR
#   release-15 table. Used when ``cqi-Table = 'table1'`` is configured
#   in the CSI-ReportConfig IE.
# * Table 5.2.2.1-2 -- "CQI Table 2": up to 256-QAM, the standard
#   sub-6 GHz / FR1 PDSCH choice for high-SNR users. **Closing the
#   Loop's default**, paired with MCS table 1 in the link-adaptation
#   adapters.
# * Table 5.2.2.1-3 -- "CQI Table 3": low-rate, designed for URLLC
#   profiles where the link operates at lower BLER targets. Useful as
#   a sweep dimension when Phase 4's targeted-tail attacks specifically
#   probe URLLC tail risk.
#
# We reproduce the tables verbatim. Spectral-efficiency values are
# kept at four decimal places (the standard's printed precision) to
# allow round-trip parity tests in test_csi_report.py without
# rounding ambiguity.

CQI_TABLE_5_2_2_1_1: tuple[CQIEntry, ...] = (
    CQIEntry(0, "", 0, 0.0),
    CQIEntry(1, "QPSK", 78, 0.1523),
    CQIEntry(2, "QPSK", 120, 0.2344),
    CQIEntry(3, "QPSK", 193, 0.3770),
    CQIEntry(4, "QPSK", 308, 0.6016),
    CQIEntry(5, "QPSK", 449, 0.8770),
    CQIEntry(6, "QPSK", 602, 1.1758),
    CQIEntry(7, "16QAM", 378, 1.4766),
    CQIEntry(8, "16QAM", 490, 1.9141),
    CQIEntry(9, "16QAM", 616, 2.4063),
    CQIEntry(10, "64QAM", 466, 2.7305),
    CQIEntry(11, "64QAM", 567, 3.3223),
    CQIEntry(12, "64QAM", 666, 3.9023),
    CQIEntry(13, "64QAM", 772, 4.5234),
    CQIEntry(14, "64QAM", 873, 5.1152),
    CQIEntry(15, "64QAM", 948, 5.5547),
)


CQI_TABLE_5_2_2_1_2: tuple[CQIEntry, ...] = (
    CQIEntry(0, "", 0, 0.0),
    CQIEntry(1, "QPSK", 78, 0.1523),
    CQIEntry(2, "QPSK", 193, 0.3770),
    CQIEntry(3, "QPSK", 449, 0.8770),
    CQIEntry(4, "16QAM", 378, 1.4766),
    CQIEntry(5, "16QAM", 490, 1.9141),
    CQIEntry(6, "16QAM", 616, 2.4063),
    CQIEntry(7, "64QAM", 466, 2.7305),
    CQIEntry(8, "64QAM", 567, 3.3223),
    CQIEntry(9, "64QAM", 666, 3.9023),
    CQIEntry(10, "64QAM", 772, 4.5234),
    CQIEntry(11, "64QAM", 873, 5.1152),
    CQIEntry(12, "256QAM", 711, 5.5547),
    CQIEntry(13, "256QAM", 797, 6.2266),
    CQIEntry(14, "256QAM", 885, 6.9141),
    CQIEntry(15, "256QAM", 948, 7.4063),
)


CQI_TABLE_5_2_2_1_3: tuple[CQIEntry, ...] = (
    CQIEntry(0, "", 0, 0.0),
    CQIEntry(1, "QPSK", 30, 0.0586),
    CQIEntry(2, "QPSK", 50, 0.0977),
    CQIEntry(3, "QPSK", 78, 0.1523),
    CQIEntry(4, "QPSK", 120, 0.2344),
    CQIEntry(5, "QPSK", 193, 0.3770),
    CQIEntry(6, "QPSK", 308, 0.6016),
    CQIEntry(7, "QPSK", 449, 0.8770),
    CQIEntry(8, "QPSK", 602, 1.1758),
    CQIEntry(9, "16QAM", 378, 1.4766),
    CQIEntry(10, "16QAM", 490, 1.9141),
    CQIEntry(11, "16QAM", 616, 2.4063),
    CQIEntry(12, "64QAM", 466, 2.7305),
    CQIEntry(13, "64QAM", 567, 3.3223),
    CQIEntry(14, "64QAM", 666, 3.9023),
    CQIEntry(15, "64QAM", 772, 4.5234),
)


#: Lookup map from spec table identifier to the entries tuple. Centralized
#: so call sites can pass strings ("5.2.2.1-2") and have one place to
#: add new tables in the future.
CQI_TABLES: dict[str, tuple[CQIEntry, ...]] = {
    "5.2.2.1-1": CQI_TABLE_5_2_2_1_1,
    "5.2.2.1-2": CQI_TABLE_5_2_2_1_2,
    "5.2.2.1-3": CQI_TABLE_5_2_2_1_3,
}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def get_cqi_table(cqi_table: str = DEFAULT_CQI_TABLE) -> tuple[CQIEntry, ...]:
    """Return the entries tuple for a named CQI table.

    Parameters
    ----------
    cqi_table
        One of the keys in :data:`CQI_TABLES`. Defaults to
        :data:`DEFAULT_CQI_TABLE` (TS 38.214 Table 5.2.2.1-2).

    Raises
    ------
    KeyError
        If ``cqi_table`` is not a recognized identifier. The error
        lists the available identifiers so a typo surfaces clearly.
    """
    if cqi_table not in CQI_TABLES:
        available = sorted(CQI_TABLES.keys())
        raise KeyError(
            f"Unknown CQI table identifier {cqi_table!r}. Available: "
            f"{available}. Add a new entry to feedback.sinr_estimator."
            "CQI_TABLES if you need a custom table."
        )
    return CQI_TABLES[cqi_table]


def cqi_to_spectral_efficiency(
    cqi: int,
    *,
    cqi_table: str = DEFAULT_CQI_TABLE,
) -> float:
    """Look up spectral efficiency (bits/RE) for a given CQI.

    Parameters
    ----------
    cqi
        CQI index in ``0..15``.
    cqi_table
        Spec-table identifier. See :data:`CQI_TABLES`.

    Returns
    -------
    float
        The ``spectral_efficiency`` field of the matching
        :class:`CQIEntry`. For ``cqi == 0`` the standard returns
        ``0.0`` (no usable rate); we surface that verbatim.
    """
    if not 0 <= cqi <= 15:
        raise ValueError(f"cqi must be in 0..15, got {cqi}")
    return get_cqi_table(cqi_table)[cqi].spectral_efficiency


def shannon_sinr_db_for_efficiency(
    spectral_efficiency: float,
    *,
    floor_db: float = -30.0,
) -> float:
    """Inverse of Shannon's capacity bound: efficiency -> SINR (dB).

    From ``C = log2(1 + SNR)`` we have ``SNR_lin = 2^C - 1``, so
    ``SNR_dB = 10 * log10(2^C - 1)``. For ``C == 0`` the linear SNR
    is exactly 0, which would give ``-inf`` in dB; we clamp to
    ``floor_db`` so callers (especially OLLA, which treats non-
    positive linear SINR as a "missing" sentinel) get a
    well-conditioned numeric value.

    Why Shannon and not BLER-curve inversion?
    ----------------------------------------
    The 3GPP CQI is operationally defined as "the highest CQI such
    that BLER <= 0.1 at the corresponding (modulation, rate, TBS)",
    so a perfectly faithful inverse would walk the precomputed BLER
    tables. Shannon is what the Closing the Loop spec asks for at
    this layer because:

    1. It is deterministic and table-free, so the trace recorder can
       reproduce the inverse without depending on the PHY abstraction
       configuration.
    2. The verifier in Phase 5 only needs a *consistent* inverse
       that agrees between the UE-side quantizer and the gNB-side
       estimator. Both use this function, so consistency holds even
       if the absolute SINR offset versus a real BLER curve is off
       by a few dB.

    Parameters
    ----------
    spectral_efficiency
        Bits per RE. Non-negative; ``0.0`` is a valid input that
        triggers the floor.
    floor_db
        Lower clamp applied when ``spectral_efficiency == 0`` (or
        is so close to zero that the linear SINR underflows). The
        default ``-30 dB`` is a "channel unusable" floor.

    Returns
    -------
    float
        SINR threshold in dB.
    """
    if spectral_efficiency < 0:
        raise ValueError(f"spectral_efficiency must be non-negative, got {spectral_efficiency}")
    sinr_lin = math.pow(2.0, spectral_efficiency) - 1.0
    if sinr_lin <= 0:
        return float(floor_db)
    return 10.0 * math.log10(sinr_lin)


def cqi_to_sinr_db(
    cqi: int,
    *,
    cqi_table: str = DEFAULT_CQI_TABLE,
    cqi_zero_sinr_floor_db: float = -30.0,
) -> float:
    """gNB-side inverse: estimated SINR (dB) for a reported CQI.

    Composition of :func:`cqi_to_spectral_efficiency` and
    :func:`shannon_sinr_db_for_efficiency`. This is the
    "what the gNB scheduler sees" function called by the harness
    after attack injection: the attacker hands the gNB a CQI
    integer, and the gNB inverts to a continuous SINR which then
    flows into OLLA / SALAD via the Sprint 2 adapters.

    Parameters
    ----------
    cqi
        CQI index in ``0..15``.
    cqi_table
        Spec-table identifier. Defaults to
        :data:`DEFAULT_CQI_TABLE`.
    cqi_zero_sinr_floor_db
        Floor applied when ``cqi == 0`` (no usable rate). Default
        ``-30 dB``. Surfaced as a parameter because Phase 5+ may
        want to study verifier behavior under different "channel
        unusable" reporting conventions.

    Returns
    -------
    float
        Estimated SINR in dB.
    """
    se = cqi_to_spectral_efficiency(cqi, cqi_table=cqi_table)
    return shannon_sinr_db_for_efficiency(se, floor_db=cqi_zero_sinr_floor_db)


def sinr_db_thresholds_for_table(
    cqi_table: str = DEFAULT_CQI_TABLE,
    *,
    cqi_zero_sinr_floor_db: float = -30.0,
) -> tuple[float, ...]:
    """Return the SINR thresholds (dB) for every CQI in a table.

    Output is a 16-tuple indexed by CQI ``0..15``. Used by
    :class:`feedback.csi_report.HonestCSIReport` to drive
    quantization without re-deriving thresholds on each call.
    """
    table = get_cqi_table(cqi_table)
    return tuple(
        shannon_sinr_db_for_efficiency(entry.spectral_efficiency, floor_db=cqi_zero_sinr_floor_db)
        for entry in table
    )
