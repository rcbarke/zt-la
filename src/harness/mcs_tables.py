"""5G NR PDSCH MCS table lookups (Phase 2 Sprint 5).

Embeds 3GPP TS 38.214 v18.4.0 MCS tables for PDSCH, used by the
offline harness to compute the ``code_rate`` field of every
:class:`harness.schema.WheatleyCSIRecord`. The harness needs a
deterministic MCS-to-code-rate mapping that does **not** depend on
Sionna being importable, because (a) the smoke test runs OLLA/SALAD
behind ``pytest.importorskip`` but the schema/metrics path must work
on hosts without torch, and (b) the RUE family in
``docs/metrics.md`` Eq. 5 is parameterized in terms of
``R_code(u_t)``, the explicit MCS-indexed code rate, not a derived
spectral-efficiency proxy.

Currently shipped
-----------------
* :data:`MCS_TABLE_5_1_3_1_2` -- PDSCH MCS index table 2 (256-QAM
  enabled). This is the table behind Sionna SYS's
  ``mcs_table_index=1`` argument and the table the paper's link-
  adaptation baselines target. Indices 0-27 are usable; 28-31 are
  "reserved" (carrying only modulation order in the standard) and
  return ``None`` from :func:`mcs_to_code_rate`.

References
----------
* 3GPP TS 38.214 v18.4.0 Section 5.1.3.1 -- "Modulation order, target
  code rate and transport block size determination".
* Boccuzzi 2025 example uses MCS=27 / CQI=15 with ``code_rate =
  948/1024 = 0.9258``, which is the regression value driving the
  ``approximately 0.47`` RUE baseline asserted in
  ``tests/integration/test_offline_runner.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MCS_TABLE_5_1_3_1_2",
    "MCSEntry",
    "mcs_to_code_rate",
    "mcs_to_modulation_order",
    "mcs_to_spectral_efficiency",
]


@dataclass(frozen=True)
class MCSEntry:
    """One row of a 3GPP TS 38.214 MCS table.

    Attributes
    ----------
    mcs
        MCS index (``0..31``).
    modulation_order
        Bits per modulation symbol (``2`` for QPSK, ``4`` for 16QAM,
        ``6`` for 64QAM, ``8`` for 256QAM, ``0`` for reserved rows).
    code_rate_x1024
        Target code rate scaled by 1024, exactly as the standard
        prints it. Stored as ``float`` because two entries (MCS=20
        and MCS=26) are half-integer (``682.5`` and ``916.5``
        respectively).
    spectral_efficiency
        Bits per RE achieved at the BLER target. Equal to
        ``modulation_order * code_rate_x1024 / 1024`` with the
        standard's printed precision.
    reserved
        ``True`` for table rows that carry only a modulation order
        in the standard (no usable code rate / spectral efficiency).
    """

    mcs: int
    modulation_order: int
    code_rate_x1024: float
    spectral_efficiency: float
    reserved: bool = False


# ---------------------------------------------------------------------------
# 3GPP TS 38.214 v18.4.0 Table 5.1.3.1-2 - MCS Index Table 2 for PDSCH
# ---------------------------------------------------------------------------
#
# Reproduced verbatim from the standard. Spectral-efficiency values
# are kept at four decimal places (the standard's printed precision)
# to allow round-trip parity tests without rounding ambiguity.
#
# Indices 28-31 carry "reserved" rows that exist only to encode the
# modulation order without a usable code rate; we mark them with
# ``reserved=True`` and set ``code_rate_x1024`` / ``spectral_efficiency``
# to zero.

MCS_TABLE_5_1_3_1_2: tuple[MCSEntry, ...] = (
    MCSEntry(0, 2, 120.0, 0.2344),
    MCSEntry(1, 2, 193.0, 0.3770),
    MCSEntry(2, 2, 308.0, 0.6016),
    MCSEntry(3, 2, 449.0, 0.8770),
    MCSEntry(4, 2, 602.0, 1.1758),
    MCSEntry(5, 4, 378.0, 1.4766),
    MCSEntry(6, 4, 434.0, 1.6953),
    MCSEntry(7, 4, 490.0, 1.9141),
    MCSEntry(8, 4, 553.0, 2.1602),
    MCSEntry(9, 4, 616.0, 2.4063),
    MCSEntry(10, 4, 658.0, 2.5703),
    MCSEntry(11, 6, 466.0, 2.7305),
    MCSEntry(12, 6, 517.0, 3.0293),
    MCSEntry(13, 6, 567.0, 3.3223),
    MCSEntry(14, 6, 616.0, 3.6094),
    MCSEntry(15, 6, 666.0, 3.9023),
    MCSEntry(16, 6, 719.0, 4.2129),
    MCSEntry(17, 6, 772.0, 4.5234),
    MCSEntry(18, 6, 822.0, 4.8164),
    MCSEntry(19, 6, 873.0, 5.1152),
    MCSEntry(20, 8, 682.5, 5.3320),
    MCSEntry(21, 8, 711.0, 5.5547),
    MCSEntry(22, 8, 754.0, 5.8906),
    MCSEntry(23, 8, 797.0, 6.2266),
    MCSEntry(24, 8, 841.0, 6.5703),
    MCSEntry(25, 8, 885.0, 6.9141),
    MCSEntry(26, 8, 916.5, 7.1602),
    MCSEntry(27, 8, 948.0, 7.4063),
    MCSEntry(28, 2, 0.0, 0.0, reserved=True),
    MCSEntry(29, 4, 0.0, 0.0, reserved=True),
    MCSEntry(30, 6, 0.0, 0.0, reserved=True),
    MCSEntry(31, 8, 0.0, 0.0, reserved=True),
)


# ---------------------------------------------------------------------------
# Public lookups
# ---------------------------------------------------------------------------


def _resolve_table(mcs_table_index: int) -> tuple[MCSEntry, ...]:
    """Map Sionna's ``mcs_table_index`` to one of our embedded tables.

    Sprint 5 ships only Table 5.1.3.1-2 (``mcs_table_index=1``).
    Other tables raise so callers get an actionable error instead of
    a silently wrong code-rate value.
    """
    if int(mcs_table_index) == 1:
        return MCS_TABLE_5_1_3_1_2
    raise NotImplementedError(
        f"mcs_table_index={mcs_table_index} is not embedded in "
        f"harness.mcs_tables yet. Sprint 5 ships only "
        f"5.1.3.1-2 (mcs_table_index=1). Add the table here when "
        f"a future sprint needs it."
    )


def mcs_to_code_rate(mcs: int, *, mcs_table_index: int = 1) -> float:
    """Map an MCS index to its target code rate (linear, not x1024).

    Returns ``0.0`` for reserved rows (``mcs in {28, 29, 30, 31}``).
    Callers that want to exclude reserved rows from RUE accounting
    should clip MCS into ``[0, 27]`` before passing it here, or
    detect ``code_rate == 0`` downstream.

    Parameters
    ----------
    mcs
        MCS index, ``0..31``.
    mcs_table_index
        TS 38.214 MCS table identifier. Default ``1``.

    Returns
    -------
    float
        Code rate in ``[0, 1]``. ``0`` for reserved rows.
    """
    if not 0 <= int(mcs) <= 31:
        raise ValueError(f"mcs must be in 0..31, got {mcs}")
    table = _resolve_table(mcs_table_index)
    return float(table[int(mcs)].code_rate_x1024) / 1024.0


def mcs_to_modulation_order(mcs: int, *, mcs_table_index: int = 1) -> int:
    """Map an MCS index to its modulation order (bits/symbol)."""
    if not 0 <= int(mcs) <= 31:
        raise ValueError(f"mcs must be in 0..31, got {mcs}")
    table = _resolve_table(mcs_table_index)
    return int(table[int(mcs)].modulation_order)


def mcs_to_spectral_efficiency(mcs: int, *, mcs_table_index: int = 1) -> float:
    """Map an MCS index to its spectral efficiency (bits/RE).

    Returns ``0.0`` for reserved rows. The value matches the
    standard's printed precision (4 decimal places).
    """
    if not 0 <= int(mcs) <= 31:
        raise ValueError(f"mcs must be in 0..31, got {mcs}")
    table = _resolve_table(mcs_table_index)
    return float(table[int(mcs)].spectral_efficiency)
