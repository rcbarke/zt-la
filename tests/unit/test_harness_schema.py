"""Unit tests for the Sprint 5 harness schema and MCS table.

Covers:

* :class:`harness.schema.WheatleyCSIRecord` HDF5 round-trip.
* Field-level dtype invariants on the column form.
* Registry persistence + integer-key recovery.
* :mod:`harness.mcs_tables` LUT correctness against TS 38.214
  Table 5.1.3.1-2 spot-checks.

These tests do not depend on torch / Sionna / SALAD; they only need
``h5py`` and ``numpy`` (both of which are in ``requirements.txt``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from harness.mcs_tables import (
    MCS_TABLE_5_1_3_1_2,
    mcs_to_code_rate,
    mcs_to_modulation_order,
    mcs_to_spectral_efficiency,
)
from harness.schema import (
    ATTACK_LABEL_REGISTRY,
    BASELINE_REGISTRY,
    CHANNEL_REGISTRY,
    DTYPE_MAP,
    SCHEMA_VERSION,
    WheatleyCSIRecord,
    load_trace_hdf5,
    records_from_columns,
    records_to_columns,
    save_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_minimal_record(slot_idx: int) -> WheatleyCSIRecord:
    """Build a fully populated :class:`WheatleyCSIRecord` for tests.

    All fields take deterministic values that cover both branches of
    every boolean field across an 8-slot trace, so the HDF5 round
    trip exercises true/false alternations rather than a single
    constant.
    """
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=42,
        channel_id=int(slot_idx % 4),
        baseline_id=int(slot_idx % 2),
        attack_label_id=int(slot_idx % 5),
        is_attacked=bool(slot_idx % 2),
        sinr_true_db=float(10.0 + slot_idx * 0.25),
        sinr_measured_db_honest=float(10.0 + slot_idx * 0.25 + 0.1),
        cqi_honest=int(8 + slot_idx % 4),
        sinr_reconstructed_db_honest=float(9.5 + slot_idx * 0.25),
        spectral_efficiency_honest=float(2.4063 + slot_idx * 0.01),
        cqi_attacked=int(10 + slot_idx % 4),
        sinr_reconstructed_db_attacked=float(11.5 + slot_idx * 0.25),
        spectral_efficiency_attacked=float(3.5 + slot_idx * 0.01),
        harq_feedback=int((slot_idx % 3) - 1),  # -1, 0, 1 cycle
        bler_predicted=float(0.05 * (slot_idx + 1)),
        decoded=bool(slot_idx % 4 != 3),
        mcs=int(12 + slot_idx),
        rank=1,
        num_allocated_re=(3003 if slot_idx % 4 != 0 else 0),
        num_prb=(273 if slot_idx % 4 != 0 else 0),
        num_data_symbols=(11 if slot_idx % 4 != 0 else 0),
        code_rate=float(0.505 if slot_idx % 4 != 0 else 0.0),
        is_dl_slot=bool(slot_idx % 4 != 0),
        olla_offset_db=float(0.5 - slot_idx * 0.05),
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=bool(slot_idx % 5 == 0),
        urllc_deadline_met=bool(slot_idx % 5 == 0 and slot_idx % 4 != 3),
    )


# ---------------------------------------------------------------------------
# WheatleyCSIRecord -- round-trip and column conversion
# ---------------------------------------------------------------------------


class TestSchema:
    """Tests for :mod:`harness.schema`."""

    def test_records_to_columns_all_fields_present(self) -> None:
        """The pivot must produce a column for every field in
        :data:`DTYPE_MAP`.
        """
        records = [_make_minimal_record(t) for t in range(8)]
        columns = records_to_columns(records)
        assert set(columns.keys()) == set(DTYPE_MAP.keys())

    def test_records_to_columns_dtypes_match_map(self) -> None:
        """Each column's dtype must match :data:`DTYPE_MAP`."""
        records = [_make_minimal_record(t) for t in range(8)]
        columns = records_to_columns(records)
        for name, expected_dtype in DTYPE_MAP.items():
            assert columns[name].dtype == expected_dtype, (
                f"column '{name}' dtype mismatch: "
                f"got {columns[name].dtype}, expected {expected_dtype}"
            )

    def test_records_to_columns_lengths_consistent(self) -> None:
        """Every column must have the same length as the input list."""
        records = [_make_minimal_record(t) for t in range(8)]
        columns = records_to_columns(records)
        for name, arr in columns.items():
            assert arr.shape == (8,), f"column '{name}' has shape {arr.shape}"

    def test_records_to_columns_empty_input(self) -> None:
        """Empty record list returns a dict of empty (but typed)
        arrays so downstream metric code can index without a None
        check.
        """
        columns = records_to_columns([])
        for name, arr in columns.items():
            assert arr.shape == (0,)
            assert arr.dtype == DTYPE_MAP[name]

    def test_records_from_columns_round_trips(self) -> None:
        """:func:`records_from_columns` must invert
        :func:`records_to_columns` exactly.
        """
        original = [_make_minimal_record(t) for t in range(8)]
        columns = records_to_columns(original)
        restored = records_from_columns(columns)
        assert original == restored

    def test_hdf5_round_trip_lossless(self, tmp_path: Path) -> None:
        """Save -> load must produce equal records and recover the
        registries with **integer** keys (the writer stringifies
        them for JSON; the reader undoes that)."""
        original = [_make_minimal_record(t) for t in range(16)]
        path = tmp_path / "trace.h5"
        save_trace_hdf5(
            path,
            original,
            run_metadata={"note": "round-trip test", "n": 16},
        )
        loaded, metadata = load_trace_hdf5(path)
        assert loaded == original

        # Schema-level metadata
        assert metadata["schema_version"] == SCHEMA_VERSION
        assert metadata["run_metadata"]["note"] == "round-trip test"
        assert metadata["run_metadata"]["n"] == 16

        # Registries: integer keys, string values
        for k, v in metadata["attack_label_registry"].items():
            assert isinstance(k, int)
            assert isinstance(v, str)
        # Default registry round-trips too
        assert metadata["attack_label_registry"][0] == "null"
        assert metadata["channel_registry"][0] == "awgn"
        assert metadata["baseline_registry"][0] == "olla"

    def test_hdf5_round_trip_with_compression_disabled(self, tmp_path: Path) -> None:
        """Disabling compression must still round-trip correctly."""
        original = [_make_minimal_record(t) for t in range(4)]
        path = tmp_path / "trace.h5"
        save_trace_hdf5(path, original, compression=None)
        loaded, _ = load_trace_hdf5(path)
        assert loaded == original

    def test_hdf5_round_trip_empty(self, tmp_path: Path) -> None:
        """Empty trace must save and load without error."""
        path = tmp_path / "empty.h5"
        save_trace_hdf5(path, [])
        loaded, metadata = load_trace_hdf5(path)
        assert loaded == []
        assert metadata["schema_version"] == SCHEMA_VERSION

    def test_hdf5_custom_registry_round_trips(self, tmp_path: Path) -> None:
        """If the caller provides custom registries, they survive
        the JSON serialization with integer keys recovered.
        """
        custom_attacks = {0: "null", 1: "custom_attack"}
        original = [_make_minimal_record(t) for t in range(4)]
        path = tmp_path / "custom.h5"
        save_trace_hdf5(path, original, attack_label_registry=custom_attacks)
        _, metadata = load_trace_hdf5(path)
        assert metadata["attack_label_registry"] == custom_attacks

    def test_records_from_columns_missing_field_raises(self) -> None:
        """If the caller hands in a column dict missing required
        fields, we get a :class:`KeyError` rather than a silently
        truncated record.
        """
        records = [_make_minimal_record(t) for t in range(4)]
        columns = records_to_columns(records)
        del columns["mcs"]
        with pytest.raises(KeyError):
            records_from_columns(columns)

    def test_records_from_columns_inconsistent_lengths_raises(self) -> None:
        """If the column dict has length mismatches, raise
        :class:`ValueError`.
        """
        records = [_make_minimal_record(t) for t in range(4)]
        columns = records_to_columns(records)
        columns["mcs"] = np.array([1, 2, 3], dtype=DTYPE_MAP["mcs"])  # wrong length
        with pytest.raises(ValueError, match="lengths disagree"):
            records_from_columns(columns)

    def test_default_registries_consistent(self) -> None:
        """The default registries must include every Sprint 5
        operator: null + the four threat-model classes."""
        assert {0, 1, 2, 3, 4} <= set(ATTACK_LABEL_REGISTRY.keys())
        assert ATTACK_LABEL_REGISTRY[0] == "null"
        assert ATTACK_LABEL_REGISTRY[1] == "over_report"
        assert ATTACK_LABEL_REGISTRY[2] == "under_report"
        assert ATTACK_LABEL_REGISTRY[3] == "oscillatory"
        assert ATTACK_LABEL_REGISTRY[4] == "targeted_tail"
        # Channels listed in threat_model.md Table I
        for name in ("awgn", "tdl_c", "tdl_d", "cdl_a"):
            assert name in CHANNEL_REGISTRY.values()
        # Baselines listed in DEVELOPMENT.md
        assert "olla" in BASELINE_REGISTRY.values()
        assert "salad" in BASELINE_REGISTRY.values()


# ---------------------------------------------------------------------------
# MCS table 5.1.3.1-2 spot checks
# ---------------------------------------------------------------------------


class TestMCSTables:
    """Tests for :mod:`harness.mcs_tables`."""

    def test_table_has_32_rows(self) -> None:
        """TS 38.214 Table 5.1.3.1-2 has 32 entries (0..31)."""
        assert len(MCS_TABLE_5_1_3_1_2) == 32

    def test_boccuzzi_mcs27_code_rate(self) -> None:
        """Boccuzzi 2025 example uses MCS=27 / code_rate = 948/1024.
        This is the value driving the 47% RUE baseline.
        """
        assert abs(mcs_to_code_rate(27) - 948.0 / 1024.0) < 1e-12
        assert abs(mcs_to_code_rate(27) - 0.92578125) < 1e-12

    def test_modulation_orders_match_spec(self) -> None:
        """QPSK rows -> 2 bits/symbol; 16QAM -> 4; 64QAM -> 6;
        256QAM -> 8.
        """
        # MCS 0..4 = QPSK (TS 38.214 Table 5.1.3.1-2)
        for mcs in range(0, 5):
            assert mcs_to_modulation_order(mcs) == 2
        # MCS 5..10 = 16QAM
        for mcs in range(5, 11):
            assert mcs_to_modulation_order(mcs) == 4
        # MCS 11..19 = 64QAM
        for mcs in range(11, 20):
            assert mcs_to_modulation_order(mcs) == 6
        # MCS 20..27 = 256QAM
        for mcs in range(20, 28):
            assert mcs_to_modulation_order(mcs) == 8

    def test_spectral_efficiency_monotonic_within_modulation(self) -> None:
        """Spectral efficiency is monotonically increasing within a
        single modulation order in TS 38.214 Table 5.1.3.1-2.
        """
        # Within QPSK (MCS 0..4)
        prev = -1.0
        for mcs in range(0, 5):
            cur = mcs_to_spectral_efficiency(mcs)
            assert cur > prev, f"non-monotonic at MCS={mcs}"
            prev = cur

    def test_reserved_rows_have_zero_code_rate(self) -> None:
        """MCS 28..31 are reserved -- code rate / spectral
        efficiency must be zero.
        """
        for mcs in (28, 29, 30, 31):
            assert mcs_to_code_rate(mcs) == 0.0
            assert mcs_to_spectral_efficiency(mcs) == 0.0

    def test_mcs_out_of_range_raises(self) -> None:
        """Negative or >31 MCS indices raise :class:`ValueError`."""
        with pytest.raises(ValueError):
            mcs_to_code_rate(-1)
        with pytest.raises(ValueError):
            mcs_to_code_rate(32)

    def test_unknown_table_raises(self) -> None:
        """Sprint 5 only ships Table 5.1.3.1-2; other indices raise
        :class:`NotImplementedError` so callers do not silently get
        the wrong table.
        """
        with pytest.raises(NotImplementedError):
            mcs_to_code_rate(0, mcs_table_index=2)

    def test_half_integer_code_rates_recovered(self) -> None:
        """MCS=20 has code_rate_x1024 = 682.5 (half-integer).
        Stored as float so the recovered code rate is exact.
        """
        assert abs(mcs_to_code_rate(20) - 682.5 / 1024.0) < 1e-12
        assert abs(mcs_to_code_rate(26) - 916.5 / 1024.0) < 1e-12
