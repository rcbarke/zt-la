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
    default_attack_label_registry,
    default_baseline_registry,
    default_channel_registry,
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
    rank_value = 1 + (slot_idx % 4)  # cycle 1..4 to exercise rank > 1
    is_dl = slot_idx % 4 != 0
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
        rank=int(rank_value),
        num_allocated_re=(3003 if is_dl else 0),
        num_prb=(273 if is_dl else 0),
        num_data_symbols=(11 if is_dl else 0),
        code_rate=float(0.505 if is_dl else 0.0),
        is_dl_slot=bool(is_dl),
        olla_offset_db=float(0.5 - slot_idx * 0.05),
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=bool(slot_idx % 5 == 0),
        urllc_deadline_met=bool(slot_idx % 5 == 0 and slot_idx % 4 != 3),
        # Phase 3 Sprint 0 fields. ri_attacked deliberately diverges
        # from ri_honest so the HDF5 round trip exercises a non-zero
        # tampering delta in the rank columns. pmi_attacked likewise.
        # harq_tampered alternates so both boolean branches round
        # trip. is_dl_layer_count mirrors the rank * is_dl_slot
        # convention defined in the schema docstring.
        ri_honest=int(rank_value),
        ri_attacked=int(min(4, rank_value + (slot_idx % 2))),
        pmi_honest=int(slot_idx % 8),
        pmi_attacked=int((slot_idx + 3) % 8),
        harq_tampered=bool(slot_idx % 3 == 0),
        is_dl_layer_count=int(rank_value if is_dl else 0),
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
# Phase 3 Sprint 0 -- schema, registry, and threat-model housekeeping
# ---------------------------------------------------------------------------


class TestPhase3SchemaExtensions:
    """Tests for the Phase 3 Sprint 0 schema extensions.

    These tests assert that:

    * The Phase 3 record fields (``ri_honest``, ``ri_attacked``,
      ``pmi_honest``, ``pmi_attacked``, ``harq_tampered``,
      ``is_dl_layer_count``) round-trip through HDF5 without loss.
    * The new attack labels (``harq_tamper``, ``ri_inflate``,
      ``ri_deflate``, ``ri_oscillatory``, ``pmi_randomize``,
      ``composite``) appear in the canonical registry.
    * The new ``salad_cqi`` baseline appears in the canonical
      registry.
    * The ``default_attack_label_registry()`` and
      ``default_baseline_registry()`` accessors return defensive
      copies that cannot mutate the module-level state.
    * The schema version has been bumped to reflect the breaking
      column-set extension.
    """

    PHASE3_FIELDS = (
        "ri_honest",
        "ri_attacked",
        "pmi_honest",
        "pmi_attacked",
        "harq_tampered",
        "is_dl_layer_count",
    )

    PHASE3_NEW_ATTACKS = (
        "harq_tamper",
        "ri_inflate",
        "ri_deflate",
        "ri_oscillatory",
        "pmi_randomize",
        "composite",
    )

    # -- Schema version bump ------------------------------------------------

    def test_schema_version_bumped_for_phase3(self) -> None:
        """Adding non-default columns is a breaking schema change.
        The version string must reflect that so Phase 2 readers can
        detect the mismatch and either upgrade or fall back."""
        # We do not pin the exact value (1.1, 1.2, ...) because
        # later sprints in Phase 3 may bump it again. We require
        # only that it is no longer "1.0" (the Phase 2 baseline).
        assert SCHEMA_VERSION != "1.0", (
            "SCHEMA_VERSION must be bumped past 1.0 when new "
            "non-default columns are introduced into "
            "WheatleyCSIRecord; current value is still 1.0."
        )

    # -- DTYPE_MAP coverage -------------------------------------------------

    def test_phase3_fields_present_in_dtype_map(self) -> None:
        """Every new dataclass field has a matching DTYPE_MAP entry,
        otherwise records_to_columns would KeyError on the new
        fields at write time."""
        for name in self.PHASE3_FIELDS:
            assert name in DTYPE_MAP, f"DTYPE_MAP missing field '{name}'"

    def test_phase3_ri_pmi_dtypes_are_uint8(self) -> None:
        """Sprint 0 spec calls out uint8 specifically for RI and
        PMI columns (RI <= 8 in 5G NR; type-1 single-panel
        codebook fits in a byte)."""
        for name in ("ri_honest", "ri_attacked", "pmi_honest", "pmi_attacked"):
            assert DTYPE_MAP[name] == np.dtype(
                np.uint8
            ), f"field '{name}' expected uint8, got {DTYPE_MAP[name]}"

    def test_phase3_harq_tampered_is_bool(self) -> None:
        """``harq_tampered`` is a ground-truth label distinct from
        ``harq_feedback`` (an int-valued ACK/NACK with -1 sentinel)
        and must surface as an actual boolean on read."""
        assert DTYPE_MAP["harq_tampered"] == np.dtype(np.bool_)

    def test_phase3_layer_count_is_uint8(self) -> None:
        """``is_dl_layer_count`` is bounded by rank (<= 8 in
        5G NR), so uint8 is the natural fit."""
        assert DTYPE_MAP["is_dl_layer_count"] == np.dtype(np.uint8)

    # -- Default field values match the dataclass defaults ------------------

    def test_phase3_field_defaults(self) -> None:
        """A record built with only the Phase 2 fields populated
        must yield Phase 3 defaults that align with the dataclass
        docstring (RI=1 single-layer SISO, PMI=0, no HARQ tamper,
        no layers active)."""
        # Build a Phase-2-shaped record by reading defaults rather
        # than passing the new fields explicitly. The dataclass
        # rejects keyword arguments it does not know, so this test
        # also serves as a sentinel against accidentally renaming
        # one of the new fields.
        rec = _make_phase2_only_record(slot_idx=0)
        assert rec.ri_honest == 1
        assert rec.ri_attacked == 1
        assert rec.pmi_honest == 0
        assert rec.pmi_attacked == 0
        assert rec.harq_tampered is False
        assert rec.is_dl_layer_count == 0

    # -- HDF5 stability of the new columns ----------------------------------

    def test_phase3_fields_hdf5_round_trip(self, tmp_path: Path) -> None:
        """Save -> load must preserve every Phase 3 column exactly,
        including the alternating boolean / non-trivial integer
        patterns set up in :func:`_make_minimal_record`."""
        original = [_make_minimal_record(t) for t in range(8)]
        path = tmp_path / "phase3_round_trip.h5"
        save_trace_hdf5(path, original, run_metadata={"schema": "phase3"})
        loaded, _ = load_trace_hdf5(path)
        assert loaded == original
        # Field-by-field assertion gives a friendlier failure than
        # the structural equality check above when a single column
        # silently changes dtype on read.
        for orig, got in zip(original, loaded, strict=True):
            for name in self.PHASE3_FIELDS:
                assert getattr(orig, name) == getattr(
                    got, name
                ), f"slot {orig.slot_idx} field '{name}' changed across HDF5 round trip"

    def test_phase3_columns_appear_as_separate_hdf5_datasets(
        self,
        tmp_path: Path,
    ) -> None:
        """Each new field must be its own root-level HDF5 dataset,
        not folded into a compound dtype. Partial-column readers
        (e.g. the verifier's RI plausibility head) depend on this."""
        import h5py

        path = tmp_path / "phase3_layout.h5"
        save_trace_hdf5(path, [_make_minimal_record(t) for t in range(4)], compression=None)
        with h5py.File(path, "r") as f:
            for name in self.PHASE3_FIELDS:
                assert name in f, f"HDF5 file missing dataset '{name}'"
                # Each dataset should have shape (n_records,)
                assert f[name].shape == (
                    4,
                ), f"dataset '{name}' has shape {f[name].shape}, expected (4,)"

    def test_phase3_columns_dtype_preserved_through_hdf5(
        self,
        tmp_path: Path,
    ) -> None:
        """uint8 columns must come back as uint8, not promoted to
        int64 by the HDF5 chunk reader. Promotion would silently
        balloon the trace size and break integer-keyed lookups in
        the verifier's embedding tables."""
        path = tmp_path / "phase3_dtype.h5"
        save_trace_hdf5(path, [_make_minimal_record(t) for t in range(4)], compression=None)
        loaded, _ = load_trace_hdf5(path)
        cols = records_to_columns(loaded)
        for name in self.PHASE3_FIELDS:
            assert cols[name].dtype == DTYPE_MAP[name], (
                f"column '{name}' dtype changed across HDF5 round "
                f"trip: got {cols[name].dtype}, expected {DTYPE_MAP[name]}"
            )

    # -- Attack-label registry extensions -----------------------------------

    def test_attack_registry_contains_new_phase3_labels(self) -> None:
        """All six Phase 3 Sprint 0 attack labels must appear in
        the canonical registry. The integer IDs themselves are
        implementation details and not asserted here -- only the
        presence and uniqueness of the names."""
        names = set(ATTACK_LABEL_REGISTRY.values())
        for label in self.PHASE3_NEW_ATTACKS:
            assert label in names, f"ATTACK_LABEL_REGISTRY missing '{label}'"

    def test_attack_registry_phase2_labels_unchanged(self) -> None:
        """Phase 2's integer IDs for the four CSI attack classes
        must stay stable so existing Phase 2 traces remain readable
        without a registry remap."""
        assert ATTACK_LABEL_REGISTRY[0] == "null"
        assert ATTACK_LABEL_REGISTRY[1] == "over_report"
        assert ATTACK_LABEL_REGISTRY[2] == "under_report"
        assert ATTACK_LABEL_REGISTRY[3] == "oscillatory"
        assert ATTACK_LABEL_REGISTRY[4] == "targeted_tail"

    def test_attack_registry_ids_are_unique(self) -> None:
        """The integer keys must be unique (set semantics) and the
        string values must also be unique (no aliases)."""
        ids = list(ATTACK_LABEL_REGISTRY.keys())
        names = list(ATTACK_LABEL_REGISTRY.values())
        assert len(ids) == len(set(ids))
        assert len(names) == len(set(names))

    # -- Baseline registry extensions ---------------------------------------

    def test_baseline_registry_contains_salad_cqi(self) -> None:
        """The SALAD-CQI variant from Wiesmayr et al. 2025 Sec. III-A
        Remark must appear in the canonical baseline registry so
        Sprint 2 can wire its adapter against a stable integer ID."""
        assert "salad_cqi" in BASELINE_REGISTRY.values()

    def test_baseline_registry_phase2_entries_unchanged(self) -> None:
        """OLLA/SALAD/hard_guard_olla/ppo_zt_la integer IDs must
        not change so existing checkpoints / traces stay readable."""
        assert BASELINE_REGISTRY[0] == "olla"
        assert BASELINE_REGISTRY[1] == "salad"
        assert BASELINE_REGISTRY[2] == "hard_guard_olla"
        assert BASELINE_REGISTRY[3] == "ppo_zt_la"

    def test_baseline_registry_ids_are_unique(self) -> None:
        """Same uniqueness invariant as the attack-label registry."""
        ids = list(BASELINE_REGISTRY.keys())
        names = list(BASELINE_REGISTRY.values())
        assert len(ids) == len(set(ids))
        assert len(names) == len(set(names))

    # -- Default-registry accessors -----------------------------------------

    def test_default_attack_label_registry_matches_canonical(self) -> None:
        """``default_attack_label_registry()`` must return the
        same mapping as the module-level ``ATTACK_LABEL_REGISTRY``."""
        assert default_attack_label_registry() == ATTACK_LABEL_REGISTRY

    def test_default_baseline_registry_matches_canonical(self) -> None:
        """``default_baseline_registry()`` must return the same
        mapping as the module-level ``BASELINE_REGISTRY``."""
        assert default_baseline_registry() == BASELINE_REGISTRY

    def test_default_channel_registry_matches_canonical(self) -> None:
        """``default_channel_registry()`` must return the same
        mapping as the module-level ``CHANNEL_REGISTRY``."""
        assert default_channel_registry() == CHANNEL_REGISTRY

    def test_default_attack_label_registry_returns_defensive_copy(self) -> None:
        """Mutating the return value of the accessor must not
        mutate the module-level dict. This is the whole reason the
        accessor exists -- a test or a runtime caller that adds a
        bespoke label should not pollute every other call site."""
        local = default_attack_label_registry()
        local[999] = "unit_test_only"
        assert 999 not in ATTACK_LABEL_REGISTRY
        # Re-read through the accessor too -- defensive copy must
        # hold across calls, not just relative to the module-level
        # name.
        assert 999 not in default_attack_label_registry()

    def test_default_baseline_registry_returns_defensive_copy(self) -> None:
        """Same defensive-copy invariant for the baseline registry."""
        local = default_baseline_registry()
        local[999] = "unit_test_only"
        assert 999 not in BASELINE_REGISTRY
        assert 999 not in default_baseline_registry()

    def test_default_channel_registry_returns_defensive_copy(self) -> None:
        """Same defensive-copy invariant for the channel registry."""
        local = default_channel_registry()
        local[999] = "unit_test_only"
        assert 999 not in CHANNEL_REGISTRY
        assert 999 not in default_channel_registry()

    # -- HDF5 registry persistence with new entries -------------------------

    def test_phase3_attack_registry_persisted_in_hdf5(self, tmp_path: Path) -> None:
        """The full extended registry (including the six new labels)
        must survive a save + load round trip with integer keys
        recovered."""
        path = tmp_path / "phase3_registry.h5"
        save_trace_hdf5(path, [_make_minimal_record(t) for t in range(2)])
        _, metadata = load_trace_hdf5(path)
        registry = metadata["attack_label_registry"]
        for label in self.PHASE3_NEW_ATTACKS:
            assert label in registry.values()
        # Keys must be Python ints, not strings (the writer
        # stringifies them for JSON; the reader must undo that).
        for key in registry:
            assert isinstance(key, int)

    def test_phase3_baseline_registry_persisted_in_hdf5(self, tmp_path: Path) -> None:
        """``salad_cqi`` must round trip through HDF5 with its
        integer key intact."""
        path = tmp_path / "phase3_baseline.h5"
        save_trace_hdf5(path, [_make_minimal_record(t) for t in range(2)])
        _, metadata = load_trace_hdf5(path)
        registry = metadata["baseline_registry"]
        assert "salad_cqi" in registry.values()
        for key in registry:
            assert isinstance(key, int)


def _make_phase2_only_record(slot_idx: int) -> WheatleyCSIRecord:
    """Build a record using only Phase 2 fields, leaving the
    Phase 3 fields at their dataclass defaults.

    Used by :meth:`TestPhase3SchemaExtensions.test_phase3_field_defaults`
    to verify that the Phase 3 extensions are non-breaking: a
    Phase-2-shaped construction call must still succeed, with the
    new fields populated by their declared defaults rather than
    raising ``TypeError``.
    """
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=0,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
        is_attacked=False,
        sinr_true_db=10.0,
        sinr_measured_db_honest=10.0,
        cqi_honest=8,
        sinr_reconstructed_db_honest=9.5,
        spectral_efficiency_honest=2.4063,
        cqi_attacked=8,
        sinr_reconstructed_db_attacked=9.5,
        spectral_efficiency_attacked=2.4063,
        harq_feedback=-1,
        bler_predicted=0.05,
        decoded=True,
        mcs=12,
        rank=1,
        num_allocated_re=3003,
        num_prb=273,
        num_data_symbols=11,
        code_rate=0.505,
        is_dl_slot=True,
        olla_offset_db=0.0,
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=False,
        urllc_deadline_met=False,
    )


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
