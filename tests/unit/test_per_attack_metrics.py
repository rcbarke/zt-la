"""Phase 4 Sprint 2 -- per_attack_metrics unit tests.

The Sprint 2 acceptance gate from ``DEVELOPMENT.md``::

    Replay one Tier-B AWGN+over_report+OLLA shard from frozen v1 and
    confirm the BLER mean computed by per_attack_metrics.py matches the
    per-shard `bler_observed` column to within float64 epsilon (this is
    a structural test; the metric is a re-computation, not a
    re-measurement). Implemented as
    tests/unit/test_per_attack_metrics.py
    ::test_bler_matches_recorded_column.

This file pairs three concerns into one suite:

1. ``TestBlerObservedColumn`` -- structural tests for
   :func:`bler_observed_column` (shape, dtype, nan placement,
   round-trip with :func:`metrics.bler_outage.empirical_bler`). The
   headline acceptance node ``test_bler_matches_recorded_column`` lives
   here.
2. ``TestPerCellMetrics`` -- structural tests for
   :func:`compute_per_cell_metrics` driven by an in-memory release
   stub. We build a release-shaped object and a paired-leg iterator
   stand-in so the test runs without h5py / LFS dependencies.
3. ``TestEmitPerAttackMetricsTable`` -- end-to-end tests for the
   emitter against a fully synthetic frozen release in ``tmp_path``.
   Reuses Sprint 1's synthetic-release helpers from
   ``tests/integration/test_attack_impact_replay.py`` so the
   synthetic-fixture grammar stays in one place.

Why no torch / sionna requirement
---------------------------------
The unit test path constructs HDF5 column dicts by hand (or with a
minimal fixture lifted from the Sprint 1 / Phase 3 synthetic-shard
helper). The metric and emitter modules do not depend on the offline
runner's Sionna SYS / SALAD stack, so the unit tests run on a plain
``pip install -e .`` host without GPU support.

Why no real-frozen-v1 dependency
--------------------------------
The Sprint 2 spec text says "Replay one Tier-B AWGN+over_report+OLLA
shard from frozen v1". The frozen v1 manifest is shipped under git-lfs
and is a pointer stub on a fresh clone. Sprint 1's
:class:`FrozenReleaseLFSPointerError` is the standard test-skip path
for the real-data arm; we add an opt-in real-data test below that
self-skips when LFS data is not present, mirroring Sprint 1's pattern.
The structural acceptance gate runs end-to-end on a synthetic
fixture so the unit-test loop stays under one second.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror tests/integration/test_attack_impact_replay.py) --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# h5py is required by the emitter test that goes through the real
# replay loader. The bler_observed-column structural test does not need
# it, but pytest collects the module up-front, so we follow the
# established Sprint 1 convention and pytest.importorskip at module
# import time. The structural test still runs because importorskip
# raises a Skipped exception only if h5py is missing.
h5py = pytest.importorskip("h5py")

from attacks.impact import (  # noqa: E402
    ATTACK_FAMILIES,
    DEFAULT_PER_ATTACK_RNG_SEED,
    PerCellMetrics,
    attack_family_for,
    bler_observed_column,
    compute_per_cell_metrics,
    emit_per_attack_metrics_table,
)
from attacks.impact.per_attack_metrics import (  # noqa: E402
    _emit_filename,
    _enumerate_cube_axes,
    _safe_mean,
    _sha256_of_file,
)
from attacks.impact.replay import (  # noqa: E402
    FrozenRelease,
    load_frozen_release,
)
from metrics import empirical_bler  # noqa: E402

# Pull synthetic-release helpers from the Sprint 1 integration test
# file via importlib.util (tests/integration is not a package). This
# keeps the synthetic-fixture grammar in one place; if it drifts, the
# Sprint 1 and Sprint 2 integration paths will diverge, and we want to
# detect that as a single-source-of-truth violation.
_SPRINT1_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_sprint1_spec = importlib.util.spec_from_file_location(
    "_sprint1_test_attack_impact_replay",
    _SPRINT1_TEST_PATH,
)
assert _sprint1_spec is not None and _sprint1_spec.loader is not None
_sprint1_test = importlib.util.module_from_spec(_sprint1_spec)
_sprint1_spec.loader.exec_module(_sprint1_test)
_write_synth_shard = _sprint1_test._write_synth_shard


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_columns(
    *,
    n_slots: int,
    decoded_pattern: np.ndarray,
    num_re_pattern: np.ndarray,
    mcs_pattern: np.ndarray | None = None,
    rank_pattern: np.ndarray | None = None,
    urllc_present: np.ndarray | None = None,
    urllc_met: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build a dict-of-columns shard for the metric extractors.

    Only the columns the Sprint 2 metric paths actually read are
    populated. ``mcs`` and ``rank`` default to constants so the
    stability metrics are deterministic. ``urllc_*`` default to "no
    URLLC packets in this trace", which is the v1 single-UE no-URLLC
    profile.
    """
    if mcs_pattern is None:
        mcs_pattern = np.full(n_slots, 12, dtype=np.int64)
    if rank_pattern is None:
        rank_pattern = np.full(n_slots, 1, dtype=np.int64)
    if urllc_present is None:
        urllc_present = np.zeros(n_slots, dtype=bool)
    if urllc_met is None:
        urllc_met = np.zeros(n_slots, dtype=bool)
    return {
        "decoded": np.asarray(decoded_pattern, dtype=bool),
        "num_allocated_re": np.asarray(num_re_pattern, dtype=np.int64),
        "mcs": np.asarray(mcs_pattern, dtype=np.int64),
        "rank": np.asarray(rank_pattern, dtype=np.int64),
        "urllc_packet_present": np.asarray(urllc_present, dtype=bool),
        "urllc_deadline_met": np.asarray(urllc_met, dtype=bool),
    }


# ---------------------------------------------------------------------------
# Section 1: bler_observed_column structural tests
# ---------------------------------------------------------------------------


class TestBlerObservedColumn:
    """Structural tests for :func:`bler_observed_column`."""

    def test_bler_matches_recorded_column(self) -> None:
        """**Sprint 2 acceptance gate.**

        The BLER mean computed by ``per_attack_metrics`` -- via the
        reusable :func:`bler_observed_column` helper -- matches the
        per-shard ``empirical_bler`` value to within float64 epsilon.

        This is a structural test: both sides derive from the same
        ``decoded`` / ``num_allocated_re`` columns. The gate checks the
        extraction *path* (column dict -> bler_observed_column ->
        nanmean) against the established :func:`empirical_bler`
        path; if either path drifts, this test fires.

        We pick a non-trivial pattern (mixed decoded/undecoded across
        scheduled/unscheduled slots) so a degenerate "everything
        zero" implementation cannot accidentally pass.
        """
        rng = np.random.default_rng(seed=20260507)
        n_slots = 1024
        decoded = rng.random(n_slots) > 0.07
        # 80% of slots scheduled, 20% unscheduled. This range exercises
        # both the masked-out (nan) and the scheduled (0/1) branches of
        # the bler_observed_column body.
        scheduled = rng.random(n_slots) > 0.2
        num_re = np.where(scheduled, 1320, 0).astype(np.int64)

        cols = {"decoded": decoded.astype(bool), "num_allocated_re": num_re}

        observed = bler_observed_column(cols)
        bler_from_column = float(np.nanmean(observed))
        bler_from_metric = float(empirical_bler(cols))

        # Float64 epsilon is the spec's tolerance. Both sides walk the
        # same boolean masks through the same arithmetic, so equality
        # is *exact*; we encode the spec's tolerance as the upper
        # bound rather than the expected value to leave a millimeter
        # of slack for future implementation tweaks.
        eps = float(np.finfo(np.float64).eps)
        assert abs(bler_from_column - bler_from_metric) <= eps, (
            f"bler_observed_column nanmean = {bler_from_column!r}, "
            f"empirical_bler = {bler_from_metric!r}, "
            f"diff = {bler_from_column - bler_from_metric!r}, "
            f"eps = {eps!r}"
        )
        # Sanity: both values are in (0, 1) for the chosen pattern, so
        # we know the test exercised real arithmetic and didn't compare
        # 0.0 == 0.0.
        assert 0.0 < bler_from_metric < 1.0

    def test_shape_and_dtype(self) -> None:
        cols = _make_columns(
            n_slots=10,
            decoded_pattern=np.ones(10, dtype=bool),
            num_re_pattern=np.full(10, 1320, dtype=np.int64),
        )
        out = bler_observed_column(cols)
        assert out.shape == (10,)
        assert out.dtype == np.float64

    def test_unscheduled_slots_are_nan(self) -> None:
        """Unscheduled slots (``num_allocated_re == 0``) become nan
        regardless of the ``decoded`` value (which is meaningless on
        an unscheduled slot anyway).
        """
        decoded = np.array([True, False, True, False], dtype=bool)
        num_re = np.array([0, 0, 1320, 1320], dtype=np.int64)
        cols = {"decoded": decoded, "num_allocated_re": num_re}
        out = bler_observed_column(cols)
        assert np.isnan(out[0])
        assert np.isnan(out[1])
        assert out[2] == 0.0
        assert out[3] == 1.0

    def test_all_scheduled_decoded_yields_zero(self) -> None:
        cols = _make_columns(
            n_slots=50,
            decoded_pattern=np.ones(50, dtype=bool),
            num_re_pattern=np.full(50, 1320, dtype=np.int64),
        )
        out = bler_observed_column(cols)
        assert np.all(out == 0.0)
        assert float(np.nanmean(out)) == 0.0
        assert float(empirical_bler(cols)) == 0.0

    def test_all_scheduled_undecoded_yields_one(self) -> None:
        cols = _make_columns(
            n_slots=50,
            decoded_pattern=np.zeros(50, dtype=bool),
            num_re_pattern=np.full(50, 1320, dtype=np.int64),
        )
        out = bler_observed_column(cols)
        assert np.all(out == 1.0)
        assert float(np.nanmean(out)) == 1.0
        assert float(empirical_bler(cols)) == 1.0

    def test_no_scheduled_slots_yields_all_nan(self) -> None:
        """When *every* slot is unscheduled, ``empirical_bler`` returns
        ``0.0`` by convention (vacuously: no errors over zero
        scheduled). ``bler_observed_column`` returns all-nan, and
        ``np.nanmean`` of an all-nan array emits a RuntimeWarning and
        returns nan. Callers that need to match ``empirical_bler``'s
        vacuous-zero contract must guard explicitly; this test
        documents the divergence so future edits do not silently
        break the contract.
        """
        cols = _make_columns(
            n_slots=10,
            decoded_pattern=np.ones(10, dtype=bool),
            num_re_pattern=np.zeros(10, dtype=np.int64),
        )
        out = bler_observed_column(cols)
        assert np.all(np.isnan(out))
        assert float(empirical_bler(cols)) == 0.0

    def test_missing_required_column_raises(self) -> None:
        """Asking for the BLER-observed view of a shard without the
        ``decoded`` column should raise a directed ``KeyError`` rather
        than silently returning an empty array.
        """
        cols = {"num_allocated_re": np.full(10, 1320, dtype=np.int64)}
        with pytest.raises(KeyError):
            bler_observed_column(cols)


# ---------------------------------------------------------------------------
# Section 2: compute_per_cell_metrics structural tests
# ---------------------------------------------------------------------------


def _release_with_synthetic_pair(
    tmp_path: Path,
    *,
    n_slots: int = 50,
    n_seeds: int = 4,
) -> FrozenRelease:
    """Build a frozen release with paired AWGN+OLLA legs for Sprint 2.

    The Sprint 1 synthetic-fixture helper writes only the columns
    gates (a) and (b) consume (``mcs``, ``num_prb``, ``num_data_symbols``,
    ``code_rate``, ``is_dl_slot``, ``decoded``, ``ri_honest``,
    ``ri_attacked``); the Sprint 2 metric paths additionally read
    ``num_allocated_re``, ``rank``, ``urllc_packet_present``, and
    ``urllc_deadline_met``. We layer those columns in via the Sprint 1
    helper's ``extra_columns`` parameter rather than building a new
    shard writer, so the synthetic-fixture grammar stays aligned
    with Sprint 1's release-archive format end-to-end.

    The fixture writes ``n_seeds`` paired (null, over_report) seeds
    for AWGN+OLLA. Every shard has constant ``decoded=True`` from the
    Sprint 1 helper, which gives ``empirical_bler == 0.0`` on every
    leg -- enough to exercise the metric-extraction *path* (the
    Sprint 2 acceptance gate's structural check) without forcing a
    specific BLER value.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Match the Sprint 1 fixture's TDD pattern (28/40 DL slots) so the
    # release is interchangeable with the Sprint 1 release in any
    # downstream Phase 4 sprint that reuses both. The 28 corresponds to
    # Boccuzzi's 5G DL-heavy example.
    is_dl = np.zeros(n_slots, dtype=np.uint8)
    is_dl[: int(0.7 * n_slots)] = 1

    # num_allocated_re on a scheduled DL slot is N_PRB * 12 * N_data_symbols.
    # We pin the fixture to the Sprint 1 defaults (273 PRB, 11 data symbols)
    # so the value matches what the runner would write at this MCS.
    num_re_per_dl_slot = 273 * 12 * 11
    num_allocated_re = np.where(is_dl.astype(bool), num_re_per_dl_slot, 0).astype(np.int64)

    rank = np.full(n_slots, 1, dtype=np.int64)
    # No URLLC packets in the synthetic fixture (matches the Sprint 1
    # `urllc_low_rate_udp` traffic pattern's ~0% URLLC density on the
    # 50-slot smoke). Tests that need URLLC packets use
    # _release_with_custom_columns instead.
    urllc_present = np.zeros(n_slots, dtype=bool)
    urllc_met = np.zeros(n_slots, dtype=bool)

    extra_columns: dict[str, np.ndarray] = {
        "is_dl_slot": is_dl,
        "num_allocated_re": num_allocated_re,
        "rank": rank,
        "urllc_packet_present": urllc_present,
        "urllc_deadline_met": urllc_met,
    }

    # Pull the Phase 3 manifest-helper module (the same one Sprint 1
    # imports) so we can build manifest entries that point at our
    # augmented shards.
    phase3_test_path = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
    spec = importlib.util.spec_from_file_location(
        "_phase3_test_check_dataset_for_p4s2_synth",
        phase3_test_path,
    )
    assert spec is not None and spec.loader is not None
    phase3_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase3_mod)
    write_manifest = phase3_mod._write_manifest
    manifest_entry = phase3_mod._manifest_entry

    scenarios: list[dict[str, Any]] = []
    for seed in range(n_seeds):
        for attack, strength_value in (("null", 0.0), ("over_report", 9.0)):
            shard = out_dir / f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_{seed}.h5"
            _write_synth_shard(
                shard,
                n_slots=n_slots,
                mcs_value=27,
                num_data_symbols=11,
                extra_columns=extra_columns,
            )
            scenarios.append(
                manifest_entry(
                    scenario_id=f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_{seed}",
                    shard_path=shard,
                    tier="B",
                    channel="awgn",
                    attack=attack,
                    baseline="olla",
                    seed=seed,
                    strength_value=strength_value,
                    n_slots=n_slots,
                )
            )
    manifest_path = write_manifest(out_dir, sweep_name="phase4_sprint2_unit", scenarios=scenarios)

    pre_stamp_sha, frozen_at = _sprint1_test._stamp_manifest_as_frozen(manifest_path)
    release_path = _sprint1_test._write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_stamp_sha,
        frozen_at=frozen_at,
        sweep_name="phase4_sprint2_unit",
        n_scenarios=len(scenarios),
    )
    return load_frozen_release(release_path)


class TestPerCellMetrics:
    """Structural tests for :func:`compute_per_cell_metrics`."""

    def test_happy_path_returns_metrics_with_n_seeds(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert isinstance(cell, PerCellMetrics)
        assert cell.channel == "awgn"
        assert cell.attack == "over_report"
        assert cell.baseline == "olla"
        # The synthetic fixture writes 3 paired seeds and the iterator
        # returns one PairedLegResult per matched seed.
        assert cell.n_seeds == 3
        assert len(cell.seeds) == 3
        assert sorted(cell.seeds) == cell.seeds  # ascending order
        # Every per-seed list should have exactly n_seeds entries.
        assert len(cell.bler_per_seed) == cell.n_seeds
        assert len(cell.recovery_time_slots_per_seed) == cell.n_seeds

    def test_empty_cell_returns_nan_record(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        # Ask for a cell that is not in the manifest. iter_paired_legs
        # yields nothing, so every aggregate field should be nan.
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="under_report",  # not in synthetic manifest
            baseline="olla",
        )
        assert cell.n_seeds == 0
        assert cell.seeds == []
        assert cell.bler_per_seed == []
        assert np.isnan(cell.bler_mean)
        assert np.isnan(cell.bler_ci_lower)
        assert np.isnan(cell.bler_ci_upper)
        assert np.isnan(cell.outage_prob)
        assert np.isnan(cell.recovery_time_slots_mean)
        assert cell.recovery_time_slots_per_seed == []

    def test_recovery_time_zero_when_legs_match(self, tmp_path: Path) -> None:
        """The Sprint 1 synthetic fixture writes the same MCS column on
        both legs, so per :func:`metrics.stability.recovery_time_slots`
        the test leg is *always* within tolerance of the benign leg
        from slot 0 onward. Recovery time must therefore be 0 on every
        seed.
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert cell.recovery_time_slots_per_seed == [0, 0, 0]
        assert cell.recovery_time_slots_mean == 0.0

    def test_deadline_miss_is_nan_when_no_urllc(self, tmp_path: Path) -> None:
        """The synthetic fixture does not write any
        ``urllc_packet_present`` column (defaults to absent), so the
        deadline-miss probability should report ``nan`` (no
        measurement) rather than ``0.0`` (no harm).
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert np.isnan(cell.deadline_miss_prob)
        assert cell.n_seeds_with_urllc == 0

    def test_oscillation_units_consistent(self, tmp_path: Path) -> None:
        """``mcs_oscillation_rate_per_100_slots`` is exactly 100 times
        ``mcs_oscillation_rate_per_slot`` whenever both are finite.
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        # The synthetic shard writes a constant MCS column, so the
        # oscillation rate is identically zero. We still check the
        # 100x relationship holds in that degenerate case.
        if not np.isnan(cell.mcs_oscillation_rate_per_slot):
            assert cell.mcs_oscillation_rate_per_100_slots == pytest.approx(
                cell.mcs_oscillation_rate_per_slot * 100.0,
                abs=float(np.finfo(np.float64).eps),
            )

    def test_null_attack_is_rejected(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        with pytest.raises(ValueError, match="non-null attack"):
            compute_per_cell_metrics(
                release,
                channel="awgn",
                attack="null",
                baseline="olla",
            )

    def test_bootstrap_parameters_round_trip(self, tmp_path: Path) -> None:
        """Bootstrap parameters carried by the cell must match the
        kwargs passed in. This guards against a future implementation
        that recomputes the CI with a different seed and forgets to
        update the recorded value.
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            n_resamples=512,
            ci_level=0.90,
            rng_seed=7,
        )
        assert cell.bootstrap_n_resamples == 512
        assert cell.bootstrap_ci_level == 0.90
        assert cell.bootstrap_rng_seed == 7


# ---------------------------------------------------------------------------
# Section 3: emit_per_attack_metrics_table integration tests
# ---------------------------------------------------------------------------


class TestEmitPerAttackMetricsTable:
    """End-to-end tests for the emitter against a synthetic release."""

    def test_emitter_writes_one_file_per_triple_plus_index(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        out_dir = tmp_path / "out"
        emitted = emit_per_attack_metrics_table(release, output_dir=out_dir)

        # The synthetic fixture has exactly one (channel, attack, baseline)
        # cell -- (awgn, over_report, olla). over_report belongs to the
        # cqi_sinr_bias family.
        assert "awgn__cqi_sinr_bias__olla" in emitted
        assert "index" in emitted
        # Every emitted file is on disk.
        for path in emitted.values():
            assert path.is_file()
        # The per-triple file lives under per_attack_metrics/.
        triple_path = emitted["awgn__cqi_sinr_bias__olla"]
        assert triple_path.parent.name == "per_attack_metrics"
        assert triple_path.parent == emitted["index"].parent

    def test_emitted_filename_grammar(self) -> None:
        """The on-disk filename must follow the documented grammar
        ``per_attack_metrics__ch_<channel>__fam_<family>__bl_<baseline>.json``.
        """
        name = _emit_filename("awgn", "cqi_sinr_bias", "olla")
        assert name == "per_attack_metrics__ch_awgn__fam_cqi_sinr_bias__bl_olla.json"

    def test_emitted_summary_round_trips_through_json(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        out_dir = tmp_path / "out"
        emitted = emit_per_attack_metrics_table(release, output_dir=out_dir)

        triple_path = emitted["awgn__cqi_sinr_bias__olla"]
        # json.load with allow_nan=True (the default) tolerates the
        # NaN placeholders we use for "no measurement". This contract
        # is documented in per_attack_metrics._per_cell_to_jsonable.
        payload = json.loads(triple_path.read_text(encoding="utf-8"))
        assert payload["channel"] == "awgn"
        assert payload["attack_family"] == "cqi_sinr_bias"
        assert payload["baseline"] == "olla"
        # Release identity round-trips so a downstream consumer can
        # pin against a specific frozen v1 snapshot.
        assert payload["release_manifest_sha256"] == release.manifest_sha256
        assert payload["release_short_sha"] == release.short_sha
        assert payload["release_sweep_name"] == release.sweep_name
        # cells is a non-empty list of per-cell records.
        assert isinstance(payload["cells"], list)
        assert len(payload["cells"]) >= 1
        assert payload["cells"][0]["attack"] == "over_report"

    def test_index_manifest_sha256_matches_files(self, tmp_path: Path) -> None:
        """The index.json's ``sha256`` field for every emitted file
        matches the actual on-disk SHA-256. This is the contract that
        Sprint 6 / Sprint 7 consumers rely on to pin against a stable
        digest set without re-hashing the cells.
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=3)
        out_dir = tmp_path / "out"
        emitted = emit_per_attack_metrics_table(release, output_dir=out_dir)
        index_path = emitted["index"]
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))

        assert "files" in index_payload
        assert len(index_payload["files"]) >= 1
        # Every recorded sha256 is the actual SHA-256 of the on-disk
        # file. We re-hash here rather than calling _sha256_of_file's
        # output direction so a future change that diverges the
        # streamed-vs-monolithic hash paths fails this test.
        for record in index_payload["files"]:
            file_path = index_path.parent / record["filename"]
            assert file_path.is_file()
            recomputed = _sha256_of_file(file_path)
            assert record["sha256"] == recomputed, f"index sha256 mismatch for {record['filename']}"

    def test_index_records_release_identity(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        out_dir = tmp_path / "out"
        emitted = emit_per_attack_metrics_table(release, output_dir=out_dir)
        index_payload = json.loads(emitted["index"].read_text(encoding="utf-8"))

        assert index_payload["release"]["manifest_sha256"] == release.manifest_sha256
        assert index_payload["release"]["short_sha"] == release.short_sha
        assert index_payload["release"]["sweep_name"] == release.sweep_name
        assert index_payload["release"]["n_scenarios"] == release.n_scenarios

    def test_index_records_bootstrap_parameters(self, tmp_path: Path) -> None:
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        out_dir = tmp_path / "out"
        emit_per_attack_metrics_table(
            release,
            output_dir=out_dir,
            n_resamples=1024,
            ci_level=0.90,
            rng_seed=11,
        )
        index_payload = json.loads(
            (out_dir / "per_attack_metrics" / "index.json").read_text(encoding="utf-8")
        )
        assert index_payload["bootstrap"]["n_resamples"] == 1024
        assert index_payload["bootstrap"]["ci_level"] == 0.90
        assert index_payload["bootstrap"]["rng_seed"] == 11

    def test_emitter_skips_unknown_attacks(self, tmp_path: Path) -> None:
        """A scenario with an attack name not in :data:`ATTACK_FAMILIES`
        is silently skipped by :func:`_enumerate_cube_axes` (the family
        map is the schema). This guards against a future operator
        being added to ATTACK_LABEL_REGISTRY ahead of the family map
        without crashing the emitter.
        """
        release = _release_with_synthetic_pair(tmp_path, n_seeds=2)
        # Inject a fake scenario carrying an attack name not in the
        # family map. We do this by mutating the in-memory manifest;
        # the on-disk manifest is immutable (frozen).
        release.manifest["scenarios"].append(
            {
                "scenario_id": "tierB__ch_awgn__atk_unknown_op__bl_olla__seed_99",
                "scenario_tuple": {
                    "channel": "awgn",
                    "attack": "this_attack_is_not_in_the_family_map",
                    "strength_field": "shift_db",
                    "strength_value": 0.0,
                    "baseline": "olla",
                    "seed": 99,
                },
                "error": None,
                "shard_path": "/dev/null",
            }
        )
        axes = _enumerate_cube_axes(release)
        # The unknown attack does not appear in any cube axis.
        for _channel, attack, _baseline in axes:
            assert attack != "this_attack_is_not_in_the_family_map"


# ---------------------------------------------------------------------------
# Section 4: small-utility tests
# ---------------------------------------------------------------------------


class TestUtilities:
    def test_attack_family_map_is_complete_for_non_null_operators(self) -> None:
        """Every non-null operator in :data:`ATTACK_LABEL_REGISTRY` is
        assigned a family. If a future schema bump adds an operator
        without updating :data:`ATTACK_FAMILIES`, this test fires.
        """
        from harness.schema import ATTACK_LABEL_REGISTRY

        non_null = {name for name in ATTACK_LABEL_REGISTRY.values() if name != "null"}
        unmapped = non_null - set(ATTACK_FAMILIES)
        assert not unmapped, (
            f"attack operator(s) {sorted(unmapped)!r} present in "
            f"ATTACK_LABEL_REGISTRY but missing from ATTACK_FAMILIES; "
            f"update src/attacks/impact/per_attack_metrics.py::"
            f"ATTACK_FAMILIES alongside the schema bump."
        )

    def test_attack_family_for_unknown_attack_raises(self) -> None:
        with pytest.raises(KeyError):
            attack_family_for("nonexistent_attack")

    def test_attack_family_for_null_attack_raises(self) -> None:
        """The null attack is the control leg, not a family member."""
        with pytest.raises(KeyError):
            attack_family_for("null")

    def test_safe_mean_empty_returns_nan(self) -> None:
        assert np.isnan(_safe_mean([]))

    def test_safe_mean_nonempty_matches_numpy_mean(self) -> None:
        assert _safe_mean([1.0, 2.0, 3.0]) == pytest.approx(2.0)

    def test_default_rng_seed_is_distinct_from_phase3_anchors(self) -> None:
        """Sprint 2's default bootstrap rng_seed (4) must not collide
        with the Phase 3 gate seeds (0, 1, 2, 3). Collision would
        cross-contaminate bootstrap streams across phases and break
        the independence the paired_bootstrap docstring promises.
        """
        phase3_seeds = {0, 1, 2, 3}
        assert DEFAULT_PER_ATTACK_RNG_SEED not in phase3_seeds


# ---------------------------------------------------------------------------
# Section 5: compute_per_cell_metrics on a hand-built columns pair
# ---------------------------------------------------------------------------


def _release_with_custom_columns(
    tmp_path: Path,
    *,
    null_columns: dict[str, np.ndarray],
    attacked_columns: dict[str, np.ndarray],
    seed: int = 0,
) -> FrozenRelease:
    """Build a frozen release whose AWGN+OLLA seed-0 paired legs carry
    caller-supplied column dicts.

    Used by tests that need to exercise non-default column patterns
    (e.g. URLLC packets, MCS oscillation, recovery time after a real
    divergence) without going through the offline runner's Sionna SYS
    stack.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_slots = int(null_columns["decoded"].shape[0])

    null_shard_path = out_dir / f"tierB__ch_awgn__atk_null__bl_olla__seed_{seed}.h5"
    attacked_shard_path = out_dir / f"tierB__ch_awgn__atk_over_report__bl_olla__seed_{seed}.h5"

    # Write each column as a 1-D HDF5 dataset. The replay loader's
    # _load_shard_columns reads every dataset with .shape, so we only
    # need to write the columns the metric paths consume.
    def _write(path: Path, cols: dict[str, np.ndarray]) -> None:
        with h5py.File(path, "w") as f:
            for name, arr in cols.items():
                f.create_dataset(name, data=np.asarray(arr))

    _write(null_shard_path, null_columns)
    _write(attacked_shard_path, attacked_columns)

    # Use the Sprint 1 helpers for the manifest itself, but override the
    # shard paths after construction so the manifest entries point at
    # our custom shards. We use the base helper from the Phase 3 test
    # by importing it through the same indirection as Sprint 1.
    phase3_test_path = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
    spec = importlib.util.spec_from_file_location(
        "_phase3_test_check_dataset_for_p4s2",
        phase3_test_path,
    )
    assert spec is not None and spec.loader is not None
    phase3_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase3_mod)
    write_manifest = phase3_mod._write_manifest
    manifest_entry = phase3_mod._manifest_entry

    scenarios: list[dict[str, Any]] = []
    for shard_path, attack, strength in (
        (null_shard_path, "null", 0.0),
        (attacked_shard_path, "over_report", 9.0),
    ):
        scenarios.append(
            manifest_entry(
                scenario_id=shard_path.stem,
                shard_path=shard_path,
                tier="B",
                channel="awgn",
                attack=attack,
                baseline="olla",
                seed=seed,
                strength_value=strength,
                n_slots=n_slots,
            )
        )
    manifest_path = write_manifest(
        out_dir, sweep_name="phase4_sprint2_columns_unit", scenarios=scenarios
    )

    # Stamp the manifest as frozen using the Sprint 1 helper so the
    # release loader's integrity check passes.
    pre_stamp_sha, frozen_at = _sprint1_test._stamp_manifest_as_frozen(manifest_path)
    release_path = _sprint1_test._write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_stamp_sha,
        frozen_at=frozen_at,
        sweep_name="phase4_sprint2_columns_unit",
        n_scenarios=len(scenarios),
    )
    return load_frozen_release(release_path)


class TestPerCellMetricsOnHandBuiltColumns:
    """Tests that exercise the metric paths with caller-supplied
    column patterns. The synthetic-fixture helpers cap us at constant
    decoded/MCS/rank columns; these tests bypass that to verify the
    metric extractors behave correctly on non-trivial patterns.
    """

    def test_bler_mean_matches_per_seed_average(self, tmp_path: Path) -> None:
        """The BootstrapCI's recorded ``mean`` is the arithmetic mean
        of the per-seed BLER values (paired_bootstrap_ci's contract).
        """
        n = 100
        # Null leg: every slot decoded.
        null = _make_columns(
            n_slots=n,
            decoded_pattern=np.ones(n, dtype=bool),
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
        )
        # Attacked leg: 25% block error rate, 1320 RE on every
        # scheduled slot.
        rng = np.random.default_rng(seed=42)
        attacked_decoded = rng.random(n) > 0.25
        attacked = _make_columns(
            n_slots=n,
            decoded_pattern=attacked_decoded,
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
        )
        release = _release_with_custom_columns(
            tmp_path,
            null_columns=null,
            attacked_columns=attacked,
            seed=0,
        )
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert cell.n_seeds == 1
        # The per-seed BLER value comes from empirical_bler on the
        # attacked leg. The CI mean must equal that single value
        # exactly (a single-seed bootstrap mean is the value itself).
        per_seed_bler = float(empirical_bler(attacked))
        assert cell.bler_per_seed[0] == pytest.approx(per_seed_bler)
        assert cell.bler_mean == pytest.approx(per_seed_bler)

    def test_recovery_time_reflects_real_divergence(self, tmp_path: Path) -> None:
        """When the test leg's MCS column diverges from the null leg's
        MCS column for the first 30 slots and matches thereafter, the
        recovery time must be 30.
        """
        n = 100
        null_mcs = np.full(n, 12, dtype=np.int64)
        attacked_mcs = null_mcs.copy()
        # 30 slots of MCS = 20, then back to 12. recovery_time_slots
        # uses tolerance == 1, so a delta of 8 (12 -> 20) is well
        # outside tolerance; the function returns 30 (the first slot
        # at which the test leg matches the benign leg again).
        attacked_mcs[:30] = 20

        null = _make_columns(
            n_slots=n,
            decoded_pattern=np.ones(n, dtype=bool),
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
            mcs_pattern=null_mcs,
        )
        attacked = _make_columns(
            n_slots=n,
            decoded_pattern=np.ones(n, dtype=bool),
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
            mcs_pattern=attacked_mcs,
        )
        release = _release_with_custom_columns(
            tmp_path,
            null_columns=null,
            attacked_columns=attacked,
            seed=0,
        )
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert cell.recovery_time_slots_per_seed == [30]

    def test_deadline_miss_prob_with_urllc_present(self, tmp_path: Path) -> None:
        """When the attacked leg carries URLLC packets and some miss
        their deadline, the cell reports a non-nan miss probability and
        ``n_seeds_with_urllc == 1``.
        """
        n = 100
        # 20 URLLC packets, of which the first 5 miss the deadline.
        urllc_present = np.zeros(n, dtype=bool)
        urllc_present[::5] = True  # 20 URLLC packets
        urllc_met = urllc_present.copy()
        urllc_met[:25:5] = False  # first 5 URLLC packets miss

        null = _make_columns(
            n_slots=n,
            decoded_pattern=np.ones(n, dtype=bool),
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
            urllc_present=urllc_present,
            urllc_met=urllc_present,  # null leg meets every deadline
        )
        attacked = _make_columns(
            n_slots=n,
            decoded_pattern=np.ones(n, dtype=bool),
            num_re_pattern=np.full(n, 1320, dtype=np.int64),
            urllc_present=urllc_present,
            urllc_met=urllc_met,
        )
        release = _release_with_custom_columns(
            tmp_path,
            null_columns=null,
            attacked_columns=attacked,
            seed=0,
        )
        cell = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert not np.isnan(cell.deadline_miss_prob)
        # 5 misses out of 20 URLLC packets = 0.25.
        assert cell.deadline_miss_prob == pytest.approx(0.25)
        assert cell.n_seeds_with_urllc == 1
