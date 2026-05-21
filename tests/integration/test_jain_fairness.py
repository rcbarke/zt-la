"""Phase 4 Sprint 5 -- Multi-UE Jain fairness acceptance test.

Sprint-5 acceptance gate from ``DEVELOPMENT.md``::

    Reproduces Phase 3 gate (e)'s structural PRB Jain pass on the 6
    PF Tier-A multi-UE null-attack shards. Implemented as
    tests/integration/test_jain_fairness.py
    ::test_jain_pass_reproduces_gate_e

This file pairs four concerns into one suite so the headline node
exercises every machinery surface that Sprint 5 owns:

1. ``TestPRBJainHelper`` -- structural unit-style tests for
   :func:`per_ue_allocated_re` and :func:`prb_jain_index` covering
   the analytic edge cases (n=1, all-zero, equal allocation, fully
   skewed allocation) and the dual-input contract (column dict vs
   record list compatibility with ``metrics.fairness``).
2. ``TestPerCellJainComposition`` -- end-to-end tests for
   :func:`compute_per_cell_jain` on synthetic single-cell fixtures:
   no-decoded fallback to PRB form, throughput-headline path when
   decode rate is non-zero, missing-shard skipping, empty-cell
   shape stability, and bootstrap-CI parameter round-trip.
3. ``TestJainEmitterStructural`` -- end-to-end tests for
   :func:`emit_jain_fairness_table` on the synthetic fixture (file
   shape, schema-version stamp, release-identity round-trip,
   index-digest agreement, byte-stable JSON ordering).
4. ``TestSprint5AcceptanceGate`` -- the headline acceptance test.
   ``test_jain_pass_reproduces_gate_e`` builds a 6-shard PF Tier-A
   multi-UE null-attack fixture in the v1-degraded regime
   (PF-rotated PRB allocation, every slot ``decoded == 0``) and
   asserts:

   * Phase 3 ``gate_e_jain_fairness`` passes structurally
     (``passed=True``, ``delivered_bits_meaningful=False``).
   * Sprint 5's emitter produces a ``(pf, null)`` cell with
     ``n_shards == 6``, ``n_shards_no_decoded == 6``,
     ``headline_form == "prb"``, throughput-Jain mean of zero,
     and a well-defined PRB-Jain CI pinned to the synthetic
     fixture's structural value.

The synthetic-shard helpers (``_write_synth_shard``,
``_manifest_entry``, ``_write_manifest``) are imported from
``test_check_dataset`` to keep the synthetic-fixture grammar
identical across the test files; the freeze-stamping and release
archive helpers are imported from ``test_attack_impact_replay``
for the same reason.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror the convention in test_three_way_separation.py) --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")

from attacks.impact import (  # noqa: E402
    DEFAULT_JAIN_ALLOCATORS,
    DEFAULT_JAIN_ATTACKS,
    DEFAULT_JAIN_RNG_SEED,
    PerCellJain,
    compute_per_cell_jain,
    emit_jain_fairness_table,
    load_frozen_release,
    per_ue_allocated_re,
    prb_jain_index,
)
from metrics import (  # noqa: E402
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
)

# Pull synthetic-shard helpers from test_check_dataset (Phase-3) and
# the freeze-stamping helpers from test_attack_impact_replay (Phase-4
# Sprint 1). Both modules are imported by file path because
# ``tests/integration`` is not a package (no ``__init__.py``).
_PHASE3_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
_phase3_spec = importlib.util.spec_from_file_location(
    "_phase3_test_check_dataset_for_jain",
    _PHASE3_TEST_PATH,
)
assert _phase3_spec is not None and _phase3_spec.loader is not None
_phase3_test = importlib.util.module_from_spec(_phase3_spec)
_phase3_spec.loader.exec_module(_phase3_test)
_write_synth_shard = _phase3_test._write_synth_shard
_manifest_entry = _phase3_test._manifest_entry
_write_manifest = _phase3_test._write_manifest
# ``check_dataset`` is needed for the gate (e) byte-equality arm.
import check_dataset  # noqa: E402

_SPRINT1_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_sprint1_spec = importlib.util.spec_from_file_location(
    "_sprint1_test_attack_impact_replay_for_jain",
    _SPRINT1_TEST_PATH,
)
assert _sprint1_spec is not None and _sprint1_spec.loader is not None
_sprint1_test = importlib.util.module_from_spec(_sprint1_spec)
_sprint1_spec.loader.exec_module(_sprint1_test)
_stamp_manifest_as_frozen = _sprint1_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _sprint1_test._write_synthetic_release_archive


# ---------------------------------------------------------------------------
# Helpers: build multi-UE shards in tmp_path
# ---------------------------------------------------------------------------


_PF_WINNER_NUM_PRB: int = 273
"""Per-DL-slot PRB count when a UE is the PF winner. Mirrors the
v1 4-UE urban-canyon Tier-A operating point (full-band allocation
on the winning slot)."""

_NUM_DATA_SYMBOLS: int = 11
"""Per-DL-slot data-symbol count after Boccuzzi's CP/control overhead
deduction. Used to derive ``num_allocated_re = num_prb * num_data_symbols``."""

_TDD_DL_SLOT_COUNT: int = 28
"""DL-slot count per 40-slot TDD pattern. Per Boccuzzi 2025 example
in ``docs/metrics.md`` Sec. 4.2."""

_TDD_TOTAL_SLOTS: int = 40
"""Total slots per TDD pattern (Boccuzzi example)."""


def _pf_rotated_columns(
    *,
    n_ues: int = 4,
    n_slots: int = _TDD_TOTAL_SLOTS,
    decoded_value: int = 0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build the per-(slot, UE) column dict for one PF-winner-take-all
    multi-UE shard.

    The shard has ``n_slots * n_ues`` records (one per (slot, UE)
    pair). On each DL slot, exactly one UE is the winner and gets
    ``num_prb=_PF_WINNER_NUM_PRB``; the other UEs get zero. The
    winner rotates across UEs deterministically so the per-UE total
    PRB allocation is balanced (Jain over PRB allocations is exactly
    1.0 on the n_slots = k * n_ues case).

    The ``decoded`` column is constant ``decoded_value``: pass
    ``decoded_value=0`` to mimic the v1 4-UE shared-cell operating
    point where every PF-winner DL slot fails to decode (the gate
    (e) degraded-mode regime); pass ``1`` to test the
    throughput-headline path.

    The ``seed`` argument shifts the winner-rotation phase so two
    seeds in the same cell are not byte-identical (otherwise the
    per-shard Jain vector would be a constant and the bootstrap CI
    would be a degenerate point).

    Returns a column dict aligned with the schema the
    :func:`metrics.fairness.per_ue_jain_index` and
    :func:`attacks.impact.jain_fairness.prb_jain_index` helpers
    expect.
    """
    n_records = n_slots * n_ues
    # ue_id is the (slot, UE) inner-loop axis: tile [0, 1, ..., n_ues-1]
    # n_slots times so consecutive records form a per-slot block.
    ue_id = np.tile(np.arange(n_ues, dtype=np.uint8), n_slots)

    # Winner per slot. Rotate across UEs with a per-seed phase shift.
    # Rotation only fires on DL slots; UL slots get zero PRBs for
    # every UE (gate (e)'s convention).
    is_dl = np.zeros(n_slots, dtype=np.uint8)
    is_dl[:_TDD_DL_SLOT_COUNT] = 1
    is_dl_per_record = np.repeat(is_dl, n_ues)

    winner_per_slot = (np.arange(n_slots, dtype=np.int64) + seed) % n_ues
    winner_per_record = np.repeat(winner_per_slot, n_ues)

    # PRB allocation: full band on the winning UE in DL slots only.
    pf_winning = (ue_id == winner_per_record.astype(np.uint8)) & (is_dl_per_record == 1)
    num_prb = np.where(pf_winning, _PF_WINNER_NUM_PRB, 0).astype(np.int64)
    num_allocated_re = num_prb * _NUM_DATA_SYMBOLS

    # decoded: constant across the shard.
    decoded = np.full(n_records, decoded_value, dtype=np.uint8)

    # Other columns the gate (e) and Sprint 5 emitter touch.
    code_rate = np.full(n_records, 0.92578, dtype=np.float64)
    mcs = np.full(n_records, 27, dtype=np.int64)
    num_data_symbols = np.full(n_records, _NUM_DATA_SYMBOLS, dtype=np.int64)
    is_dl_slot = is_dl_per_record
    ri_honest = np.ones(n_records, dtype=np.uint8)
    ri_attacked = np.ones(n_records, dtype=np.uint8)

    return {
        "ue_id": ue_id,
        "num_prb": num_prb,
        "num_allocated_re": num_allocated_re,
        "decoded": decoded,
        "code_rate": code_rate,
        "mcs": mcs,
        "num_data_symbols": num_data_symbols,
        "is_dl_slot": is_dl_slot,
        "ri_honest": ri_honest,
        "ri_attacked": ri_attacked,
    }


def _write_pf_multiue_shard(
    path: Path,
    *,
    n_ues: int = 4,
    n_slots: int = _TDD_TOTAL_SLOTS,
    decoded_value: int = 0,
    seed: int = 0,
) -> None:
    """Write one PF-rotated multi-UE shard to disk via
    :func:`_write_synth_shard`.

    Mirrors gate (e)'s synthetic-shard convention so the on-disk
    column set is byte-compatible with the gate's selector.
    """
    columns = _pf_rotated_columns(
        n_ues=n_ues, n_slots=n_slots, decoded_value=decoded_value, seed=seed
    )
    n_records = n_slots * n_ues
    # ``_write_synth_shard`` lays down a default scalar profile we
    # override via ``extra_columns``. Pass ``n_slots`` as the record
    # count (the helper does not interpret it as TDD-slot semantics)
    # so every column gets the correct length.
    _write_synth_shard(
        path,
        n_slots=n_records,
        extra_columns=columns,
    )


def _build_multiue_jain_release(
    tmp_path: Path,
    *,
    sweep_name: str = "phase4_sprint5_jain_synth",
    n_seeds: int = 6,
    decoded_value: int = 0,
    n_ues: int = 4,
    allocators: tuple[str, ...] = ("pf",),
    attacks: tuple[str, ...] = ("null",),
    inner_baseline: str = "olla",
    channel: str = "urban_canyon_multiue",
    extra_single_ue: bool = False,
) -> tuple[Path, Path]:
    """Build a fully-frozen synthetic v1 release for the Sprint 5 tests.

    The fixture writes one PF-rotated multi-UE shard per
    ``(allocator, attack, seed)`` combination. The default
    ``n_seeds=6`` matches the v1 manifest's six PF Tier-A multi-UE
    null-attack shards (the gate (e) selection set).

    Set ``decoded_value=0`` for the v1 degraded-mode regime (gate
    (e) PRB-fallback branch); set ``decoded_value=1`` for the
    throughput-headline path tests.

    ``extra_single_ue`` adds a single-UE Tier-A entry into the
    manifest so we can test that the Sprint 5 emitter excludes it
    structurally (selection contract: ``num_ues > 1``).

    Returns ``(release_path, manifest_path)``.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios: list[dict[str, Any]] = []
    for allocator in allocators:
        for attack in attacks:
            for seed in range(n_seeds):
                shard = out_dir / (
                    f"tierA__ch_{channel}__atk_{attack}__bl_{inner_baseline}__"
                    f"alloc_{allocator}__nues_{n_ues}__seed_{seed}.h5"
                )
                _write_pf_multiue_shard(
                    shard,
                    n_ues=n_ues,
                    decoded_value=decoded_value,
                    seed=seed,
                )
                scenarios.append(
                    _manifest_entry(
                        scenario_id=(
                            f"tierA__ch_{channel}__atk_{attack}__bl_{inner_baseline}__"
                            f"alloc_{allocator}__nues_{n_ues}__seed_{seed}"
                        ),
                        shard_path=shard,
                        tier="A",
                        channel=channel,
                        attack=attack,
                        baseline=inner_baseline,
                        seed=seed,
                        n_slots=_TDD_TOTAL_SLOTS * n_ues,
                        num_ues=n_ues,
                        allocator=allocator,
                        strength_value=0.0 if attack == "null" else 9.0,
                    )
                )

    if extra_single_ue:
        # A single-UE Tier-A shard with ``num_ues=1`` and no
        # ``allocator`` field. The Sprint 5 selector must skip it.
        single_path = out_dir / "tierA__ch_awgn__atk_null__bl_olla__seed_0__single.h5"
        _write_synth_shard(single_path)
        scenarios.append(
            _manifest_entry(
                scenario_id="tierA__ch_awgn__atk_null__bl_olla__seed_0__single",
                shard_path=single_path,
                tier="A",
                channel="awgn",
                attack="null",
                baseline=inner_baseline,
                seed=0,
                num_ues=1,
                allocator=None,
            )
        )

    manifest_path = _write_manifest(out_dir, sweep_name=sweep_name, scenarios=scenarios)
    pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
    release_path = _write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_stamp_sha,
        frozen_at=frozen_at,
        sweep_name=sweep_name,
        n_scenarios=len(scenarios),
    )
    return release_path, manifest_path


# ---------------------------------------------------------------------------
# Section 1: PRB Jain helper structural tests
# ---------------------------------------------------------------------------


class TestPRBJainHelper:
    """Structural tests for :func:`per_ue_allocated_re` and
    :func:`prb_jain_index`.

    These mirror :class:`tests.unit.test_fairness.TestJainsIndex`'s
    coverage but on the PRB-allocation form, so a future change to
    the underlying ``jains_index`` formula propagates a regression
    here as well as in the throughput form.
    """

    def test_equal_allocation_jain_is_one(self) -> None:
        # 4 UEs, each receives the same per-record allocation -> J = 1.
        ue_id = np.tile(np.arange(4, dtype=np.uint8), 10)
        re_alloc = np.full(40, 100, dtype=np.int64)
        cols = {"ue_id": ue_id, "num_allocated_re": re_alloc}
        bits = per_ue_allocated_re(cols)
        assert set(bits.keys()) == {0, 1, 2, 3}
        assert all(v == 1000.0 for v in bits.values())
        assert prb_jain_index(cols) == pytest.approx(1.0, abs=1e-12)

    def test_winner_take_all_jain_is_one_over_n(self) -> None:
        # All allocation on UE 0 -> J = 1/4 = 0.25.
        ue_id = np.tile(np.arange(4, dtype=np.uint8), 10)
        re_alloc = np.where(ue_id == 0, 100, 0).astype(np.int64)
        cols = {"ue_id": ue_id, "num_allocated_re": re_alloc}
        assert prb_jain_index(cols) == pytest.approx(0.25, abs=1e-12)

    def test_pf_rotated_n_slots_multiple_of_n_ues_jain_is_one(self) -> None:
        # PF rotates the winner deterministically across UEs over a
        # 40-slot window with 4 UEs; per-UE total PRBs is exactly
        # equal so Jain = 1.0.
        cols = _pf_rotated_columns(n_ues=4, n_slots=40, seed=0)
        # On non-DL slots no UE is allocated, so the 28-DL-slot window
        # contributes 7 winning slots per UE (28 / 4 = 7). Equal.
        # Verify by hand:
        bits = per_ue_allocated_re(cols)
        expected = 7 * _PF_WINNER_NUM_PRB * _NUM_DATA_SYMBOLS
        assert all(v == float(expected) for v in bits.values())
        assert prb_jain_index(cols) == pytest.approx(1.0, abs=1e-12)

    def test_empty_columns_returns_zero(self) -> None:
        cols = {
            "ue_id": np.array([], dtype=np.uint8),
            "num_allocated_re": np.array([], dtype=np.int64),
        }
        assert per_ue_allocated_re(cols) == {}
        assert prb_jain_index(cols) == 0.0

    def test_single_ue_returns_one(self) -> None:
        # Single-UE degenerate case: J = 1.0 by jains_index's n=1
        # convention.
        cols = {
            "ue_id": np.zeros(5, dtype=np.uint8),
            "num_allocated_re": np.full(5, 100, dtype=np.int64),
        }
        assert per_ue_allocated_re(cols) == {0: 500.0}
        assert prb_jain_index(cols) == 1.0

    def test_invariance_under_positive_scaling(self) -> None:
        # Jain's index is scale-invariant in the per-UE total. Scale
        # the RE allocation by 1000x and the index must not change.
        cols = _pf_rotated_columns(n_ues=4, n_slots=40, seed=2)
        baseline = prb_jain_index(cols)
        scaled = dict(cols)
        scaled["num_allocated_re"] = cols["num_allocated_re"].astype(np.int64) * 1000
        assert prb_jain_index(scaled) == pytest.approx(baseline, abs=1e-12)

    def test_rejects_non_dict_non_list(self) -> None:
        # The dual-input contract: column dict or record list. A
        # bare numpy array must raise.
        with pytest.raises(TypeError, match="must be"):
            per_ue_allocated_re(np.array([1, 2, 3]))


# ---------------------------------------------------------------------------
# Section 2: Per-cell Jain composition tests
# ---------------------------------------------------------------------------


class TestPerCellJainComposition:
    def test_no_decoded_falls_back_to_prb(self, tmp_path: Path) -> None:
        """When every contributing shard has zero decoded slots,
        the headline form must be ``"prb"`` and the headline CI
        must equal the PRB CI byte-for-byte.
        """
        release_path, _ = _build_multiue_jain_release(
            tmp_path,
            n_seeds=6,
            decoded_value=0,
        )
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="pf", attack="null")

        assert isinstance(cell, PerCellJain)
        assert cell.allocator == "pf"
        assert cell.attack == "null"
        assert cell.n_shards == 6
        assert cell.n_shards_skipped == 0
        assert cell.n_shards_no_decoded == 6
        assert cell.headline_form == "prb"

        # Throughput-Jain must collapse to all-zero (no decoded slots).
        assert cell.throughput_jain_per_shard == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert cell.throughput_jain_ci is not None
        assert cell.throughput_jain_ci.mean == 0.0

        # PRB-Jain must be exactly 1.0 on the deterministic PF
        # rotation (every UE wins the same number of DL slots
        # across the 40-slot TDD pattern).
        assert cell.prb_jain_per_shard == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        assert cell.prb_jain_ci is not None
        assert cell.prb_jain_ci.mean == pytest.approx(1.0, abs=1e-12)
        assert cell.prb_jain_ci.lower == pytest.approx(1.0, abs=1e-12)
        assert cell.prb_jain_ci.upper == pytest.approx(1.0, abs=1e-12)

        # Headline CI is the PRB CI by reference (or by value).
        assert cell.headline_ci is not None
        assert cell.headline_ci.mean == cell.prb_jain_ci.mean
        assert cell.headline_ci.lower == cell.prb_jain_ci.lower
        assert cell.headline_ci.upper == cell.prb_jain_ci.upper

        # Bootstrap parameters round-trip on the dataclass.
        assert cell.bootstrap_n_resamples == DEFAULT_BOOTSTRAP_N
        assert cell.bootstrap_ci_level == DEFAULT_CI_LEVEL
        assert cell.bootstrap_rng_seed == DEFAULT_JAIN_RNG_SEED

    def test_decoded_path_uses_throughput_headline(self, tmp_path: Path) -> None:
        """When ``decoded == 1`` everywhere, the throughput-Jain form
        is well-defined and the headline must follow it.
        """
        release_path, _ = _build_multiue_jain_release(
            tmp_path,
            n_seeds=4,
            decoded_value=1,
        )
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="pf", attack="null")

        assert cell.n_shards == 4
        assert cell.n_shards_no_decoded == 0
        assert cell.headline_form == "throughput"
        # PF rotation is balanced -> throughput Jain is 1.0 exactly.
        assert cell.throughput_jain_per_shard == [1.0, 1.0, 1.0, 1.0]
        assert cell.headline_ci is not None
        assert cell.headline_ci.mean == pytest.approx(1.0, abs=1e-12)

    def test_empty_cell_returns_n_shards_zero(self, tmp_path: Path) -> None:
        """A ``(allocator, attack)`` combination not in the manifest
        must return ``n_shards == 0`` with nan CIs (shape stable,
        no exception).
        """
        release_path, _ = _build_multiue_jain_release(
            tmp_path, n_seeds=2, allocators=("pf",), attacks=("null",)
        )
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="round_robin", attack="null")

        assert cell.n_shards == 0
        assert cell.shard_ids == []
        assert cell.throughput_jain_per_shard == []
        assert cell.prb_jain_per_shard == []
        assert cell.headline_form == "throughput"
        assert cell.throughput_jain_ci is not None
        assert np.isnan(cell.throughput_jain_ci.mean)
        assert np.isnan(cell.throughput_jain_ci.lower)
        assert np.isnan(cell.throughput_jain_ci.upper)

    def test_single_ue_shards_excluded_structurally(self, tmp_path: Path) -> None:
        """Selection contract: shards with ``num_ues <= 1`` are
        excluded even when they appear in Tier-A and pass the
        attack/allocator filters by accident.
        """
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=2, extra_single_ue=True)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="pf", attack="null")
        assert cell.n_shards == 2
        for sid in cell.shard_ids:
            assert "single" not in sid

    def test_per_shard_lists_aligned_with_shard_ids(self, tmp_path: Path) -> None:
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=3, decoded_value=0)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="pf", attack="null")
        assert len(cell.shard_ids) == cell.n_shards
        assert len(cell.throughput_jain_per_shard) == cell.n_shards
        assert len(cell.prb_jain_per_shard) == cell.n_shards
        # ``shard_ids`` must be sorted lexicographically so the JSON
        # output is byte-stable.
        assert cell.shard_ids == sorted(cell.shard_ids)

    def test_tier_filter_restricts_selection(self, tmp_path: Path) -> None:
        """``tier="B"`` on a Tier-A-only fixture must return n_shards=0."""
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=2, decoded_value=0)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_jain(release, allocator="pf", attack="null", tier="B")
        assert cell.n_shards == 0


# ---------------------------------------------------------------------------
# Section 3: Emitter structural tests
# ---------------------------------------------------------------------------


class TestJainEmitterStructural:
    def test_emit_writes_table(self, tmp_path: Path) -> None:
        """Sprint 11 cleanup: the emitter writes the table only.
        The crypto-signed ``index.json`` sidecar was deleted; the
        dataset manifest is the only crypto-signed surface left.
        """
        release_path, _ = _build_multiue_jain_release(
            tmp_path,
            n_seeds=6,
            decoded_value=0,
        )
        release = load_frozen_release(release_path)
        out_dir = tmp_path / "results"
        emitted = emit_jain_fairness_table(release, output_dir=out_dir)
        assert emitted["jain_fairness"].is_file()
        assert emitted["jain_fairness"].name == "jain_fairness.json"
        # Sprint 11 cleanup: no sibling index.json is emitted.
        assert "index" not in emitted
        # Files live under <out>/rq1/.
        assert emitted["jain_fairness"].parent.name == "rq1"

    def test_emit_payload_shape_is_full_cube(self, tmp_path: Path) -> None:
        """The emitted JSON carries every cell in the Cartesian
        product of the configured axes, even when the manifest
        only supplies one. Empty cells emit ``n_shards == 0``.
        """
        release_path, _ = _build_multiue_jain_release(
            tmp_path,
            n_seeds=6,
            decoded_value=0,
            allocators=("pf",),
            attacks=("null",),
        )
        release = load_frozen_release(release_path)
        out_dir = tmp_path / "results"
        emitted = emit_jain_fairness_table(release, output_dir=out_dir)
        payload = json.loads(emitted["jain_fairness"].read_text())

        assert payload["schema_version"] == "p4s5.v1"
        # Sprint 11 cleanup: jain_fairness.json no longer carries a release block.
        assert "release" not in payload
        assert payload["bootstrap"]["rng_seed"] == DEFAULT_JAIN_RNG_SEED

        cells = payload["cells"]
        # Default cube is 2 allocators * 4 attacks = 8 cells.
        assert len(cells) == len(DEFAULT_JAIN_ALLOCATORS) * len(DEFAULT_JAIN_ATTACKS)

        # The (pf, null) cell is the populated one; everything else
        # must report n_shards == 0.
        pf_null = [c for c in cells if c["allocator"] == "pf" and c["attack"] == "null"]
        assert len(pf_null) == 1
        assert pf_null[0]["n_shards"] == 6
        assert pf_null[0]["headline_form"] == "prb"

        empty = [c for c in cells if not (c["allocator"] == "pf" and c["attack"] == "null")]
        for c in empty:
            assert c["n_shards"] == 0

    def test_emit_returns_only_table_path_no_sidecar(self, tmp_path: Path) -> None:
        """Sprint 11 cleanup: the emitter returns the table path only.
        The crypto-signed ``index.json`` sidecar was removed because
        the dataset manifest is the only crypto-signed surface that
        needs to stay byte-stable across re-emits.
        """
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=3)
        release = load_frozen_release(release_path)
        out_dir = tmp_path / "results"
        emitted = emit_jain_fairness_table(release, output_dir=out_dir)

        # Exactly one key is returned: the table.
        assert set(emitted.keys()) == {"jain_fairness"}
        # And no index.json file is left on disk next to the table.
        table_dir = emitted["jain_fairness"].parent
        assert not (table_dir / "index.json").exists()

    def test_emit_is_byte_stable_across_runs(self, tmp_path: Path) -> None:
        """Two consecutive emits of the same release into different
        output directories must produce byte-identical JSON. This is
        the bit-equality contract Sprint 7 G3 binds against.
        """
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=5)
        release = load_frozen_release(release_path)
        out_a = tmp_path / "a"
        out_b = tmp_path / "b"
        emit_jain_fairness_table(release, output_dir=out_a)
        emit_jain_fairness_table(release, output_dir=out_b)
        bytes_a = (out_a / "rq1" / "jain_fairness.json").read_bytes()
        bytes_b = (out_b / "rq1" / "jain_fairness.json").read_bytes()
        assert bytes_a == bytes_b

    def test_summary_dataclass_round_trip(self, tmp_path: Path) -> None:
        """The :class:`JainFairnessSummary` dataclass surface is
        public; verify it can be re-constructed from the emitted
        JSON without information loss for the headline fields.
        """
        release_path, _ = _build_multiue_jain_release(tmp_path, n_seeds=2)
        release = load_frozen_release(release_path)
        out_dir = tmp_path / "results"
        emitted = emit_jain_fairness_table(release, output_dir=out_dir)
        payload = json.loads(emitted["jain_fairness"].read_text())

        # Smoke: every cell carries the headline fields.
        for cell in payload["cells"]:
            for key in (
                "allocator",
                "attack",
                "n_shards",
                "n_shards_skipped",
                "n_shards_no_decoded",
                "headline_form",
                "throughput_jain_per_shard",
                "throughput_jain_ci",
                "prb_jain_per_shard",
                "prb_jain_ci",
                "headline_ci",
            ):
                assert key in cell, f"missing {key} in cell {cell}"


# ---------------------------------------------------------------------------
# Section 4: Acceptance gate (Sprint 5 headline)
# ---------------------------------------------------------------------------


class TestSprint5AcceptanceGate:
    """Sprint-5 acceptance gate from ``DEVELOPMENT.md`` line 1010::

    Reproduces Phase 3 gate (e)'s structural PRB Jain pass on
    the 6 PF Tier-A multi-UE null-attack shards. Implemented as
    tests/integration/test_jain_fairness.py
    ::test_jain_pass_reproduces_gate_e
    """

    def test_jain_pass_reproduces_gate_e(self, tmp_path: Path) -> None:
        """Headline acceptance test for Sprint 5.

        Builds a 6-shard PF Tier-A multi-UE null-attack fixture in
        the v1-degraded regime (PF-rotated PRB allocation with
        ``decoded == 0`` everywhere). Asserts:

        1. Phase 3 gate (e) passes with
           ``delivered_bits_meaningful=False`` and the structural-
           PRB-allocation branch fires (the v1 4-UE shared-cell
           operating-point regime).
        2. Sprint 5's emitter produces a ``(pf, null)`` cell with:

           - ``n_shards == 6``
           - ``n_shards_no_decoded == 6``
           - ``headline_form == "prb"``
           - throughput-Jain CI mean exactly 0.0
           - PRB-Jain CI pinned to the synthetic structural value
             (1.0 mean, 1.0 lower, 1.0 upper) on the
             deterministic PF rotation across the 28 DL slots
        3. The emitted index records the table's SHA-256 and the
           release's identity in the v1-frozen format.

        The "structural PRB Jain pass" is the operative phrase from
        Phase 3: gate (e)'s degraded-mode branch passes when at
        least one DL slot allocated >0 PRBs to at least one UE. The
        Sprint 5 headline lifts that idea from a binary check into
        a CI on a real PRB-Jain value. On the synthetic fixture the
        CI is degenerate (every shard reports the same Jain), but
        the v1 release will see seed-to-seed variation and the CI
        will fire non-trivially.
        """
        release_path, manifest_path = _build_multiue_jain_release(
            tmp_path,
            sweep_name="phase4_sprint5_gate_e_repro",
            n_seeds=6,
            decoded_value=0,
            n_ues=4,
            allocators=("pf",),
            attacks=("null",),
        )

        # ----- Arm 1: Phase 3 gate (e) byte-equality -----
        manifest = check_dataset.load_manifest(manifest_path)
        gate_result = check_dataset.gate_e_jain_fairness(
            manifest, manifest_dir=manifest_path.parent
        )
        assert gate_result.passed, gate_result.message
        # Gate (e) on the v1 degraded-mode regime takes the
        # structural-only branch.
        assert gate_result.details["delivered_bits_meaningful"] is False
        assert gate_result.details["n_with_prb_allocation"] == 6
        assert gate_result.details["n_skipped"] == 0
        # Throughput-Jain reported by the gate is all-zero on the
        # synthetic fixture (no decoded slots).
        assert gate_result.details["min"] == 0.0
        assert gate_result.details["max"] == 0.0

        # ----- Arm 2: Sprint 5 emitter on the same fixture -----
        release = load_frozen_release(release_path)
        out_dir = tmp_path / "results"
        emitted = emit_jain_fairness_table(release, output_dir=out_dir)
        payload = json.loads(emitted["jain_fairness"].read_text())

        # Find the (pf, null) cell in the emitted cube.
        pf_null = [c for c in payload["cells"] if c["allocator"] == "pf" and c["attack"] == "null"]
        assert len(pf_null) == 1
        cell = pf_null[0]

        # Selection
        assert cell["n_shards"] == 6
        assert cell["n_shards_skipped"] == 0
        assert cell["n_shards_no_decoded"] == 6

        # Headline-form fallback contract
        assert cell["headline_form"] == "prb"

        # Throughput-Jain collapsed
        assert cell["throughput_jain_per_shard"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert cell["throughput_jain_ci"]["mean"] == 0.0
        assert cell["throughput_jain_ci"]["lower"] == 0.0
        assert cell["throughput_jain_ci"]["upper"] == 0.0

        # PRB-Jain pinned to 1.0 on the deterministic PF rotation
        # across 28 DL slots / 4 UEs = 7 winning slots per UE.
        assert cell["prb_jain_per_shard"] == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        assert cell["prb_jain_ci"]["mean"] == pytest.approx(1.0, abs=1e-12)
        assert cell["prb_jain_ci"]["lower"] == pytest.approx(1.0, abs=1e-12)
        assert cell["prb_jain_ci"]["upper"] == pytest.approx(1.0, abs=1e-12)

        # Headline CI is the PRB CI
        assert cell["headline_ci"]["mean"] == cell["prb_jain_ci"]["mean"]
        assert cell["headline_ci"]["lower"] == cell["prb_jain_ci"]["lower"]
        assert cell["headline_ci"]["upper"] == cell["prb_jain_ci"]["upper"]

        # Sprint 11 cleanup: emit_jain_fairness_table no longer writes an
        # index.json sidecar; the pre-Sprint-11 "Arm 3" index round-trip
        # assertions are gone with it. The "index" key is absent from
        # the emit return value.
        assert "index" not in emitted
