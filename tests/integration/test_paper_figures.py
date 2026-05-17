"""Phase 4 Sprint 6 -- Paper figure generation acceptance test.

Sprint-6 acceptance gate from ``DEVELOPMENT.md``::

    scripts/10_make_paper_figures.py --check-bit-equality reproduces
    SVG byte-for-byte. Implemented as
    tests/integration/test_paper_figures.py
    ::test_fig_3a_bit_equality and ::test_fig_3d_bit_equality.

The two headline test methods are
:meth:`TestPaperFigureBitEquality.test_fig_3a_bit_equality` and
:meth:`TestPaperFigureBitEquality.test_fig_3d_bit_equality`. Both
re-render the canonical SVG into a temp directory and assert
SHA-256 equality against the original emit.

The synthetic-release pattern follows
:file:`tests/integration/test_jain_fairness.py` and
:file:`tests/integration/test_three_way_separation.py`: build a
small Tier-B v1 release in ``tmp_path_factory`` once per session,
run Sprints 2-5 emitters once, then exercise the Sprint 6 surface
multiple times against that frozen pre-computed table set. The
heavy work (Sprints 2-5 bootstrap) is paid in a session-scoped
fixture so the per-test cost is dominated by matplotlib rendering.

Test classes:

1. :class:`TestFigureLoaders` -- structural unit-style tests for
   the four loaders in :mod:`attacks.impact.figures`
   (``load_per_attack_metrics_dir``, ``load_rue_table``,
   ``load_three_way_separation``, ``load_jain_fairness``). Asserts
   each loader returns a payload with a non-empty index, a
   ``source_sha256`` matching the recomputed digest of the
   on-disk file, and the ``schema_version`` stamps that
   downstream Sprint 6 builders rely on.
2. :class:`TestPaperFigureEmit` -- end-to-end tests for
   :func:`attacks.impact.figures.make_fig_3a` and
   :func:`attacks.impact.figures.make_fig_3d`: assert all three
   output formats (svg, pdf, png) land at the expected paths,
   ``n_curves`` is consistent with the synthetic-fixture cube,
   and the returned ``sha256`` map covers every emitted file.
3. :class:`TestPaperFigureBitEquality` -- the headline acceptance
   class. ``test_fig_3a_bit_equality`` and
   ``test_fig_3d_bit_equality`` are the named gate from
   ``DEVELOPMENT.md`` Sec. Sprint 6. Both rerun the figure
   pipeline into a temp directory and compare SVG SHA-256 against
   the canonical emit. The bit-equality contract is **SVG-only**
   per the figure-module docstring (PDF metadata zeroing is
   best-effort and PNG bytes can shift with libpng patch
   versions).
4. :class:`TestPaperFigureCli` -- exercises the
   ``scripts/10_make_paper_figures.py`` entry point as a
   subprocess with ``--check-bit-equality``, the same gate
   ``DEVELOPMENT.md`` names. Asserts return code zero, the figure
   trio (svg/pdf/png) plus ``fig_metadata.json`` are produced, and
   metadata sources cover all four Sprint 2-5 tables.
5. :class:`TestStubsRaiseForPhase8` -- asserts the placeholder
   entries for Fig 3(b) and Fig 3(c) raise
   ``NotImplementedError("Phase 8 deliverable")`` so a future PPO
   wiring is forced to update this test rather than silently
   stub-passing.
6. :class:`TestFigMetadataSchema` -- structural tests on
   ``fig_metadata.json``: ``schema_version == "p4s6.v1"``, source
   records use basenames (portable across hosts), figure records
   carry the per-format SHA-256 dict the bit-equality contract
   relies on, and ``hashsalt`` matches ``MATPLOTLIB_HASHSALT``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror the convention in test_jain_fairness.py) --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")
pytest.importorskip("matplotlib")

from attacks.impact import (  # noqa: E402
    BIT_EQUALITY_TIMESTAMP,
    DEFAULT_ATTACK_FAMILIES,
    DEFAULT_BASELINES,
    DEFAULT_RUE_PANELS,
    FIG_1_FILENAME_STEM,
    FIG_3A_FILENAME_STEM,
    FIG_3D_FILENAME_STEM,
    FIG_METADATA_FILENAME,
    MATPLOTLIB_HASHSALT,
    emit_jain_fairness_table,
    emit_per_attack_metrics_table,
    emit_rue_table,
    emit_three_way_separation_table,
    load_frozen_release,
    load_jain_fairness,
    load_per_attack_metrics_dir,
    load_rue_table,
    load_three_way_separation,
    sha256_of_file,
)

# The Sprint 6 figure-emission API is dual-layer:
#   * ``attacks.impact.figures.make_fig_3a`` -- low-level renderer that
#     consumes a pre-loaded bundle and writes to an ``output_stem``.
#   * ``scripts/10_make_paper_figures.py::make_fig_3a`` -- script
#     wrapper that takes ``input_dir`` + ``output_dir``, loads the
#     bundle, and delegates. This is the public API the bit-equality
#     contract is pinned against, so the integration tests target it.
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "10_make_paper_figures.py"
_script_spec = importlib.util.spec_from_file_location(
    "_sprint6_paper_figs_script",
    _SCRIPT_PATH,
)
assert _script_spec is not None and _script_spec.loader is not None
_paper_figs_script = importlib.util.module_from_spec(_script_spec)
_script_spec.loader.exec_module(_paper_figs_script)
# Sprint 10 Phase A: the script's Fig. 3(a) entry point was split.
# ``make_fig_1`` is the post-Sprint-10 paper figure (the multi-metric
# attack-success signature catalog); ``make_fig_3a_v95`` regenerates
# the pre-Sprint-10 Fig. 3(a) into an ``output_dir/v95/`` subdir for
# the byte-equality regression test. The script no longer exports a
# bare ``make_fig_3a``.
make_fig_1 = _paper_figs_script.make_fig_1
make_fig_3a_v95 = _paper_figs_script.make_fig_3a_v95
make_fig_3d = _paper_figs_script.make_fig_3d
make_fig_3b = _paper_figs_script.make_fig_3b
make_fig_3c = _paper_figs_script.make_fig_3c

# Pull synthetic-shard helpers from test_check_dataset (Phase 3) and
# the freeze-stamping helpers from test_attack_impact_replay (Phase 4
# Sprint 1). Both modules are imported by file path because
# ``tests/integration`` is not a package (no ``__init__.py``).
_PHASE3_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
_phase3_spec = importlib.util.spec_from_file_location(
    "_phase3_test_check_dataset_for_paper_figures",
    _PHASE3_TEST_PATH,
)
assert _phase3_spec is not None and _phase3_spec.loader is not None
_phase3_test = importlib.util.module_from_spec(_phase3_spec)
_phase3_spec.loader.exec_module(_phase3_test)
_write_synth_shard = _phase3_test._write_synth_shard
_manifest_entry = _phase3_test._manifest_entry
_write_manifest = _phase3_test._write_manifest

_SPRINT1_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_sprint1_spec = importlib.util.spec_from_file_location(
    "_sprint1_test_attack_impact_replay_for_paper_figures",
    _SPRINT1_TEST_PATH,
)
assert _sprint1_spec is not None and _sprint1_spec.loader is not None
_sprint1_test = importlib.util.module_from_spec(_sprint1_spec)
_sprint1_spec.loader.exec_module(_sprint1_test)
_stamp_manifest_as_frozen = _sprint1_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _sprint1_test._write_synthetic_release_archive

# ---------------------------------------------------------------------------
# Synthetic Tier-B fixture cube
# ---------------------------------------------------------------------------

# Modest cube to keep Sprints 2-5 bootstrap under a few seconds:
#   2 channels x 3 baselines x 5 (attack, strength) x 3 seeds = 90 shards.
# This is the minimum cube that exercises every figure path:
#   * 2 channels  -> per-channel mean axis is non-trivial
#   * 3 baselines -> Fig 3a/3d overlay all three baseline curves
#   * 5 (attack, strength) tuples spanning all four families
#     (cqi_sinr_bias, oscillatory, targeted_tail, spatial_harq) plus
#     the null reference, so every Fig 3a column has at least one point
#   * 3 seeds     -> bootstrap CI is well-defined (>=2 required)
_SYNTH_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c")
_SYNTH_BASELINES: tuple[str, ...] = ("olla", "salad", "salad_cqi")
_SYNTH_ATTACKS: tuple[tuple[str, float, str], ...] = (
    ("null", 0.0, "strength_db"),
    ("over_report", 6.0, "strength_db"),
    ("oscillatory", 6.0, "amplitude_db"),
    ("targeted_tail", 6.0, "strength_db"),
    ("ri_inflate", 1.0, "strength"),
)
_SYNTH_SEEDS: tuple[int, ...] = (0, 1, 2)

# Per-baseline failure cadence drives a deterministic-but-distinct
# BLER per cell so Fig 3a's per-baseline curves are not degenerate.
_FAIL_EVERY_BY_BASELINE: dict[str, int] = {
    "olla": 3,
    "salad": 5,
    "salad_cqi": 4,
}

# Boccuzzi 2025 Sec. 4.2 numerology: 273 PRB, 12 subcarriers/PRB,
# 11 data symbols/slot after CP/control overhead deduction.
_NUM_PRB: int = 273
_NUM_DATA_SYMBOLS: int = 11
_NUM_RE_PER_DL_SLOT: int = _NUM_PRB * 12 * _NUM_DATA_SYMBOLS

_TDD_DL_SLOTS: int = 28
_TDD_TOTAL_SLOTS: int = 40

# Bootstrap resamples kept low: each Sprint 2-5 emitter calls bootstrap
# once per cell. With (90 shards / 5 seeds) = 18 cells per Sprint 2 and
# similar for the others, n_resamples=128 lands the full Sprint 2-5
# emit in well under a minute. The bit-equality contract is unaffected
# by n_resamples since the figure renders means and CIs that are
# themselves deterministic in the underlying RNG seed.
_TEST_BOOTSTRAP_N: int = 128


def _build_synth_shard_columns() -> dict[str, np.ndarray]:
    """Build the column dict shared across every (channel, attack,
    baseline, seed) shard in the synthetic cube.

    All columns are slot-aligned with ``n_slots = _TDD_TOTAL_SLOTS``
    (40). The ``num_allocated_re`` column carries
    ``_NUM_RE_PER_DL_SLOT`` on each scheduled DL slot so Sprint 2's
    ``bler_outage.empirical_bler`` mask is non-empty (this column is
    not in :func:`_write_synth_shard`'s default set; cf. Sprint 5's
    multi-UE jain shards which add it via ``extra_columns`` for the
    same reason). The ``rank``/``urllc_*`` columns satisfy Sprint 5's
    schema dependency on a Phase 4 column-set.
    """
    is_dl = np.zeros(_TDD_TOTAL_SLOTS, dtype=np.uint8)
    is_dl[:_TDD_DL_SLOTS] = 1
    num_allocated_re = np.where(is_dl.astype(bool), _NUM_RE_PER_DL_SLOT, 0).astype(np.int64)
    rank = np.full(_TDD_TOTAL_SLOTS, 1, dtype=np.int64)
    urllc_present = np.zeros(_TDD_TOTAL_SLOTS, dtype=bool)
    urllc_met = np.zeros(_TDD_TOTAL_SLOTS, dtype=bool)
    return {
        "is_dl_slot": is_dl,
        "num_allocated_re": num_allocated_re,
        "rank": rank,
        "urllc_packet_present": urllc_present,
        "urllc_deadline_met": urllc_met,
    }


def _build_synth_release(out_root: Path) -> Path:
    """Build a synthetic Tier-B v1 frozen release on disk.

    Returns the absolute path of the freeze-stamped release JSON.
    """
    out_dir = out_root / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_columns = _build_synth_shard_columns()
    is_dl = base_columns["is_dl_slot"]

    scenarios: list[dict[str, Any]] = []
    for channel in _SYNTH_CHANNELS:
        for baseline in _SYNTH_BASELINES:
            fail_every = _FAIL_EVERY_BY_BASELINE[baseline]
            for attack, strength_value, strength_field in _SYNTH_ATTACKS:
                # The null reference passes through unmodified
                # (every DL slot decodes), regardless of baseline.
                local_fail = 0 if attack == "null" else fail_every
                for seed in _SYNTH_SEEDS:
                    sid = (
                        f"tierB__ch_{channel}__atk_{attack}__"
                        f"str_{strength_value}__bl_{baseline}__seed_{seed}"
                    )
                    shard = out_dir / f"{sid}.h5"
                    decoded = np.ones(_TDD_TOTAL_SLOTS, dtype=np.uint8)
                    if local_fail > 0:
                        for slot_idx in range(_TDD_TOTAL_SLOTS):
                            if slot_idx % local_fail == 0 and is_dl[slot_idx]:
                                decoded[slot_idx] = 0
                    extra = dict(base_columns)
                    extra["decoded"] = decoded
                    _write_synth_shard(
                        shard,
                        n_slots=_TDD_TOTAL_SLOTS,
                        mcs_value=27,
                        num_data_symbols=_NUM_DATA_SYMBOLS,
                        extra_columns=extra,
                    )
                    scenarios.append(
                        _manifest_entry(
                            scenario_id=sid,
                            shard_path=shard,
                            tier="B",
                            channel=channel,
                            attack=attack,
                            baseline=baseline,
                            seed=seed,
                            strength_value=strength_value,
                            strength_field=strength_field,
                        )
                    )

    manifest_path = _write_manifest(
        out_dir, sweep_name="sprint6_paper_figures", scenarios=scenarios
    )
    pre_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
    release_path = _write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_sha,
        frozen_at=frozen_at,
        sweep_name="sprint6_paper_figures",
        n_scenarios=len(scenarios),
    )
    return release_path


# ---------------------------------------------------------------------------
# Session-scoped fixtures: build release + run Sprint 2-5 emitters once
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synth_release_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the synthetic Tier-B v1 release once per test module.

    The release is built in a module-scoped tmp dir; downstream
    fixtures (the Sprint 2-5 emit stage and the Sprint 6 figure
    stage) share this release.
    """
    out_root = tmp_path_factory.mktemp("sprint6_release")
    return _build_synth_release(out_root)


@pytest.fixture(scope="module")
def emitted_rq1_dir(
    synth_release_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Run the four Sprint 2-5 emitters against ``synth_release_path``
    and return the ``rq1/`` directory containing
    ``per_attack_metrics/``, ``rue_table.json``,
    ``three_way_separation.json``, and ``jain_fairness.json``.
    """
    out_root = tmp_path_factory.mktemp("sprint6_results")
    rq1_dir = out_root / "rq1"

    release = load_frozen_release(synth_release_path)
    emit_per_attack_metrics_table(
        release,
        output_dir=rq1_dir,
        n_resamples=_TEST_BOOTSTRAP_N,
    )
    emit_rue_table(
        release,
        output_dir=out_root,
        n_resamples=_TEST_BOOTSTRAP_N,
        tier="B",
    )
    emit_three_way_separation_table(
        release,
        output_dir=out_root,
        n_resamples=_TEST_BOOTSTRAP_N,
        tier="B",
    )
    emit_jain_fairness_table(
        release,
        output_dir=out_root,
        n_resamples=_TEST_BOOTSTRAP_N,
        tier=None,
    )

    # Sanity: every Sprint 2-5 deliverable is present. If a future
    # refactor splits these emitters, this is the failure surface.
    assert (rq1_dir / "per_attack_metrics").is_dir()
    assert (rq1_dir / "per_attack_metrics" / "index.json").is_file()
    assert (rq1_dir / "rue_table.json").is_file()
    assert (rq1_dir / "three_way_separation.json").is_file()
    assert (rq1_dir / "jain_fairness.json").is_file()
    return rq1_dir


@pytest.fixture(scope="module")
def emitted_figures_dir(
    emitted_rq1_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Path:
    """Run the Sprint 10 Phase A figure pipeline once per module.

    Emits the full post-Sprint-10 figure set:

    * ``fig_1.{svg,pdf,png}`` -- Sprint 10 Phase A multi-metric
      attack-success signature catalog (the post-Sprint-10 paper
      Fig. 1).
    * ``v95/fig_3a.{svg,pdf,png}`` -- pre-Sprint-10 Fig. 3(a) BLER
      / outage panel, preserved in a ``v95`` subdir as the byte-
      equality regression anchor.
    * ``fig_3d.{svg,pdf,png}`` -- Sprint 6 RUE family panel
      (Sprint 10 Phase B will rewrite this as Fig. 2; for now the
      Sprint 6 emit is the canonical).

    The script entry points are called directly (not via the CLI)
    so the return values can be asserted on. The CLI path is
    exercised separately in :class:`TestPaperFigureCli`.
    """
    out_root = tmp_path_factory.mktemp("sprint10_figures")
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig_1(input_dir=emitted_rq1_dir, output_dir=fig_dir)
    make_fig_3a_v95(input_dir=emitted_rq1_dir, output_dir=fig_dir)
    make_fig_3d(input_dir=emitted_rq1_dir, output_dir=fig_dir)
    return fig_dir


# ---------------------------------------------------------------------------
# 1. Loader structural tests
# ---------------------------------------------------------------------------


class TestFigureLoaders:
    """Structural tests for the four loaders in
    :mod:`attacks.impact.figures`. Each loader is a pure
    JSON-plus-SHA reader; the tests pin the contract that downstream
    Sprint 6 builders depend on (payload shape, recomputed SHA-256
    matches on-disk file, ``schema_version`` stamps).
    """

    def test_load_per_attack_metrics_dir_round_trip(
        self,
        emitted_rq1_dir: Path,
    ) -> None:
        bundle = load_per_attack_metrics_dir(emitted_rq1_dir / "per_attack_metrics")
        assert isinstance(bundle, dict)
        assert "index" in bundle
        assert "by_triple" in bundle
        assert "source_sha256" in bundle
        # Index points to N >= 1 file and every (channel, attack,
        # baseline) triple is loaded.
        assert len(bundle["index"]["files"]) >= 1
        assert len(bundle["by_triple"]) >= 1
        # Spot-check schema_version stamp on one record. Sprint 2
        # established the ``p4s2.v1`` shape; Sprint 10 Phase D.1.a
        # bumped to ``p4s10.v1`` when ``PerCellMetrics`` gained
        # ``allocator`` and ``selective_aggregation`` for the MIMO
        # selective per-attack-metrics fix. Accept either so the
        # assertion holds against legacy archives as well (mirrors
        # the rue_table tuple-accept below).
        sample_triple = next(iter(bundle["by_triple"].values()))
        assert sample_triple.get("schema_version", "").startswith(("p4s2", "p4s10"))

    def test_load_rue_table_round_trip(
        self,
        emitted_rq1_dir: Path,
    ) -> None:
        bundle = load_rue_table(emitted_rq1_dir / "rue_table.json")
        assert "payload" in bundle
        assert "source_sha256" in bundle
        assert "by_cell" in bundle
        # Recomputed SHA matches the file we just hashed.
        on_disk = sha256_of_file(emitted_rq1_dir / "rue_table.json")
        assert bundle["source_sha256"] == on_disk
        # Schema version stamp pins the rue_emitter contract. Sprint 3
        # established the ``p4s3.v1`` shape; Sprint 10 Phase C bumped
        # to ``p4s10.v1`` when ``PerCellRUE`` gained ``allocator`` and
        # ``selective_aggregation`` for the MIMO selective fix. Accept
        # either so the assertion holds against legacy archives as well.
        assert bundle["payload"].get("schema_version", "").startswith(("p4s3", "p4s10"))

    def test_load_three_way_separation_round_trip(
        self,
        emitted_rq1_dir: Path,
    ) -> None:
        bundle = load_three_way_separation(emitted_rq1_dir / "three_way_separation.json")
        assert "payload" in bundle
        assert "source_sha256" in bundle
        on_disk = sha256_of_file(emitted_rq1_dir / "three_way_separation.json")
        assert bundle["source_sha256"] == on_disk
        assert bundle["payload"].get("schema_version", "").startswith("p4s4")

    def test_load_jain_fairness_round_trip(
        self,
        emitted_rq1_dir: Path,
    ) -> None:
        bundle = load_jain_fairness(emitted_rq1_dir / "jain_fairness.json")
        assert "payload" in bundle
        assert "source_sha256" in bundle
        on_disk = sha256_of_file(emitted_rq1_dir / "jain_fairness.json")
        assert bundle["source_sha256"] == on_disk
        assert bundle["payload"].get("schema_version", "").startswith("p4s5")

    def test_loader_raises_on_missing_input(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_rue_table(tmp_path / "does_not_exist.json")
        with pytest.raises(FileNotFoundError):
            load_three_way_separation(tmp_path / "does_not_exist.json")
        with pytest.raises(FileNotFoundError):
            load_jain_fairness(tmp_path / "does_not_exist.json")
        with pytest.raises(FileNotFoundError):
            load_per_attack_metrics_dir(tmp_path / "missing_dir")


# ---------------------------------------------------------------------------
# 2. End-to-end emit tests
# ---------------------------------------------------------------------------


class TestPaperFigureEmit:
    """Tests for :func:`make_fig_1`, :func:`make_fig_3a_v95`, and
    :func:`make_fig_3d` against the synthetic Sprint 2-5 fixtures.
    Asserts the output trio (svg, pdf, png) lands at the expected
    paths and that returned SHA-256s match on-disk files.
    """

    def test_fig_1_emits_three_format_trio(
        self,
        emitted_figures_dir: Path,
    ) -> None:
        """Sprint 10 Phase A: the post-Sprint-10 paper figure lands at
        ``<output_dir>/fig_1.{svg,pdf,png}`` (top-level, alongside
        ``fig_metadata.json``).
        """
        for fmt in ("svg", "pdf", "png"):
            path = emitted_figures_dir / f"{FIG_1_FILENAME_STEM}.{fmt}"
            assert path.is_file(), f"missing fig_1.{fmt}"
            assert path.stat().st_size > 0

    def test_fig_3a_v95_emits_three_format_trio(
        self,
        emitted_figures_dir: Path,
    ) -> None:
        """Sprint 10 Phase A: the v95 archive of the pre-Sprint-10
        Fig. 3(a) lands at ``<output_dir>/v95/fig_3a.{svg,pdf,png}``
        (one level deeper than the post-Sprint-10 figure set so it
        does not collide).
        """
        for fmt in ("svg", "pdf", "png"):
            path = emitted_figures_dir / "v95" / f"{FIG_3A_FILENAME_STEM}.{fmt}"
            assert path.is_file(), f"missing v95/fig_3a.{fmt}"
            assert path.stat().st_size > 0

    def test_fig_3d_emits_three_format_trio(
        self,
        emitted_figures_dir: Path,
    ) -> None:
        for fmt in ("svg", "pdf", "png"):
            path = emitted_figures_dir / f"{FIG_3D_FILENAME_STEM}.{fmt}"
            assert path.is_file(), f"missing fig_3d.{fmt}"
            assert path.stat().st_size > 0

    def test_fig_1_curve_count_matches_panel_shape(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        # Sprint 10 Phase A: Fig. 1 ``n_curves`` is the cube-shape
        # attempt count, invariant to data density. Panels (a)-(c)
        # contribute one curve per baseline = 3 each. Panel (d) crosses
        # the allocator axis and contributes baselines x allocators
        # = 3 x 2 = 6. Total = 3 + 3 + 3 + 6 = 15. This is a property
        # of the panel definitions in FIG_PANEL_1_AXES, not of the
        # input cube, so the synthetic fixture and the real archive
        # both yield 15.
        result = make_fig_1(input_dir=emitted_rq1_dir, output_dir=tmp_path)
        assert result["n_curves"] == 15

    def test_fig_3a_v95_curve_count_matches_baselines_x_families(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        # The pre-Sprint-10 cube shape: 3 baselines x 4 families = 12.
        result = make_fig_3a_v95(input_dir=emitted_rq1_dir, output_dir=tmp_path)
        assert result["n_curves"] == len(DEFAULT_BASELINES) * len(DEFAULT_ATTACK_FAMILIES)

    def test_fig_3d_curve_count_matches_panels_x_baselines_x_families(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        result = make_fig_3d(input_dir=emitted_rq1_dir, output_dir=tmp_path)
        # Fig 3d overlays one curve per (panel, baseline, family)
        # triple. 4 panels x 3 baselines x 4 families = 48.
        expected = len(DEFAULT_RUE_PANELS) * len(DEFAULT_BASELINES) * len(DEFAULT_ATTACK_FAMILIES)
        assert result["n_curves"] == expected

    def test_returned_sha_matches_on_disk_files(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        result = make_fig_1(input_dir=emitted_rq1_dir, output_dir=tmp_path)
        for fmt in ("svg", "pdf", "png"):
            path = result["paths"][fmt]
            on_disk = sha256_of_file(path)
            assert result["sha256"][fmt] == on_disk


# ---------------------------------------------------------------------------
# 3. Bit-equality acceptance gate -- THE Sprint 6 headline tests
# ---------------------------------------------------------------------------


def _re_render_and_hash_svg(
    *,
    fig_factory_kwargs: dict[str, Any],
    fig_factory: Any,
    fmt: str = "svg",
    svg_subpath: str | None = None,
) -> str:
    """Re-render a figure into a tempdir under ``fig_factory_kwargs``
    and return the SHA-256 of the named-format output.

    Used by the bit-equality tests to compare against the canonical
    emit byte-stably.

    Parameters
    ----------
    svg_subpath
        Optional path under the tempdir to read the SVG from instead
        of the factory's returned path. Used by the v95 bit-equality
        test, which writes into a ``v95`` subdirectory; the factory
        returns a path into that subdir so this kwarg is informational
        (it documents the expected layout in the test) -- the helper
        still reads from ``result["paths"][fmt]``.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tdir:
        out = Path(tdir)
        result = fig_factory(output_dir=out, **fig_factory_kwargs)
        path = result["paths"][fmt]
        if svg_subpath is not None:
            # Sanity check that the factory landed where we expected.
            # The factory return is the source of truth for the read;
            # the subpath argument is for human-readable test
            # documentation and as a guardrail against silent path
            # drift.
            expected_path = out / svg_subpath
            assert (
                path.resolve() == expected_path.resolve()
            ), f"figure factory landed at {path}, expected {expected_path}"
        return sha256_of_file(path)


class TestPaperFigureBitEquality:
    """The Sprint 6 headline acceptance gate. Each method re-renders
    the named figure into a fresh temp directory and asserts the
    SVG output is byte-equal to the canonical emit.

    The bit-equality contract is **SVG-only**. The figure module
    canonicalizes the SVG via :func:`canonicalize_svg_bytes` (strips
    the ``<dc:date>`` block, the matplotlib metadata block, and the
    matplotlib signature comment) and forces ``svg.fonttype="path"``
    so glyphs render as paths and are font-cache-independent. PDF
    metadata is zeroed best-effort (``CreationDate=None``,
    ``ModDate=None``, ``Producer=""``) but cross-version PDF byte
    stability requires a fixed matplotlib patch version, so PDF is
    explicitly excluded from this gate. PNG depends on libpng patch
    version and is also excluded.
    """

    def test_fig_1_bit_equality(
        self,
        emitted_rq1_dir: Path,
        emitted_figures_dir: Path,
    ) -> None:
        """Sprint 10 Phase A acceptance gate: Fig. 1 SVG re-renders
        byte-equal.

        The post-Sprint-10 paper figure is the load-bearing artifact
        for the INFOCOM 2026 submission; this is THE test the Phase 4
        Sprint 10 Phase A delivery rests on.
        """
        canonical_path = emitted_figures_dir / f"{FIG_1_FILENAME_STEM}.svg"
        assert canonical_path.is_file(), (
            "canonical fig_1.svg missing -- emitted_figures_dir fixture "
            "did not produce expected artifacts"
        )
        canonical_sha = sha256_of_file(canonical_path)
        rerender_sha = _re_render_and_hash_svg(
            fig_factory=make_fig_1,
            fig_factory_kwargs={"input_dir": emitted_rq1_dir},
            fmt="svg",
        )
        assert rerender_sha == canonical_sha, (
            f"Fig 1 SVG bit-equality failed: "
            f"canonical={canonical_sha[:16]}... "
            f"rerender={rerender_sha[:16]}..."
        )

    def test_fig_3a_v95_bit_equality(
        self,
        emitted_rq1_dir: Path,
        emitted_figures_dir: Path,
    ) -> None:
        """Sprint 10 Phase A: the pre-Sprint-10 Fig. 3(a) is preserved
        as a v95 archive at ``v95/fig_3a.svg`` and continues to
        re-render byte-equal even after Sprint 10 Phase A widens
        :data:`attacks.impact.figures.DEFAULT_CHANNELS`.

        This anchors the v95 channel-pin (``DEFAULT_CHANNELS_V95``)
        works as intended -- without the pin the byte stream would
        shift the moment a new channel was added to the manifest.
        """
        canonical_path = emitted_figures_dir / "v95" / f"{FIG_3A_FILENAME_STEM}.svg"
        assert canonical_path.is_file(), (
            "canonical v95/fig_3a.svg missing -- emitted_figures_dir "
            "fixture did not produce expected artifacts"
        )
        canonical_sha = sha256_of_file(canonical_path)
        rerender_sha = _re_render_and_hash_svg(
            fig_factory=make_fig_3a_v95,
            fig_factory_kwargs={"input_dir": emitted_rq1_dir},
            fmt="svg",
            svg_subpath="v95/fig_3a.svg",
        )
        assert rerender_sha == canonical_sha, (
            f"v95 Fig 3(a) SVG bit-equality failed: "
            f"canonical={canonical_sha[:16]}... "
            f"rerender={rerender_sha[:16]}..."
        )

    def test_fig_3d_bit_equality(
        self,
        emitted_rq1_dir: Path,
        emitted_figures_dir: Path,
    ) -> None:
        """Sprint 6 acceptance gate (preserved through Phase A): Fig.
        3(d) SVG re-renders byte-equal. Phase B will rewrite this as
        Fig. 2; until then the Sprint 6 emit is the canonical.
        """
        canonical_path = emitted_figures_dir / f"{FIG_3D_FILENAME_STEM}.svg"
        assert canonical_path.is_file(), (
            "canonical fig_3d.svg missing -- emitted_figures_dir fixture "
            "did not produce expected artifacts"
        )
        canonical_sha = sha256_of_file(canonical_path)
        rerender_sha = _re_render_and_hash_svg(
            fig_factory=make_fig_3d,
            fig_factory_kwargs={"input_dir": emitted_rq1_dir},
            fmt="svg",
        )
        assert rerender_sha == canonical_sha, (
            f"Fig 3(d) SVG bit-equality failed: "
            f"canonical={canonical_sha[:16]}... "
            f"rerender={rerender_sha[:16]}..."
        )

    def test_three_consecutive_renders_all_byte_equal(
        self,
        emitted_rq1_dir: Path,
    ) -> None:
        """Stronger convergence check: three consecutive Fig. 1
        renders into three different tempdirs all produce the same
        SVG SHA. Catches non-determinism that would only surface on
        the third invocation (rare, but mpl has historically had
        defaults-cache races).
        """
        shas = [
            _re_render_and_hash_svg(
                fig_factory=make_fig_1,
                fig_factory_kwargs={"input_dir": emitted_rq1_dir},
                fmt="svg",
            )
            for _ in range(3)
        ]
        assert len(set(shas)) == 1, f"Fig 1 SVG SHA drifted across 3 renders: {shas}"


# ---------------------------------------------------------------------------
# 4. CLI subprocess gate -- the literal `--check-bit-equality` invocation
# ---------------------------------------------------------------------------


class TestPaperFigureCli:
    """Exercises ``scripts/10_make_paper_figures.py`` as a subprocess
    with ``--check-bit-equality``, the literal command named in
    ``DEVELOPMENT.md`` Sec. Sprint 6. Asserts return code zero, the
    full output file set, and metadata coverage.
    """

    def test_cli_check_bit_equality_returns_zero(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        fig_dir = tmp_path / "figures"
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(emitted_rq1_dir),
            "--output-dir",
            str(fig_dir),
            "--check-bit-equality",
            "--quiet",
        ]
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert (
            result.returncode == 0
        ), f"CLI exited {result.returncode}: stdout={result.stdout!r} stderr={result.stderr!r}"

    def test_cli_emits_full_output_set(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        fig_dir = tmp_path / "figures"
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(emitted_rq1_dir),
            "--output-dir",
            str(fig_dir),
            "--quiet",
        ]
        subprocess.run(cmd, check=True, timeout=300)

        # Sprint 10 Phase A: the top-level output set carries fig_1
        # and fig_3d (Phase B will rewrite fig_3d as Fig. 2). The
        # v95 archive lives one level deeper.
        expected_top = {
            f"{FIG_1_FILENAME_STEM}.svg",
            f"{FIG_1_FILENAME_STEM}.pdf",
            f"{FIG_1_FILENAME_STEM}.png",
            f"{FIG_3D_FILENAME_STEM}.svg",
            f"{FIG_3D_FILENAME_STEM}.pdf",
            f"{FIG_3D_FILENAME_STEM}.png",
            FIG_METADATA_FILENAME,
        }
        actual_top = {p.name for p in fig_dir.iterdir() if p.is_file()}
        assert expected_top.issubset(
            actual_top
        ), f"missing top-level outputs: {expected_top - actual_top}"

        # v95 archive must also land under output_dir/v95/.
        v95_dir = fig_dir / "v95"
        assert v95_dir.is_dir(), "v95 archive subdir missing"
        expected_v95 = {
            f"{FIG_3A_FILENAME_STEM}.svg",
            f"{FIG_3A_FILENAME_STEM}.pdf",
            f"{FIG_3A_FILENAME_STEM}.png",
        }
        actual_v95 = {p.name for p in v95_dir.iterdir() if p.is_file()}
        assert expected_v95.issubset(
            actual_v95
        ), f"missing v95 outputs: {expected_v95 - actual_v95}"

    def test_cli_returns_two_on_missing_input_dir(
        self,
        tmp_path: Path,
    ) -> None:
        """Negative path: missing ``--input-dir`` should exit 2,
        not 1, so a CI gate can distinguish missing-input from
        bit-equality drift.
        """
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(tmp_path / "does_not_exist"),
            "--output-dir",
            str(tmp_path / "figures"),
            "--quiet",
        ]
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 2


# ---------------------------------------------------------------------------
# 5. Phase 8 stub gate -- Fig 3(b) and Fig 3(c) MUST raise
# ---------------------------------------------------------------------------


class TestStubsRaiseForPhase8:
    """The make_fig_3b and make_fig_3c entry points are
    Phase-8-deliverable placeholders (PPO-ZT-LA dependency). They
    MUST raise ``NotImplementedError`` until Phase 7 lands the agent
    artifact. A regression that silently no-ops these would make
    Sprint 6 falsely look complete.
    """

    def test_make_fig_3b_raises_notimplemented(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(NotImplementedError, match="Phase 8 deliverable"):
            make_fig_3b(input_dir=emitted_rq1_dir, output_dir=tmp_path)

    def test_make_fig_3c_raises_notimplemented(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(NotImplementedError, match="Phase 8 deliverable"):
            make_fig_3c(input_dir=emitted_rq1_dir, output_dir=tmp_path)


# ---------------------------------------------------------------------------
# 6. fig_metadata.json schema gate
# ---------------------------------------------------------------------------


class TestFigMetadataSchema:
    """Pin the structural contract on ``fig_metadata.json`` so a
    downstream consumer (paper-build or release archive) can rely on
    it without inspecting the figure module's internals.
    """

    def test_metadata_carries_schema_version_and_hashsalt(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        fig_dir = tmp_path / "figures"
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(emitted_rq1_dir),
            "--output-dir",
            str(fig_dir),
            "--quiet",
        ]
        subprocess.run(cmd, check=True, timeout=300)
        meta = json.loads((fig_dir / FIG_METADATA_FILENAME).read_text())
        # Sprint 10 Phase A bumped the schema version. Asserting on
        # the new stamp ensures the figure module and the consumer
        # contract are in sync.
        assert meta["schema_version"] == "p4s10.v1"
        assert meta["hashsalt"] == MATPLOTLIB_HASHSALT
        assert meta.get("matplotlib_version")
        assert meta["timestamp"] == BIT_EQUALITY_TIMESTAMP
        # The four Sprint 2-5 source tables must all be referenced.
        for key in (
            "per_attack_metrics",
            "rue_table",
            "three_way_separation",
            "jain_fairness",
        ):
            assert key in meta["sources"], f"missing source: {key}"
        # Sprint 10 Phase A: the provenance seed must be recorded.
        assert meta["rng_seeds"].get("sprint_10_phase_a_provenance") == 17

    def test_metadata_sources_use_basenames_not_absolute(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        fig_dir = tmp_path / "figures"
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(emitted_rq1_dir),
            "--output-dir",
            str(fig_dir),
            "--quiet",
        ]
        subprocess.run(cmd, check=True, timeout=300)
        meta = json.loads((fig_dir / FIG_METADATA_FILENAME).read_text())
        for source_key, source_record in meta["sources"].items():
            if not isinstance(source_record, dict):
                continue
            for record_key in ("path", "filename"):
                value = source_record.get(record_key)
                if value is None:
                    continue
                assert (
                    "/" not in value and "\\" not in value
                ), f"source {source_key}.{record_key} is not a basename: {value!r}"

    def test_metadata_figure_records_carry_per_format_sha(
        self,
        emitted_rq1_dir: Path,
        tmp_path: Path,
    ) -> None:
        fig_dir = tmp_path / "figures"
        cmd = [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "10_make_paper_figures.py"),
            "--input-dir",
            str(emitted_rq1_dir),
            "--output-dir",
            str(fig_dir),
            "--quiet",
        ]
        subprocess.run(cmd, check=True, timeout=300)
        meta = json.loads((fig_dir / FIG_METADATA_FILENAME).read_text())
        # Sprint 10 Phase A: figure_record keys are fig_1, fig_3a_v95,
        # fig_3d (the post-Sprint-10 set). The v95 record carries an
        # explicit ``subdir`` field ("v95") so a downstream consumer
        # can resolve the on-disk path as
        # ``output_dir / subdir / filename``. The top-level records
        # omit ``subdir`` (or carry an empty string).
        for fig_key in ("fig_1", "fig_3a_v95", "fig_3d"):
            assert fig_key in meta["figures"], f"missing figure record: {fig_key}"
            record = meta["figures"][fig_key]
            for fmt in ("svg", "pdf", "png"):
                assert fmt in record, f"{fig_key} missing {fmt} record"
                fmt_record = record[fmt]
                # SHA-256 is 64 hex chars.
                assert len(fmt_record["sha256"]) == 64
                # Filename is basename-only; subdir (if present)
                # contains any path separators.
                assert "/" not in fmt_record["filename"]
                assert "\\" not in fmt_record["filename"]
                subdir = fmt_record.get("subdir", "")
                on_disk_path = fig_dir / subdir / fmt_record["filename"]
                assert on_disk_path.is_file(), f"{fig_key}/{fmt} not found at {on_disk_path}"
                on_disk_sha = hashlib.sha256(on_disk_path.read_bytes()).hexdigest()
                assert fmt_record["sha256"] == on_disk_sha
        # The v95 record must specifically carry subdir="v95".
        for fmt in ("svg", "pdf", "png"):
            assert meta["figures"]["fig_3a_v95"][fmt].get("subdir") == "v95"
