"""Revision Sprint R3.1 unit tests -- Gate-1 full-release f_ch coverage.

Exercises the ``--full-release`` mode of
``scripts/infra/check_fch_source_coverage.py`` on fixture manifests
built entirely in ``tmp_path``: tiny HDF5 shards written through the
REAL :func:`harness.schema.save_trace_hdf5` writer, fixture channel
YAMLs carrying each ``source_family``, and a manifest.json in the
generator's ``manifest_format_version: v1`` shape.

The Gate-1 contract under test (DEFENSE_PEER_REVIEW.md Sprint R3.1):

  * ``test_full_release_mixed_manifest_passes`` -- the happy path:
    AWGN exact-sentinel, selective PHY, analytic exact-sentinel, and
    two RT channels each non-sentinel on BOTH the selectivity and
    deep-fade axes; the absent doc-named ``cdl_a_rt`` surfaces as a
    WARNING, never a silent pass or a hard failure.
  * ``test_per_rt_channel_regression_not_masked_by_sibling`` -- the
    load-bearing strengthening over the R0.4 smoke gate: a fully
    sentinel RT channel FAILS even when a sibling RT channel is
    non-sentinel. This is exactly the per-cell RT regression a
    small-N smoke shard can miss.
  * ``test_rt_deep_fade_count_zero_still_passes`` -- pins the R0.2
    physics finding: ``n_deep_fade_subcarriers == 0`` on every
    urban-canyon record is EXPECTED (max fade depth ~1.2 dB is
    structurally below the 10 dB threshold) and must never fail the
    deep-fade axis, whose predicate is p10-vs-x_t deviation.

The negative suite proves every new violation branch fires: AWGN
selectivity/p10 violations, analytic p10 violation, per-channel
deep-fade-axis flatness, LFS pointer stubs, escalated doc-named RT
absence, and the PARTIAL banner. Numpy + h5py only; torch-free,
sionna-free; identical in sandbox and on host.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from harness.schema import (  # noqa: E402
    FCH_SENTINELS,
    WheatleyCSIRecord,
    save_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Checker-script loader (test_fch_source_coverage.py idiom)
# ---------------------------------------------------------------------------


def _import_checker_module() -> Any:
    script_path = _REPO_ROOT / "scripts" / "infra" / "check_fch_source_coverage.py"
    assert script_path.is_file(), f"checker script missing: {script_path}"
    mod_name = "_r31_fch_full_release_checker"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

_N_SLOTS = 8


def _sinr_true(slot_idx: int) -> float:
    """The fixture's channel-grounded SINR trajectory (dB)."""
    return 10.0 + slot_idx * 0.25


def _make_record(slot_idx: int, *, fch: dict[str, float | int]) -> WheatleyCSIRecord:
    """Fully populated record with an explicit Block 10."""
    rank_value = 1 + (slot_idx % 2)
    is_dl = slot_idx % 4 != 0
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=0,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
        is_attacked=False,
        sinr_true_db=_sinr_true(slot_idx),
        sinr_measured_db_honest=_sinr_true(slot_idx) + 0.1,
        cqi_honest=int(8 + slot_idx % 4),
        sinr_reconstructed_db_honest=_sinr_true(slot_idx) - 0.5,
        spectral_efficiency_honest=2.4063,
        cqi_attacked=int(8 + slot_idx % 4),
        sinr_reconstructed_db_attacked=_sinr_true(slot_idx) - 0.5,
        spectral_efficiency_attacked=2.4063,
        harq_feedback=int((slot_idx % 3) - 1),
        bler_predicted=0.05,
        decoded=bool(slot_idx % 4 != 3),
        mcs=int(12 + slot_idx % 8),
        rank=int(rank_value),
        num_allocated_re=(3003 if is_dl else 0),
        num_prb=(273 if is_dl else 0),
        num_data_symbols=(11 if is_dl else 0),
        code_rate=float(0.505 if is_dl else 0.0),
        is_dl_slot=bool(is_dl),
        olla_offset_db=0.5,
        salad_sinr_estimate_db=0.0,
        urllc_packet_present=bool(slot_idx % 5 == 0),
        urllc_deadline_met=bool(slot_idx % 5 == 0 and slot_idx % 4 != 3),
        ri_honest=int(rank_value),
        ri_attacked=int(rank_value),
        pmi_honest=int(slot_idx % 8),
        pmi_attacked=int(slot_idx % 8),
        harq_tampered=False,
        is_dl_layer_count=int(rank_value if is_dl else 0),
        **fch,
    )


def _fch_awgn_exact(slot_idx: int) -> dict[str, float | int]:
    """Computed-AWGN block: five exact sentinels; p10 == x_t exactly."""
    fch = dict(FCH_SENTINELS)
    fch["sinr_deep_fade_p10_db"] = _sinr_true(slot_idx)
    return fch


def _fch_rt_selective(slot_idx: int, *, p10_gap_db: float = 1.2) -> dict[str, float | int]:
    """Non-sentinel RT block: selective AND deep-fade-deviant.

    ``n_deep_fade_subcarriers`` stays 0 on purpose -- the R0.2 physics
    finding says the count is structurally zero on the urban-canyon
    grid, and the Gate-1 deep-fade axis must not key on it.
    """
    return {
        "sinr_selectivity_std_db": 0.6,
        "sinr_deep_fade_p10_db": _sinr_true(slot_idx) - p10_gap_db,
        "sinr_freq_spread_db": 1.2,
        "coherence_slot_corr": 0.97,
        "sinr_time_delta_db": 0.25 if slot_idx > 0 else 0.0,
        "n_deep_fade_subcarriers": 0,
    }


def _fch_rt_selective_flat_p10(slot_idx: int) -> dict[str, float | int]:
    """Selectivity axis fires, deep-fade axis flat (p10 == x_t)."""
    fch = _fch_rt_selective(slot_idx)
    fch["sinr_deep_fade_p10_db"] = _sinr_true(slot_idx)
    return fch


def _write_shard(
    path: Path,
    *,
    fch_source: str,
    fch_of_slot: Any,
    n_slots: int = _N_SLOTS,
) -> None:
    records = [_make_record(t, fch=fch_of_slot(t)) for t in range(n_slots)]
    save_trace_hdf5(
        path,
        records,
        run_metadata={"scenario_id": path.stem, "fch_source": fch_source},
        compression=None,
    )


def _write_channel_yaml(configs_root: Path, channel: str, body: str) -> None:
    channels_dir = configs_root / "channels"
    channels_dir.mkdir(parents=True, exist_ok=True)
    (channels_dir / f"{channel}.yaml").write_text(body, encoding="utf-8")


def _manifest_entry(scenario_id: str, channel: str, shard_path: Path) -> dict[str, Any]:
    return {
        "scenario_id": scenario_id,
        "tier": "B",
        "online_eligible": False,
        "shard_path": str(shard_path),
        "provenance_path": None,
        "n_records": _N_SLOTS,
        "slot_count": _N_SLOTS,
        "wall_clock_seconds": 0.0,
        "shard_sha256": None,
        "scenario_tuple": {"channel": channel},
        "error": None,
    }


def _write_manifest(manifest_dir: Path, entries: list[dict[str, Any]]) -> Path:
    manifest = {
        "manifest_format_version": "v1",
        "schema_version": "1.5",
        "sweep_name": "r31_fixture",
        "git_commit": "test",
        "versions": {"pytest": "fixture"},
        "n_scenarios": len(entries),
        "scenarios": entries,
    }
    path = manifest_dir / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


class _Fixture:
    """A configurable full-release fixture set in tmp_path."""

    def __init__(self, tmp_path: Path) -> None:
        self.mod = _import_checker_module()
        self.configs_root = tmp_path / "configs"
        self.shard_dir = tmp_path / "manifests" / "fixture"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.entries: list[dict[str, Any]] = []

    def add_shard(
        self,
        scenario_id: str,
        channel: str,
        *,
        source_family: str,
        fch_source: str,
        fch_of_slot: Any,
    ) -> Path:
        yaml_body = f"channel_id: 0\nsource_family: {source_family}\n"
        _write_channel_yaml(self.configs_root, channel, yaml_body)
        shard = self.shard_dir / f"{scenario_id}.h5"
        _write_shard(shard, fch_source=fch_source, fch_of_slot=fch_of_slot)
        self.entries.append(_manifest_entry(scenario_id, channel, shard))
        return shard

    def add_stub(self, scenario_id: str, channel: str, *, source_family: str) -> Path:
        yaml_body = f"channel_id: 0\nsource_family: {source_family}\n"
        _write_channel_yaml(self.configs_root, channel, yaml_body)
        stub = self.shard_dir / f"{scenario_id}.h5"
        stub.write_bytes(
            b"version https://git-lfs.github.com/spec/v1\n"
            b"oid sha256:" + b"0" * 64 + b"\nsize 12345\n"
        )
        self.entries.append(_manifest_entry(scenario_id, channel, stub))
        return stub

    def run(self, **kwargs: Any) -> Any:
        manifest_path = _write_manifest(self.shard_dir, self.entries)
        manifest = self.mod.load_manifest(manifest_path)
        return self.mod.check_fch_full_release(
            manifest,
            manifest_dir=manifest_path.parent,
            configs_root=self.configs_root,
            **kwargs,
        )

    def manifest_path(self) -> Path:
        return _write_manifest(self.shard_dir, self.entries)


def _build_green_fixture(tmp_path: Path) -> _Fixture:
    """AWGN + selective PHY + analytic + both urban-canyon RT channels."""
    fx = _Fixture(tmp_path)
    fx.add_shard(
        "awgn_scn",
        "awgn",
        source_family="phy",
        fch_source="sionna_truth",
        fch_of_slot=_fch_awgn_exact,
    )
    fx.add_shard(
        "tdl_scn",
        "tdl_c_fx",
        source_family="phy",
        fch_source="sionna_truth",
        fch_of_slot=_fch_rt_selective,
    )
    fx.add_shard(
        "analytic_scn",
        "gauss_fx",
        source_family="analytic",
        fch_source="analytic_sentinel",
        fch_of_slot=lambda _t: dict(FCH_SENTINELS),
    )
    fx.add_shard(
        "uc_scn",
        "urban_canyon_multiue",
        source_family="rt",
        fch_source="sionna_truth",
        fch_of_slot=_fch_rt_selective,
    )
    fx.add_shard(
        "uc_mimo_scn",
        "urban_canyon_multiue_mimo",
        source_family="rt",
        fch_source="sionna_truth",
        fch_of_slot=_fch_rt_selective,
    )
    return fx


# ---------------------------------------------------------------------------
# Happy path + doc-named roll call
# ---------------------------------------------------------------------------


class TestFullReleaseHappyPath:
    def test_full_release_mixed_manifest_passes(self, tmp_path: Path) -> None:
        fx = _build_green_fixture(tmp_path)
        report = fx.run()
        assert report.passed, report.failures
        assert report.n_checked == 5
        assert report.rt_channels_seen == (
            "urban_canyon_multiue",
            "urban_canyon_multiue_mimo",
        )
        # cdl_a_rt is doc-named but contributes zero scenarios to the
        # v1 sweep: a WARNING for adjudication, never a hard failure.
        assert any("cdl_a_rt" in w for w in report.warnings)
        assert not report.partial

    def test_rt_deep_fade_count_zero_still_passes(self, tmp_path: Path) -> None:
        """R0.2 physics finding: the count is NOT the deep-fade axis."""
        fx = _build_green_fixture(tmp_path)
        report = fx.run()
        assert report.passed, report.failures
        # The fixture's RT blocks carry n_deep_fade_subcarriers == 0 on
        # every record by construction (see _fch_rt_selective); a green
        # verdict proves the axis keys on p10-vs-x_t deviation.

    def test_require_rt_channels_escalates_absence(self, tmp_path: Path) -> None:
        fx = _build_green_fixture(tmp_path)
        report = fx.run(require_rt_channels=("cdl_a_rt",))
        assert not report.passed
        assert any("cdl_a_rt" in f and "escalated" in f for f in report.failures), report.failures


# ---------------------------------------------------------------------------
# Exact-sentinel clause (A)
# ---------------------------------------------------------------------------


class TestExactSentinelClause:
    def test_awgn_nonzero_selectivity_fails(self, tmp_path: Path) -> None:
        fx = _Fixture(tmp_path)

        def bad_awgn(t: int) -> dict[str, float | int]:
            fch = _fch_awgn_exact(t)
            fch["sinr_selectivity_std_db"] = 0.3
            return fch

        fx.add_shard(
            "awgn_scn",
            "awgn",
            source_family="phy",
            fch_source="sionna_truth",
            fch_of_slot=bad_awgn,
        )
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        report = fx.run()
        assert not report.passed
        assert any(
            "exact-sentinel violation" in f and "sinr_selectivity_std_db" in f
            for f in report.failures
        ), report.failures

    def test_awgn_p10_deviation_fails(self, tmp_path: Path) -> None:
        fx = _Fixture(tmp_path)

        def bad_awgn(t: int) -> dict[str, float | int]:
            fch = _fch_awgn_exact(t)
            fch["sinr_deep_fade_p10_db"] = _sinr_true(t) - 0.5
            return fch

        fx.add_shard(
            "awgn_scn",
            "awgn",
            source_family="phy",
            fch_source="sionna_truth",
            fch_of_slot=bad_awgn,
        )
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        report = fx.run()
        assert not report.passed
        assert any("AWGN p10 deviates" in f for f in report.failures), report.failures

    def test_awgn_p10_within_atol_passes(self, tmp_path: Path) -> None:
        """The ~1e-6 dB accumulation-order ulp must not trip the gate."""
        fx = _Fixture(tmp_path)

        def ulp_awgn(t: int) -> dict[str, float | int]:
            fch = _fch_awgn_exact(t)
            fch["sinr_deep_fade_p10_db"] = _sinr_true(t) + 1e-6
            return fch

        fx.add_shard(
            "awgn_scn",
            "awgn",
            source_family="phy",
            fch_source="sionna_truth",
            fch_of_slot=ulp_awgn,
        )
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        report = fx.run()
        assert report.passed, report.failures

    def test_analytic_nonzero_p10_fails(self, tmp_path: Path) -> None:
        fx = _Fixture(tmp_path)

        def bad_analytic(_t: int) -> dict[str, float | int]:
            fch = dict(FCH_SENTINELS)
            fch["sinr_deep_fade_p10_db"] = 3.0
            return fch

        fx.add_shard(
            "analytic_scn",
            "gauss_fx",
            source_family="analytic",
            fch_source="analytic_sentinel",
            fch_of_slot=bad_analytic,
        )
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        report = fx.run()
        assert not report.passed
        assert any(
            "exact-sentinel violation" in f and "sinr_deep_fade_p10_db" in f
            for f in report.failures
        ), report.failures


# ---------------------------------------------------------------------------
# Per-RT-channel two-axis clause (B)
# ---------------------------------------------------------------------------


class TestPerRtChannelClause:
    def test_per_rt_channel_regression_not_masked_by_sibling(self, tmp_path: Path) -> None:
        """A sentinel-only RT channel fails even beside a healthy sibling.

        This is the strengthening over the R0.4 smoke gate ('>= 1 RT
        shard non-sentinel'), which a healthy sibling would satisfy.
        """
        fx = _Fixture(tmp_path)
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        fx.add_shard(
            "uc_mimo_scn",
            "urban_canyon_multiue_mimo",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=lambda _t: dict(FCH_SENTINELS),
        )
        report = fx.run()
        assert not report.passed
        assert any(
            "urban_canyon_multiue_mimo" in f and "selectivity axis" in f for f in report.failures
        ), report.failures
        assert any(
            "urban_canyon_multiue_mimo" in f and "deep-fade axis" in f for f in report.failures
        ), report.failures
        # The healthy sibling must not be blamed.
        assert not any(
            "'urban_canyon_multiue'" in f and "axis" in f for f in report.failures
        ), report.failures

    def test_rt_flat_deep_fade_axis_fails(self, tmp_path: Path) -> None:
        """Selectivity firing alone is not enough: p10 flat -> FAIL."""
        fx = _Fixture(tmp_path)
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective_flat_p10,
        )
        report = fx.run()
        assert not report.passed
        assert any(
            "urban_canyon_multiue" in f and "deep-fade axis" in f for f in report.failures
        ), report.failures
        assert not any("selectivity axis" in f for f in report.failures), report.failures

    def test_missing_rt_family_fails(self, tmp_path: Path) -> None:
        fx = _Fixture(tmp_path)
        fx.add_shard(
            "tdl_scn",
            "tdl_c_fx",
            source_family="phy",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        report = fx.run()
        assert not report.passed
        assert any("no rt-family scenario" in f for f in report.failures), report.failures


# ---------------------------------------------------------------------------
# Stubs, partial runs, CLI
# ---------------------------------------------------------------------------


class TestStubsPartialAndCli:
    def test_lfs_pointer_stub_fails(self, tmp_path: Path) -> None:
        fx = _build_green_fixture(tmp_path)
        fx.add_stub("stub_scn", "urban_canyon_multiue", source_family="rt")
        report = fx.run()
        assert not report.passed
        assert any("git-lfs pointer stub" in f for f in report.failures), report.failures

    def test_limit_marks_partial(self, tmp_path: Path) -> None:
        fx = _build_green_fixture(tmp_path)
        report = fx.run(limit=1)
        assert report.partial
        assert report.n_checked == 1

    def test_cli_full_release_pass_exit_zero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fx = _build_green_fixture(tmp_path)
        manifest_path = fx.manifest_path()
        rc = fx.mod.main(
            [
                "--manifest",
                str(manifest_path),
                "--configs-root",
                str(fx.configs_root),
                "--full-release",
                "--progress-every",
                "0",
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0, out
        assert "FULL-RELEASE PASS" in out
        assert "WARNING" in out and "cdl_a_rt" in out

    def test_cli_full_release_fail_exit_one(self, tmp_path: Path) -> None:
        fx = _Fixture(tmp_path)
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=lambda _t: dict(FCH_SENTINELS),
        )
        manifest_path = fx.manifest_path()
        rc = fx.mod.main(
            [
                "--manifest",
                str(manifest_path),
                "--configs-root",
                str(fx.configs_root),
                "--full-release",
                "--progress-every",
                "0",
            ]
        )
        assert rc == 1

    def test_smoke_mode_semantics_unchanged(self, tmp_path: Path) -> None:
        """The R0.4 smoke gate must still PASS where full-release fails.

        A single non-sentinel-selectivity RT shard with a flat p10
        satisfies the smoke contract ('>= 1 RT shard non-sentinel')
        but fails the Gate-1 deep-fade axis: proves the strengthening
        lives ONLY behind --full-release.
        """
        fx = _Fixture(tmp_path)
        fx.add_shard(
            "tdl_scn",
            "tdl_c_fx",
            source_family="phy",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective,
        )
        fx.add_shard(
            "uc_scn",
            "urban_canyon_multiue",
            source_family="rt",
            fch_source="sionna_truth",
            fch_of_slot=_fch_rt_selective_flat_p10,
        )
        manifest_path = fx.manifest_path()
        manifest = fx.mod.load_manifest(manifest_path)
        smoke_report = fx.mod.check_fch_source_coverage(
            manifest,
            manifest_dir=manifest_path.parent,
            configs_root=fx.configs_root,
        )
        assert smoke_report.passed, smoke_report.failures
        full_report = fx.run()
        assert not full_report.passed
