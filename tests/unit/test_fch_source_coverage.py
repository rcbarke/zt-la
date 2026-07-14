"""Revision Sprint R0.4 unit tests -- f_ch source-family coverage check.

Exercises ``scripts/infra/check_fch_source_coverage.py`` on fixture
manifests built entirely in ``tmp_path``: tiny HDF5 shards written
through the REAL :func:`harness.schema.save_trace_hdf5` writer,
fixture channel YAMLs carrying each ``source_family``, and a
manifest.json in the generator's ``manifest_format_version: v1``
shape. The two spec-named tests pin the Gate-0 contract:

  * ``test_all_source_families_emit_fch`` -- every family present in
    the manifest (phy, rt, and analytic) emits all six Block 10
    columns with the correct ``fch_source`` provenance label.
  * ``test_rt_channel_block_non_sentinel`` -- a manifest whose RT
    shard ships the flat sentinel block on every record FAILS: this
    is the fail-loud inverse of the AWGN exact-sentinel gate,
    guarding the scalar-typed RT-cache regression.

The negative suite proves every violation branch fires: missing RT
family, reader-synthesized (pre-1.5) columns masquerading as
coverage, wrong provenance label, non-finite values, errored
manifest entries, and missing shards. Numpy + h5py only; torch-free,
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
    FCH_FIELDS,
    FCH_SENTINELS,
    WheatleyCSIRecord,
    save_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Checker-script loader (test_generate_smoke_fch.py idiom)
# ---------------------------------------------------------------------------


def _import_checker_module() -> Any:
    script_path = _REPO_ROOT / "scripts" / "infra" / "check_fch_source_coverage.py"
    assert script_path.is_file(), f"checker script missing: {script_path}"
    mod_name = "_r04_fch_coverage_checker"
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

#: A deterministic non-sentinel block: strictly positive selectivity is
#: the checker's non-sentinel predicate; the rest are plausible
#: frequency-selective values.
_NON_SENTINEL_FCH: dict[str, float | int] = {
    "sinr_selectivity_std_db": 2.5,
    "sinr_deep_fade_p10_db": 6.0,
    "sinr_freq_spread_db": 9.0,
    "coherence_slot_corr": 0.97,
    "sinr_time_delta_db": 0.4,
    "n_deep_fade_subcarriers": 3,
}


def _make_record(slot_idx: int, *, fch: dict[str, float | int]) -> WheatleyCSIRecord:
    """Fully populated record with an explicit Block 10 (test_harness_schema idiom)."""
    rank_value = 1 + (slot_idx % 2)
    is_dl = slot_idx % 4 != 0
    return WheatleyCSIRecord(
        slot_idx=int(slot_idx),
        seed=0,
        channel_id=0,
        baseline_id=0,
        attack_label_id=0,
        is_attacked=False,
        sinr_true_db=float(10.0 + slot_idx * 0.25),
        sinr_measured_db_honest=float(10.1 + slot_idx * 0.25),
        cqi_honest=int(8 + slot_idx % 4),
        sinr_reconstructed_db_honest=float(9.5 + slot_idx * 0.25),
        spectral_efficiency_honest=2.4063,
        cqi_attacked=int(8 + slot_idx % 4),
        sinr_reconstructed_db_attacked=float(9.5 + slot_idx * 0.25),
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


def _write_shard(
    path: Path,
    *,
    fch_source: str,
    fch: dict[str, float | int],
    n_slots: int = 8,
) -> None:
    records = [_make_record(t, fch=fch) for t in range(n_slots)]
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
        "n_records": 8,
        "slot_count": 8,
        "wall_clock_seconds": 0.0,
        "shard_sha256": None,
        "scenario_tuple": {"channel": channel},
        "error": None,
    }


def _write_manifest(manifest_dir: Path, entries: list[dict[str, Any]]) -> Path:
    manifest = {
        "manifest_format_version": "v1",
        "schema_version": "1.5",
        "sweep_name": "r04_fixture",
        "git_commit": "test",
        "versions": {"pytest": "fixture"},
        "n_scenarios": len(entries),
        "scenarios": entries,
    }
    path = manifest_dir / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _build_fixture(
    tmp_path: Path,
    *,
    include_rt: bool = True,
    include_analytic: bool = False,
    rt_sentinel_only: bool = False,
) -> tuple[Path, Path, Any]:
    """Build a complete fixture set; returns (manifest_path, configs_root, mod)."""
    mod = _import_checker_module()
    configs_root = tmp_path / "configs"
    shard_dir = tmp_path / "manifests" / "fixture"
    shard_dir.mkdir(parents=True, exist_ok=True)

    _write_channel_yaml(configs_root, "tdl_c_fx", "channel_id: 2\nsource_family: phy\n")
    entries: list[dict[str, Any]] = []

    phy_shard = shard_dir / "phy_shard.h5"
    _write_shard(phy_shard, fch_source="sionna_truth", fch=_NON_SENTINEL_FCH)
    entries.append(_manifest_entry("phy_scn", "tdl_c_fx", phy_shard))

    if include_rt:
        _write_channel_yaml(configs_root, "cdl_a_rt_fx", "channel_id: 4\nsource_family: rt\n")
        rt_shard = shard_dir / "rt_shard.h5"
        rt_fch = dict(FCH_SENTINELS) if rt_sentinel_only else _NON_SENTINEL_FCH
        _write_shard(rt_shard, fch_source="sionna_truth", fch=rt_fch)
        entries.append(_manifest_entry("rt_scn", "cdl_a_rt_fx", rt_shard))

    if include_analytic:
        # No source_family key -> the generator's "analytic" default.
        _write_channel_yaml(configs_root, "gauss_fx", "channel_id: 0\n")
        an_shard = shard_dir / "analytic_shard.h5"
        _write_shard(an_shard, fch_source="analytic_sentinel", fch=dict(FCH_SENTINELS))
        entries.append(_manifest_entry("analytic_scn", "gauss_fx", an_shard))

    manifest_path = _write_manifest(shard_dir, entries)
    return manifest_path, configs_root, mod


def _run_checker(manifest_path: Path, configs_root: Path, mod: Any) -> Any:
    manifest = mod.load_manifest(manifest_path)
    return mod.check_fch_source_coverage(
        manifest,
        manifest_dir=manifest_path.parent,
        configs_root=configs_root,
    )


# ---------------------------------------------------------------------------
# Spec-named tests
# ---------------------------------------------------------------------------


class TestFchSourceCoverage:
    def test_all_source_families_emit_fch(self, tmp_path: Path) -> None:
        """Happy path: phy, rt, and analytic families all pass with the
        correct provenance labels; the whole-manifest report passes."""
        manifest_path, configs_root, mod = _build_fixture(
            tmp_path, include_rt=True, include_analytic=True
        )
        report = _run_checker(manifest_path, configs_root, mod)
        assert report.families_seen == ("analytic", "phy", "rt")
        assert all(s.passed for s in report.shard_reports), [
            s.failures for s in report.shard_reports if not s.passed
        ]
        assert report.passed, report.failures

    def test_rt_channel_block_non_sentinel(self, tmp_path: Path) -> None:
        """An RT shard shipping the flat sentinel block on every record
        must fail the whole gate -- the scalar-typed-RT-cache regression
        guard. The per-shard checks still pass (columns present, finite,
        provenance correct); the failure is the manifest-level
        non-sentinel invariant."""
        manifest_path, configs_root, mod = _build_fixture(
            tmp_path, include_rt=True, rt_sentinel_only=True
        )
        report = _run_checker(manifest_path, configs_root, mod)
        rt_reports = [s for s in report.shard_reports if s.source_family == "rt"]
        assert rt_reports and rt_reports[0].passed
        assert not rt_reports[0].non_sentinel
        assert not report.passed
        assert any("sentinel-only" in msg for msg in report.failures)


# ---------------------------------------------------------------------------
# Negative-branch coverage
# ---------------------------------------------------------------------------


class TestFchSourceCoverageNegative:
    def test_missing_rt_family_fails(self, tmp_path: Path) -> None:
        """Gate 0 must not go green on PHY-only coverage."""
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=False)
        report = _run_checker(manifest_path, configs_root, mod)
        assert not report.passed
        assert any("PHY-only" in msg for msg in report.failures)

    def test_pre_1_5_shard_synthesized_sentinels_do_not_count(self, tmp_path: Path) -> None:
        """Strip Block 10 from the RT shard's HDF5 and downgrade its
        schema attr: load_trace_hdf5 will synthesize sentinel columns,
        but the checker's raw-presence check must still fail loud."""
        import h5py

        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=True)
        rt_shard = manifest_path.parent / "rt_shard.h5"
        with h5py.File(rt_shard, "r+") as f:
            for name in FCH_FIELDS:
                del f[name]
            f.attrs["schema_version"] = "1.4"
        report = _run_checker(manifest_path, configs_root, mod)
        rt_reports = [s for s in report.shard_reports if s.source_family == "rt"]
        assert rt_reports and not rt_reports[0].passed
        assert any("physically absent" in msg for msg in rt_reports[0].failures)
        assert any("schema_version" in msg for msg in rt_reports[0].failures)
        assert not report.passed

    def test_wrong_fch_source_label_fails(self, tmp_path: Path) -> None:
        """An RT shard labelled analytic_sentinel violates the R0.3
        provenance contract even when its columns are populated."""
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=True)
        rt_shard = manifest_path.parent / "rt_shard.h5"
        rt_shard.unlink()
        _write_shard(rt_shard, fch_source="analytic_sentinel", fch=_NON_SENTINEL_FCH)
        report = _run_checker(manifest_path, configs_root, mod)
        rt_reports = [s for s in report.shard_reports if s.source_family == "rt"]
        assert rt_reports and not rt_reports[0].passed
        assert any("fch_source" in msg for msg in rt_reports[0].failures)
        assert not report.passed

    def test_non_finite_fch_value_fails(self, tmp_path: Path) -> None:
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=True)
        phy_shard = manifest_path.parent / "phy_shard.h5"
        phy_shard.unlink()
        bad = dict(_NON_SENTINEL_FCH)
        bad["sinr_freq_spread_db"] = float("nan")
        _write_shard(phy_shard, fch_source="sionna_truth", fch=bad)
        report = _run_checker(manifest_path, configs_root, mod)
        phy_reports = [s for s in report.shard_reports if s.source_family == "phy"]
        assert phy_reports and not phy_reports[0].passed
        assert any("non-finite" in msg for msg in phy_reports[0].failures)
        assert not report.passed

    def test_errored_manifest_entry_fails(self, tmp_path: Path) -> None:
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=True)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["scenarios"].append(
            {
                "scenario_id": "boom_scn",
                "scenario_tuple": {"channel": "tdl_c_fx"},
                "shard_path": None,
                "error": "RuntimeError: synthetic",
            }
        )
        report = mod.check_fch_source_coverage(
            manifest,
            manifest_dir=manifest_path.parent,
            configs_root=configs_root,
        )
        assert not report.passed
        assert any("generation error" in msg for msg in report.failures)

    def test_missing_shard_on_disk_fails(self, tmp_path: Path) -> None:
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=True)
        (manifest_path.parent / "phy_shard.h5").unlink()
        report = _run_checker(manifest_path, configs_root, mod)
        phy_reports = [s for s in report.shard_reports if s.source_family == "phy"]
        assert phy_reports and not phy_reports[0].passed
        assert any("missing on disk" in msg for msg in phy_reports[0].failures)
        assert not report.passed

    def test_resolve_source_family_default_and_unknown(self, tmp_path: Path) -> None:
        mod = _import_checker_module()
        configs_root = tmp_path / "configs"
        _write_channel_yaml(configs_root, "nokey_fx", "channel_id: 0\n")
        assert mod.resolve_source_family("nokey_fx", configs_root=configs_root) == "analytic"
        _write_channel_yaml(configs_root, "bogus_fx", "source_family: warp\n")
        with pytest.raises(ValueError, match="unknown source_family"):
            mod.resolve_source_family("bogus_fx", configs_root=configs_root)
        with pytest.raises(FileNotFoundError):
            mod.resolve_source_family("absent_fx", configs_root=configs_root)


# ---------------------------------------------------------------------------
# CLI exit codes
# ---------------------------------------------------------------------------


class TestCoverageCli:
    def test_cli_pass_exit_zero(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        manifest_path, configs_root, mod = _build_fixture(
            tmp_path, include_rt=True, include_analytic=True
        )
        rc = mod.main(["--manifest", str(manifest_path), "--configs-root", str(configs_root)])
        out = capsys.readouterr().out
        assert rc == 0
        # The gate script parses exactly these verdict lines for its DoD
        # "PHY/RT smoke shard validated" log records -- pin them here so
        # a print-format drift cannot silently blind the gate.
        assert "shard PASS" in out and "family=phy" in out
        assert "family=rt" in out and "non-sentinel" in out

    def test_cli_fail_exit_one(self, tmp_path: Path) -> None:
        manifest_path, configs_root, mod = _build_fixture(tmp_path, include_rt=False)
        rc = mod.main(["--manifest", str(manifest_path), "--configs-root", str(configs_root)])
        assert rc == 1

    def test_cli_bad_manifest_exit_two(self, tmp_path: Path) -> None:
        mod = _import_checker_module()
        bad = tmp_path / "manifest.json"
        bad.write_text('{"manifest_format_version": "v0"}\n', encoding="utf-8")
        assert mod.main(["--manifest", str(bad)]) == 2
        assert mod.main(["--manifest", str(tmp_path / "nope.json")]) == 2
