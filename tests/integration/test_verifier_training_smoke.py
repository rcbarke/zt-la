"""Phase 5 Sprint 5.3 -- verifier training-driver smoke test.

Exercises ``scripts/03_train_verifier.py`` end-to-end on the LFS-free
vignette-preview path (Phase 5 DoD: "unit tests pass on vignette-preview
features without the LFS archive"):

* the ``--vignette-dir`` smoke path builds bundles, trains the full Sec. VI
  ablation grid, and writes one checkpoint + provenance JSON per cell plus
  an ``emit_summary.json``;
* the ``--dry-run`` path resolves configs without training;
* the driver refuses when neither / both of ``--manifest`` and
  ``--vignette-dir`` are given;
* the emitted provenance JSON is byte-identical across two runs at a fixed
  seed (the Sprint 5.3 re-run gate).

The driver is invoked as a subprocess so the test covers the real CLI
surface (argparse, exit codes) rather than a hand-stitched ``main(argv=)``.
torch is required (the trainer needs it); the whole module skips without it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "03_train_verifier.py"
_ABLATIONS = (
    "srs_dmrs_only",
    "four_stage_spatial_only",
    "reported_only",
    "harq_only",
    "olla_salad_state_only",
    "full_fusion",
)


# ---------------------------------------------------------------------------
# Synthetic vignette corpus
# ---------------------------------------------------------------------------


def _preview_block(*, attacked: bool, n: int = 60, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bias = 6.0 if attacked else 0.0
    return {
        "feature_source_section": "IV",
        "feature_source_eq": "4",
        "sinr_true_db": rng.normal(10, 2, n).round(4).tolist(),
        "sinr_reconstructed_db_attacked": (rng.normal(10, 2, n) + bias).round(4).tolist(),
        "cqi_attacked": rng.integers(3, 13, n).tolist(),
        "ri_attacked": rng.integers(1, 3, n).tolist(),
        "pmi_attacked": rng.integers(0, 4, n).tolist(),
        "scheduled_rank": rng.integers(1, 3, n).tolist(),
        "n_useful_layers": rng.integers(1, 3, n).tolist(),
        "precoder_mismatch_db": rng.uniform(0, 3, n).round(4).tolist(),
        "per_layer_sinr_db_str": ["10.0,9.0"] * n,
        "harq_feedback": rng.integers(0, 2, n).tolist(),
        "bler_predicted": rng.uniform(0, 0.2, n).round(4).tolist(),
        "olla_offset_db": np.cumsum(rng.normal(0, 0.3, n)).round(4).tolist(),
        "salad_sinr_estimate_db": rng.normal(10, 1, n).round(4).tolist(),
    }


@pytest.fixture
def vignette_dir(tmp_path: Path) -> Path:
    """A synthetic data_samples/ with attacked + null previews."""
    vdir = tmp_path / "data_samples"
    vdir.mkdir()
    attacked = {
        "over_report_olla_awgn_9db_s0": True,
        "oscillatory_olla_awgn_9db_s0": True,
        "targeted_tail_olla_awgn_9db_s0": True,
        "ri_inflate_olla_ucmm_s3_sel0": True,
        "under_report_olla_awgn_9db_s0": True,
    }
    for i, (name, att) in enumerate(attacked.items()):
        rec = {"vignette_id": name, "verifier_features": _preview_block(attacked=att, seed=i)}
        (vdir / f"{name}.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    # Two honest null previews so the detector sees both classes.
    for i, name in enumerate(("null_olla_awgn_s0", "null_olla_awgn_s1")):
        rec = {
            "vignette_id": name,
            "verifier_features": _preview_block(attacked=False, seed=50 + i),
        }
        (vdir / f"{name}.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    return vdir


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_driver_requires_exactly_one_data_source(tmp_path: Path) -> None:
    proc = _run("--output", str(tmp_path / "out"))
    assert proc.returncode == 2
    assert "exactly one" in proc.stderr


def test_driver_dry_run_resolves_all_ablations(vignette_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "dry"
    proc = _run(
        "--vignette-dir", str(vignette_dir), "--ablation", "all", "--dry-run", "--output", str(out)
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["data_path"] == "vignette_preview"
    assert {t["ablation"] for t in summary["trained"]} == set(_ABLATIONS)


def test_driver_dry_run_does_not_read_shards(vignette_dir: Path, tmp_path: Path) -> None:
    # A dry run must NOT build bundles, so it never computes class balance
    # (that requires reading every shard). Its split block must therefore
    # carry no positive_rate key.
    out = tmp_path / "dry"
    proc = _run(
        "--vignette-dir", str(vignette_dir), "--ablation", "all", "--dry-run", "--output", str(out)
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert (
        "train_positive_rate" not in summary["split"]
    ), "dry run computed class balance -- it must not read shards"
    assert "n_vignettes" in summary["split"]


def test_driver_real_run_records_class_balance(vignette_dir: Path, tmp_path: Path) -> None:
    # The real run reports positive_rate so a degenerate single-class split is
    # visible in the emit summary (the class-balance pre-flight).
    out = tmp_path / "train"
    proc = _run(
        "--vignette-dir",
        str(vignette_dir),
        "--ablation",
        "full_fusion",
        "--seeds",
        "1",
        "--output",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert "train_positive_rate" in summary["split"]
    assert 0.0 <= summary["split"]["train_positive_rate"] <= 1.0


def test_driver_trains_full_grid_and_writes_checkpoints(vignette_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "train"
    proc = _run(
        "--vignette-dir",
        str(vignette_dir),
        "--ablation",
        "all",
        "--seeds",
        "1",
        "--config",
        str(_REPO_ROOT / "configs" / "verifier" / "full_fusion.yaml"),
        "--output",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert len(summary["trained"]) == len(_ABLATIONS)

    oracle_by_ablation = {t["ablation"]: t["oracle_mediated"] for t in summary["trained"]}
    # Only channel_ref / four_stage_spatial (and full_fusion) are oracle-mediated.
    assert oracle_by_ablation["srs_dmrs_only"] is True
    assert oracle_by_ablation["four_stage_spatial_only"] is True
    assert oracle_by_ablation["full_fusion"] is True
    assert oracle_by_ablation["reported_only"] is False
    assert oracle_by_ablation["harq_only"] is False
    assert oracle_by_ablation["olla_salad_state_only"] is False

    for ablation in _ABLATIONS:
        cell = out / ablation
        pts = list(cell.glob("*.pt"))
        provs = list(cell.glob("*.provenance.json"))
        assert pts, f"{ablation}: no checkpoint written"
        assert provs, f"{ablation}: no provenance written"


def test_driver_provenance_is_byte_stable(vignette_dir: Path, tmp_path: Path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    for out in (out_a, out_b):
        proc = _run(
            "--vignette-dir",
            str(vignette_dir),
            "--ablation",
            "full_fusion",
            "--seeds",
            "1",
            "--output",
            str(out),
        )
        assert proc.returncode == 0, proc.stderr
    prov_a = next((out_a / "full_fusion").glob("*.provenance.json")).read_text(encoding="utf-8")
    prov_b = next((out_b / "full_fusion").glob("*.provenance.json")).read_text(encoding="utf-8")
    assert prov_a == prov_b, "training provenance is not byte-identical across runs"
