"""Phase 6 Sprint 6.2 -- detection-eval driver smoke test.

Exercises ``scripts/04_eval_detection.py`` end-to-end on the LFS-free
vignette-preview path (the Phase-6 counterpart of the Sprint-5.3 training
smoke): train the ablation grid with ``03_train_verifier.py``, then replay the
same vignette corpus through ``04_eval_detection.py`` at each frozen
``theta_trust`` and check the emitted ``detection_metrics.json``.

Asserted
--------
* the driver refuses when neither / both of ``--manifest`` and
  ``--vignette-dir`` are given (exit 2);
* ``--dry-run`` resolves the full ablation grid and reports per-cell
  checkpoint / calibration presence without scoring;
* a real run emits ``detection_metrics.json`` with the *ablation grid as the
  outer axis*, ``split_kind`` inner, ``seed_N`` leaves, per-cell stratified
  metrics, and the diagnostic-only pooled cell;
* the emitted ``frozen_theta_trust`` equals the value the calibrator froze into
  ``<stem>.calibration.json`` (the threshold really is frozen, not recomputed);
* ``detection_metrics.json`` is byte-identical across two eval runs against the
  same checkpoints (the RQ2 byte-equality contract, Sprint 6.3 preview).

torch is required (scoring needs it); the module skips without it, so this runs
on the workstation and no-ops in a torch-free CI shard.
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
_TRAIN_SCRIPT = _REPO_ROOT / "scripts" / "03_train_verifier.py"
_EVAL_SCRIPT = _REPO_ROOT / "scripts" / "04_eval_detection.py"
_CONFIG = _REPO_ROOT / "configs" / "verifier" / "full_fusion.yaml"
_ABLATIONS = (
    "srs_dmrs_only",
    "four_stage_spatial_only",
    "reported_only",
    "harq_only",
    "olla_salad_state_only",
    "full_fusion",
)


# ---------------------------------------------------------------------------
# Synthetic vignette corpus (mirrors the Sprint-5.3 training smoke)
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


@pytest.fixture(scope="module")
def vignette_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic data_samples/ with multiple attack families + honest legs.

    Sized so every stratum cell clears the default ``min_verdicts_floor`` (each
    preview is 60 slots): cqi_sinr_bias pools over_report + under_report (120
    attacked verdicts), targeted_tail 60, benign 120 honest verdicts.
    """
    vdir = tmp_path_factory.mktemp("data_samples")
    attacked = (
        "over_report_olla_awgn_9db_s0",
        "under_report_olla_awgn_9db_s0",
        "targeted_tail_olla_awgn_9db_s0",
    )
    for i, name in enumerate(attacked):
        rec = {"vignette_id": name, "verifier_features": _preview_block(attacked=True, seed=i)}
        (vdir / f"{name}.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    for i, name in enumerate(("null_olla_awgn_s0", "null_olla_awgn_s1")):
        rec = {
            "vignette_id": name,
            "verifier_features": _preview_block(attacked=False, seed=50 + i),
        }
        (vdir / f"{name}.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    return vdir


@pytest.fixture(scope="module")
def checkpoint_root(vignette_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train the full ablation grid once; return the checkpoint root."""
    out = tmp_path_factory.mktemp("verifier_ckpts")
    proc = _run(
        _TRAIN_SCRIPT,
        "--vignette-dir",
        str(vignette_dir),
        "--ablation",
        "all",
        "--seeds",
        "1",
        "--config",
        str(_CONFIG),
        "--output",
        str(out),
    )
    assert proc.returncode == 0, f"training failed:\n{proc.stderr}"
    return out


def _run(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _eval(*args: str) -> subprocess.CompletedProcess[str]:
    return _run(_EVAL_SCRIPT, *args)


# ---------------------------------------------------------------------------
# Argument-surface guards
# ---------------------------------------------------------------------------


def test_eval_requires_exactly_one_data_source(tmp_path: Path) -> None:
    proc = _eval("--output", str(tmp_path / "out"))
    assert proc.returncode == 2
    assert "exactly one" in proc.stderr


def test_eval_rejects_both_sources(vignette_dir: Path, tmp_path: Path) -> None:
    proc = _eval(
        "--manifest",
        str(tmp_path / "nonexistent.json"),
        "--vignette-dir",
        str(vignette_dir),
    )
    assert proc.returncode == 2
    assert "exactly one" in proc.stderr


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def test_eval_dry_run_reports_grid_presence(
    vignette_dir: Path, checkpoint_root: Path, tmp_path: Path
) -> None:
    out = tmp_path / "dry"
    proc = _eval(
        "--vignette-dir",
        str(vignette_dir),
        "--ablation",
        "all",
        "--checkpoint-root",
        str(checkpoint_root),
        "--dry-run",
        "--output",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["data_path"] == "vignette_preview"
    grid = summary["dry_run_grid"]
    assert {g["ablation"] for g in grid} == set(_ABLATIONS)
    # The grid was just trained, so every cell's artifacts are present.
    assert all(g["checkpoint_present"] and g["calibration_present"] for g in grid)


# ---------------------------------------------------------------------------
# Real run
# ---------------------------------------------------------------------------


def _run_eval_grid(vignette_dir: Path, checkpoint_root: Path, out: Path) -> dict[str, Any]:
    proc = _eval(
        "--vignette-dir",
        str(vignette_dir),
        "--ablation",
        "all",
        "--seeds",
        "1",
        "--checkpoint-root",
        str(checkpoint_root),
        "--config",
        str(_CONFIG),
        "--output",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads((out / "detection_metrics.json").read_text(encoding="utf-8"))


def test_eval_emits_ablation_grid_outer_axis(
    vignette_dir: Path, checkpoint_root: Path, tmp_path: Path
) -> None:
    metrics = _run_eval_grid(vignette_dir, checkpoint_root, tmp_path / "rq2")
    assert metrics["sprint"] == "6.2"
    assert metrics["data_path"] == "vignette_preview"
    grid = metrics["detection_grid"]
    # Outer axis: ablation. Inner: split_kind. Leaf: seed_N.
    assert set(grid.keys()) == set(_ABLATIONS)
    for ablation in _ABLATIONS:
        by_split = grid[ablation]
        assert list(by_split.keys()) == ["vignette_preview_smoke"]
        seeds = by_split["vignette_preview_smoke"]
        assert list(seeds.keys()) == ["seed_0"]


def test_eval_cells_are_stratified_with_pooled_diagnostic(
    vignette_dir: Path, checkpoint_root: Path, tmp_path: Path
) -> None:
    metrics = _run_eval_grid(vignette_dir, checkpoint_root, tmp_path / "rq2")
    seed_report = metrics["detection_grid"]["full_fusion"]["vignette_preview_smoke"]["seed_0"]
    cells = seed_report["cells"]
    # attack_family separates cqi_sinr_bias, targeted_tail, benign -> >= 3 cells.
    assert len(cells) >= 3
    families = {cell["stratum"]["attack_family"] for cell in cells.values()}
    assert {"cqi_sinr_bias", "targeted_tail", "benign"} <= families
    # Cell keys are emitted sorted (byte-stability precondition).
    assert list(cells.keys()) == sorted(cells.keys())
    pooled = seed_report["diagnostic_pooled"]
    assert pooled["diagnostic_only"] is True
    assert "roc_auc" in pooled


def test_eval_uses_frozen_theta_from_calibration(
    vignette_dir: Path, checkpoint_root: Path, tmp_path: Path
) -> None:
    metrics = _run_eval_grid(vignette_dir, checkpoint_root, tmp_path / "rq2")
    seed_report = metrics["detection_grid"]["full_fusion"]["vignette_preview_smoke"]["seed_0"]
    calibration_path = Path(seed_report["calibration"])
    frozen = json.loads(calibration_path.read_text(encoding="utf-8"))
    assert seed_report["frozen_theta_trust"] == pytest.approx(frozen["theta_trust"])


def test_eval_detection_metrics_is_byte_identical(
    vignette_dir: Path, checkpoint_root: Path, tmp_path: Path
) -> None:
    out_a = tmp_path / "rq2_a"
    out_b = tmp_path / "rq2_b"
    _run_eval_grid(vignette_dir, checkpoint_root, out_a)
    _run_eval_grid(vignette_dir, checkpoint_root, out_b)
    text_a = (out_a / "detection_metrics.json").read_text(encoding="utf-8")
    text_b = (out_b / "detection_metrics.json").read_text(encoding="utf-8")
    # detection_metrics.json is timing-free (wall_clock lives in emit_summary),
    # so the whole file must be byte-identical across eval runs.
    assert text_a == text_b
