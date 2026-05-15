"""Integration test for Phase 4 Sprint 10 Phase C paper-artifact driver.

Exercises ``scripts/11_make_paper_artifacts.py`` end-to-end against a
small synthetic ``results/rq1/`` archive (assembled in a tmp dir) and
asserts:

* The driver exits 0 and emits every artifact the spec calls for.
* The emit is byte-stable across two consecutive runs against the
  same input archive (the Phase C bit-equality contract).
* The ``tables_metadata.json`` index correctly lists every emitted
  file with a SHA-256 that matches the on-disk file.
* The ``--check-bit-equality`` flag exits 0 against a freshly-
  emitted archive.

The synthetic archive is intentionally minimal: one cell per table
shape so the per-table builders fall through without exception. The
test does NOT verify numerical correctness (that's the unit-test
suite's job); it verifies the I/O surface and bit-equality contract.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Synthetic archive
# ---------------------------------------------------------------------------


_RELEASE_BLOCK = {
    "manifest_sha256": "ab" * 32,
    "short_sha": "ab" * 6,
    "sweep_name": "v1_test",
    "schema_version": "1.4",
    "n_scenarios": 4,
    "frozen_at": "2026-05-15T00:00:00Z",
}


def _write_synthetic_archive(root: Path) -> None:
    """Materialize a minimal results/rq1/ archive under ``root``."""
    root.mkdir(parents=True, exist_ok=True)

    rue = {
        "schema_version": "p4s10.v1",
        "release": _RELEASE_BLOCK,
        "bootstrap": {
            "n_resamples": 4096,
            "ci_level": 0.95,
            "rng_seed_per_cell": 5,
            "rng_seed_directional": 6,
        },
        "scheduling_window": {},
        "tier": "A",
        "per_cell": [
            {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "strength_field": "strength_db",
                "strength_value": 0.0,
                "n_seeds": 5,
                "seeds": [0, 1, 2, 3, 4],
                "rue_sched_mean": 0.4091,
                "rue_sched_ci_lower": 0.4054,
                "rue_sched_ci_upper": 0.4130,
                "rue_sched_per_seed": [0.41] * 5,
                "rue_good_mean": 0.3981,
                "rue_good_ci_lower": 0.3939,
                "rue_good_ci_upper": 0.4019,
                "rue_good_per_seed": [0.4] * 5,
                "rue_waste_mean": 0.0110,
                "rue_waste_ci_lower": 0.0101,
                "rue_waste_ci_upper": 0.0120,
                "rue_waste_per_seed": [0.01] * 5,
                "delta_rue_good_mean": float("nan"),
                "delta_rue_good_ci_lower": float("nan"),
                "delta_rue_good_ci_upper": float("nan"),
                "delta_rue_good_per_seed": [],
                "bootstrap_n_resamples": 4096,
                "bootstrap_ci_level": 0.95,
                "bootstrap_rng_seed": 5,
                "allocator": None,
                "selective_aggregation": None,
            },
        ],
        "directional": [],
    }
    (root / "rue_table.json").write_text(json.dumps(rue, indent=2), encoding="utf-8")

    jain = {
        "schema_version": "p4s8.v1",
        "release": _RELEASE_BLOCK,
        "tier": "A",
        "cells": [
            {
                "allocator": "pf",
                "attack": "null",
                "n_shards": 5,
                "shard_ids": ["tierA__ch_urban_canyon_multiue__atk_null"],
                "headline_ci": {"mean": 0.999, "lower": 0.998, "upper": 1.0},
                "prb_jain_ci": {"mean": 0.95, "lower": 0.93, "upper": 0.97},
            },
            {
                "allocator": "pf",
                "attack": "over_report",
                "n_shards": 5,
                "shard_ids": ["tierA__ch_urban_canyon_multiue__atk_over_report"],
                "headline_ci": {"mean": 0.93, "lower": 0.91, "upper": 0.95},
                "prb_jain_ci": {"mean": 0.9, "lower": 0.88, "upper": 0.92},
            },
        ],
    }
    (root / "jain_fairness.json").write_text(json.dumps(jain, indent=2), encoding="utf-8")

    flat_cell = {
        "schema_version": "p4s9_9.v1",
        "release": _RELEASE_BLOCK,
        "verdicts": [
            {
                "verdict_class": "harq_path_invariant",
                "coordinate": {
                    "channel": "awgn",
                    "attack": "over_report",
                    "baseline": "salad",
                },
                "evidence": {
                    "columns": ["bler_observed", "mcs", "harq_feedback"],
                    "byte_equal": True,
                    "all_zeros_sha256": "00" * 32,
                    "diff_sha256": "00" * 32,
                    "n_seeds": 5,
                    "n_slots_per_seed": 200,
                },
                "n_seeds": 5,
                "precondition_check": "ok",
            },
            {
                "verdict_class": "no_op_strength_anchor",
                "coordinate": {
                    "channel": "awgn",
                    "attack": "over_report",
                    "baseline": "olla",
                },
                "evidence": {"columns": []},
                "n_seeds": 5,
                "precondition_check": "ok",
            },
        ],
    }
    (root / "flat_cell_attestation.json").write_text(
        json.dumps(flat_cell, indent=2), encoding="utf-8"
    )

    three_way = {
        "schema_version": "p4s4.v1",
        "release": _RELEASE_BLOCK,
        "contrasts": [
            {
                "channel": "awgn",
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "olla_vs_vanilla_salad": {
                    "double_difference_mean": 0.21,
                    "double_difference_ci_lower": 0.15,
                    "double_difference_ci_upper": 0.27,
                },
                "olla_vs_salad_with_cqi": {
                    "double_difference_mean": 0.08,
                    "double_difference_ci_lower": 0.02,
                    "double_difference_ci_upper": 0.14,
                },
                "salad_cqi_transient": {
                    "channel": "awgn",
                    "attack": "over_report",
                    "baseline": "salad_cqi",
                    "delta_mean": 0.03,
                    "delta_ci_lower": 0.01,
                    "delta_ci_upper": 0.05,
                    "delta_per_seed": [0.02, 0.03, 0.04, 0.03, 0.03],
                    "n_seeds": 5,
                    "seeds": [0, 1, 2, 3, 4],
                    "window_start": 0,
                    "window_end": 50,
                    "bootstrap_n_resamples": 4096,
                    "bootstrap_ci_level": 0.95,
                    "bootstrap_rng_seed": 7,
                },
                "overlap": {"distinguishable": True},
                "vanilla_salad_mcs_immunity": {"immune": True},
            }
        ],
    }
    (root / "three_way_separation.json").write_text(
        json.dumps(three_way, indent=2), encoding="utf-8"
    )

    pa_dir = root / "per_attack_metrics"
    pa_dir.mkdir()
    pa_payload = {
        "schema_version": "p4s2.v1",
        "channel": "awgn",
        "attack_family": "cqi_sinr_bias",
        "baseline": "olla",
        "cells": [
            {
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "bler_mean": 0.55,
                "bler_ci_lower": 0.5,
                "bler_ci_upper": 0.6,
                "outage_prob": 0.6,
                "mcs_variance": 12.3,
                "recovery_time_slots_mean": 4.2,
            }
        ],
    }
    (pa_dir / "awgn_cqi_sinr_bias_olla.json").write_text(
        json.dumps(pa_payload, indent=2), encoding="utf-8"
    )
    pa_index = {
        "schema_version": "p4s2.v1",
        "release": _RELEASE_BLOCK,
        "files": [
            {
                "filename": "awgn_cqi_sinr_bias_olla.json",
                "channel": "awgn",
                "attack_family": "cqi_sinr_bias",
                "baseline": "olla",
                "sha256": hashlib.sha256(
                    (pa_dir / "awgn_cqi_sinr_bias_olla.json").read_bytes()
                ).hexdigest(),
            }
        ],
    }
    (pa_dir / "index.json").write_text(json.dumps(pa_index, indent=2), encoding="utf-8")


def _write_synthetic_configs(root: Path) -> None:
    """Materialize a minimal configs/ tree under ``root``."""
    (root / "channels").mkdir(parents=True)
    (root / "channels" / "awgn.yaml").write_text("name: awgn\n")
    (root / "attacks").mkdir()
    (root / "attacks" / "null.yaml").write_text(
        "name: null\nstrength:\n  field: strength_db\n  grid: [0.0]\n"
    )
    (root / "attacks" / "over_report.yaml").write_text(
        "name: over_report\nstrength:\n  field: strength_db\n  grid: [0.0, 9.0]\n"
    )
    (root / "baselines").mkdir()
    (root / "baselines" / "olla.yaml").write_text("name: olla\n")
    (root / "sweep").mkdir()
    (root / "sweep" / "v1.yaml").write_text("blocks: []\n")


def _run_driver(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the Phase C driver as a subprocess. Returns the
    CompletedProcess. Working directory is the repo root."""
    repo_root = Path(__file__).resolve().parents[2]
    env_pythonpath = str(repo_root / "src")
    cmd = [sys.executable, str(repo_root / "scripts" / "11_make_paper_artifacts.py"), *args]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": env_pythonpath, "PATH": "/usr/bin:/bin"},
        check=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_driver_emits_full_artifact_set(tmp_path: Path) -> None:
    input_dir = tmp_path / "rq1"
    output_dir = tmp_path / "out"
    configs_root = tmp_path / "configs"
    _write_synthetic_archive(input_dir)
    _write_synthetic_configs(configs_root)

    result = _run_driver(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--configs-root",
            str(configs_root),
            "--quiet",
        ]
    )
    assert result.returncode == 0, result.stderr

    expected_files = {
        "table_1_attack_success_contrasts.csv",
        "table_1_attack_success_contrasts.md",
        "table_1_attack_success_contrasts.tex",
        "table_2_multiue_jain_fairness.csv",
        "table_2_multiue_jain_fairness.md",
        "table_2_multiue_jain_fairness.tex",
        "table_3_rue_waste_across_threats.csv",
        "table_3_rue_waste_across_threats.md",
        "table_3_rue_waste_across_threats.tex",
        "dataset_description.tex",
        "dataset_description.md",
        "dataset_axes_table.csv",
        "dataset_axes_table.md",
        "dataset_axes_table.tex",
        "discussion_metrics.json",
        "tables_metadata.json",
    }
    actual = {p.name for p in output_dir.iterdir()}
    assert expected_files <= actual, f"missing: {expected_files - actual}"


def test_driver_is_byte_stable_across_runs(tmp_path: Path) -> None:
    input_dir = tmp_path / "rq1"
    configs_root = tmp_path / "configs"
    _write_synthetic_archive(input_dir)
    _write_synthetic_configs(configs_root)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    for out in (out_a, out_b):
        r = _run_driver(
            [
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(out),
                "--configs-root",
                str(configs_root),
                "--quiet",
            ]
        )
        assert r.returncode == 0, r.stderr

    for f in out_a.iterdir():
        b = out_b / f.name
        assert b.is_file(), f"missing in second emit: {f.name}"
        assert f.read_bytes() == b.read_bytes(), f"byte mismatch on {f.name}"


def test_tables_metadata_sha256s_match_files(tmp_path: Path) -> None:
    input_dir = tmp_path / "rq1"
    output_dir = tmp_path / "out"
    configs_root = tmp_path / "configs"
    _write_synthetic_archive(input_dir)
    _write_synthetic_configs(configs_root)

    r = _run_driver(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--configs-root",
            str(configs_root),
            "--quiet",
        ]
    )
    assert r.returncode == 0, r.stderr

    meta = json.loads((output_dir / "tables_metadata.json").read_text())
    assert meta["schema_version"] == "p4s10.v1"
    assert meta["sprint_10_phase_c_provenance_seed"] == 19
    for fname, block in meta["files"].items():
        path = output_dir / fname
        if not path.is_file():
            # The metadata can include the discussion_metrics entry
            # keyed by name rather than filename; skip those for the
            # filename-shape assertion.
            continue
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert (
            block["sha256"] == actual_sha
        ), f"sha256 mismatch for {fname}: meta={block['sha256']} disk={actual_sha}"


def test_driver_check_bit_equality_passes(tmp_path: Path) -> None:
    input_dir = tmp_path / "rq1"
    output_dir = tmp_path / "out"
    configs_root = tmp_path / "configs"
    _write_synthetic_archive(input_dir)
    _write_synthetic_configs(configs_root)

    # First run: emit canonical artifacts.
    r1 = _run_driver(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--configs-root",
            str(configs_root),
            "--quiet",
        ]
    )
    assert r1.returncode == 0, r1.stderr

    # Second run: --check-bit-equality re-emits to a temp dir and
    # compares sha256s.
    r2 = _run_driver(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--configs-root",
            str(configs_root),
            "--check-bit-equality",
            "--quiet",
        ]
    )
    assert r2.returncode == 0, r2.stderr
