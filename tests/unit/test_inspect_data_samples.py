"""Regression tests for the Sprint 5.3 data_samples feature inspector.

Guards ``scripts/infra/inspect_data_samples_features.py`` against the two
bugs found running it on the real ``data_samples/*.json`` corpus:

* **Self-ingestion.** The inspector writes a report JSON. An earlier version
  wrote it *into* the scanned directory and then, on the next run, globbed it
  back in as a "vignette" -- crashing the feature builder (the report has no
  ``verifier_features`` block). The report now defaults outside the scanned
  dir, is excluded from the glob by name, and any non-vignette JSON is
  skipped. This test asserts a second run is a clean no-crash idempotent
  repeat and that a report deliberately dropped into the scanned dir is
  skipped, not ingested.
* **Filename-stem label guessing.** The real vignette carries ground truth in
  ``metadata.vignette_spec.attack``; the inspector now labels from that
  (falling back to the stem only when metadata is absent).

The inspector is loaded by path (it is a numbered ``scripts/infra`` file, not
an importable package module) and ``main(argv=...)`` is driven directly.
torch is not required (the inspector is numpy-only), so this runs on any host.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INSPECTOR_PATH = _REPO_ROOT / "scripts" / "infra" / "inspect_data_samples_features.py"


def _load_inspector():
    spec = importlib.util.spec_from_file_location("inspect_data_samples_features", _INSPECTOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


inspector = _load_inspector()


# ---------------------------------------------------------------------------
# Real-schema vignette fixture
# ---------------------------------------------------------------------------


def _leg(*, n: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "slot": list(range(n)),
        "sinr_true_db": rng.normal(10, 2, n).round(4).tolist(),
        "mcs": rng.integers(4, 20, n).tolist(),
        "olla_offset_db": np.cumsum(rng.normal(0, 0.3, n)).round(4).tolist(),
        "salad_sinr_estimate_db": rng.normal(10, 1, n).round(4).tolist(),
        "harq_feedback": rng.integers(0, 2, n).tolist(),
        "harq_tampered": rng.integers(0, 2, n).tolist(),
        "bler_predicted": rng.uniform(0, 0.2, n).round(4).tolist(),
        "decoded": rng.integers(0, 2, n).tolist(),
        "urllc_slot_decoded": rng.integers(0, 2, n).tolist(),
    }


def _verifier_features(*, attacked: bool, n: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 7)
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


def _vignette(vid: str, attack: str, *, n: int = 60, seed: int = 0) -> dict[str, Any]:
    """A real-schema vignette record (mirrors vignette_emit output shape)."""
    return {
        "metadata": {
            "vignette_id": vid,
            "n_slots": n,
            "schema_version": "1.4",
            "release_short_sha": "57942482e4f4",
            "vignette_spec": {"attack": attack},
        },
        "numerology": {"numerology_mu": 1, "n_slots": n},
        "scheduling_abstraction": {"tdd_pattern": "DDDU"},
        "null_leg": _leg(n=n, seed=seed),
        "attacked_leg": _leg(n=n, seed=seed + 1),
        "mechanism_verdict": {"predicate_id": "p", "passed": True},
        "verifier_features": _verifier_features(attacked=attack != "null", n=n, seed=seed),
    }


@pytest.fixture
def real_vignette_dir(tmp_path: Path) -> Path:
    vdir = tmp_path / "data_samples"
    vdir.mkdir()
    specs = {
        "harq_tamper_salad_awgn_p025_s0": "harq_tamper",
        "over_report_olla_awgn_9db_s0": "over_report",
        "ri_inflate_olla_ucmm_s3_sel0": "ri_inflate",
        "targeted_tail_olla_awgn_9db_s0": "targeted_tail",
    }
    for i, (vid, attack) in enumerate(specs.items()):
        (vdir / f"{vid}.json").write_text(
            json.dumps(_vignette(vid, attack, seed=i), sort_keys=True), encoding="utf-8"
        )
    return vdir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_inspector_loads_real_schema(real_vignette_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    rc = inspector.main(["--vignette-dir", str(real_vignette_dir), "--output", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_loaded"] == 4
    assert report["n_skipped"] == 0
    assert report["bundle"]["n_scenarios"] == 4


def test_inspector_labels_from_metadata(real_vignette_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    inspector.main(["--vignette-dir", str(real_vignette_dir), "--output", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    by_stem = {r["vignette"]: r for r in report["vignettes"]}
    # harq_tamper is a real registry operator only resolvable from metadata
    # (the stem starts with "harq_tamper" so it agrees here, but ri_inflate's
    # stem also does -- the point is the label comes from vignette_spec.attack).
    assert by_stem["harq_tamper_salad_awgn_p025_s0"]["attack"] == "harq_tamper"
    assert by_stem["ri_inflate_olla_ucmm_s3_sel0"]["attack"] == "ri_inflate"
    assert by_stem["targeted_tail_olla_awgn_9db_s0"]["attack"] == "targeted_tail"


def test_inspector_second_run_does_not_self_ingest(real_vignette_dir: Path, tmp_path: Path) -> None:
    # Write the report INTO the scanned dir (the original crash trigger) and
    # confirm a second run skips it instead of feeding it to the builder.
    in_dir_report = real_vignette_dir / inspector._REPORT_FILENAME
    rc1 = inspector.main(["--vignette-dir", str(real_vignette_dir), "--output", str(in_dir_report)])
    assert rc1 == 0
    assert in_dir_report.is_file()

    rc2 = inspector.main(["--vignette-dir", str(real_vignette_dir), "--output", str(in_dir_report)])
    assert rc2 == 0, "second run crashed on its own report file (self-ingestion regression)"
    report = json.loads(in_dir_report.read_text(encoding="utf-8"))
    assert report["n_loaded"] == 4  # the 4 vignettes, not the report itself


def test_inspector_skips_non_vignette_json(real_vignette_dir: Path, tmp_path: Path) -> None:
    (real_vignette_dir / "bogus.json").write_text('{"not": "a vignette"}', encoding="utf-8")
    out = tmp_path / "report.json"
    rc = inspector.main(["--vignette-dir", str(real_vignette_dir), "--output", str(out)])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    skipped = [r for r in report["vignettes"] if r["status"] == "skipped"]
    assert any(r["vignette"] == "bogus" for r in skipped)
    assert report["n_loaded"] == 4


def test_resolve_attack_prefers_metadata_over_stem() -> None:
    # A stem that would infer "over_report", but metadata says "oscillatory".
    record = {"metadata": {"vignette_spec": {"attack": "oscillatory"}}}
    assert inspector._resolve_attack(record, "over_report_olla_awgn_9db_s0") == "oscillatory"


def test_resolve_attack_falls_back_to_stem() -> None:
    # No metadata block -> stem inference.
    assert inspector._resolve_attack({}, "over_report_olla_awgn_9db_s0") == "over_report"
    assert inspector._resolve_attack({}, "no_known_operator_prefix") == "null"


def test_is_vignette_record_guard() -> None:
    assert inspector._is_vignette_record({"verifier_features": {"cqi_attacked": [1]}})
    assert inspector._is_vignette_record({"sinr_reconstructed_db_attacked": [1.0]})
    assert not inspector._is_vignette_record({"is_attacked": 1, "vignettes": []})
    assert not inspector._is_vignette_record([1, 2, 3])
