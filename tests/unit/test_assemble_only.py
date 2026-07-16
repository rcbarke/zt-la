"""Unit tests for the Sprint R3.3 ``--assemble-only`` fragment merge.

Exercises ``scripts/04_eval_detection.py::_assemble_only`` and its CLI wiring
on a torch-free host: the mode must emit a metrics payload byte-identical to
the resume path over the same fragments WITHOUT touching HDF5, the bundle
builder, or torch -- and must fail loud (never recompute) on a missing
fragment, on fragments that disagree on ``n_test_slots``, and on a
``--split-prov-from`` reference whose ``split`` block does not match the
manifest-recomputed provenance.

The script is loaded via ``importlib`` (numeric-prefixed CLI module), the
same pattern as ``tests/unit/test_detection_eval_stratify.py``. Torch-touching
helpers (``_load_base_config`` / ``_resolve_ablation_configs`` /
``_load_release_or_none``) are monkeypatched with torch-free fakes; the
fragment reader/writer, split builders, cross-checks, payload construction,
and JSON emission all run for real.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")
_SHA = "cd0bf4a889c0"


def _load_driver() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "04_eval_detection.py"
    spec = importlib.util.spec_from_file_location("assemble_only_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Fakes (torch-free, no HDF5)
# ---------------------------------------------------------------------------


class _FakeRelease:
    """Minimal ``ReleaseLike``: scenarios only; resolve_shard_path forbidden."""

    def __init__(self, scenarios: list[dict[str, Any]]) -> None:
        self._scenarios = scenarios

    @property
    def scenarios(self) -> list[dict[str, Any]]:
        return self._scenarios

    def resolve_shard_path(self, entry: dict[str, Any]) -> Path:  # pragma: no cover
        raise AssertionError("--assemble-only must never resolve a shard path")


def _make_scenarios(n_pair_groups: int = 10) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for g in range(n_pair_groups):
        for attack in ("null", "over_report"):
            tup = {
                "channel": "awgn",
                "attack": attack,
                "strength_field": "over_db" if attack != "null" else None,
                "strength_value": 9.0 if attack != "null" else None,
                "baseline": "olla",
                "traffic": "urllc_low_rate",
                "mobility": "stationary",
                "num_ues": 1,
                "allocator": None,
                "selective_target_ue_id": None,
                "seed": g,
            }
            scenarios.append(
                {"scenario_id": f"grp{g}__{attack}", "scenario_tuple": tup, "pair_group": g}
            )
    return scenarios


def _fake_cfg(name: str = "full_fusion", ablation: str = "full_fusion") -> Any:
    split = SimpleNamespace(
        mode="kfold",
        folds=5,
        seed=0,
        block_policy="pair_group",
        window=10,
        test_fold=0,
        val_fold=None,
        held_out_families=[],
        val_fraction=0.2,
        benign_test_fraction=0.2,
    )
    model = SimpleNamespace(harq_history=None)
    detection = SimpleNamespace(stratify_by=list(_AXES))
    cfg = SimpleNamespace(
        name=name, ablation=ablation, split=split, model=model, detection=detection
    )
    cfg.resolved_ablation = lambda: ablation
    return cfg


def _fragment_report(
    *, checkpoint: str, split_kind: str, n_test_scenarios: int, n_test_slots: int, seed: int
) -> dict[str, Any]:
    return {
        "frozen_theta_trust": 0.5,
        "targeted_tail_predicate_k": 3,
        "oracle_mediated": True,
        "calibration_oracle_mediated": True,
        "checkpoint": checkpoint,
        "calibration": checkpoint.replace(".pt", ".calibration.json"),
        "split_kind": split_kind,
        "n_test_scenarios": n_test_scenarios,
        "n_test_slots": n_test_slots,
        "min_verdicts_floor": 20,
        "bootstrap_resamples": 5000,
        "ci_level": 0.95,
        "ece_bins": 15,
        "cells": {"channel=awgn": {"n_verdicts": 100, "seed_marker": seed}},
        "diagnostic_pooled": {"accuracy": 0.9},
    }


@pytest.fixture()
def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Monkeypatch the torch-touching seams and lay down matched fragments."""
    release = _FakeRelease(_make_scenarios())
    cfg = _fake_cfg()
    monkeypatch.setattr(_DRIVER, "_load_base_config", lambda _path: cfg)
    monkeypatch.setattr(_DRIVER, "_resolve_ablation_configs", lambda _cfg, _arg, _dir: [cfg])
    monkeypatch.setattr(_DRIVER, "_load_release_or_none", lambda _manifest: release)
    monkeypatch.setattr(_DRIVER, "_git_commit_hash", lambda: "deadbeef")

    split = _DRIVER._build_split(release, cfg.split)
    test_ids = _DRIVER._test_ids(split, cfg.split)
    split_kind = _DRIVER._split_kind(split)
    assert test_ids, "fixture split must yield a non-empty test partition"

    output_dir = tmp_path / "rq2"
    pairs_dir = tmp_path / "pairs"
    checkpoint_root = tmp_path / "ckpt"
    n_slots = 4321
    for seed in (0, 1):
        ckpt = _DRIVER._checkpoint_paths(checkpoint_root, cfg.name, cfg.ablation, seed)[
            "checkpoint"
        ]
        _DRIVER._write_pair_fragment(
            pairs_dir,
            ablation=cfg.ablation,
            split_kind=split_kind,
            seed=seed,
            dataset_short_sha=_SHA,
            report=_fragment_report(
                checkpoint=str(ckpt),
                split_kind=split_kind,
                n_test_scenarios=len(test_ids),
                n_test_slots=n_slots,
                seed=seed,
            ),
        )

    split_prov = split.provenance()
    split_prov["partition"] = "test"
    split_prov["n_test_scenarios"] = len(test_ids)
    split_prov["n_test_slots"] = n_slots
    split_prov["test_positive_rate"] = 0.123456
    reference = tmp_path / "reference_metrics.json"
    reference.write_text(
        json.dumps({"split": split_prov}, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    return {
        "cfg": cfg,
        "manifest": manifest,
        "output_dir": output_dir,
        "pairs_dir": pairs_dir,
        "checkpoint_root": checkpoint_root,
        "reference": reference,
        "split_kind": split_kind,
        "n_test_scenarios": len(test_ids),
        "n_slots": n_slots,
        "split_prov": split_prov,
    }


def _argv(w: dict[str, Any], **overrides: str) -> list[str]:
    args = {
        "--manifest": str(w["manifest"]),
        "--ablation": "full_fusion",
        "--seeds": "2",
        "--pairs-dir": str(w["pairs_dir"]),
        "--checkpoint-root": str(w["checkpoint_root"]),
        "--output": str(w["output_dir"]),
        "--dataset-short-sha": _SHA,
        "--split-prov-from": str(w["reference"]),
    }
    args.update(overrides)
    argv = ["--assemble-only"]
    for key, value in args.items():
        argv.extend([key, value])
    return argv


# ---------------------------------------------------------------------------
# Happy path: byte-exact payload, zero shard reads
# ---------------------------------------------------------------------------


def test_assemble_only_emits_full_payload(wired: dict[str, Any]) -> None:
    rc = _DRIVER.main(_argv(wired))
    assert rc == 0

    metrics = json.loads((wired["output_dir"] / "detection_metrics.json").read_text())
    assert metrics["dataset_short_sha"] == _SHA
    assert metrics["git_commit"] == "deadbeef"
    assert metrics["data_path"] == "hdf5"
    assert metrics["split"] == json.loads(json.dumps(wired["split_prov"]))
    grid = metrics["detection_grid"]["full_fusion"][wired["split_kind"]]
    assert set(grid) == {"seed_0", "seed_1"}
    assert grid["seed_0"]["cells"]["channel=awgn"]["seed_marker"] == 0
    assert grid["seed_1"]["n_test_slots"] == wired["n_slots"]

    summary = json.loads((wired["output_dir"] / "emit_summary.json").read_text())
    assert summary["assemble_only"] is True
    assert summary["pairs_resumed"] == 2
    assert summary["pairs_computed"] == 0


def test_assemble_only_is_byte_deterministic(wired: dict[str, Any]) -> None:
    assert _DRIVER.main(_argv(wired)) == 0
    first = (wired["output_dir"] / "detection_metrics.json").read_bytes()
    assert _DRIVER.main(_argv(wired)) == 0
    second = (wired["output_dir"] / "detection_metrics.json").read_bytes()
    assert first == second


def test_assemble_only_defaults_reference_to_existing_output(wired: dict[str, Any]) -> None:
    # First pass (explicit reference) writes the canonical file; a second
    # pass WITHOUT --split-prov-from must reuse it and stay byte-identical.
    assert _DRIVER.main(_argv(wired)) == 0
    first = (wired["output_dir"] / "detection_metrics.json").read_bytes()
    argv = [a for a in _argv(wired) if a != str(wired["reference"])]
    argv.remove("--split-prov-from")
    assert _DRIVER.main(argv) == 0
    assert (wired["output_dir"] / "detection_metrics.json").read_bytes() == first


# ---------------------------------------------------------------------------
# Fail-loud paths (never recompute, never trust a mismatched reference)
# ---------------------------------------------------------------------------


def test_assemble_only_fails_loud_on_missing_fragment(wired: dict[str, Any]) -> None:
    victim = sorted(wired["pairs_dir"].glob("pair__*__seed1.json"))[0]
    victim.unlink()
    rc = _DRIVER.main(_argv(wired))
    assert rc == 1
    assert not (wired["output_dir"] / "detection_metrics.json").exists()


def test_assemble_only_fails_loud_on_n_slots_disagreement(wired: dict[str, Any]) -> None:
    victim = sorted(wired["pairs_dir"].glob("pair__*__seed1.json"))[0]
    payload = json.loads(victim.read_text())
    payload["report"]["n_test_slots"] = wired["n_slots"] + 1
    victim.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rc = _DRIVER.main(_argv(wired))
    assert rc == 1
    assert not (wired["output_dir"] / "detection_metrics.json").exists()


def test_assemble_only_fails_loud_on_reference_mismatch(wired: dict[str, Any]) -> None:
    ref = json.loads(wired["reference"].read_text())
    ref["split"]["n_test_scenarios"] = wired["n_test_scenarios"] + 7
    wired["reference"].write_text(
        json.dumps(ref, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    rc = _DRIVER.main(_argv(wired))
    assert rc == 1
    assert not (wired["output_dir"] / "detection_metrics.json").exists()


def test_assemble_only_fails_loud_without_any_reference(wired: dict[str, Any]) -> None:
    argv = [a for a in _argv(wired) if a != str(wired["reference"])]
    argv.remove("--split-prov-from")
    rc = _DRIVER.main(argv)  # output dir empty: no default reference either
    assert rc == 1
    assert not (wired["output_dir"] / "detection_metrics.json").exists()


def test_assemble_only_rejects_no_resume(wired: dict[str, Any]) -> None:
    rc = _DRIVER.main([*_argv(wired), "--no-resume"])
    assert rc == 2
