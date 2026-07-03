"""Sprint 6.3 -- RQ2 defense-gate unit tests (torch-free, LFS-free).

Builds synthetic ``detection_metrics.json``-shaped payloads spanning the
full six-ablation grid and exercises every gate's pass / fail / skip
branch, the claim-anchor template expansion, the byte-stable report
determinism, and the gate-map YAML's agreement with
:mod:`verifier.ablations`.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from validation.detection_gates import (
    GateError,
    gate_g1_finiteness,
    gate_g1b_label_coverage,
    gate_g2_ablation_directionality,
    gate_g3_targeted_tail_integrity,
    gate_g4_oracle_provenance,
    gate_rq2_claims,
    load_detection_metrics,
    load_gate_map,
    run_rq2_gates,
)
from verifier.ablations import ABLATION_NAMES, is_oracle_mediated

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"

_NAN = float("nan")
_SEEDS = ("seed_0", "seed_1", "seed_2")
_SPLIT = "blocked_kfold"

#: Pooled (false_accept, false_reject) per ablation. full_fusion strictly
#: dominates FA and matches FR, so the default G2 contrast passes.
_POOLED_RATES: dict[str, tuple[float, float]] = {
    "full_fusion": (0.02, 0.003),
    "srs_dmrs_only": (0.13, 0.003),
    "four_stage_spatial_only": (0.70, 0.08),
    "reported_only": (0.35, 0.27),
    "harq_only": (0.48, 0.24),
    "olla_salad_state_only": (0.27, 0.42),
}

#: Family-level false-accept per ablation used for the stratified cells.
#: reported_only is blind to harq_tamper / spatial_ri (high FA), fused low.
_FAMILY_FA: dict[str, dict[str, float]] = {
    "full_fusion": {"harq_tamper": 0.05, "spatial_ri": 0.16, "targeted_tail": 0.0},
    "reported_only": {"harq_tamper": 0.80, "spatial_ri": 0.66, "targeted_tail": 0.54},
    "srs_dmrs_only": {"harq_tamper": 0.20, "spatial_ri": 0.30, "targeted_tail": 0.0},
    "four_stage_spatial_only": {"harq_tamper": 0.75, "spatial_ri": 0.10, "targeted_tail": 0.7},
    "harq_only": {"harq_tamper": 0.10, "spatial_ri": 0.60, "targeted_tail": 0.19},
    "olla_salad_state_only": {"harq_tamper": 0.30, "spatial_ri": 0.55, "targeted_tail": 0.09},
}


def _metric_block(
    value: float,
    n: int,
    *,
    insufficient: bool = False,
    ci: tuple[float, float] | None = None,
) -> dict:
    if insufficient or (isinstance(value, float) and math.isnan(value) and ci is None):
        lo, hi = _NAN, _NAN
    elif ci is not None:
        lo, hi = ci
    else:
        span = 0.01
        lo, hi = max(0.0, value - span), value + span
    return {
        "value": value,
        "ci_lower": lo,
        "ci_upper": hi,
        "n": n,
        "insufficient_n": insufficient,
    }


def _cell(
    *,
    family: str,
    strength: str,
    n_pos: int,
    n_neg: int,
    fa: float,
    fr: float = 0.01,
    tail_events: int = 0,
    tail_miss: float = _NAN,
    oracle: bool = True,
) -> dict:
    n_slots = n_pos + n_neg
    single_class = n_pos == 0 or n_neg == 0
    roc = _metric_block(_NAN if single_class else 0.95, n_slots)
    pr = _metric_block(_NAN if single_class else 0.9, n_slots)
    fa_block = _metric_block(_NAN, 0, insufficient=True) if n_pos == 0 else _metric_block(fa, n_pos)
    fr_block = _metric_block(_NAN, 0, insufficient=True) if n_neg == 0 else _metric_block(fr, n_neg)
    tail_block = (
        _metric_block(_NAN, 0, insufficient=True)
        if tail_events == 0
        else _metric_block(tail_miss, tail_events)
    )
    return {
        "stratum": {
            "channel": "awgn",
            "attack_family": family,
            "strength": strength,
            "baseline_controller": "olla",
            "traffic_profile": "urllc_low_rate_udp",
        },
        "n_slots": n_slots,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_targeted_tail_events": tail_events,
        "roc_auc": roc,
        "pr_auc": pr,
        "false_accept_rate": fa_block,
        "false_reject_rate": fr_block,
        "detection_delay_slots": _metric_block(_NAN, 0, insufficient=True),
        "undetected_episode_fraction": _metric_block(_NAN, 0, insufficient=True),
        "expected_calibration_error": _metric_block(0.02, n_slots),
        "targeted_tail_miss_rate": tail_block,
        "theta_trust": 0.46,
        "min_verdicts_floor": 20,
        "bootstrap_resamples": 5000,
        "ci_level": 0.95,
        "oracle_mediated": oracle,
    }


def _seed_block(ablation: str, seed_idx: int) -> dict:
    fa, fr = _POOLED_RATES[ablation]
    # Tiny deterministic per-seed jitter so bootstrap CIs are nondegenerate.
    jitter = 0.0005 * seed_idx
    fam_fa = _FAMILY_FA[ablation]
    oracle = is_oracle_mediated(ablation)
    cells = {}
    for family, strength, n_pos, n_neg, kwargs in (
        ("benign", "strength_db=0", 0, 400, {}),
        ("cqi_sinr_bias", "strength_db=9", 200, 200, {}),
        ("harq_tamper", "p_flip=0.25", 100, 300, {}),
        ("spatial_ri", "ri_delta=2", 150, 250, {}),
        (
            "targeted_tail",
            "strength_db=9",
            80,
            320,
            {"tail_events": 80, "tail_miss": fam_fa["targeted_tail"]},
        ),
    ):
        fam_rate = fam_fa.get(family, fa)
        key = (
            f"channel=awgn|attack_family={family}|strength={strength}"
            "|baseline_controller=olla|traffic_profile=urllc_low_rate_udp"
        )
        cells[key] = _cell(
            family=family,
            strength=strength,
            n_pos=n_pos,
            n_neg=n_neg,
            fa=min(1.0, fam_rate + jitter),
            oracle=oracle,
            **kwargs,
        )
    pooled = {
        "diagnostic_only": True,
        "note": "pooled diagnostic",
        "n_slots": 2400,
        "n_positive": 530,
        "n_negative": 1870,
        "n_targeted_tail_events": 80,
        "roc_auc": _metric_block(0.99, 2400, ci=(_NAN, _NAN)),
        "pr_auc": _metric_block(0.98, 2400, ci=(_NAN, _NAN)),
        "false_accept_rate": _metric_block(min(1.0, fa + jitter), 530),
        "false_reject_rate": _metric_block(min(1.0, fr + jitter), 1870),
        "detection_delay_slots": _metric_block(0.5, 40, ci=(_NAN, _NAN)),
        "undetected_episode_fraction": _metric_block(0.01, 40),
        "expected_calibration_error": _metric_block(0.004, 2400, ci=(_NAN, _NAN)),
        "targeted_tail_miss_rate": _metric_block(fam_fa["targeted_tail"], 80),
        "theta_trust": 0.46,
        "min_verdicts_floor": 20,
        "bootstrap_resamples": 0,
        "ci_level": 0.95,
        "oracle_mediated": oracle,
    }
    return {
        "frozen_theta_trust": 0.46,
        "targeted_tail_predicate_k": None,
        "oracle_mediated": oracle,
        "calibration_oracle_mediated": oracle,
        "checkpoint": f"/tmp/{ablation}_seed{seed_idx}.pt",
        "calibration": f"/tmp/{ablation}_seed{seed_idx}.calibration.json",
        "split_kind": _SPLIT,
        "n_test_scenarios": 12,
        "n_test_slots": 2400,
        "min_verdicts_floor": 20,
        "bootstrap_resamples": 5000,
        "ci_level": 0.95,
        "ece_bins": 15,
        "cells": cells,
        "diagnostic_pooled": pooled,
    }


def _payload() -> dict:
    grid = {
        ablation: {_SPLIT: {seed: _seed_block(ablation, i) for i, seed in enumerate(_SEEDS)}}
        for ablation in ABLATION_NAMES
    }
    return {
        "phase": 6,
        "sprint": "6.2",
        "task": "verifier_detection_eval",
        "stratify_by": [
            "channel",
            "attack_family",
            "strength",
            "baseline_controller",
            "traffic_profile",
        ],
        "detection_grid": grid,
    }


def _gate_map() -> dict:
    return load_gate_map(_REPO_ROOT / "configs" / "paper" / "detection_gate_map.yaml")


# ---------------------------------------------------------------------------
# RQ2-G1
# ---------------------------------------------------------------------------


class TestG1Finiteness:
    def test_pass_on_well_formed_payload(self) -> None:
        verdict = gate_g1_finiteness(_payload(), _gate_map())
        assert verdict.passed, verdict.failures

    def test_none_value_leak_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_0"]
        key = next(iter(block["cells"]))
        block["cells"][key]["false_accept_rate"]["value"] = None
        verdict = gate_g1_finiteness(payload, _gate_map())
        assert not verdict.passed
        assert any("None" in f or "not a numeric scalar" in f for f in verdict.failures)

    def test_unflagged_nan_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_0"]
        key = next(k for k in block["cells"] if "cqi_sinr_bias" in k)
        block["cells"][key]["false_accept_rate"] = {
            "value": _NAN,
            "ci_lower": _NAN,
            "ci_upper": _NAN,
            "n": 200,
            "insufficient_n": False,
        }
        verdict = gate_g1_finiteness(payload, _gate_map())
        assert not verdict.passed
        assert any("without an insufficient_n flag" in f for f in verdict.failures)

    def test_single_class_roc_nan_is_exempt(self) -> None:
        # The benign cell already carries nan ROC/PR with n_positive == 0.
        verdict = gate_g1_finiteness(_payload(), _gate_map())
        assert verdict.passed, verdict.failures

    def test_insufficient_flag_with_finite_value_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["harq_only"][_SPLIT]["seed_1"]
        key = next(iter(block["cells"]))
        cell = block["cells"][key]
        cell["expected_calibration_error"]["insufficient_n"] = True
        verdict = gate_g1_finiteness(payload, _gate_map())
        assert not verdict.passed
        assert any("flagged insufficient_n" in f for f in verdict.failures)

    def test_count_incoherence_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_2"]
        key = next(iter(block["cells"]))
        block["cells"][key]["n_slots"] = 999
        verdict = gate_g1_finiteness(payload, _gate_map())
        assert not verdict.passed
        assert any("n_positive+n_negative" in f for f in verdict.failures)


# ---------------------------------------------------------------------------
# RQ2-G1b
# ---------------------------------------------------------------------------


class TestG1bLabelCoverage:
    def test_pass_when_every_family_has_positives(self) -> None:
        verdict = gate_g1b_label_coverage(_payload(), _gate_map())
        assert verdict.passed, verdict.failures

    def test_harq_zero_positive_regression_fails(self) -> None:
        # Reproduce the frozen-eval failure mode: every harq_tamper cell
        # carries n_positive == 0 across nonzero strengths.
        payload = _payload()
        for ablation in payload["detection_grid"]:
            for block in payload["detection_grid"][ablation][_SPLIT].values():
                for key, cell in block["cells"].items():
                    if "harq_tamper" not in key:
                        continue
                    cell["n_negative"] = cell["n_slots"]
                    cell["n_positive"] = 0
                    cell["false_accept_rate"] = {
                        "value": _NAN,
                        "ci_lower": _NAN,
                        "ci_upper": _NAN,
                        "n": 0,
                        "insufficient_n": True,
                    }
        verdict = gate_g1b_label_coverage(payload, _gate_map())
        assert not verdict.passed
        assert any("harq_tamper" in f for f in verdict.failures)

    def test_exempt_family_is_skipped_with_note(self) -> None:
        payload = _payload()
        for ablation in payload["detection_grid"]:
            for block in payload["detection_grid"][ablation][_SPLIT].values():
                for key, cell in block["cells"].items():
                    if "spatial_ri" in key:
                        cell["n_negative"] = cell["n_slots"]
                        cell["n_positive"] = 0
        gate_map = copy.deepcopy(_gate_map())
        gate_map["label_coverage"]["exempt_families"] = ["spatial_ri"]
        verdict = gate_g1b_label_coverage(payload, gate_map)
        assert verdict.passed, verdict.failures
        assert any("spatial_ri" in n for n in verdict.notes)


# ---------------------------------------------------------------------------
# RQ2-G2
# ---------------------------------------------------------------------------


class TestG2Directionality:
    def test_pass_when_fused_dominates(self) -> None:
        verdict = gate_g2_ablation_directionality(_payload(), _gate_map())
        assert verdict.passed, verdict.failures
        assert "false_accept_rate" in verdict.detail["pooled_contrasts"]

    def test_fail_when_fused_is_worse(self) -> None:
        payload = _payload()
        for block in payload["detection_grid"]["full_fusion"][_SPLIT].values():
            block["diagnostic_pooled"]["false_accept_rate"]["value"] = 0.5
        verdict = gate_g2_ablation_directionality(payload, _gate_map())
        assert not verdict.passed
        assert any("false_accept_rate" in f for f in verdict.failures)

    def test_fr_tolerance_absorbs_small_regression(self) -> None:
        payload = _payload()
        for block in payload["detection_grid"]["full_fusion"][_SPLIT].values():
            # +0.05 pp above the best single stream; inside the 0.2 pp budget.
            block["diagnostic_pooled"]["false_reject_rate"]["value"] = 0.0035
        verdict = gate_g2_ablation_directionality(payload, _gate_map())
        assert verdict.passed, verdict.failures

    def test_displaced_surface_contrast_fails_when_blind_matches_fused(self) -> None:
        payload = _payload()
        for block in payload["detection_grid"]["reported_only"][_SPLIT].values():
            for key, cell in block["cells"].items():
                if "harq_tamper" in key:
                    cell["false_accept_rate"]["value"] = 0.05
        verdict = gate_g2_ablation_directionality(payload, _gate_map())
        assert not verdict.passed
        assert any("harq_tamper" in f for f in verdict.failures)

    def test_displaced_surface_skips_without_finite_cells(self) -> None:
        payload = _payload()
        for ablation in ("reported_only", "full_fusion"):
            for block in payload["detection_grid"][ablation][_SPLIT].values():
                for key, cell in block["cells"].items():
                    if "harq_tamper" in key:
                        cell["false_accept_rate"] = {
                            "value": _NAN,
                            "ci_lower": _NAN,
                            "ci_upper": _NAN,
                            "n": 0,
                            "insufficient_n": True,
                        }
        verdict = gate_g2_ablation_directionality(payload, _gate_map())
        # The skipped contrast must not silently pass or fail the gate.
        records = verdict.detail["displaced_surface_contrasts"]
        harq = next(r for r in records if r["attack_family"] == "harq_tamper")
        assert harq["skipped"] is True
        assert any("harq_tamper" in n and "SKIPPED" in n for n in verdict.notes)


# ---------------------------------------------------------------------------
# RQ2-G3
# ---------------------------------------------------------------------------


class TestG3TargetedTail:
    def test_pass_on_well_formed_payload(self) -> None:
        verdict = gate_g3_targeted_tail_integrity(_payload(), _gate_map())
        assert verdict.passed, verdict.failures
        assert any("predicate_k" in n for n in verdict.notes)

    def test_diluted_miss_rate_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_0"]
        key = next(k for k in block["cells"] if "targeted_tail" in k)
        block["cells"][key]["targeted_tail_miss_rate"]["n"] = 400
        verdict = gate_g3_targeted_tail_integrity(payload, _gate_map())
        assert not verdict.passed
        assert any("not" in f and "event-window" in f for f in verdict.failures)

    def test_events_outside_tail_family_fail(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_0"]
        key = next(k for k in block["cells"] if "cqi_sinr_bias" in k)
        block["cells"][key]["n_targeted_tail_events"] = 5
        block["cells"][key]["targeted_tail_miss_rate"]["n"] = 5
        # Keep the pooled sum coherent so only the family check trips.
        block["diagnostic_pooled"]["n_targeted_tail_events"] += 5
        verdict = gate_g3_targeted_tail_integrity(payload, _gate_map())
        assert not verdict.passed
        assert any("may bear events" in f for f in verdict.failures)

    def test_pooled_event_sum_mismatch_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_1"]
        block["diagnostic_pooled"]["n_targeted_tail_events"] = 1
        verdict = gate_g3_targeted_tail_integrity(payload, _gate_map())
        assert not verdict.passed
        assert any("sum over cells" in f for f in verdict.failures)

    def test_density_band_enforced_when_predicate_k_frozen(self) -> None:
        payload = _payload()
        for block in payload["detection_grid"]["full_fusion"][_SPLIT].values():
            block["targeted_tail_predicate_k"] = 2
        gate_map = copy.deepcopy(_gate_map())
        gate_map["g3"]["event_density_band_by_k"] = {"2": [0.9, 1.0]}
        verdict = gate_g3_targeted_tail_integrity(payload, gate_map)
        # Synthetic tail cells label events == positives -> density 1.0.
        assert verdict.passed, verdict.failures
        gate_map["g3"]["event_density_band_by_k"] = {"2": [0.0, 0.5]}
        verdict = gate_g3_targeted_tail_integrity(payload, gate_map)
        assert not verdict.passed


# ---------------------------------------------------------------------------
# RQ2-G4
# ---------------------------------------------------------------------------


class TestG4OracleProvenance:
    def test_pass_when_flags_match_registry(self) -> None:
        verdict = gate_g4_oracle_provenance(_payload(), _gate_map())
        assert verdict.passed, verdict.failures
        expected = verdict.detail["expected_oracle_mediated"]
        assert expected["full_fusion"] is True
        assert expected["reported_only"] is False

    def test_mislabeled_cell_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["reported_only"][_SPLIT]["seed_0"]
        key = next(iter(block["cells"]))
        block["cells"][key]["oracle_mediated"] = True
        verdict = gate_g4_oracle_provenance(payload, _gate_map())
        assert not verdict.passed
        assert any("reported_only" in f for f in verdict.failures)

    def test_none_flag_fails(self) -> None:
        payload = _payload()
        block = payload["detection_grid"]["full_fusion"][_SPLIT]["seed_0"]
        block["calibration_oracle_mediated"] = None
        verdict = gate_g4_oracle_provenance(payload, _gate_map())
        assert not verdict.passed


# ---------------------------------------------------------------------------
# RQ2-CLAIMS
# ---------------------------------------------------------------------------


class TestClaims:
    def test_shipped_claim_map_resolves_on_synthetic_payload(self) -> None:
        verdict = gate_rq2_claims(_payload(), _gate_map())
        assert verdict.passed, verdict.failures
        # The forward-declared OOD claim must be surfaced as skipped.
        assert any("VI.det.6" in n and "SKIPPED" in n for n in verdict.notes)

    def test_band_violation_fails(self) -> None:
        payload = _payload()
        for block in payload["detection_grid"]["full_fusion"][_SPLIT].values():
            block["diagnostic_pooled"]["false_accept_rate"]["value"] = 0.30
        verdict = gate_rq2_claims(payload, _gate_map())
        assert not verdict.passed
        assert any("VI.det.3" in f for f in verdict.failures)

    def test_template_expansion_covers_every_seed(self) -> None:
        gate_map = copy.deepcopy(_gate_map())
        gate_map["detection_claims"] = [
            {
                "claim_id": "T.1",
                "anchor_key_path": ("detection_grid.<ablation>.<split>.<seed>.frozen_theta_trust"),
                "ablations": ["full_fusion"],
            }
        ]
        verdict = gate_rq2_claims(_payload(), gate_map)
        assert verdict.passed, verdict.failures
        assert verdict.n_checked == len(_SEEDS)

    def test_unresolved_path_fails(self) -> None:
        gate_map = copy.deepcopy(_gate_map())
        gate_map["detection_claims"] = [
            {"claim_id": "T.2", "anchor_key_path": "detection_grid.nonexistent.value"}
        ]
        verdict = gate_rq2_claims(_payload(), gate_map)
        assert not verdict.passed


# ---------------------------------------------------------------------------
# Composite + determinism + CLI
# ---------------------------------------------------------------------------


class TestComposite:
    def test_composite_passes_and_is_deterministic(self) -> None:
        payload = _payload()
        gate_map = _gate_map()
        report_a = run_rq2_gates(payload, gate_map, detection_metrics_path="x", gate_map_path="y")
        report_b = run_rq2_gates(payload, gate_map, detection_metrics_path="x", gate_map_path="y")
        assert report_a.passed, [(v.gate_id, v.failures) for v in report_a.verdicts if not v.passed]
        text_a = json.dumps(report_a.as_dict(), sort_keys=True, indent=2)
        text_b = json.dumps(report_b.as_dict(), sort_keys=True, indent=2)
        assert text_a == text_b

    def test_skipped_gate_does_not_block_composite(self) -> None:
        payload = _payload()
        gate_map = copy.deepcopy(_gate_map())
        # Reduce the grid to full_fusion only: G2 goes vacuous-skip.
        payload["detection_grid"] = {"full_fusion": payload["detection_grid"]["full_fusion"]}
        report = run_rq2_gates(payload, gate_map)
        g2 = next(v for v in report.verdicts if v.gate_id == "RQ2-G2")
        assert g2.skipped
        assert report.passed, [(v.gate_id, v.failures) for v in report.verdicts if not v.passed]

    def test_cli_exit_codes(self, tmp_path: Path) -> None:
        metrics = tmp_path / "detection_metrics.json"
        metrics.write_text(json.dumps(_payload()), encoding="utf-8")
        gate_map_path = _REPO_ROOT / "configs" / "paper" / "detection_gate_map.yaml"
        env_path = f"{_SRC_ROOT}:{_REPO_ROOT}"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "validation.detection_gates",
                "--detection-metrics",
                str(metrics),
                "--gate-map",
                str(gate_map_path),
                "--quiet",
            ],
            env={"PYTHONPATH": env_path, "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        report_path = tmp_path / "rq2_gate_report.json"
        assert report_path.is_file()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["passed"] is True
        assert set(report["gates"]) == {
            "RQ2-G1",
            "RQ2-G1b",
            "RQ2-G2",
            "RQ2-G3",
            "RQ2-G4",
            "RQ2-CLAIMS",
        }

    def test_missing_metrics_raises_gate_error(self, tmp_path: Path) -> None:
        with pytest.raises(GateError):
            load_detection_metrics(tmp_path / "absent.json")

    def test_lfs_pointer_raises_remediation_error(self, tmp_path: Path) -> None:
        pointer = tmp_path / "detection_metrics.json"
        pointer.write_text(
            "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 1\n",
            encoding="utf-8",
        )
        with pytest.raises(GateError, match="git-LFS pointer"):
            load_detection_metrics(pointer)


class TestGateMapConfig:
    def test_shipped_gate_map_parses(self) -> None:
        gate_map = _gate_map()
        assert gate_map["g2"]["fused_ablation"] == "full_fusion"
        assert isinstance(gate_map["detection_claims"], list)

    def test_g4_expectations_align_with_ablation_registry(self) -> None:
        # The gate derives oracle expectations from verifier.ablations at
        # run time; this pins the registry's shape so a rename there
        # surfaces here rather than as a silent G4 skip.
        oracle = {name for name in ABLATION_NAMES if is_oracle_mediated(name)}
        assert oracle == {"srs_dmrs_only", "four_stage_spatial_only", "full_fusion"}

    def test_displaced_surface_blind_ablations_exist(self) -> None:
        gate_map = _gate_map()
        for spec in gate_map["g2"]["displaced_surface_contrasts"]:
            assert spec["blind_ablation"] in ABLATION_NAMES
