"""Unit tests for the Phase 8 Sprint 8.5 defense gates (DEF-G1..G5).

Exercises :mod:`validation.defense_gates` on synthetic Sprint 8.2 /
Sprint 8.4 surfaces -- no frozen release, checkpoint, torch, or gymnasium
(the Sprint 8.5 DoD: the pure gate core unit-tests on a bare host). Each
gate is checked for both a clean PASS on a valid surface and a targeted FAIL
that isolates that gate alone.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

# -- src/ on path so ``validation.*`` imports resolve under a bare pytest
# -- invocation (no PYTHONPATH=src). Mirrors tests/unit/test_defense_artifacts.py.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from validation.defense_gates import run_defense_gates  # noqa: E402

_OBJECTIVE = ("empirical_bler", "urllc_deadline_miss_p99", "rue_good", "rue_waste")


def _block(values: tuple[float, float, float, float]) -> dict[str, Any]:
    return {
        metric: {"mean": v, "ci_lower": v, "ci_upper": v}
        for metric, v in zip(_OBJECTIVE, values, strict=True)
    }


def _cell(
    *,
    channel: str = "awgn",
    family: str = "cqi_sinr_bias",
    verdict: str = "ppo_dominant",
    choice: str = "full_ppo_zt_la",
    passthrough: bool = False,
    nominal: tuple[float, float, float, float] = (0.09, 0.01, 0.30, 0.05),
    ppo: tuple[float, float, float, float] = (0.05, 0.005, 0.42, 0.05),
    guard: tuple[float, float, float, float] = (0.05, 0.005, 0.28, 0.05),
    oracle_mediated: bool = True,
    below_floor: bool = False,
) -> dict[str, Any]:
    return {
        "stratum": {"channel": channel, "attack_family": family},
        "oracle_mediated": oracle_mediated,
        "below_floor": below_floor,
        "absolute": {
            "nominal_no_defense": _block(nominal),
            "full_ppo_zt_la": _block(ppo),
            "hard_guard": _block(guard),
        },
        "ladder_verdict": {
            "verdict": verdict,
            "ladder_choice": choice,
            "def_g2_passthrough": passthrough,
        },
    }


def _valid_surface() -> dict[str, Any]:
    return {
        "meta": {"oracle_mediated": True},
        "cells": {
            "awgn|cqi_sinr_bias": _cell(),
            "tdl_c|oscillatory": _cell(
                channel="tdl_c",
                family="oscillatory",
                verdict="hard_guard_dominant",
                choice="hard_guard",
                ppo=(0.60, 0.20, 0.20, 0.30),
            ),
            "awgn|benign": _cell(
                family="benign",
                verdict="tie",
                choice="hard_guard",
                passthrough=True,
                nominal=(0.09, 0.01, 0.30, 0.05),
                ppo=(0.09, 0.01, 0.30, 0.05),
                guard=(0.09, 0.01, 0.30, 0.05),
            ),
        },
    }


def _write_inputs(
    tmp_path: Path,
    *,
    rue: Mapping[str, Any],
    defense_metrics: Mapping[str, Any] | None = None,
    claims: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    if defense_metrics is None:
        defense_metrics = {"headline_defense_findings": {"x": {"y": 1.0}}}
    if claims is None:
        claims = {
            "defense_claims": [
                {
                    "claim_id": "c.structural",
                    "section": "V",
                    "anchor_key_path": "headline_defense_findings.x",
                }
            ]
        }
    rue_path = tmp_path / "defended_rue_metrics.json"
    dm_path = tmp_path / "defense_metrics.json"
    cm_path = tmp_path / "claim_anchor_map.yaml"
    rue_path.write_text(json.dumps(rue), encoding="utf-8")
    dm_path.write_text(json.dumps(defense_metrics), encoding="utf-8")
    cm_path.write_text(yaml.safe_dump(claims), encoding="utf-8")
    return rue_path, dm_path, cm_path


def _failed_gate_ids(report: Any) -> list[str]:
    return [g.gate_id for g in report.gates if not g.passed]


# ---------------------------------------------------------------------------
# Clean-surface PASS
# ---------------------------------------------------------------------------


def test_valid_surface_all_gates_pass(tmp_path: Path) -> None:
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=_valid_surface())
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert report.passed
    assert report.n_cells == 3
    assert report.oracle_mediated is True
    assert {g.gate_id for g in report.gates} == {
        "DEF-G1",
        "DEF-G2",
        "DEF-G3",
        "DEF-G4",
        "DEF-G5",
    }


def test_report_serializes_byte_stable_ascii(tmp_path: Path) -> None:
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=_valid_surface())
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    text_a = json.dumps(report.to_dict(), sort_keys=True, indent=2, ensure_ascii=True)
    text_b = json.dumps(report.to_dict(), sort_keys=True, indent=2, ensure_ascii=True)
    assert text_a == text_b
    text_a.encode("ascii")  # raises if any non-ASCII slipped in


# ---------------------------------------------------------------------------
# DEF-G1 -- finiteness + provenance
# ---------------------------------------------------------------------------


def test_g1_fails_on_missing_oracle_flag(tmp_path: Path) -> None:
    surface = _valid_surface()
    del surface["cells"]["awgn|cqi_sinr_bias"]["oracle_mediated"]
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G1"]


def test_g1_fails_on_unflagged_nan(tmp_path: Path) -> None:
    surface = _valid_surface()
    surface["cells"]["awgn|cqi_sinr_bias"]["absolute"]["full_ppo_zt_la"]["rue_good"]["mean"] = (
        float("nan")
    )
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G1"]


def test_g1_passes_on_flagged_nan(tmp_path: Path) -> None:
    # A NaN objective is acceptable iff the cell is explicitly flagged
    # (below_floor / na verdict) -- never silently dropped.
    surface = _valid_surface()
    cell = surface["cells"]["awgn|cqi_sinr_bias"]
    cell["absolute"]["full_ppo_zt_la"]["rue_good"]["mean"] = float("nan")
    cell["below_floor"] = True
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert report.gates[0].gate_id == "DEF-G1"
    assert report.gates[0].passed


# ---------------------------------------------------------------------------
# DEF-G2 -- LUT-preservation attestation
# ---------------------------------------------------------------------------


def test_g2_fails_on_raw_index_choice(tmp_path: Path) -> None:
    # A ladder_choice that is not a LUT-preserving rung (e.g. a raw MCS
    # index) means the emitter bypassed the LUT: a DEF-G2 security failure.
    surface = _valid_surface()
    surface["cells"]["awgn|cqi_sinr_bias"]["ladder_verdict"]["ladder_choice"] = "mcs_17"
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G2"]


def test_g2_fails_on_fake_passthrough(tmp_path: Path) -> None:
    # A def_g2_passthrough cell whose PPO objective differs from the nominal
    # objective is not a genuine delta_ZT = 0 passthrough.
    surface = _valid_surface()
    cell = surface["cells"]["awgn|cqi_sinr_bias"]
    cell["ladder_verdict"]["def_g2_passthrough"] = True  # but ppo != nominal here
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G2"]


def test_g2_passthrough_within_tolerance_passes(tmp_path: Path) -> None:
    surface = _valid_surface()
    # The benign cell is a genuine passthrough (ppo == nominal); with the
    # default zero tolerance it must pass DEF-G2.
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    g2 = next(g for g in report.gates if g.gate_id == "DEF-G2")
    assert g2.passed


# ---------------------------------------------------------------------------
# DEF-G3 -- no self-inflicted DoS
# ---------------------------------------------------------------------------


def test_g3_fails_when_honest_leg_regresses(tmp_path: Path) -> None:
    # On a benign stratum the ladder choice must not raise BLER / URLLC-tail
    # over nominal beyond tolerance (false-reject discipline).
    surface = _valid_surface()
    surface["cells"] = {
        "awgn|benign": _cell(
            family="benign",
            verdict="hard_guard_dominant",
            choice="hard_guard",
            nominal=(0.09, 0.01, 0.30, 0.05),
            guard=(0.30, 0.01, 0.30, 0.05),  # BLER 0.30 >> nominal 0.09
        )
    }
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G3"]


def test_g3_ignores_attacked_strata(tmp_path: Path) -> None:
    # A large BLER on an ATTACKED stratum is expected (that is the attack) and
    # must not trip DEF-G3, which only disciplines honest legs.
    surface = _valid_surface()
    surface["cells"] = {
        "tdl_c|oscillatory": _cell(
            channel="tdl_c",
            family="oscillatory",
            verdict="hard_guard_dominant",
            choice="hard_guard",
            nominal=(0.09, 0.01, 0.30, 0.05),
            guard=(0.40, 0.30, 0.20, 0.30),  # worse than nominal, but attacked
        )
    }
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    g3 = next(g for g in report.gates if g.gate_id == "DEF-G3")
    assert g3.passed
    assert g3.n_cells_checked == 0


# ---------------------------------------------------------------------------
# DEF-G4 -- goodput non-fabrication
# ---------------------------------------------------------------------------


def test_g4_fails_on_negative_waste(tmp_path: Path) -> None:
    # RUEwaste < 0 means decoded goodput exceeded scheduled resource: the
    # Boccuzzi non-fabrication violation.
    surface = _valid_surface()
    surface["cells"]["awgn|cqi_sinr_bias"]["absolute"]["full_ppo_zt_la"]["rue_waste"][
        "mean"
    ] = -0.10
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert _failed_gate_ids(report) == ["DEF-G4"]


def test_g4_allows_legitimate_goodput_recovery(tmp_path: Path) -> None:
    # The defended leg re-decodes at the frozen TRUE SINR and legitimately
    # recovers goodput above the attacked-nominal leg -- this is the paper's
    # headline result and must NOT trip DEF-G4 (which is a within-leg
    # RUEwaste >= 0 invariant, not a cross-leg ceiling).
    surface = _valid_surface()
    cell = surface["cells"]["awgn|cqi_sinr_bias"]
    cell["absolute"]["nominal_no_defense"]["rue_good"]["mean"] = 0.20  # attacked, low
    cell["absolute"]["full_ppo_zt_la"]["rue_good"]["mean"] = 0.42  # recovered, higher
    cell["absolute"]["full_ppo_zt_la"]["rue_waste"]["mean"] = 0.05  # still >= 0
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    g4 = next(g for g in report.gates if g.gate_id == "DEF-G4")
    assert g4.passed


# ---------------------------------------------------------------------------
# DEF-G5 -- claim coverage (banded)
# ---------------------------------------------------------------------------


def test_g5_banded_in_band_passes(tmp_path: Path) -> None:
    dm = {"headline_defense_findings": {"ppo": {"n": 20}}}
    claims = {
        "defense_claims": [
            {
                "claim_id": "V.RQ3.ppo",
                "section": "V.C",
                "anchor_key_path": "headline_defense_findings.ppo.n",
                "expected_band": [20, 20],
            }
        ]
    }
    rue_path, dm_path, cm_path = _write_inputs(
        tmp_path, rue=_valid_surface(), defense_metrics=dm, claims=claims
    )
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=True,
    )
    g5 = next(g for g in report.gates if g.gate_id == "DEF-G5")
    assert g5.passed


def test_g5_banded_out_of_band_fails(tmp_path: Path) -> None:
    dm = {"headline_defense_findings": {"ppo": {"n": 20}}}
    claims = {
        "defense_claims": [
            {
                "claim_id": "V.RQ3.ppo",
                "section": "V.C",
                "anchor_key_path": "headline_defense_findings.ppo.n",
                "expected_band": [36, 36],
            }
        ]
    }
    rue_path, dm_path, cm_path = _write_inputs(
        tmp_path, rue=_valid_surface(), defense_metrics=dm, claims=claims
    )
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=True,
    )
    assert _failed_gate_ids(report) == ["DEF-G5"]


def test_g5_dead_value_fails_inverse_coverage(tmp_path: Path) -> None:
    # A headline_defense_findings key with no defense claim is a dead value.
    dm = {
        "headline_defense_findings": {
            "referenced": {"n": 1},
            "orphan": {"n": 2},
        }
    }
    claims = {
        "defense_claims": [
            {
                "claim_id": "V.only",
                "section": "V",
                "anchor_key_path": "headline_defense_findings.referenced.n",
            }
        ]
    }
    rue_path, dm_path, cm_path = _write_inputs(
        tmp_path, rue=_valid_surface(), defense_metrics=dm, claims=claims
    )
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=True,
    )
    g5 = next(g for g in report.gates if g.gate_id == "DEF-G5")
    assert not g5.passed
    assert any("orphan" in v for v in g5.violations)


# ---------------------------------------------------------------------------
# Input hygiene
# ---------------------------------------------------------------------------


def test_missing_defended_rue_metrics_raises(tmp_path: Path) -> None:
    _, dm_path, cm_path = _write_inputs(tmp_path, rue=_valid_surface())
    with pytest.raises(FileNotFoundError):
        run_defense_gates(
            defended_rue_metrics_path=tmp_path / "does_not_exist.json",
            defense_metrics_path=dm_path,
            claim_anchor_map_path=cm_path,
            enforce_bands=False,
        )


def test_oracle_mediation_from_cells_when_meta_absent(tmp_path: Path) -> None:
    surface = _valid_surface()
    surface["meta"] = {}  # no top-level flag; must fall back to cell flags
    rue_path, dm_path, cm_path = _write_inputs(tmp_path, rue=surface)
    report = run_defense_gates(
        defended_rue_metrics_path=rue_path,
        defense_metrics_path=dm_path,
        claim_anchor_map_path=cm_path,
        enforce_bands=False,
    )
    assert report.oracle_mediated is True


# ---------------------------------------------------------------------------
# Sprint R3.4: prose-named ladder legs resolve from payload meta
# ---------------------------------------------------------------------------


def test_ladder_legs_from_meta_prose_names() -> None:
    from validation.defense_gates import _LadderLegs

    legs = _LadderLegs.from_meta(
        {
            "nominal_controller": "nominal_no_defense",
            "ppo_controller": "full_ppo_zt_la_fch",
            "guard_controller": "hard_guard",
        }
    )
    assert legs.ppo == "full_ppo_zt_la_fch"
    assert legs.choices == frozenset({"full_ppo_zt_la_fch", "hard_guard"})


def test_ladder_legs_from_meta_defaults_to_legacy() -> None:
    from validation.defense_gates import _LadderLegs

    legs = _LadderLegs.from_meta({})
    assert legs.ppo == "full_ppo_zt_la"
    assert legs.choices == frozenset({"full_ppo_zt_la", "hard_guard"})


def test_gate_g2_accepts_prose_ladder_choice() -> None:
    from validation.defense_gates import _gate_g2, _LadderLegs

    legs = _LadderLegs(ppo="full_ppo_zt_la_fch")
    cell = {
        "ladder_verdict": {
            "verdict": "ppo_dominant",
            "ladder_choice": "full_ppo_zt_la_fch",
            "def_g2_passthrough": False,
        }
    }
    result = _gate_g2([("cell_a", cell)], tol=0.0, legs=legs)
    assert result.passed, result.violations
    # and the same choice FAILS under legacy legs (the pre-R3.4 defect)
    legacy = _gate_g2([("cell_a", cell)], tol=0.0)
    assert not legacy.passed
