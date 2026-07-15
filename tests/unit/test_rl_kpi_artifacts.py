"""Unit tests for the Sprint R2.4 RL KPI artifacts.

Exercises the torch-free R2.4 surface of
:mod:`attacks.impact.defense_artifacts` (DEFENSE_PEER_REVIEW.md Part II):

* :func:`make_table_rl_kpi` / :func:`build_table_rl_kpi_rows` /
  :func:`render_table_rl_kpi` -- Table IV (RL constraint & intervention
  economy) over the Sprint-R2.1 ``resilient_la_metrics.json`` surface:
  six-controller x K1-K4 coverage, the oscillatory-only K3 scope, the
  K4 headline range, byte stability, and the fail-loud paths (missing
  controller leg, missing KPI block, bad headline controller).
* :func:`make_table_training_diagnostics` /
  :func:`build_table_training_diag_rows` -- the K5/K6 table over the
  Sprint-R2.2 ``training_diagnostics.json`` emits: cross-learner schema
  validation, deterministic sort, duplicate-run rejection, byte
  stability.
* :func:`pareto_frontier_controllers` + the R2.4
  :func:`make_fig_defense` extension -- the six-controller learner
  contrast, the Pareto-frontier overlay, the legacy three-controller
  default, and the absent-leg fail-loud path.
* :func:`load_rl_kpi_claims` + the ``rl_kpi_claims:`` block of
  ``configs/paper/claim_anchor_map.yaml`` -- every Table IV cell has an
  anchor, the K4/K8 headline bands are present, and the emitted
  sidecars actually resolve the anchor paths (the Gate-5 walk in
  miniature).

Everything runs on synthetic fixtures shaped to the real driver
surfaces -- no release, checkpoint, or LFS artifact is touched (the
Sprint 8.4 / R2.3 test convention).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from attacks.impact import defense_artifacts as da  # noqa: E402
from ppo_zt_la.diagnostics import build_training_diagnostics  # noqa: E402
from validation.claim_coverage import resolve_anchor_path  # noqa: E402

_CLAIM_MAP = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")

#: The fixture stratum grid: two families on AWGN plus one oscillatory
#: fading stratum, so the K3 oscillatory scope and the K4 range both have
#: more than one supporting cell.
_FIXTURE_STRATA: tuple[tuple[str, str], ...] = (
    ("awgn", "cqi_sinr_bias"),
    ("awgn", "oscillatory"),
    ("tdl_c", "oscillatory"),
)

#: Per-stratum K4 means for the f_ch residual, chosen inside the seeded
#: Run-4 headline bands ([0.0, 0.25] min / [0.017, 0.30] max) so the
#: banded anchor claims resolve in-band against the fixture emit.
_FCH_K4_BY_STRATUM: dict[tuple[str, str], float] = {
    ("awgn", "cqi_sinr_bias"): 0.05,
    ("awgn", "oscillatory"): 0.12,
    ("tdl_c", "oscillatory"): 0.20,
}


def _blk(mean: float, *, half_width: float = 0.01) -> dict[str, Any]:
    return {
        "mean": mean,
        "ci_lower": mean - half_width,
        "ci_upper": mean + half_width,
        "per_seed": [mean, mean, mean],
    }


def _cell_key(stratum: dict[str, str]) -> str:
    return "|".join(f"{ax}={stratum[ax]}" for ax in _AXES)


# ---------------------------------------------------------------------------
# rq3 fixture (the scripts/06_eval_resilient_la.py surface Table IV reads)
# ---------------------------------------------------------------------------


def _rq3_controller_block(
    *,
    controller: str,
    channel: str,
    family: str,
) -> dict[str, Any]:
    """One controller's metric-bootstrap block, deterministic per identity."""
    import hashlib

    digest = hashlib.sha256(f"{controller}|{channel}|{family}".encode("ascii")).digest()
    salt = (digest[0] % 97) / 10000.0
    k4 = 0.0
    if controller == da.PPO_FCH_CONTROLLER:
        k4 = _FCH_K4_BY_STRATUM.get((channel, family), 0.05)
    elif controller == da.HARD_GUARD_CONTROLLER:
        k4 = 0.0
    elif controller != da.NOMINAL_CONTROLLER:
        k4 = 0.02
    block = {
        "empirical_bler": _blk(0.10 + salt),
        "urllc_deadline_miss_p99": _blk(0.20 + salt),
        "rue_good": _blk(0.30 + salt),
        "rue_waste": _blk(0.10),
        "mcs_variance": _blk(5.0 + salt * 100.0),
        "k1_sat_j_bler": _blk(0.8),
        "k1_sat_j_p99_urllc": _blk(0.9),
        "k1_sat_j_fr": _blk(1.0),
        "k1_sat_j_osc": _blk(0.7),
        "k2_intervention_rate": _blk(0.25),
        "k2_false_reject_rate_honest": _blk(0.0),
        "k4_delta_rue_good_above_quarantine": _blk(k4),
    }
    return block


def _rq3_cell(
    *,
    channel: str,
    family: str,
    controllers: tuple[str, ...] = da.RL_ABLATION_CONTROLLERS,
    baseline: str = "olla",
    strength: str = "bias_db=9",
    traffic: str = "urllc_low_rate_udp",
) -> tuple[str, dict[str, Any]]:
    stratum = {
        "channel": channel,
        "attack_family": family,
        "strength": strength,
        "baseline_controller": baseline,
        "traffic_profile": traffic,
    }
    cell = {
        "stratum": stratum,
        "n_seeds": 3,
        "seeds": [0, 1, 2],
        "below_floor": False,
        "oracle_mediated": True,
        "controllers": {
            c: _rq3_controller_block(controller=c, channel=channel, family=family)
            for c in controllers
        },
        "attestations": {"k7_non_fabrication": len(controllers) * 3},
    }
    return _cell_key(stratum), cell


def _rq3_payload(
    controllers: tuple[str, ...] = da.RL_ABLATION_CONTROLLERS,
) -> dict[str, Any]:
    cells = dict(
        _rq3_cell(channel=ch, family=fam, controllers=controllers) for ch, fam in _FIXTURE_STRATA
    )
    # A benign cell must be excluded by the selection filter.
    key, cell = _rq3_cell(channel="awgn", family="benign", controllers=controllers)
    cells[key] = cell
    return {
        "cells": cells,
        "meta": {
            "tau": 0.1,
            "oracle_mediated": True,
            "dataset_short_sha": "57942482e4f4",
            "controllers": list(controllers),
        },
    }


def _write_rq3(tmp_path: Path, payload: dict[str, Any]) -> Path:
    p = tmp_path / "resilient_la_metrics.json"
    p.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")
    return p


# ---------------------------------------------------------------------------
# rq4 fixture (the scripts/07_eval_rue.py surface the figure reads)
# ---------------------------------------------------------------------------


def _abs_controller(*, bler: float, p99: float, good: float, waste: float) -> dict[str, Any]:
    return {
        "empirical_bler": _blk(bler),
        "urllc_deadline_miss_p99": _blk(p99),
        "rue_good": _blk(good),
        "rue_waste": _blk(waste),
    }


def _rq4_six_cell(
    *,
    channel: str,
    family: str,
    choice: str,
) -> tuple[str, dict[str, Any]]:
    stratum = {
        "channel": channel,
        "attack_family": family,
        "strength": "bias_db=9",
        "baseline_controller": "olla",
        "traffic_profile": "urllc_low_rate_udp",
    }
    # Dominance layout: fch strictly dominates 9d and direct_mcs_rl; the
    # hard guard trades BLER for goodput against fch (both non-dominated);
    # nominal and dqn are dominated by fch on every axis.
    absolute = {
        da.NOMINAL_CONTROLLER: _abs_controller(bler=0.60, p99=0.50, good=0.15, waste=0.45),
        da.HARD_GUARD_CONTROLLER: _abs_controller(bler=0.02, p99=0.03, good=0.25, waste=0.10),
        da.DIRECT_MCS_RL_CONTROLLER: _abs_controller(bler=0.08, p99=0.09, good=0.35, waste=0.12),
        da.DQN_CONTROLLER: _abs_controller(bler=0.09, p99=0.10, good=0.30, waste=0.12),
        da.PPO_9D_CONTROLLER: _abs_controller(bler=0.06, p99=0.07, good=0.38, waste=0.09),
        da.PPO_FCH_CONTROLLER: _abs_controller(bler=0.04, p99=0.05, good=0.42, waste=0.08),
    }
    cell = {
        "stratum": stratum,
        "n_seeds": 3,
        "seeds": [0, 1, 2],
        "below_floor": False,
        "oracle_mediated": True,
        "absolute": absolute,
        "ladder_verdict": {
            "verdict": da.VERDICT_PPO,
            "ladder_choice": choice,
            "def_g2_passthrough": False,
        },
    }
    return _cell_key(stratum), cell


def _rq4_six_payload() -> dict[str, Any]:
    cells = dict(
        [
            _rq4_six_cell(channel="awgn", family="cqi_sinr_bias", choice=da.PPO_FCH_CONTROLLER),
            _rq4_six_cell(channel="tdl_c", family="oscillatory", choice=da.HARD_GUARD_CONTROLLER),
        ]
    )
    return {
        "cells": cells,
        "ladder_summary": {
            "n_cells": len(cells),
            "verdict_counts": {da.VERDICT_PPO: 2},
            "ladder_choice_counts": {},
            "n_def_g2_passthrough": 0,
        },
        "meta": {
            "tau": 0.1,
            "theta_trust": 0.47,
            "oracle_mediated": True,
            "objective": ["empirical_bler", "urllc_deadline_miss_p99", "rue_good"],
            "dataset_short_sha": "57942482e4f4",
        },
    }


def _write_rq4(tmp_path: Path, payload: dict[str, Any]) -> Path:
    p = tmp_path / "defended_rue_metrics.json"
    p.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")
    return p


# ---------------------------------------------------------------------------
# Table IV -- coverage, K3 scope, K4 headline, byte stability, fail-loud
# ---------------------------------------------------------------------------


def test_table_iv_has_all_controllers_and_kpis(tmp_path: Path) -> None:
    src = _write_rq3(tmp_path, _rq3_payload())
    out = tmp_path / "out"
    result = da.make_table_rl_kpi(resilient_source=src, output_dir=out)

    n_strata = len(_FIXTURE_STRATA)
    assert result["n_rows"] == n_strata * len(da.RL_ABLATION_CONTROLLERS)
    assert result["controllers"] == list(da.RL_ABLATION_CONTROLLERS)

    sidecar = json.loads((out / da.TABLE_RL_KPI_METRICS_FILENAME).read_text())
    kpi_keys = [k for k, _m, _l, _o in da.RL_KPI_TABLE_COLUMNS]
    assert sidecar["kpis"] == kpi_keys
    for controller in da.RL_ABLATION_CONTROLLERS:
        assert controller in sidecar["cells"], controller
        for kpi in kpi_keys:
            assert kpi in sidecar["cells"][controller], (controller, kpi)
            assert sidecar["cells"][controller][kpi], (controller, kpi)

    # The rendered .md carries every controller label and every column label.
    md = (out / f"{da.TABLE_RL_KPI_FILENAME_STEM}.md").read_text()
    for controller in da.RL_ABLATION_CONTROLLERS:
        assert da._urllc_controller_label(controller) in md
    for _k, _m, label, _o in da.RL_KPI_TABLE_COLUMNS:
        assert label in md


def test_table_iv_bytes_stable(tmp_path: Path) -> None:
    src = _write_rq3(tmp_path, _rq3_payload())
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    ra = da.make_table_rl_kpi(resilient_source=src, output_dir=out_a)
    rb = da.make_table_rl_kpi(resilient_source=src, output_dir=out_b)
    assert ra["sha256"] == rb["sha256"]
    for fmt in ("tex", "csv", "md", "json"):
        assert fmt in ra["sha256"], fmt
        assert Path(ra["paths"][fmt]).read_bytes() == Path(rb["paths"][fmt]).read_bytes(), fmt


def test_k3_scoped_to_oscillatory_stratum(tmp_path: Path) -> None:
    rows = da.build_table_rl_kpi_rows(_rq3_payload(), traffic_profile="urllc_low_rate_udp")
    for row in rows:
        triple = row.values["k3_mcs_variance"]
        if row.attack_family == "oscillatory":
            assert triple is not None and triple[0] == triple[0]
        else:
            assert triple is None
    # Non-oscillatory K3 renders as the out-of-scope marker.
    rendered = da.render_table_rl_kpi(rows)
    k3_col = 3 + [k for k, _m, _l, _o in da.RL_KPI_TABLE_COLUMNS].index("k3_mcs_variance")
    for row, cells in zip(rows, rendered, strict=True):
        if row.attack_family != "oscillatory":
            assert cells[k3_col] == "--"
        else:
            assert cells[k3_col] != "--"


def test_k4_headline_matches_cells(tmp_path: Path) -> None:
    src = _write_rq3(tmp_path, _rq3_payload())
    out = tmp_path / "out"
    result = da.make_table_rl_kpi(resilient_source=src, output_dir=out)
    headline = result["headline"]["k4_delta_rue_good_above_quarantine"]
    expected = sorted(_FCH_K4_BY_STRATUM.values())
    assert headline["controller"] == da.PPO_FCH_CONTROLLER
    assert headline["min_over_strata"] == pytest.approx(expected[0])
    assert headline["max_over_strata"] == pytest.approx(expected[-1])
    assert headline["n_strata"] == len(_FIXTURE_STRATA)


def test_table_iv_missing_controller_fails_loud(tmp_path: Path) -> None:
    five = tuple(c for c in da.RL_ABLATION_CONTROLLERS if c != da.DQN_CONTROLLER)
    src = _write_rq3(tmp_path, _rq3_payload(controllers=five))
    with pytest.raises(da.DefenseArtifactError, match="dqn"):
        da.make_table_rl_kpi(resilient_source=src, output_dir=tmp_path / "out")


def test_table_iv_missing_kpi_metric_fails_loud(tmp_path: Path) -> None:
    payload = _rq3_payload()
    victim_key = next(k for k in payload["cells"] if "benign" not in k)
    block = payload["cells"][victim_key]["controllers"][da.DQN_CONTROLLER]
    del block["k2_intervention_rate"]
    src = _write_rq3(tmp_path, payload)
    with pytest.raises(da.DefenseArtifactError, match="k2_intervention_rate"):
        da.make_table_rl_kpi(resilient_source=src, output_dir=tmp_path / "out")


def test_table_iv_headline_controller_must_be_requested(tmp_path: Path) -> None:
    src = _write_rq3(tmp_path, _rq3_payload())
    with pytest.raises(da.DefenseArtifactError, match="headline_controller"):
        da.make_table_rl_kpi(
            resilient_source=src,
            output_dir=tmp_path / "out",
            controllers=(da.NOMINAL_CONTROLLER, da.HARD_GUARD_CONTROLLER),
            headline_controller=da.PPO_FCH_CONTROLLER,
        )


def test_table_iv_rejects_rq4_surface(tmp_path: Path) -> None:
    # An rq4 cell carries `absolute`, not `controllers` -- the builder must
    # name the source mismatch instead of emitting an empty table.
    src = _write_rq4(tmp_path, _rq4_six_payload())
    with pytest.raises(da.DefenseArtifactError, match="controllers"):
        da.make_table_rl_kpi(resilient_source=src, output_dir=tmp_path / "out")


# ---------------------------------------------------------------------------
# Pareto frontier + the R2.4 make_fig_defense extension
# ---------------------------------------------------------------------------


def test_pareto_frontier_hand_computed() -> None:
    _key, cell = _rq4_six_cell(channel="awgn", family="cqi_sinr_bias", choice=da.PPO_FCH_CONTROLLER)
    frontier = da.pareto_frontier_controllers(cell, da.RL_ABLATION_CONTROLLERS)
    # fch dominates direct_mcs_rl, dqn, 9d, and nominal; the hard guard is
    # better on BLER/p99 but worse on goodput than fch -> both survive.
    assert frontier == [da.HARD_GUARD_CONTROLLER, da.PPO_FCH_CONTROLLER]


def test_pareto_frontier_excludes_absent_and_nonfinite_legs() -> None:
    _key, cell = _rq4_six_cell(channel="awgn", family="cqi_sinr_bias", choice=da.PPO_FCH_CONTROLLER)
    cell["absolute"][da.DQN_CONTROLLER]["rue_good"] = {"mean": float("nan")}
    del cell["absolute"][da.PPO_9D_CONTROLLER]
    frontier = da.pareto_frontier_controllers(cell, da.RL_ABLATION_CONTROLLERS)
    assert da.DQN_CONTROLLER not in frontier
    assert da.PPO_9D_CONTROLLER not in frontier
    assert frontier == [da.HARD_GUARD_CONTROLLER, da.PPO_FCH_CONTROLLER]


def test_pareto_frontier_tie_keeps_both() -> None:
    _key, cell = _rq4_six_cell(channel="awgn", family="cqi_sinr_bias", choice=da.PPO_FCH_CONTROLLER)
    cell["absolute"][da.DQN_CONTROLLER] = dict(cell["absolute"][da.PPO_FCH_CONTROLLER])
    frontier = da.pareto_frontier_controllers(cell, (da.DQN_CONTROLLER, da.PPO_FCH_CONTROLLER))
    assert frontier == [da.DQN_CONTROLLER, da.PPO_FCH_CONTROLLER]


def test_make_fig_defense_six_controller_contrast(tmp_path: Path) -> None:
    src = _write_rq4(tmp_path, _rq4_six_payload())
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    ra = da.make_fig_defense(
        defense_source=src,
        output_dir=out_a,
        formats=("svg",),
        traffic_profile="urllc_low_rate_udp",
        controllers=da.RL_ABLATION_CONTROLLERS,
    )
    rb = da.make_fig_defense(
        defense_source=src,
        output_dir=out_b,
        formats=("svg",),
        traffic_profile="urllc_low_rate_udp",
        controllers=da.RL_ABLATION_CONTROLLERS,
    )
    assert ra["sha256"]["svg"] == rb["sha256"]["svg"]
    assert ra["controllers"] == list(da.RL_ABLATION_CONTROLLERS)
    # Six bars per channel tick per panel: (families x channels) grid x
    # 3 metric rows x 6 legs (unpopulated grid ticks still draw the group).
    assert ra["n_curves"] == len(ra["families"]) * len(ra["channels"]) * 3 * 6
    # The frontier is recorded per stratum and contains the pinned choice.
    assert set(ra["pareto_frontier"]) == {"awgn|cqi_sinr_bias", "tdl_c|oscillatory"}
    for stratum_key, frontier in ra["pareto_frontier"].items():
        assert frontier, stratum_key
        assert frontier == [da.HARD_GUARD_CONTROLLER, da.PPO_FCH_CONTROLLER]


def test_make_fig_defense_absent_leg_fails_loud(tmp_path: Path) -> None:
    payload = _rq4_six_payload()
    for cell in payload["cells"].values():
        del cell["absolute"][da.DQN_CONTROLLER]
    src = _write_rq4(tmp_path, payload)
    with pytest.raises(da.DefenseArtifactError, match="dqn"):
        da.make_fig_defense(
            defense_source=src,
            output_dir=tmp_path / "out",
            formats=("svg",),
            traffic_profile="urllc_low_rate_udp",
            controllers=da.RL_ABLATION_CONTROLLERS,
        )


def test_make_fig_defense_legacy_default_still_renders(tmp_path: Path) -> None:
    # The Run-4-era trio surface must keep rendering with controllers=None
    # (the frozen Sprint-8.4 pipeline default), now with the frontier block.
    payload = _rq4_six_payload()
    for cell in payload["cells"].values():
        cell["absolute"] = {
            da.NOMINAL_CONTROLLER: cell["absolute"][da.NOMINAL_CONTROLLER],
            da.HARD_GUARD_CONTROLLER: cell["absolute"][da.HARD_GUARD_CONTROLLER],
            da.PPO_CONTROLLER: cell["absolute"][da.PPO_FCH_CONTROLLER],
        }
        cell["ladder_verdict"]["ladder_choice"] = da.PPO_CONTROLLER
    src = _write_rq4(tmp_path, payload)
    r = da.make_fig_defense(
        defense_source=src,
        output_dir=tmp_path / "out",
        formats=("svg",),
        traffic_profile="urllc_low_rate_udp",
    )
    assert r["controllers"] == list(da._FIG_CONTROLLER_ORDER)
    assert r["n_curves"] == len(r["families"]) * len(r["channels"]) * 3 * 3
    for frontier in r["pareto_frontier"].values():
        assert da.PPO_CONTROLLER in frontier


# ---------------------------------------------------------------------------
# Training-diagnostics table (K5/K6)
# ---------------------------------------------------------------------------


def _diag_payload(
    *,
    learner: str,
    name: str,
    seed: int,
    entropy: float | None,
    epsilon: float | None,
) -> dict[str, Any]:
    history = [
        {"iteration": 1, "objective": 0.10, "feasible": False},
        {"iteration": 2, "objective": 0.25, "feasible": True},
        {"iteration": 3, "objective": 0.30, "feasible": True},
    ]
    return build_training_diagnostics(
        task="zt_la",
        learner=learner,
        name=name,
        variant="fch",
        seed=seed,
        eval_history=history,
        best={"iteration": 3, "objective": 0.30},
        iterations_run=3,
        metric_precision=8,
        policy_action_entropy=entropy,
        epsilon_final=epsilon,
    )


def _write_diags(tmp_path: Path) -> list[Path]:
    paths: list[Path] = []
    specs = [
        ("ppo", "ppo_zt_la_run5", 0, -1.25, None),
        ("ppo", "ppo_zt_la_run5", 1, -1.30, None),
        ("dqn", "dqn_run5", 0, None, 0.05),
    ]
    for learner, name, seed, entropy, epsilon in specs:
        payload = _diag_payload(
            learner=learner, name=name, seed=seed, entropy=entropy, epsilon=epsilon
        )
        p = tmp_path / f"training_diagnostics_{learner}_{seed}.json"
        p.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")
        paths.append(p)
    return paths


def test_training_diag_table_rows_and_bytes_stable(tmp_path: Path) -> None:
    paths = _write_diags(tmp_path)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    # Reversed argument order must not perturb the emit (deterministic sort).
    ra = da.make_table_training_diagnostics(diagnostics_sources=paths, output_dir=out_a)
    rb = da.make_table_training_diagnostics(
        diagnostics_sources=list(reversed(paths)), output_dir=out_b
    )
    assert ra["sha256"] == rb["sha256"]
    assert ra["n_rows"] == 3
    assert ra["learners"] == ["dqn", "ppo"]
    sidecar = json.loads((out_a / da.TABLE_TRAINING_DIAG_METRICS_FILENAME).read_text())
    assert sidecar["kpis"] == ["K5", "K6"]
    assert sidecar["n_runs"] == 3
    # dqn sorts first; its K5 signal is the epsilon analog.
    assert sidecar["runs"][0]["learner"] == "dqn"
    assert sidecar["runs"][0]["policy_action_entropy"] is None
    assert sidecar["runs"][0]["epsilon_final"] == pytest.approx(0.05)
    md = (out_a / f"{da.TABLE_TRAINING_DIAG_FILENAME_STEM}.md").read_text()
    assert "K5 entropy (nats)" in md
    assert "K6 conv. iter" in md


def test_training_diag_duplicate_run_fails_loud(tmp_path: Path) -> None:
    paths = _write_diags(tmp_path)
    with pytest.raises(da.DefenseArtifactError, match="duplicate"):
        da.make_table_training_diagnostics(
            diagnostics_sources=[*paths, paths[0]], output_dir=tmp_path / "out"
        )


def test_training_diag_schema_drift_fails_loud(tmp_path: Path) -> None:
    payload = _diag_payload(learner="ppo", name="run", seed=0, entropy=-1.0, epsilon=None)
    payload["learner_private_extra"] = 1
    p = tmp_path / "training_diagnostics_bad.json"
    p.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")
    with pytest.raises(da.DefenseArtifactError, match="key set"):
        da.make_table_training_diagnostics(diagnostics_sources=[p], output_dir=tmp_path / "out")


def test_training_diag_requires_at_least_one_source(tmp_path: Path) -> None:
    with pytest.raises(da.DefenseArtifactError, match="at least one"):
        da.make_table_training_diagnostics(diagnostics_sources=[], output_dir=tmp_path / "out")


# ---------------------------------------------------------------------------
# rl_kpi_claims -- every Table IV cell anchored; K4/K8 headline bands present
# ---------------------------------------------------------------------------


def test_load_rl_kpi_claims_well_formed() -> None:
    claims = da.load_rl_kpi_claims(_CLAIM_MAP)
    ids = [c["claim_id"] for c in claims]
    assert len(ids) == len(set(ids)), "duplicate rl_kpi claim_id"
    for claim in claims:
        assert claim.get("anchor_key_path"), claim
        assert claim.get("prose_excerpt"), claim
        assert claim.get("artifact") in da.RL_KPI_CLAIM_ARTIFACTS, claim
        band = claim.get("expected_band")
        if band is not None:
            assert len(band) == 2 and band[0] <= band[1], claim


def test_claim_anchor_entries_present(tmp_path: Path) -> None:
    """Every Table IV cell has an anchor; the K4/K8 headline bands exist.

    The Sprint-R2.4 acceptance test: the anchor map must carry one claim
    per (controller x KPI column) binding into the Table IV sidecar,
    plus the banded K4 headline pair and the K8 headline claims. Checked
    both directions: every emitted sidecar cell path has a claim, and
    every table-artifact claim resolves against a live fixture emit.
    """
    claims = da.load_rl_kpi_claims(_CLAIM_MAP)
    table_claims = {
        c["anchor_key_path"]: c for c in claims if c["artifact"] == da.TABLE_RL_KPI_METRICS_FILENAME
    }

    # Forward direction: every (controller x KPI) cell block is anchored.
    for controller in da.RL_ABLATION_CONTROLLERS:
        for kpi_key, _m, _l, _o in da.RL_KPI_TABLE_COLUMNS:
            path = f"cells.{controller}.{kpi_key}"
            assert path in table_claims, f"Table IV cell block unanchored: {path}"

    # The K4 headline pair is present AND banded (the DEF-G5 discipline).
    for suffix in ("min_over_strata", "max_over_strata"):
        path = f"headline.k4_delta_rue_good_above_quarantine.{suffix}"
        assert path in table_claims, path
        assert table_claims[path].get("expected_band"), f"K4 headline unbanded: {path}"

    # K8 headline claims bind into the R2.3 CDF sidecar; flat is banded.
    k8 = [c for c in claims if c["artifact"] == da.URLLC_CDF_METRICS_FILENAME]
    assert any(
        c["anchor_key_path"].endswith(".miss_rate") and c.get("expected_band") for c in k8
    ), "no banded K8 flat-regime headline claim"

    # Reverse direction: the table-artifact claims resolve against a live
    # emit, and the banded K4 values sit inside their bands on the fixture.
    src = _write_rq3(tmp_path, _rq3_payload())
    da.make_table_rl_kpi(resilient_source=src, output_dir=tmp_path / "out")
    sidecar = json.loads((tmp_path / "out" / da.TABLE_RL_KPI_METRICS_FILENAME).read_text())
    for path, claim in table_claims.items():
        resolved, value = resolve_anchor_path(sidecar, path)
        assert resolved, f"claim {claim['claim_id']} did not resolve: {path}"
        band = claim.get("expected_band")
        if band is not None:
            assert band[0] <= float(value) <= band[1], (path, value, band)
        elif isinstance(value, dict):
            assert value, f"claim {claim['claim_id']} resolved to an empty block: {path}"


def test_load_rl_kpi_claims_missing_block_fails(tmp_path: Path) -> None:
    p = tmp_path / "claim_anchor_map.yaml"
    p.write_text("schema_version: x\nclaims: []\n", encoding="ascii")
    with pytest.raises(da.DefenseArtifactError, match="rl_kpi_claims"):
        da.load_rl_kpi_claims(p)


def test_load_rl_kpi_claims_rejects_unknown_artifact(tmp_path: Path) -> None:
    p = tmp_path / "claim_anchor_map.yaml"
    p.write_text(
        "rl_kpi_claims:\n"
        "  - claim_id: x\n"
        "    artifact: bogus.json\n"
        "    prose_excerpt: y\n"
        "    anchor_key_path: z\n",
        encoding="ascii",
    )
    with pytest.raises(da.DefenseArtifactError, match="unknown artifact"):
        da.load_rl_kpi_claims(p)


# ---------------------------------------------------------------------------
# Driver shims (scripts/10 --defense-controllers; scripts/11 --rl-kpi)
# ---------------------------------------------------------------------------


def _load_script(name: str, alias: str) -> Any:
    import importlib.util

    path = _REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_script_10_fig_defense_six_controllers(tmp_path: Path) -> None:
    mod = _load_script("10_make_paper_figures.py", "make_paper_figures_r24")
    src = _write_rq4(tmp_path, _rq4_six_payload())
    out = tmp_path / "figs"
    rc = mod.main(
        [
            "--input-dir",
            str(tmp_path),
            "--output-dir",
            str(out),
            "--fig-defense",
            "--defense-source",
            str(src),
            "--defense-controllers",
            ",".join(da.RL_ABLATION_CONTROLLERS),
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
            "--formats",
            "svg",
            "--quiet",
        ]
    )
    assert rc == 0
    assert (out / f"{da.FIG_DEFENSE_FILENAME_STEM}.svg").is_file()


def test_script_10_fig_defense_bad_controller_exits_2(tmp_path: Path) -> None:
    mod = _load_script("10_make_paper_figures.py", "make_paper_figures_r24b")
    src = _write_rq4(tmp_path, _rq4_six_payload())
    rc = mod.main(
        [
            "--input-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "figs"),
            "--fig-defense",
            "--defense-source",
            str(src),
            "--defense-controllers",
            "nominal_no_defense,hard_guard,not_a_leg",
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
            "--formats",
            "svg",
            "--quiet",
        ]
    )
    assert rc == 2


def test_script_11_rl_kpi_mode_emits_all_artifacts(tmp_path: Path) -> None:
    mod = _load_script("11_make_paper_artifacts.py", "make_paper_artifacts_r24")
    src = _write_rq3(tmp_path, _rq3_payload())
    diag_paths = _write_diags(tmp_path)
    out = tmp_path / "rl_kpi"
    rc = mod.main(
        [
            "--rl-kpi",
            "--resilient-la-metrics",
            str(src),
            "--training-diagnostics",
            *[str(p) for p in diag_paths],
            "--rl-output-dir",
            str(out),
            "--quiet",
        ]
    )
    assert rc == 0
    for stem in (da.TABLE_RL_KPI_FILENAME_STEM, da.TABLE_TRAINING_DIAG_FILENAME_STEM):
        for ext in ("tex", "csv", "md"):
            assert (out / f"{stem}.{ext}").is_file(), (stem, ext)
    assert (out / da.TABLE_RL_KPI_METRICS_FILENAME).is_file()
    assert (out / da.TABLE_TRAINING_DIAG_METRICS_FILENAME).is_file()
    meta = json.loads((out / "rl_kpi_artifacts_metadata.json").read_text())
    assert meta["sprint"] == "R2.4"
    assert "table_rl_kpi" in meta["artifacts"]
    assert "table_training_diagnostics" in meta["artifacts"]


def test_script_11_rl_kpi_no_emit_writes_nothing(tmp_path: Path) -> None:
    mod = _load_script("11_make_paper_artifacts.py", "make_paper_artifacts_r24b")
    src = _write_rq3(tmp_path, _rq3_payload())
    out = tmp_path / "rl_kpi"
    rc = mod.main(
        [
            "--rl-kpi",
            "--resilient-la-metrics",
            str(src),
            "--rl-output-dir",
            str(out),
            "--no-emit",
            "--quiet",
        ]
    )
    assert rc == 0
    assert not out.exists()


def test_script_11_rl_kpi_missing_source_exits_2(tmp_path: Path) -> None:
    mod = _load_script("11_make_paper_artifacts.py", "make_paper_artifacts_r24c")
    rc = mod.main(
        [
            "--rl-kpi",
            "--resilient-la-metrics",
            str(tmp_path / "absent.json"),
            "--rl-output-dir",
            str(tmp_path / "rl_kpi"),
            "--quiet",
        ]
    )
    assert rc == 2
