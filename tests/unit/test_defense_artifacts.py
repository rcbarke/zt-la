"""Unit tests for the Sprint 8.4 Section V defense artifact builders.

Exercises the torch-free surface of
:mod:`attacks.impact.defense_artifacts` (the ONE-figure / ONE-table /
ONE-algorithm float budget plus ``defense_metrics.json`` and the body
snippets), the DEF-G5 pure checker in
:mod:`validation.defense_claims`, and the ``--defense`` /
``--fig-defense`` opt-in driver paths of scripts 11 and 10. Everything
runs on synthetic Sprint 6.2 / 8.2 / 8.3 surfaces shaped to the frozen
schemas -- no release, checkpoint, or LFS artifact is touched (the
sandbox only carries LFS pointers; the loaders' pointer guard is itself
under test).

Drivers are loaded via ``importlib`` because the numbered scripts are
CLI entry points, not package modules (mirrors the Sprint 8.1/8.2 test
convention).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from attacks.impact import defense_artifacts as da  # noqa: E402
from validation import defense_claims as dc  # noqa: E402

_CLAIM_MAP = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"


def _load_script(name: str, alias: str) -> ModuleType:
    path = _REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic surface builders (frozen Sprint 6.2 / 8.2 / 8.3 schemas)
# ---------------------------------------------------------------------------

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")


def _blk(mean: float, half: float = 0.01) -> dict[str, Any]:
    return {"mean": mean, "ci_lower": mean - half, "ci_upper": mean + half, "n_seeds": 3}


def _abs_controller(*, bler: float, p99: float, good: float, waste: float) -> dict[str, Any]:
    return {
        "empirical_bler": _blk(bler),
        "urllc_deadline_miss_p99": _blk(p99),
        "rue_good": _blk(good),
        "rue_waste": _blk(waste),
    }


def _cell_key(stratum: dict[str, str]) -> str:
    return "|".join(f"{ax}={stratum[ax]}" for ax in _AXES)


def _rue_cell(
    *,
    channel: str,
    family: str,
    baseline: str = "olla",
    strength: str = "bias_db=9",
    traffic: str = "urllc_low_rate_udp",
    verdict: str = da.VERDICT_PPO,
    choice: str = da.PPO_CONTROLLER,
    passthrough: bool = False,
    ppo_good: float = 0.40,
    guard_good: float = 0.25,
    guard_bler: float = 0.05,
    waste_reduction: float = 0.10,
    below_floor: bool = False,
) -> tuple[str, dict[str, Any]]:
    stratum = {
        "channel": channel,
        "attack_family": family,
        "strength": strength,
        "baseline_controller": baseline,
        "traffic_profile": traffic,
    }
    contrast = {
        "delta_rue_good_vs_nominal": _blk(0.15),
        "rue_waste_reduction": _blk(waste_reduction),
    }
    cell = {
        "stratum": stratum,
        "n_seeds": 3,
        "seeds": [0, 1, 2],
        "below_floor": below_floor,
        "oracle_mediated": True,
        "absolute": {
            da.NOMINAL_CONTROLLER: _abs_controller(bler=0.60, p99=0.50, good=0.15, waste=0.45),
            da.HARD_GUARD_CONTROLLER: _abs_controller(
                bler=guard_bler, p99=0.05, good=guard_good, waste=0.10
            ),
            da.PPO_CONTROLLER: _abs_controller(bler=0.04, p99=0.04, good=ppo_good, waste=0.08),
        },
        "contrasts": {
            da.HARD_GUARD_CONTROLLER: dict(contrast),
            da.PPO_CONTROLLER: dict(contrast),
        },
        "ladder_verdict": {
            "verdict": verdict,
            "ladder_choice": choice,
            "def_g2_passthrough": passthrough,
        },
    }
    return _cell_key(stratum), cell


def _rue_payload(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    # Mirror the REAL scripts/07_eval_rue.py::ladder_summary() shape so the
    # by-cell DEF-G5 anchor paths (verdict_counts.*, n_cells,
    # n_def_g2_passthrough) resolve exactly as they do against the shipped
    # defended_rue_metrics.json (Sprint 8.5 re-pin).
    verdict_counts: dict[str, int] = {
        da.VERDICT_PPO: 0,
        da.VERDICT_GUARD: 0,
        da.VERDICT_TIE: 0,
        da.VERDICT_NA: 0,
    }
    choice_counts: dict[str, int] = {}
    n_passthrough = 0
    for cell in cells.values():
        v = str(cell["ladder_verdict"]["verdict"])
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        choice = str(cell["ladder_verdict"].get("ladder_choice", da.VERDICT_NA))
        choice_counts[choice] = choice_counts.get(choice, 0) + 1
        if bool(cell["ladder_verdict"].get("def_g2_passthrough", False)):
            n_passthrough += 1
    return {
        "cells": cells,
        "ladder_summary": {
            "n_cells": len(cells),
            "verdict_counts": verdict_counts,
            "ladder_choice_counts": choice_counts,
            "n_def_g2_passthrough": n_passthrough,
        },
        "meta": {
            "tau": 0.1,
            "theta_trust": 0.47,
            "oracle_mediated": True,
            "objective": ["empirical_bler", "urllc_deadline_miss_p99", "rue_good"],
            "dataset_short_sha": "57942482e4f4",
        },
    }


def _default_rue_payload() -> dict[str, Any]:
    cells = dict(
        [
            _rue_cell(channel="awgn", family="cqi_sinr_bias"),
            _rue_cell(
                channel="awgn",
                family="oscillatory",
                verdict=da.VERDICT_PPO,
                waste_reduction=0.30,
            ),
            _rue_cell(
                channel="tdl_c",
                family="cqi_sinr_bias",
                verdict=da.VERDICT_GUARD,
                choice=da.HARD_GUARD_CONTROLLER,
                guard_bler=0.11,
                waste_reduction=0.20,
            ),
            _rue_cell(
                channel="tdl_c",
                family="oscillatory",
                verdict=da.VERDICT_TIE,
                choice=da.HARD_GUARD_CONTROLLER,
                passthrough=True,
                waste_reduction=0.05,
            ),
        ]
    )
    return _rue_payload(cells)


def _scalar_ci(value: float, *, insufficient: bool = False) -> dict[str, Any]:
    return {
        "value": value,
        "ci_lower": value,
        "ci_upper": value,
        "n": 100,
        "insufficient_n": insufficient,
    }


def _detection_cell(
    *, far: float, frr: float, tail: float | None = None, insufficient: bool = False
) -> dict[str, Any]:
    cell: dict[str, Any] = {
        "false_accept_rate": _scalar_ci(far, insufficient=insufficient),
        "false_reject_rate": _scalar_ci(frr),
        "roc_auc": _scalar_ci(0.99),
    }
    if tail is not None:
        cell["targeted_tail_miss_rate"] = _scalar_ci(tail)
    return cell


def _detection_payload(*, seeds: int = 2) -> dict[str, Any]:
    grid: dict[str, Any] = {}
    for ablation in (
        "reported_only",
        "harq_only",
        "srs_dmrs_only",
        "four_stage_spatial_only",
        "olla_salad_state_only",
        "full_fusion",
    ):
        seed_reports: dict[str, Any] = {}
        for s in range(seeds):
            base = 0.30 if ablation == "reported_only" else 0.01
            seed_reports[f"seed_{s}"] = {
                "frozen_theta_trust": 0.47,
                "oracle_mediated": True,
                "cells": {
                    "channel=awgn|attack_family=cqi_sinr_bias|strength=bias_db=9": (
                        _detection_cell(far=base, frr=0.02)
                    ),
                    "channel=awgn|attack_family=targeted_tail|strength=na": _detection_cell(
                        far=base + 0.01, frr=0.02, tail=0.05
                    ),
                    "channel=tdl_c|attack_family=benign|strength=na": _detection_cell(
                        far=0.50, frr=0.01
                    ),
                    "channel=tdl_c|attack_family=oscillatory|strength=na": _detection_cell(
                        far=0.99, frr=0.02, insufficient=True
                    ),
                },
            }
        grid[ablation] = {"blocked_kfold": seed_reports}
    return {"detection_grid": grid, "meta": {}}


def _timing_payload() -> dict[str, Any]:
    return {
        "compute_envelope": {
            "feature_extraction": {
                "mode": "batched_per_scenario",
                "per_slot_amortized": {"p50": 12.0, "p99": 40.0, "unit": "microseconds"},
            },
            "verifier": {
                "mode": "batched_per_scenario",
                "oracle_mediated": True,
                "per_slot_amortized": {"p50": 25.0, "p99": 70.0, "unit": "microseconds"},
            },
            "policy": {
                "mode": "per_slot",
                "per_slot": {"p50": 55.0, "p99": 120.0, "unit": "microseconds"},
            },
        },
        "disclaimers": [f"disclaimer {i}" for i in range(6)],
        "meta": {},
    }


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="ascii")
    return path


# ---------------------------------------------------------------------------
# Constant guard vs scripts/07 (no drift between 8.2 and 8.4 vocab)
# ---------------------------------------------------------------------------


def test_controller_and_verdict_constants_match_sprint_8_2_driver() -> None:
    driver = _load_script("07_eval_rue.py", "defended_rue_driver_for_84")
    assert da.NOMINAL_CONTROLLER == driver._NOMINAL_CONTROLLER
    assert da.HARD_GUARD_CONTROLLER == driver._HARD_GUARD_CONTROLLER
    assert da.PPO_CONTROLLER == driver._PPO_CONTROLLER
    assert da.VERDICT_PPO == driver._VERDICT_PPO
    assert da.VERDICT_GUARD == driver._VERDICT_GUARD
    assert da.VERDICT_TIE == driver._VERDICT_TIE
    assert da.VERDICT_NA == driver._VERDICT_NA
    # The three figure metric rows are a subset of the 8.2 absolute metrics.
    absolute = set(driver._ABSOLUTE_METRICS)
    for metric, _label, _lower in da._FIG_METRIC_ROWS:
        assert metric in absolute
    assert "rue_waste" in absolute


# ---------------------------------------------------------------------------
# Loaders (LFS-pointer + shape guards)
# ---------------------------------------------------------------------------


def test_loaders_reject_lfs_pointers(tmp_path: Path) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 12345\n"
    p = tmp_path / "defended_rue_metrics.json"
    p.write_text(pointer, encoding="ascii")
    with pytest.raises(da.DefenseArtifactError, match="Git-LFS pointer"):
        da.load_defended_rue_metrics(p)
    with pytest.raises(da.DefenseArtifactError, match="Git-LFS pointer"):
        da.load_detection_metrics(p)
    with pytest.raises(da.DefenseArtifactError, match="Git-LFS pointer"):
        da.load_timing_metrics(p)


def test_loaders_reject_missing_blocks(tmp_path: Path) -> None:
    p = _write(tmp_path / "x.json", {"unrelated": 1})
    with pytest.raises(da.DefenseArtifactError, match="missing top-level"):
        da.load_defended_rue_metrics(p)
    with pytest.raises(da.DefenseArtifactError, match="missing top-level"):
        da.load_detection_metrics(p)
    with pytest.raises(da.DefenseArtifactError, match="missing top-level"):
        da.load_timing_metrics(p)


def test_loader_missing_file_names_producer(tmp_path: Path) -> None:
    with pytest.raises(da.DefenseArtifactError, match="07_eval_rue"):
        da.load_defended_rue_metrics(tmp_path / "absent.json")


# ---------------------------------------------------------------------------
# Stratum parsing
# ---------------------------------------------------------------------------


def test_strength_value_of_parses_field_form_and_bare_and_na() -> None:
    assert da.strength_value_of("bias_db=9") == pytest.approx(9.0)
    assert da.strength_value_of("period_slots=20") == pytest.approx(20.0)
    assert da.strength_value_of("9.0") == pytest.approx(9.0)
    assert math.isnan(da.strength_value_of("na"))
    assert math.isnan(da.strength_value_of("bias_db=high"))


# ---------------------------------------------------------------------------
# Figure cell selection
# ---------------------------------------------------------------------------


def test_select_cells_filters_baseline_strength_and_excludes_benign() -> None:
    cells = dict(
        [
            _rue_cell(channel="awgn", family="cqi_sinr_bias"),
            _rue_cell(channel="awgn", family="cqi_sinr_bias", baseline="salad_cqi"),
            _rue_cell(channel="awgn", family="cqi_sinr_bias", strength="bias_db=3"),
            _rue_cell(channel="awgn", family="benign", strength="na"),
        ]
    )
    selected = da.select_defense_figure_cells(cells, baseline_controller="olla", strength_value=9.0)
    assert set(selected) == {("awgn", "cqi_sinr_bias")}


def test_select_cells_ambiguous_traffic_fails_listing_choices() -> None:
    cells = dict(
        [
            _rue_cell(channel="awgn", family="cqi_sinr_bias", traffic="embb_high_rate"),
            _rue_cell(channel="awgn", family="cqi_sinr_bias", traffic="urllc_low_rate_udp"),
        ]
    )
    with pytest.raises(da.DefenseArtifactError, match="traffic"):
        da.select_defense_figure_cells(cells, baseline_controller="olla", strength_value=9.0)
    # Passing the profile resolves the ambiguity.
    selected = da.select_defense_figure_cells(
        cells,
        baseline_controller="olla",
        strength_value=9.0,
        traffic_profile="urllc_low_rate_udp",
    )
    assert selected[("awgn", "cqi_sinr_bias")]["stratum"]["traffic_profile"] == "urllc_low_rate_udp"


def test_select_cells_empty_filter_lists_available_axes() -> None:
    cells = dict([_rue_cell(channel="awgn", family="cqi_sinr_bias")])
    with pytest.raises(da.DefenseArtifactError, match="traffic profiles present"):
        da.select_defense_figure_cells(cells, baseline_controller="olla", strength_value=42.0)
    # A traffic profile absent from the surface is the same fail-loud path.
    with pytest.raises(da.DefenseArtifactError, match="traffic profiles present"):
        da.select_defense_figure_cells(
            cells,
            baseline_controller="olla",
            strength_value=9.0,
            traffic_profile="full_buffer",
        )


# ---------------------------------------------------------------------------
# Figure emit (deterministic; panel-count pin)
# ---------------------------------------------------------------------------


def test_make_fig_defense_emits_deterministic_svg(tmp_path: Path) -> None:
    src = _write(tmp_path / "defended_rue_metrics.json", _default_rue_payload())
    out_a = tmp_path / "figs_a"
    out_b = tmp_path / "figs_b"
    ra = da.make_fig_defense(defense_source=src, output_dir=out_a, formats=("svg",))
    rb = da.make_fig_defense(defense_source=src, output_dir=out_b, formats=("svg",))
    # 3 metric rows x 2 families; 3 controllers x 2 channels x 6 panels bars.
    assert ra["n_panels"] == 6
    assert ra["families"] == ["cqi_sinr_bias", "oscillatory"]
    assert ra["channels"] == ["awgn", "tdl_c"]
    assert ra["oracle_mediated"] is True
    svg_a = ra["paths"]["svg"].read_bytes()
    svg_b = rb["paths"]["svg"].read_bytes()
    assert svg_a == svg_b, "canonicalized defense SVG must be byte-stable"
    assert (out_a / f"{da.FIG_DEFENSE_FILENAME_STEM}.svg").is_file()


def test_make_fig_defense_flags_below_floor_strata(tmp_path: Path) -> None:
    payload = _rue_payload(
        dict(
            [
                _rue_cell(channel="awgn", family="cqi_sinr_bias", below_floor=True),
                _rue_cell(channel="tdl_c", family="cqi_sinr_bias"),
            ]
        )
    )
    src = _write(tmp_path / "defended_rue_metrics.json", payload)
    r = da.make_fig_defense(defense_source=src, output_dir=tmp_path / "figs", formats=("svg",))
    assert r["below_floor_strata"] == ["awgn|cqi_sinr_bias"]


# ---------------------------------------------------------------------------
# Verifier table (Table 4)
# ---------------------------------------------------------------------------


def test_verifier_table_rows_median_worst_and_insufficient_skip() -> None:
    rows = da.build_verifier_table_rows(_detection_payload(seeds=2), split_kind="blocked_kfold")
    assert [r.ablation for r in rows] == list(da._ABLATION_ORDER)
    full = rows[-1]
    assert full.ablation == "full_fusion"
    # cqi_sinr_bias: value 0.01 across 2 seeds -> median == worst == 0.01.
    med, worst, n = full.far_by_family["cqi_sinr_bias"]
    assert med == pytest.approx(0.01)
    assert worst == pytest.approx(0.01)
    assert n == 2
    # oscillatory cells are insufficient_n -> excluded entirely.
    assert "oscillatory" not in full.far_by_family
    # benign cells never contribute to FAR but do contribute FRR; the
    # insufficient_n flag on the oscillatory FAR block does not censor
    # its (independent) FRR block. 4 cells x 2 seeds.
    frr_med, _frr_worst, frr_n = full.frr
    assert frr_n == 8
    assert frr_med == pytest.approx(0.02)
    tail_med, _tail_worst, tail_n = full.tail_miss
    assert tail_n == 2
    assert tail_med == pytest.approx(0.05)
    assert full.n_seeds == 2
    assert full.oracle_mediated is True


def test_verifier_table_missing_ablation_is_hard_error() -> None:
    payload = _detection_payload()
    del payload["detection_grid"]["full_fusion"]
    with pytest.raises(da.DefenseArtifactError, match="full_fusion"):
        da.build_verifier_table_rows(payload, split_kind="blocked_kfold")


def test_verifier_table_missing_split_kind_lists_available() -> None:
    with pytest.raises(da.DefenseArtifactError, match="blocked_kfold"):
        da.build_verifier_table_rows(_detection_payload(), split_kind="kfold")


def test_default_split_kind_matches_detection_eval_vocabulary() -> None:
    # Regression for the real-data dispatch failure: the Sprint 6.2
    # surface emits 'blocked_kfold' / 'ood_by_attack_family'
    # (scripts/04_eval_detection.py::_split_kind), never bare 'kfold'.
    assert da.DEFAULT_SPLIT_KIND == "blocked_kfold"
    assert da.OOD_SPLIT_KIND == "ood_by_attack_family"
    rows = da.build_verifier_table_rows(_detection_payload())  # default kind
    assert [r.ablation for r in rows] == list(da._ABLATION_ORDER)
    dm = da.build_defense_metrics(
        rue_payload=_default_rue_payload(),
        detection_payload=_detection_payload(),
        timing_payload=_timing_payload(),
    )
    op = dm["headline_defense_findings"]["verifier_operating_point"]
    assert op["split_kind"] == "blocked_kfold"


def test_render_verifier_table_shapes_and_na(tmp_path: Path) -> None:
    rows = da.build_verifier_table_rows(_detection_payload(), split_kind="blocked_kfold")
    rendered = da.render_verifier_table(rows)
    families = da._verifier_table_families(rows)
    assert len(rendered) == len(rows)
    # ablation + per-family FAR + FRR + tail + seeds
    assert all(len(r) == 1 + len(families) + 3 for r in rendered)
    result = da.emit_verifier_table(rows, output_dir=tmp_path)
    assert result.stem == da.TABLE_4_FILENAME_STEM
    tex = result.paths["tex"].read_text(encoding="ascii")
    assert "tab:zt-csi-verifier" in tex
    assert "oracle-mediated" in tex
    # Byte-stable re-emit.
    again = da.emit_verifier_table(rows, output_dir=tmp_path)
    assert again.sha256 == result.sha256


# ---------------------------------------------------------------------------
# Algorithm float
# ---------------------------------------------------------------------------


def test_algorithm_params_defaults_match_repo_configs() -> None:
    loaded = da.load_algorithm_params(_REPO_ROOT / "configs")
    assert loaded == da.AlgorithmParams(), (
        "AlgorithmParams defaults drifted from configs/ppo/*.yaml -- update "
        "the dataclass so the float cannot desynchronize from the configs."
    )


def test_emit_algorithm_tex_content(tmp_path: Path) -> None:
    path = da.emit_ppo_zt_la_algorithm(tmp_path, params=da.AlgorithmParams())
    text = path.read_text(encoding="ascii")  # raises on non-ASCII
    assert "\\begin{algorithm}" in text
    assert "\\end{algorithmic}" in text
    assert "alg:ppo-zt-la" in text
    assert "= 4" in text  # delta_max_db
    assert "= 12" in text  # report_authority_max_db
    assert "LUT-preserving" in text
    assert "DEF-G2" in text
    assert "duals move once per iteration" in text
    # Deterministic re-emit.
    text_2 = da.emit_ppo_zt_la_algorithm(tmp_path, params=da.AlgorithmParams()).read_text(
        encoding="ascii"
    )
    assert text == text_2


def test_load_algorithm_params_missing_config_fails(tmp_path: Path) -> None:
    with pytest.raises(da.DefenseArtifactError, match="config not found"):
        da.load_algorithm_params(tmp_path)


# ---------------------------------------------------------------------------
# defense_metrics.json builder
# ---------------------------------------------------------------------------


def _default_defense_metrics() -> dict[str, Any]:
    return da.build_defense_metrics(
        rue_payload=_default_rue_payload(),
        detection_payload=_detection_payload(),
        timing_payload=_timing_payload(),
    )


def test_defense_metrics_channel_family_rollup_counts() -> None:
    dm = _default_defense_metrics()
    cf = dm["headline_defense_findings"]["hybrid_ladder_verdicts_by_channel_family"]
    assert cf["n_strata"] == 4
    assert cf["ppo_dominant"] == 2
    assert cf["hard_guard_dominant"] == 1
    assert cf["tie"] == 1
    assert cf["mixed"] == 0
    assert cf["n_def_g2_passthrough_strata"] == 1
    assert cf["per_stratum"]["tdl_c|oscillatory"] == da.VERDICT_TIE


def test_defense_metrics_mixed_rollup_when_cells_disagree() -> None:
    cells = dict(
        [
            _rue_cell(channel="awgn", family="cqi_sinr_bias", baseline="olla"),
            _rue_cell(
                channel="awgn",
                family="cqi_sinr_bias",
                baseline="salad_cqi",
                verdict=da.VERDICT_GUARD,
                choice=da.HARD_GUARD_CONTROLLER,
            ),
        ]
    )
    dm = da.build_defense_metrics(
        rue_payload=_rue_payload(cells),
        detection_payload=_detection_payload(),
        timing_payload=_timing_payload(),
    )
    cf = dm["headline_defense_findings"]["hybrid_ladder_verdicts_by_channel_family"]
    assert cf["mixed"] == 1
    assert cf["ppo_dominant"] == 0
    assert cf["per_stratum"]["awgn|cqi_sinr_bias"] == da.VERDICT_MIXED


def test_defense_metrics_recovery_and_ceiling() -> None:
    dm = _default_defense_metrics()
    rec = dm["headline_defense_findings"]["ppo_goodput_recovery_over_hard_guard"]
    # Two ppo_dominant cells, each 0.40 - 0.25 = 0.15.
    assert rec["n_cells"] == 2
    assert rec["min"] == pytest.approx(0.15)
    assert rec["max"] == pytest.approx(0.15)
    ceil = dm["headline_defense_findings"]["hard_guard_bler_ceiling"]
    assert ceil["n_cells"] == 4
    assert ceil["max"] == pytest.approx(0.11)
    assert ceil["min"] == pytest.approx(0.05)


def test_recovery_resolves_six_leg_surface_without_run4_leg() -> None:
    """Sprint R3.5 regression: on the R3.4 six-leg surface no cell
    carries the plain ``full_ppo_zt_la`` leg -- the absolute block has
    ``full_ppo_zt_la_fch`` / ``full_ppo_zt_la_9d`` and the ladder_choice
    names the fch leg. The pre-R3.5 extractor hardcoded PPO_CONTROLLER
    and returned NaN / n_cells=0 against the real 996-cell emit (the
    V.RQ4 non_finite_value violations in the 2026-07-17 def_gate_report).
    The fixed extractor must resolve the ladder_choice leg.
    """
    key, cell = _rue_cell(
        channel="awgn",
        family="cqi_sinr_bias",
        verdict=da.VERDICT_PPO,
        choice=da.PPO_FCH_CONTROLLER,
    )
    # Rebuild the absolute block as the six-leg surface carries it:
    # fch + 9d legs present, Run-4 plain leg ABSENT.
    ppo_abs = cell["absolute"].pop(da.PPO_CONTROLLER)
    cell["absolute"][da.PPO_FCH_CONTROLLER] = ppo_abs
    cell["absolute"][da.PPO_9D_CONTROLLER] = _abs_controller(
        bler=0.04, p99=0.04, good=0.39, waste=0.08
    )
    cell["contrasts"][da.PPO_FCH_CONTROLLER] = cell["contrasts"].pop(da.PPO_CONTROLLER)
    rec = da._ppo_goodput_recovery({key: cell})
    assert rec["n_cells"] == 1
    # ladder_choice (fch) leg wins the resolution: 0.40 - 0.25.
    assert rec["min"] == pytest.approx(0.15)
    assert rec["max"] == pytest.approx(0.15)


def test_recovery_falls_back_to_run4_leg_name() -> None:
    """Run-4-era surfaces (plain ``full_ppo_zt_la``, ladder_choice may
    equal that leg) must keep working through the fallback tuple."""
    key, cell = _rue_cell(
        channel="awgn",
        family="cqi_sinr_bias",
        verdict=da.VERDICT_PPO,
        choice=da.PPO_CONTROLLER,
    )
    rec = da._ppo_goodput_recovery({key: cell})
    assert rec["n_cells"] == 1
    assert rec["min"] == pytest.approx(0.15)


def test_defense_metrics_notable_signatures_sorted_and_capped() -> None:
    cells: dict[str, dict[str, Any]] = {}
    for i in range(12):
        key, cell = _rue_cell(
            channel=f"ch_{i:02d}",
            family="cqi_sinr_bias",
            waste_reduction=0.01 * (i + 1),
        )
        cells[key] = cell
    dm = da.build_defense_metrics(
        rue_payload=_rue_payload(cells),
        detection_payload=_detection_payload(),
        timing_payload=_timing_payload(),
    )
    sigs = dm["notable_rue_reduction_signatures"]
    assert len(sigs) == 8
    values = [s["rue_waste_reduction_mean"] for s in sigs]
    assert values == sorted(values, reverse=True)
    assert values[0] == pytest.approx(0.12)
    assert all(s["controller"] == da.PPO_CONTROLLER for s in sigs)
    assert all(s["oracle_mediated"] for s in sigs)


def test_defense_metrics_verifier_and_timing_findings() -> None:
    dm = _default_defense_metrics()
    hd = dm["headline_defense_findings"]
    far = hd["verifier_false_accept"]
    # full_fusion kfold: two sufficient attacked cells x 2 seeds; benign excluded.
    assert far["n_cells"] == 4
    assert far["median"] == pytest.approx(0.015)
    assert far["worst"] == pytest.approx(0.02)
    op = hd["verifier_operating_point"]
    assert op["ablation"] == "full_fusion"
    assert op["theta_trust_median"] == pytest.approx(0.47)
    assert op["oracle_mediated"] is True
    env = hd["compute_envelope_per_slot"]
    assert env["policy_p99_us"] == pytest.approx(120.0)
    assert env["verifier_p50_us"] == pytest.approx(25.0)
    assert env["n_disclaimers"] == 6
    assert env["verifier_oracle_mediated"] is True
    assert dm["scope_note"] == da.DEFENSE_SCOPE_NOTE
    assert dm["schema_version"] == da.DEFENSE_SCHEMA_VERSION


def test_write_defense_metrics_byte_stable(tmp_path: Path) -> None:
    dm = _default_defense_metrics()
    p1 = da.write_defense_metrics(dm, output_dir=tmp_path / "a")
    p2 = da.write_defense_metrics(dm, output_dir=tmp_path / "b")
    b1, b2 = p1.read_bytes(), p2.read_bytes()
    assert b1 == b2
    assert b1.endswith(b"\n")
    b1.decode("ascii")  # ASCII-only contract


# ---------------------------------------------------------------------------
# Body snippets (non-float)
# ---------------------------------------------------------------------------


def test_body_snippets_render_dm_numbers(tmp_path: Path) -> None:
    dm = _default_defense_metrics()
    paths = da.emit_defense_body_snippets(dm, output_dir=tmp_path)
    assert set(paths) == {
        "defense_ladder_summary",
        "defense_detection_summary",
        "defense_compute_envelope",
    }
    ladder = paths["defense_ladder_summary"].read_text(encoding="ascii")
    assert "NOT a float" in ladder
    assert "4 attacked channel" in ladder  # n_strata
    assert "in 2 strata" in ladder  # ppo_dominant count
    detection = paths["defense_detection_summary"].read_text(encoding="ascii")
    assert "0.47" in detection
    assert "oracle-mediated" in detection
    envelope = paths["defense_compute_envelope"].read_text(encoding="ascii")
    assert "120.0" in envelope  # policy p99
    assert "compute envelope only" in envelope
    assert "arXiv:2606.23110" in envelope


# ---------------------------------------------------------------------------
# DEF-G5 claim coverage (configs/paper/claim_anchor_map.yaml)
# ---------------------------------------------------------------------------


def test_claim_map_defense_claims_well_formed() -> None:
    claims = dc.load_defense_claims(_CLAIM_MAP)
    ids = [c["claim_id"] for c in claims]
    assert len(ids) == len(set(ids)), "duplicate defense claim_id"
    for claim in claims:
        assert claim.get("anchor_key_path"), claim
        assert claim.get("prose_excerpt"), claim
        assert str(claim.get("section", "")).startswith("V"), claim
        band = claim.get("expected_band")
        if band is not None:
            assert len(band) == 2 and band[0] <= band[1], claim


def test_claim_map_structural_pass_on_synthetic_metrics(tmp_path: Path) -> None:
    dm = _default_defense_metrics()
    metrics_path = da.write_defense_metrics(dm, output_dir=tmp_path)
    result = dc.check_defense_claim_coverage(
        defense_metrics_path=metrics_path,
        claim_anchor_map_path=_CLAIM_MAP,
        enforce_bands=False,
    )
    failures = [v for v in result.verdicts if not v.passed]
    assert not failures, f"unresolved defense claims: {failures}"
    assert (
        result.inverse_coverage_passed
    ), f"dead headline findings (no claim references them): {result.inverse_coverage_unreferenced}"
    assert result.passed


def test_claim_map_bands_enforced(tmp_path: Path) -> None:
    dm = _default_defense_metrics()
    # The synthetic channel x family rollup (ppo=2 / guard=1 / tie=1 / mixed=0)
    # matches the re-pinned ppo band [2, 2] but violates the guard [5, 5], tie
    # [3, 3], and mixed [4, 4] bands, so banded mode must fail loudly on
    # exactly those adjudicated claims (Sprint 8.5 re-pin).
    metrics_path = da.write_defense_metrics(dm, output_dir=tmp_path)
    result = dc.check_defense_claim_coverage(
        defense_metrics_path=metrics_path,
        claim_anchor_map_path=_CLAIM_MAP,
        enforce_bands=True,
    )
    assert not result.passed
    failed_ids = {v.claim_id for v in result.verdicts if not v.passed}
    assert "V.RQ3.strata_hard_guard_dominant" in failed_ids
    assert "V.RQ3.strata_tie" in failed_ids
    assert "V.RQ3.strata_mixed" in failed_ids
    for v in result.verdicts:
        if not v.passed:
            assert "value_out_of_band" in v.failure_reason


def test_defense_claims_loader_requires_list(tmp_path: Path) -> None:
    p = tmp_path / "claim_anchor_map.yaml"
    p.write_text("claims: []\n", encoding="ascii")
    with pytest.raises(ValueError, match="defense_claims"):
        dc.load_defense_claims(p)


# ---------------------------------------------------------------------------
# Driver integration (scripts/11 --defense, scripts/10 --fig-defense)
# ---------------------------------------------------------------------------


def _synthetic_inputs(tmp_path: Path) -> dict[str, Path]:
    return {
        "rue": _write(tmp_path / "rq4" / "defended_rue_metrics.json", _default_rue_payload()),
        "detection": _write(tmp_path / "rq2" / "detection_metrics.json", _detection_payload()),
        "timing": _write(tmp_path / "rq5" / "timing_compute_metrics.json", _timing_payload()),
    }


def test_script_11_defense_mode_emits_all_artifacts(tmp_path: Path) -> None:
    inputs = _synthetic_inputs(tmp_path)
    out = tmp_path / "defense"
    driver = _load_script("11_make_paper_artifacts.py", "paper_artifacts_driver_for_84")
    rc = driver.main(
        [
            "--defense",
            "--detection-metrics",
            str(inputs["detection"]),
            "--defended-rue-metrics",
            str(inputs["rue"]),
            "--timing-metrics",
            str(inputs["timing"]),
            "--defense-output-dir",
            str(out),
            "--configs-root",
            str(_REPO_ROOT / "configs"),
            "--quiet",
        ]
    )
    assert rc == 0
    for name in (
        f"{da.TABLE_4_FILENAME_STEM}.tex",
        f"{da.TABLE_4_FILENAME_STEM}.csv",
        f"{da.TABLE_4_FILENAME_STEM}.md",
        da.DEFENSE_METRICS_FILENAME,
        da.ALGORITHM_PPO_ZT_LA_FILENAME,
        "defense_ladder_summary.tex",
        "defense_detection_summary.tex",
        "defense_compute_envelope.tex",
        "defense_artifacts_metadata.json",
    ):
        assert (out / name).is_file(), f"missing defense artifact: {name}"
    meta = json.loads((out / "defense_artifacts_metadata.json").read_text(encoding="ascii"))
    assert meta["sprint"] == "8.4"
    assert meta["float_budget"]["table"] == da.TABLE_4_FILENAME_STEM


def test_script_11_defense_no_emit_writes_nothing(tmp_path: Path) -> None:
    inputs = _synthetic_inputs(tmp_path)
    out = tmp_path / "defense"
    driver = _load_script("11_make_paper_artifacts.py", "paper_artifacts_driver_for_84b")
    rc = driver.main(
        [
            "--defense",
            "--no-emit",
            "--detection-metrics",
            str(inputs["detection"]),
            "--defended-rue-metrics",
            str(inputs["rue"]),
            "--timing-metrics",
            str(inputs["timing"]),
            "--defense-output-dir",
            str(out),
            "--configs-root",
            str(_REPO_ROOT / "configs"),
            "--quiet",
        ]
    )
    assert rc == 0
    assert not out.exists()


def test_script_11_defense_fails_loud_on_lfs_pointer(tmp_path: Path) -> None:
    inputs = _synthetic_inputs(tmp_path)
    pointer = tmp_path / "rq4" / "pointer.json"
    pointer.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n",
        encoding="ascii",
    )
    driver = _load_script("11_make_paper_artifacts.py", "paper_artifacts_driver_for_84c")
    rc = driver.main(
        [
            "--defense",
            "--detection-metrics",
            str(inputs["detection"]),
            "--defended-rue-metrics",
            str(pointer),
            "--timing-metrics",
            str(inputs["timing"]),
            "--defense-output-dir",
            str(tmp_path / "defense"),
            "--configs-root",
            str(_REPO_ROOT / "configs"),
            "--quiet",
        ]
    )
    assert rc == 2


def test_script_10_fig_defense_only(tmp_path: Path) -> None:
    src = _write(tmp_path / "rq4" / "defended_rue_metrics.json", _default_rue_payload())
    out = tmp_path / "figures"
    driver = _load_script("10_make_paper_figures.py", "paper_figures_driver_for_84")
    rc = driver.main(
        [
            "--fig-defense",
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
            "--defense-source",
            str(src),
            "--input-dir",
            str(tmp_path / "does_not_exist_rq1"),
            "--output-dir",
            str(out),
            "--formats",
            "svg",
            "--quiet",
        ]
    )
    assert rc == 0
    assert (out / f"{da.FIG_DEFENSE_FILENAME_STEM}.svg").is_file()
    meta = json.loads((out / "fig_metadata.json").read_text(encoding="utf-8"))
    assert "fig_defense" in meta["figures"]
    assert any("Sprint 8.4" in note for note in meta["notes"])
