"""Sprint R3.6 unit tests -- publication-optimized Section V figures.

Contract pinned here (one test per property the manuscript relies on):

* geometry is authored at the printed two-column ``\\textwidth``, so an
  ``\\includegraphics[width=\\textwidth]`` renders point sizes 1:1 -- the
  regression that made the Sprint-8.4 grid unreadable was a 4.1x
  down-scale, not the data;
* the ladder map READS the pinned ``ladder_verdict.ladder_choice`` and
  fails loud when it is absent -- it must never re-adjudicate a cell or
  default a category;
* the flat / frequency-selective split comes from the pinned
  ``urllc_cdf_regimes:`` block, never from channel-name inference, and
  an unpinned channel fails loud;
* channels order flat-block first and canonically within a block, so the
  redesigned figures and the frozen ``fig_5`` grid agree;
* deadline-miss rates are pooled strictly WITHIN a regime;
* the Sprint-8.4 / R2.3 / R3.5 builders are untouched and still exported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from attacks.impact.defense_artifacts import DefenseArtifactError
from attacks.impact.defense_figures_compact import (
    FIG_BOUNDARY_FILENAME_STEM,
    FIG_LADDER_FILENAME_STEM,
    FigureGeometry,
    make_fig_action_class_boundary,
    make_fig_ladder_adjudication,
    regime_of_channel,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ANCHOR_MAP = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"

_GUARD = "hard_guard"
_PPO = "full_ppo_zt_la_fch"
_DQN = "dqn"
_NOMINAL = "nominal_no_defense"

#: (channel, family, ladder_choice, ppo_rue_good, dqn_rue_good). Two flat
#: channels and two frequency-selective ones so the regime rule, the block
#: ordering, and the within-block canonical order are all exercised.
_CELLS: tuple[tuple[str, str, str, float, float], ...] = (
    ("awgn", "cqi_sinr_bias", _PPO, 0.509, 0.418),
    ("awgn", "oscillatory", _PPO, 0.400, 0.325),
    ("urban_canyon_multiue", "cqi_sinr_bias", _GUARD, 0.334, 0.261),
    ("tdl_d", "cqi_sinr_bias", _GUARD, 0.354, 0.354),
    ("tdl_c", "oscillatory", _GUARD, 0.255, 0.261),
    ("cdl_a", "oscillatory", _GUARD, 0.157, 0.168),
)


def _block(mean: float) -> dict[str, float]:
    return {"mean": mean, "ci_lower": mean - 0.004, "ci_upper": mean + 0.004}


def _absolute(ppo_good: float, dqn_good: float) -> dict[str, Any]:
    legs = {
        _NOMINAL: 0.290,
        _GUARD: 0.300,
        _PPO: ppo_good,
        _DQN: dqn_good,
    }
    return {
        leg: {
            "rue_good": _block(good),
            "rue_waste": _block(max(0.0, 0.42 - good)),
            "empirical_bler": _block(0.02),
            "urllc_deadline_miss_p99": _block(0.01),
        }
        for leg, good in legs.items()
    }


def _write_defended(path: Path, *, drop_verdict: bool = False) -> Path:
    cells: dict[str, Any] = {}
    for i, (channel, family, choice, ppo, dqn) in enumerate(_CELLS):
        cell: dict[str, Any] = {
            "stratum": {
                "channel": channel,
                "attack_family": family,
                "baseline_controller": "olla",
                "strength": "bias_db=9",
                "traffic_profile": "urllc_low_rate_udp",
            },
            "absolute": _absolute(ppo, dqn),
            "below_floor": False,
        }
        if not drop_verdict:
            cell["ladder_verdict"] = {"ladder_choice": choice}
        cells[f"cell_{i:04d}"] = cell
    path.write_text(
        json.dumps(
            {"meta": {"tau": 0.1}, "ladder_summary": {}, "cells": cells},
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_rq3(path: Path) -> Path:
    cells = {
        f"cell_{i:04d}": {
            "stratum": {"channel": channel},
            "controllers": {
                "full_ppo_zt_la_9d": {
                    "rue_good": {"mean": 0.300},
                    "empirical_bler": {"mean": 0.020},
                    "urllc_deadline_miss_p99": {"mean": 0.010},
                },
                _PPO: {
                    "rue_good": {"mean": 0.300 + 0.001 * i},
                    "empirical_bler": {"mean": 0.020},
                    "urllc_deadline_miss_p99": {"mean": 0.010},
                },
            },
        }
        for i, (channel, *_rest) in enumerate(_CELLS)
    }
    path.write_text(
        json.dumps({"meta": {}, "cells": cells}, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _write_urllc(path: Path, *, extra_channel: str | None = None) -> Path:
    #: Distinct per-regime miss counts so a cross-regime pool would be
    #: numerically detectable rather than merely suspicious.
    per_channel_miss = {
        "awgn": 10,
        "urban_canyon_multiue": 10,
        "tdl_c": 500,
        "tdl_d": 500,
        "cdl_a": 500,
    }
    if extra_channel is not None:
        per_channel_miss[extra_channel] = 1
    total = 1000
    packets = {
        channel: {
            leg: {
                "slack_slots": [0] * (total - n_miss) + [-1] * n_miss,
                "n_packets": total,
                "n_met": total - n_miss,
                "n_missed": n_miss,
                "n_censored": 0,
            }
            for leg in (_NOMINAL, _GUARD, _PPO)
        }
        for channel, n_miss in per_channel_miss.items()
    }
    path.write_text(
        json.dumps({"meta": {"deadline_window_slots": 1}, "packets": packets}) + "\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def ladder_result(tmp_path: Path) -> dict[str, Any]:
    return make_fig_ladder_adjudication(
        defense_source=_write_defended(tmp_path / "defended_rue_metrics.json"),
        anchor_map=_ANCHOR_MAP,
        output_dir=tmp_path / "out",
        formats=("png",),
    )


# ---------------------------------------------------------------------------
# Geometry -- the regression that caused the legibility complaint
# ---------------------------------------------------------------------------


def test_geometry_defaults_to_printed_two_column_textwidth() -> None:
    """Author at the size the manuscript prints at, or point sizes shrink."""
    geometry = FigureGeometry()
    assert geometry.width_in == pytest.approx(7.16, abs=0.01)
    assert geometry.height_in <= 3.0


def test_geometry_is_frozen() -> None:
    with pytest.raises((AttributeError, TypeError)):
        FigureGeometry().width_in = 12.5  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Fig. 6 -- ladder adjudication
# ---------------------------------------------------------------------------


def test_ladder_emits_figure_and_byte_stable_sidecar(ladder_result: dict[str, Any]) -> None:
    png = ladder_result["paths"]["png"]
    assert png.is_file() and png.stat().st_size > 0
    assert png.stem == FIG_LADDER_FILENAME_STEM
    sidecar = Path(ladder_result["sidecar_path"])
    text = sidecar.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"


def test_ladder_reads_the_pinned_verdict_and_never_reassigns_it(
    ladder_result: dict[str, Any],
) -> None:
    cells = json.loads(Path(ladder_result["sidecar_path"]).read_text(encoding="utf-8"))["cells"]
    for channel, family, choice, *_ in _CELLS:
        assert cells[f"{channel}|{family}"]["ladder_choice"] == choice
    assert ladder_result["verdict_counts"]["residual"] == 2
    assert ladder_result["verdict_counts"]["guard"] == 4


def test_ladder_reports_the_offer_even_where_it_abstained(
    ladder_result: dict[str, Any],
) -> None:
    """An abstention cell must still show what was on offer, not a blank.

    The redesign's whole argument is that guard selection is a measured
    decision; a cell rendered empty would read as missing data.
    """
    cells = json.loads(Path(ladder_result["sidecar_path"]).read_text(encoding="utf-8"))["cells"]
    guard_cell = cells["urban_canyon_multiue|cqi_sinr_bias"]
    assert guard_cell["choice_kind"] == "guard"
    assert guard_cell["best_learned_delta_rue_good"] == pytest.approx(0.034, abs=1e-6)


def test_ladder_missing_verdict_fails_loud(tmp_path: Path) -> None:
    source = _write_defended(tmp_path / "defended.json", drop_verdict=True)
    with pytest.raises(DefenseArtifactError, match="ladder_verdict"):
        make_fig_ladder_adjudication(
            defense_source=source,
            anchor_map=_ANCHOR_MAP,
            output_dir=tmp_path / "out",
            formats=("png",),
        )


def test_ladder_orders_flat_block_first_then_canonically(
    ladder_result: dict[str, Any],
) -> None:
    assert ladder_result["channels"] == [
        "awgn",
        "urban_canyon_multiue",
        "tdl_c",
        "tdl_d",
        "cdl_a",
    ]


def test_ladder_agreement_points_are_deltas_above_quarantine(
    ladder_result: dict[str, Any],
) -> None:
    points = json.loads(Path(ladder_result["sidecar_path"]).read_text(encoding="utf-8"))[
        "learner_agreement_points"
    ]
    awgn = next(p for p in points if p["channel"] == "awgn" and p["attack_family"] == "oscillatory")
    assert awgn["ppo_delta"] == pytest.approx(0.100, abs=1e-6)
    assert awgn["dqn_delta"] == pytest.approx(0.025, abs=1e-6)
    assert awgn["regime"] == "flat"


def test_ladder_absent_learner_leg_fails_loud(tmp_path: Path) -> None:
    with pytest.raises(DefenseArtifactError, match="rue_good"):
        make_fig_ladder_adjudication(
            defense_source=_write_defended(tmp_path / "defended.json"),
            anchor_map=_ANCHOR_MAP,
            output_dir=tmp_path / "out",
            formats=("png",),
            dqn_leg="a_leg_this_surface_does_not_carry",
        )


# ---------------------------------------------------------------------------
# Fig. 7 -- action-class boundary
# ---------------------------------------------------------------------------


def test_boundary_pools_miss_rate_strictly_within_regime(tmp_path: Path) -> None:
    result = make_fig_action_class_boundary(
        metrics_path=_write_rq3(tmp_path / "resilient_la_metrics.json"),
        urllc_source=_write_urllc(tmp_path / "urllc_packet_surface.json"),
        anchor_map=_ANCHOR_MAP,
        output_dir=tmp_path / "out",
        formats=("png",),
        miss_controllers=(_NOMINAL, _GUARD, _PPO),
    )
    assert Path(result["paths"]["png"]).stem == FIG_BOUNDARY_FILENAME_STEM
    rates = result["deadline_miss_rate"][_PPO]
    # 10/1000 within the flat block, 500/1000 within the selective block --
    # a cross-regime pool would land both on the 0.204 grand mean.
    assert rates["flat"] == pytest.approx(0.010, abs=1e-6)
    assert rates["frequency_selective"] == pytest.approx(0.500, abs=1e-6)


def test_boundary_unpinned_channel_fails_loud(tmp_path: Path) -> None:
    source = _write_urllc(tmp_path / "urllc.json", extra_channel="tdl_b_unpinned")
    with pytest.raises(DefenseArtifactError, match="neither pinned regime"):
        make_fig_action_class_boundary(
            metrics_path=_write_rq3(tmp_path / "rq3.json"),
            urllc_source=source,
            anchor_map=_ANCHOR_MAP,
            output_dir=tmp_path / "out",
            formats=("png",),
            miss_controllers=(_NOMINAL, _GUARD, _PPO),
        )


def test_boundary_unpaired_fch_surface_fails_loud(tmp_path: Path) -> None:
    path = tmp_path / "rq3_unpaired.json"
    path.write_text(
        json.dumps(
            {
                "meta": {},
                "cells": {
                    "cell_0000": {
                        "stratum": {"channel": "awgn"},
                        "controllers": {_PPO: {"rue_good": {"mean": 0.3}}},
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DefenseArtifactError, match="f_ch attribution"):
        make_fig_action_class_boundary(
            metrics_path=path,
            urllc_source=_write_urllc(tmp_path / "urllc.json"),
            anchor_map=_ANCHOR_MAP,
            output_dir=tmp_path / "out",
            formats=("png",),
            miss_controllers=(_NOMINAL, _GUARD, _PPO),
        )


# ---------------------------------------------------------------------------
# Regime membership + non-regression on the frozen builders
# ---------------------------------------------------------------------------


def test_regime_of_channel_refuses_name_inference() -> None:
    regimes = {"flat": ["awgn"], "frequency_selective": ["tdl_c"]}
    assert regime_of_channel("awgn", regimes) == "flat"
    assert regime_of_channel("tdl_c", regimes) == "frequency_selective"
    with pytest.raises(DefenseArtifactError, match="neither pinned regime"):
        regime_of_channel("tdl_d", regimes)


def test_frozen_sprint_84_builders_remain_exported() -> None:
    """The redesign supersedes these in the manuscript, not in the repo."""
    from attacks.impact import defense_artifacts as frozen

    for name in ("make_fig_defense", "make_fig_urllc_cdf", "make_fig_fch_delta"):
        assert callable(getattr(frozen, name))
    assert frozen.FIG_DEFENSE_FILENAME_STEM == "fig_5_defense_ladder"


# ---------------------------------------------------------------------------
# Sprint R3.6 audit follow-ups
# ---------------------------------------------------------------------------


def test_cell_label_never_renders_a_signed_zero() -> None:
    """``-0.000`` in a printed cell reads as a typo, not as a magnitude."""
    from attacks.impact.defense_figures_compact import _fmt_delta

    assert _fmt_delta(-0.00034728) == "0.000"
    assert _fmt_delta(0.0) == "0.000"
    assert _fmt_delta(0.00082463) == "+0.001"
    assert _fmt_delta(-0.00316352) == "-0.003"
    assert _fmt_delta(float("nan")) == "--"


def test_unknown_ladder_choice_fails_loud_instead_of_binning_as_tie(
    tmp_path: Path,
) -> None:
    """A verdict the figure cannot interpret must not become a grey swatch."""
    source = tmp_path / "defended.json"
    _write_defended(source)
    payload = json.loads(source.read_text(encoding="utf-8"))
    first = next(iter(payload["cells"]))
    payload["cells"][first]["ladder_verdict"]["ladder_choice"] = "some_future_leg"
    source.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(DefenseArtifactError, match="unrecognized ladder_choice"):
        make_fig_ladder_adjudication(
            defense_source=source,
            anchor_map=_ANCHOR_MAP,
            output_dir=tmp_path / "out",
            formats=("png",),
        )


def test_categorical_verdict_labels_are_accepted_as_tie(tmp_path: Path) -> None:
    """``tie`` / ``na`` / ``mixed`` are legitimate Sprint-8.2 emitter labels."""
    source = tmp_path / "defended.json"
    _write_defended(source)
    payload = json.loads(source.read_text(encoding="utf-8"))
    first = next(iter(payload["cells"]))
    payload["cells"][first]["ladder_verdict"]["ladder_choice"] = "tie"
    source.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    result = make_fig_ladder_adjudication(
        defense_source=source,
        anchor_map=_ANCHOR_MAP,
        output_dir=tmp_path / "out",
        formats=("png",),
    )
    assert result["verdict_counts"]["tie"] == 1
