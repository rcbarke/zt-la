"""Unit tests for Phase 4 Sprint 10 Phase C table emitters.

Tests cover the row builders (Tables 1/2/3), the float-formatting
helpers, the per-format emitters (CSV / Markdown / LaTeX), the
dataset-description emitter, and the discussion-metrics extractor.
Each test feeds synthetic payloads so the test surface does not
depend on the v1 archive being on disk.

Bit-equality is exercised by the integration test in
:mod:`tests.integration.test_paper_artifacts`; here we only check
shape and per-row content.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from attacks.impact.tables import (
    NA_CELL,
    NA_MIMO_RUE_PHASE_5,
    NA_OUT_OF_CUBE_SCOPE,
    AttackSuccessContrastRow,
    MultiUEJainRow,
    _table_1_row_cells,
    _table_2_row_cells,
    _table_3_row_cells,
    build_table_1_rows,
    build_table_2_rows,
    build_table_3_rows,
    emit_table_csv,
    emit_table_latex,
    emit_table_markdown,
    format_ci_bracket,
    format_float,
    format_int,
    format_pct,
    write_table_three_formats,
)

# ---------------------------------------------------------------------------
# Float formatters
# ---------------------------------------------------------------------------


def test_format_float_basic() -> None:
    assert format_float(0.12345) == "0.1235"
    assert format_float(0.12345, precision=2) == "0.12"
    assert format_float(-0.0) == "0.0000"
    assert format_float(float("nan")) == NA_CELL
    assert format_float(float("inf")) == NA_CELL
    assert format_float(None) == NA_CELL  # type: ignore[arg-type]


def test_format_ci_bracket_nan_safe() -> None:
    assert format_ci_bracket(0.1, 0.2) == "[0.1000, 0.2000]"
    assert format_ci_bracket(float("nan"), 0.2) == NA_CELL
    assert format_ci_bracket(0.1, float("nan")) == NA_CELL


def test_format_int_pct() -> None:
    assert format_int(5) == "5"
    assert format_int(5.7) == "6"
    assert format_int(None) == NA_CELL
    assert format_int(float("nan")) == NA_CELL
    assert format_pct(58.123) == "58.1"
    assert format_pct(float("nan")) == NA_CELL


# ---------------------------------------------------------------------------
# Table 1 builder
# ---------------------------------------------------------------------------


def _fake_per_attack_bundle() -> dict[str, object]:
    cells_olla = [
        {
            "attack": "over_report",
            "strength_field": "strength_db",
            "strength_value": 9.0,
            "bler_mean": 0.5,
            "bler_ci_lower": 0.45,
            "bler_ci_upper": 0.55,
            "outage_prob": 0.6,
            "mcs_variance": 12.3,
            "recovery_time_slots_mean": 4.2,
        },
        {
            "attack": "oscillatory",
            "strength_field": "amplitude_db",
            "strength_value": 9.0,
            "bler_mean": 0.3,
            "bler_ci_lower": 0.25,
            "bler_ci_upper": 0.35,
            "outage_prob": 0.4,
            "mcs_variance": 9.8,
            "recovery_time_slots_mean": 3.1,
        },
        {
            "attack": "targeted_tail",
            "strength_field": "strength_db",
            "strength_value": 9.0,
            "bler_mean": 0.4,
            "bler_ci_lower": 0.35,
            "bler_ci_upper": 0.45,
            "outage_prob": 0.5,
            "mcs_variance": 11.0,
            "recovery_time_slots_mean": 3.6,
        },
        {
            "attack": "harq_tamper",
            "strength_field": "p_flip",
            "strength_value": 0.25,
            "bler_mean": 0.22,
            "bler_ci_lower": 0.18,
            "bler_ci_upper": 0.27,
            "outage_prob": 0.3,
            "mcs_variance": 5.5,
            "recovery_time_slots_mean": 6.4,
        },
    ]
    return {
        "by_triple": {
            ("awgn", "cqi_sinr_bias", "olla"): {"cells": cells_olla},
            ("awgn", "cqi_sinr_bias", "salad"): {"cells": cells_olla},
            ("awgn", "cqi_sinr_bias", "salad_cqi"): {"cells": cells_olla},
            ("awgn", "oscillatory", "olla"): {"cells": cells_olla},
            ("awgn", "oscillatory", "salad"): {"cells": cells_olla},
            ("awgn", "oscillatory", "salad_cqi"): {"cells": cells_olla},
            ("awgn", "targeted_tail", "olla"): {"cells": cells_olla},
            ("awgn", "targeted_tail", "salad"): {"cells": cells_olla},
            ("awgn", "targeted_tail", "salad_cqi"): {"cells": cells_olla},
            ("awgn", "spatial_harq", "olla"): {"cells": cells_olla},
            ("awgn", "spatial_harq", "salad"): {"cells": cells_olla},
            ("awgn", "spatial_harq", "salad_cqi"): {"cells": cells_olla},
        }
    }


def _fake_three_way_payload() -> dict[str, object]:
    return {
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
            }
        ]
    }


def test_build_table_1_emits_per_family_per_baseline() -> None:
    rows = build_table_1_rows(
        per_attack_bundle=_fake_per_attack_bundle(),
        three_way_payload=_fake_three_way_payload(),
        channels=("awgn",),
        baselines=("olla", "salad", "salad_cqi"),
    )
    # 5 families on awgn -> spatial_harq_ri row is cube-gap (awgn is
    # not the MIMO channel). Other 4 families emit 3 baseline rows
    # each = 12. Plus 1 cube-gap row for spatial_harq_ri = 13.
    assert len(rows) == 13
    # Pick out the OLLA row of cqi_sinr_bias and check the DD CI.
    olla = [
        r
        for r in rows
        if r.attack_family == "cqi_sinr_bias" and r.baseline == "olla" and not r.cube_gap
    ]
    assert len(olla) == 1
    assert math.isclose(olla[0].dd_vs_vanilla_mean, 0.21)
    assert math.isclose(olla[0].dd_vs_salad_cqi_mean, 0.08)
    # Non-OLLA baseline rows leave DD blank.
    salad = [
        r
        for r in rows
        if r.attack_family == "cqi_sinr_bias" and r.baseline == "salad" and not r.cube_gap
    ]
    assert len(salad) == 1
    assert math.isnan(salad[0].dd_vs_vanilla_mean)


def test_table_1_row_cells_handles_cube_gap() -> None:
    row = AttackSuccessContrastRow(
        channel="cdl_a_rt",
        attack_family="cqi_sinr_bias",
        attack_operator="over_report",
        strength_field="strength_db",
        strength_value=9.0,
        baseline="--",
        cube_gap=True,
        note="reserved",
    )
    cells = _table_1_row_cells(row)
    # The 5th cell (baseline column) should carry the cube-gap
    # marker; the rest after are NA.
    assert NA_OUT_OF_CUBE_SCOPE in cells[4]


# ---------------------------------------------------------------------------
# Table 2 builder
# ---------------------------------------------------------------------------


def test_build_table_2_orders_lockstep_then_selective() -> None:
    jain = {
        "cells": [
            {
                "allocator": "pf",
                "attack": "null",
                "n_shards": 5,
                "shard_ids": ["tierA__ch_urban_canyon_multiue__atk_null"],
                "headline_ci": {"mean": 0.99, "lower": 0.98, "upper": 1.0},
                "prb_jain_ci": {"mean": 0.95, "lower": 0.93, "upper": 0.97},
            }
        ]
    }
    sel = {
        "cells": [
            {
                "allocator": "pf",
                "attack": "ri_inflate",
                "target_ue_id": 0,
                "n_shards": 5,
                "shard_ids": ["tierA__ch_urban_canyon_multiue_mimo__atk_ri_inflate__sel_ue_0"],
                "cell_jain_ci": {"mean": 0.8, "lower": 0.75, "upper": 0.85},
                "spared_jain_ci": {"mean": 0.7, "lower": 0.65, "upper": 0.75},
            }
        ]
    }
    rows = build_table_2_rows(jain_payload=jain, jain_selective_payload=sel)
    assert rows[0].regime == "lockstep"
    assert rows[1].regime == "selective"
    assert rows[1].channel == "urban_canyon_multiue_mimo"
    assert rows[1].target_ue_id == 0
    assert math.isclose(rows[1].spared_jain_mean, 0.7)


def test_table_2_row_cells_targets() -> None:
    row = MultiUEJainRow(
        regime="selective",
        channel="urban_canyon_multiue_mimo",
        allocator="pf",
        attack="ri_inflate",
        target_ue_id=2,
        n_shards=5,
        throughput_jain_mean=0.8,
        throughput_jain_ci_lower=0.75,
        throughput_jain_ci_upper=0.85,
        prb_jain_mean=float("nan"),
        prb_jain_ci_lower=float("nan"),
        prb_jain_ci_upper=float("nan"),
        spared_jain_mean=0.7,
        spared_jain_ci_lower=0.65,
        spared_jain_ci_upper=0.75,
    )
    cells = _table_2_row_cells(row)
    assert cells[4] == "2"  # target_ue_id column
    assert "0.7000" in cells[8]  # spared_jain cell


# ---------------------------------------------------------------------------
# Table 3 builder
# ---------------------------------------------------------------------------


def test_build_table_3_populates_anchor() -> None:
    rue_bundle = {
        "by_cell": {
            ("awgn", "null", "olla", "strength_db", 0.0, None): {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "n_seeds": 5,
                "allocator": None,
                "rue_sched_mean": 0.4091,
                "rue_sched_ci_lower": 0.4054,
                "rue_sched_ci_upper": 0.4130,
                "rue_good_mean": 0.3981,
                "rue_good_ci_lower": 0.3939,
                "rue_good_ci_upper": 0.4019,
                "rue_waste_mean": 0.0110,
                "rue_waste_ci_lower": 0.0101,
                "rue_waste_ci_upper": 0.0120,
                "delta_rue_good_mean": float("nan"),
            },
        }
    }
    rows = build_table_3_rows(
        rue_bundle=rue_bundle,
        channels=("awgn",),
        operators=("null",),
        baselines=("olla",),
    )
    assert len(rows) == 1
    r = rows[0]
    assert math.isclose(r.rue_sched_mean, 0.4091)
    # waste_share = 100 * 0.0110 / 0.4091 ~ 2.689
    assert 2.5 < r.waste_share_of_sched_pct < 3.0


def test_build_table_3_mimo_unsupported_flag() -> None:
    """Pre-Sprint-10 MIMO cell shape: allocator=None, n_seeds=0 -> mimo_unsupported."""
    rue_bundle = {
        "by_cell": {
            (
                "urban_canyon_multiue_mimo",
                "ri_inflate",
                "olla",
                "strength",
                3.0,
                None,
            ): {
                "channel": "urban_canyon_multiue_mimo",
                "attack": "ri_inflate",
                "baseline": "olla",
                "n_seeds": 0,
                "allocator": None,
                "rue_sched_mean": float("nan"),
            },
        }
    }
    rows = build_table_3_rows(
        rue_bundle=rue_bundle,
        channels=("urban_canyon_multiue_mimo",),
        operators=("ri_inflate",),
        baselines=("olla",),
    )
    assert rows[0].mimo_unsupported is True
    cells = _table_3_row_cells(rows[0])
    assert NA_MIMO_RUE_PHASE_5 in cells[4]


def test_build_table_3_mimo_post_fix_shape() -> None:
    """Post-Sprint-10 MIMO cell shape: allocator!=None, populated."""
    cell = {
        "channel": "urban_canyon_multiue_mimo",
        "attack": "ri_inflate",
        "baseline": "olla",
        "n_seeds": 5,
        "allocator": "pf",
        "rue_sched_mean": 0.2,
        "rue_sched_ci_lower": 0.18,
        "rue_sched_ci_upper": 0.22,
        "rue_good_mean": 0.05,
        "rue_good_ci_lower": 0.04,
        "rue_good_ci_upper": 0.06,
        "rue_waste_mean": 0.15,
        "rue_waste_ci_lower": 0.14,
        "rue_waste_ci_upper": 0.16,
        "delta_rue_good_mean": 0.10,
    }
    rue_bundle = {
        "by_cell": {
            (
                "urban_canyon_multiue_mimo",
                "ri_inflate",
                "olla",
                "strength",
                3.0,
                "pf",
            ): cell,
        }
    }
    rows = build_table_3_rows(
        rue_bundle=rue_bundle,
        channels=("urban_canyon_multiue_mimo",),
        operators=("ri_inflate",),
        baselines=("olla",),
    )
    assert rows[0].mimo_unsupported is False
    assert math.isclose(rows[0].rue_sched_mean, 0.2)
    # waste_share = 100 * 0.15 / 0.2 = 75.0
    assert math.isclose(rows[0].waste_share_of_sched_pct, 75.0)


# ---------------------------------------------------------------------------
# Per-format emitters
# ---------------------------------------------------------------------------


def test_emit_csv_byte_stable(tmp_path: Path) -> None:
    cells = [["a", "b", "c"], ["1", "2.5", "[0.1, 0.2]"]]
    headers = ["X", "Y", "Z"]
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    emit_table_csv(cells, headers=headers, output_path=a)
    emit_table_csv(cells, headers=headers, output_path=b)
    assert a.read_bytes() == b.read_bytes()
    # Newlines are unix-style.
    assert b"\r\n" not in a.read_bytes()
    assert a.read_text().splitlines()[0] == "X,Y,Z"


def test_emit_markdown_escapes_pipes(tmp_path: Path) -> None:
    cells = [["with|pipe", "no"]]
    headers = ["A", "B"]
    out = tmp_path / "m.md"
    emit_table_markdown(cells, headers=headers, output_path=out, caption="c")
    text = out.read_text()
    assert "with\\|pipe" in text
    assert text.endswith("\n")


def test_emit_latex_escapes_metacharacters(tmp_path: Path) -> None:
    cells = [["50% off", "$x_2$"]]
    headers = ["Pct", "Token"]
    out = tmp_path / "l.tex"
    emit_table_latex(
        cells,
        headers=headers,
        output_path=out,
        caption="c",
        label="t:test",
    )
    text = out.read_text()
    assert "50\\%" in text
    assert "\\$" in text
    assert "\\_" in text
    assert text.startswith("\\begin{table}")
    assert text.rstrip().endswith("\\end{table}")


def test_write_table_three_formats_returns_sha256s(tmp_path: Path) -> None:
    headers = [("col1", "Col 1"), ("col2", "Col 2")]
    cells = [["a", "b"], ["c", "d"]]
    result = write_table_three_formats(
        stem="test_table",
        headers=headers,
        rendered_rows=cells,
        output_dir=tmp_path,
        latex_caption="cap",
        latex_label="tab:t",
    )
    assert set(result.sha256) == {"csv", "tex", "md"}
    assert all(len(h) == 64 for h in result.sha256.values())
    # Re-emit produces identical sha256s.
    result2 = write_table_three_formats(
        stem="test_table",
        headers=headers,
        rendered_rows=cells,
        output_dir=tmp_path,
        latex_caption="cap",
        latex_label="tab:t",
    )
    assert result.sha256 == result2.sha256


# ---------------------------------------------------------------------------
# Dataset description
# ---------------------------------------------------------------------------


def test_dataset_axes_table_rows_walks_configs(tmp_path: Path) -> None:
    from attacks.impact.dataset_description import build_dataset_axes_table_rows

    # Minimal configs/ subset
    (tmp_path / "channels").mkdir()
    (tmp_path / "channels" / "awgn.yaml").write_text("name: awgn\n")
    (tmp_path / "channels" / "tdl_c.yaml").write_text("name: tdl_c\n")
    (tmp_path / "attacks").mkdir()
    (tmp_path / "attacks" / "null.yaml").write_text(
        "name: null\nstrength:\n  field: strength_db\n  grid: [0.0]\n"
    )
    (tmp_path / "attacks" / "over_report.yaml").write_text(
        "name: over_report\nstrength:\n  field: strength_db\n  grid: [0.0, 9.0]\n"
    )
    (tmp_path / "baselines").mkdir()
    (tmp_path / "baselines" / "olla.yaml").write_text("name: olla\n")
    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep" / "v1.yaml").write_text("blocks: []\n")

    rows = build_dataset_axes_table_rows(configs_root=tmp_path)
    # 10 axes (channel, attack, strength, baseline, allocator,
    # selective_target_ue_id, traffic, mobility, seed, num_ues).
    axis_names = [r.axis_name for r in rows]
    assert "channel" in axis_names
    assert "attack" in axis_names
    assert "selective_target_ue_id" in axis_names


# ---------------------------------------------------------------------------
# Discussion metrics
# ---------------------------------------------------------------------------


def test_extract_discussion_metrics_anchor_and_histogram() -> None:
    from attacks.impact.discussion import extract_discussion_metrics

    rue = {
        "release": {
            "manifest_sha256": "abc",
            "short_sha": "abc12345",
            "n_scenarios": 100,
        },
        "per_cell": [
            {
                "channel": "awgn",
                "attack": "null",
                "baseline": "olla",
                "strength_value": 0.0,
                "n_seeds": 5,
                "rue_sched_mean": 0.4091,
                "rue_sched_ci_lower": 0.4054,
                "rue_sched_ci_upper": 0.4130,
                "rue_waste_mean": 0.01,
            },
            {
                "channel": "awgn",
                "attack": "over_report",
                "baseline": "olla",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "n_seeds": 5,
                "rue_sched_mean": 0.4,
                "rue_waste_mean": 0.25,
            },
        ],
    }
    jain = {
        "cells": [
            {"allocator": "pf", "attack": "null", "headline_ci": {"mean": 0.99}},
            {
                "allocator": "pf",
                "attack": "over_report",
                "headline_ci": {"mean": 0.9},
            },
        ]
    }
    flat_cell = {
        "verdicts": [
            {
                "verdict_class": "harq_path_invariant",
                "evidence": {"columns": ["bler_observed", "mcs"]},
                "coordinate": {
                    "channel": "awgn",
                    "attack": "over_report",
                    "baseline": "salad",
                },
            },
            {"verdict_class": "no_op_strength_anchor", "evidence": {}},
        ]
    }
    three_way = {"contrasts": []}
    per_attack = {"by_triple": {}}

    dm = extract_discussion_metrics(
        rue_payload=rue,
        jain_payload=jain,
        flat_cell_payload=flat_cell,
        three_way_payload=three_way,
        per_attack_bundle=per_attack,
    )

    assert dm["schema_version"] == "p4s10e.v1"
    assert dm["boccuzzi_rue_sched_calibration_anchor"]["rue_sched_mean"] == 0.4091
    assert dm["flat_cell_verdict_histogram"]["harq_path_invariant"] == 1
    assert dm["vanilla_salad_immunity_extent"]["n_verdicts"] == 1
    # 100 * 0.25 / 0.4 = 62.5%, above the 50% threshold
    assert len(dm["notable_rue_waste_signatures"]) == 1
    assert dm["notable_rue_waste_signatures"][0]["waste_share_of_sched_pct"] == 62.5
    # Multi-UE Jain drop: null=0.99, attacked=0.9 -> drop=0.09
    drops = dm["multi_ue_lockstep_jain_drop_per_attack"]
    assert len(drops) == 1
    assert math.isclose(drops[0]["jain_drop"], 0.09, rel_tol=1e-9)


def test_write_discussion_metrics_ascii_byte_stable(tmp_path: Path) -> None:
    from attacks.impact.discussion import write_discussion_metrics

    payload = {"schema_version": "p4s10.v1", "nan_field": None, "value": 1.5}
    a = write_discussion_metrics(payload, output_dir=tmp_path, filename="a.json")
    b = write_discussion_metrics(payload, output_dir=tmp_path, filename="b.json")
    assert a.read_bytes() == b.read_bytes()
    text = a.read_text()
    # ASCII-encodable and ends in newline
    assert text.endswith("\n")
    assert text.encode("ascii") == a.read_bytes()
    assert json.loads(text)["schema_version"] == "p4s10.v1"
