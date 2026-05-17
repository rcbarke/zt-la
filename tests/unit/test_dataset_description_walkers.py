"""Phase 4 Sprint 10 Phase D.1.b / D.1.c -- dataset_description walker tests.

D.1.b pins :func:`_attack_strength_grid` to walk both the legacy
``strength: { field, grid }`` block AND the v1 top-level
``strength_grid`` / ``strength_field`` shape. The Phase C emit
relied on Shape A, which the v1 attack YAMLs do not carry, so
the strength row rendered blank.

D.1.c pins :func:`_per_block_breakdown` to walk both the legacy
``blocks: [...]`` list AND the v1 top-level ``tier_*`` keys. The
Phase C emit relied on Shape A, which ``v1.yaml`` does not have,
so section 3 rendered ``?`` for every block.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from attacks.impact.dataset_description import (  # noqa: E402
    _attack_strength_grid,
    _per_block_breakdown,
    _tier_label_from_block_key,
)

# ---------------------------------------------------------------------------
# D.1.b -- _attack_strength_grid
# ---------------------------------------------------------------------------


def _write_attack_yaml(configs_root: Path, attack: str, body: dict) -> None:
    """Write an attack YAML to configs/attacks/<attack>.yaml."""
    attack_dir = configs_root / "attacks"
    attack_dir.mkdir(parents=True, exist_ok=True)
    (attack_dir / f"{attack}.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")


class TestAttackStrengthGridShapeA:
    """Legacy nested ``strength: { field, grid }`` shape."""

    def test_reads_field_and_grid_from_nested_block(self, tmp_path: Path) -> None:
        _write_attack_yaml(
            tmp_path,
            "legacy_attack",
            {"strength": {"field": "strength_db", "grid": [0.0, 3.0, 6.0]}},
        )
        field, grid = _attack_strength_grid(tmp_path, "legacy_attack")
        assert field == "strength_db"
        assert grid == [0.0, 3.0, 6.0]

    def test_sorted_output(self, tmp_path: Path) -> None:
        _write_attack_yaml(
            tmp_path,
            "unsorted",
            {"strength": {"field": "p_flip", "grid": [0.5, 0.0, 0.25]}},
        )
        _field, grid = _attack_strength_grid(tmp_path, "unsorted")
        assert grid == sorted(grid)


class TestAttackStrengthGridShapeB:
    """v1 top-level ``strength_grid`` / ``strength_field`` shape."""

    def test_reads_top_level_strength_grid(self, tmp_path: Path) -> None:
        _write_attack_yaml(
            tmp_path,
            "over_report",
            {
                "strength_grid": [0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
                "strength_field": "strength_db",
            },
        )
        field, grid = _attack_strength_grid(tmp_path, "over_report")
        assert field == "strength_db"
        assert grid == [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]

    def test_admits_integer_grid_values(self, tmp_path: Path) -> None:
        _write_attack_yaml(
            tmp_path,
            "ri_inflate",
            {"strength_grid": [0, 1, 2, 3], "strength_field": "strength"},
        )
        field, grid = _attack_strength_grid(tmp_path, "ri_inflate")
        assert field == "strength"
        assert grid == [0.0, 1.0, 2.0, 3.0]

    def test_against_live_v1_attack_yaml(self) -> None:
        """The v1 over_report.yaml in the repo is the canonical
        Shape B reference. This regression test would have surfaced
        the pre-D.1.b bug in CI: pre-patch returned ``("", [])``.
        """
        configs_root = _REPO_ROOT / "configs"
        if not (configs_root / "attacks" / "over_report.yaml").is_file():
            pytest.skip("configs/attacks/over_report.yaml missing")
        field, grid = _attack_strength_grid(configs_root, "over_report")
        assert field == "strength_db"
        assert len(grid) > 0
        assert 0.0 in grid


class TestAttackStrengthGridMissing:
    def test_missing_yaml_returns_empty(self, tmp_path: Path) -> None:
        field, grid = _attack_strength_grid(tmp_path, "no_such_attack")
        assert field == ""
        assert grid == []

    def test_neither_shape_returns_empty(self, tmp_path: Path) -> None:
        _write_attack_yaml(
            tmp_path,
            "no_strength_block",
            {"name": "no_strength_block"},
        )
        field, grid = _attack_strength_grid(tmp_path, "no_strength_block")
        assert field == ""
        assert grid == []


# ---------------------------------------------------------------------------
# D.1.c -- _per_block_breakdown
# ---------------------------------------------------------------------------


class TestPerBlockBreakdownShapeA:
    """Legacy ``blocks: [...]`` list shape."""

    def test_renders_one_line_per_block(self) -> None:
        sweep = {
            "blocks": [
                {
                    "name": "tier_a",
                    "tier": "A",
                    "channels": ["awgn", "tdl_c"],
                    "num_ues": 1,
                },
                {
                    "name": "tier_a_multiue",
                    "tier": "A",
                    "channels": ["urban_canyon_multiue"],
                    "num_ues": 4,
                },
            ],
        }
        report = {"counts_by_block": {"tier_a": 1305, "tier_a_multiue": 204}}
        lines = _per_block_breakdown(sweep, report)
        assert len(lines) == 2
        assert "tier_a:" in lines[0]
        assert "scenarios=1305" in lines[0]
        assert "tier_a_multiue:" in lines[1]
        assert "scenarios=204" in lines[1]


class TestPerBlockBreakdownShapeB:
    """v1 top-level ``tier_*`` key shape."""

    def test_renders_one_line_per_tier_block(self) -> None:
        sweep = {
            "name": "v1",
            "tier_a": {
                "channels": ["awgn", "tdl_c", "tdl_d", "cdl_a"],
                "attacks": ["null", "over_report", "ri_inflate"],
                "baselines": ["olla", "salad", "salad_cqi"],
                "num_ues": 1,
            },
            "tier_b": {
                "channels": ["awgn", "tdl_c", "tdl_d"],
                "attacks": ["null", "over_report"],
                "baselines": ["olla", "salad"],
                "num_ues": 1,
            },
            "tier_a_multiue": {
                "channels": ["urban_canyon_multiue"],
                "attacks": ["null", "over_report"],
                "baselines": ["olla", "salad"],
                "num_ues": 4,
                "allocators": ["pf", "round_robin"],
            },
            # Seed lists with the tier_ prefix on the sibling key
            # must NOT be treated as blocks.
            "seeds_tier_a": [0],
            "seeds_tier_b": [0, 1, 2, 3, 4],
        }
        lines = _per_block_breakdown(sweep, None)
        # 3 tier blocks (the seeds_* keys are filtered out by the
        # ``startswith("tier_")`` test in the walker).
        tier_lines = [line for line in lines if line.startswith("tier_")]
        assert len(tier_lines) == 3
        # Sorted order: tier_a, tier_a_multiue, tier_b
        names = [line.split(":", 1)[0] for line in tier_lines]
        assert names == ["tier_a", "tier_a_multiue", "tier_b"]

    def test_tier_label_derived_from_block_key(self) -> None:
        sweep = {
            "tier_b_mimo": {
                "channels": ["tdl_c", "tdl_d"],
                "attacks": ["ri_inflate"],
                "baselines": ["olla"],
            },
        }
        lines = _per_block_breakdown(sweep, None)
        assert any("tier=B" in line for line in lines)

    def test_against_live_v1_sweep(self) -> None:
        v1_path = _REPO_ROOT / "configs" / "sweep" / "v1.yaml"
        if not v1_path.is_file():
            pytest.skip("configs/sweep/v1.yaml missing")
        sweep = yaml.safe_load(v1_path.read_text(encoding="utf-8"))
        lines = _per_block_breakdown(sweep, None)
        # v1.yaml carries 6 top-level tier_* blocks.
        tier_lines = [line for line in lines if line.startswith("tier_")]
        assert len(tier_lines) == 6
        names = [line.split(":", 1)[0] for line in tier_lines]
        assert "tier_a" in names
        assert "tier_b" in names
        assert "tier_a_multiue" in names
        assert "tier_b_mimo" in names


class TestTierLabelFromBlockKey:
    def test_simple_tier_keys(self) -> None:
        assert _tier_label_from_block_key("tier_a") == "A"
        assert _tier_label_from_block_key("tier_b") == "B"

    def test_compound_tier_keys(self) -> None:
        assert _tier_label_from_block_key("tier_a_multiue") == "A"
        assert _tier_label_from_block_key("tier_b_mimo") == "B"
        assert _tier_label_from_block_key("tier_a_multiue_selective_csi") == "A"

    def test_non_tier_key(self) -> None:
        assert _tier_label_from_block_key("seeds_tier_a") == ""
        assert _tier_label_from_block_key("name") == ""
