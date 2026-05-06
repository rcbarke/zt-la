"""Unit tests for the Sprint 8 multi-UE axis on the sweep materializer.

These pin the byte-equivalence contract Sprint 8 promised:
single-UE blocks (``tier_a`` / ``tier_b``) materialize to
exactly the same flat list of :class:`ScenarioSpec` rows as
Sprint 7 produced, and a new ``tier_a_multiue`` block produces
specs with the right ``num_ues`` / ``allocator`` / ``tier``
shape without contaminating the single-UE shards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from harness.sweep import (
    ScenarioSpec,
    materialize_sweep,
    scenario_id,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_minimal_configs(configs_root: Path) -> None:
    """Write the minimum component YAMLs the materializer needs.

    The fixtures only carry enough fields to materialize cleanly --
    the tests assert on the materialization shape, not on runtime
    behaviour, so the per-component YAMLs are stripped to the
    operator and a one-element strength_grid.
    """
    (configs_root / "channels").mkdir(parents=True)
    (configs_root / "attacks").mkdir(parents=True)
    (configs_root / "baselines").mkdir(parents=True)
    (configs_root / "traffic").mkdir(parents=True)

    (configs_root / "channels" / "awgn.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "awgn",
                "channel_id": 0,
                "source_family": "phy",
                "tier": "B",
                "online_eligible": True,
                "channel_config": {"_target_": "channel.AWGNConfig"},
                "mean_snr_db_grid": [10.0],
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "channels" / "urban_canyon_multiue.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "urban_canyon_multiue",
                "channel_id": 5,
                "source_family": "rt",
                "scene_preset": "urban_street_canyon",
                "num_vehicle_ues": 4,
                "tier": "A",
                "online_eligible": False,
                "mean_snr_db_grid": [12.0],
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "attacks" / "null.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "null",
                "attack_label_id": 0,
                "tier": "B",
                "online_eligible": True,
                "operator": {"_target_": "attacks.NullAttack"},
                "strength_grid": [0.0],
                "strength_field": "shift_db",
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "attacks" / "over_report.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "over_report",
                "attack_label_id": 1,
                "tier": "B",
                "online_eligible": True,
                "operator": {
                    "_target_": "attacks.OverReportAttack",
                    "strength_db": 6.0,
                },
                "strength_grid": [3.0, 6.0],
                "strength_field": "shift_db",
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "baselines" / "olla.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "olla",
                "baseline_id": 0,
                "_target_": "link_adaptation.OLLALinkAdapter",
                "bler_target": 0.1,
                "delta_up": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "baselines" / "salad.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "salad",
                "baseline_id": 1,
                "_target_": "link_adaptation.SALADLinkAdapter",
                "bler_target": 0.1,
            }
        ),
        encoding="utf-8",
    )
    (configs_root / "traffic" / "urllc_low_rate_udp.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "urllc_low_rate_udp",
                "tier": "B",
                "online_eligible": True,
                "schedule": {"period": 5, "offset": 0},
            }
        ),
        encoding="utf-8",
    )


def _write_sweep(out_dir: Path, sweep_dict: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep_dict), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# scenario_id
# ---------------------------------------------------------------------------


class TestScenarioIdSprint8:
    def test_single_ue_id_byte_equivalent_to_sprint7(self) -> None:
        # The Sprint 8 default (num_ues=1, allocator=None) MUST
        # produce the same scenario_id as the pre-Sprint-8 form
        # (without the new kwargs at all).
        legacy_form = scenario_id(
            tier="A",
            channel="awgn",
            attack="over_report",
            strength_field="strength_db",
            strength_value=6.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
        )
        sprint8_form = scenario_id(
            tier="A",
            channel="awgn",
            attack="over_report",
            strength_field="strength_db",
            strength_value=6.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
            num_ues=1,
            allocator=None,
        )
        assert legacy_form == sprint8_form

    def test_multiue_id_appends_nues_and_alloc_segments(self) -> None:
        sid = scenario_id(
            tier="A",
            channel="urban_canyon_multiue",
            attack="over_report",
            strength_field="strength_db",
            strength_value=6.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
            num_ues=4,
            allocator="pf",
        )
        assert "nues_4" in sid
        assert "alloc_pf" in sid
        # Single-UE form must NOT contain those segments.
        single_ue_sid = scenario_id(
            tier="A",
            channel="urban_canyon_multiue",
            attack="over_report",
            strength_field="strength_db",
            strength_value=6.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
        )
        assert "nues_" not in single_ue_sid
        assert "alloc_" not in single_ue_sid

    def test_two_allocators_produce_distinct_ids(self) -> None:
        common = {
            "tier": "A",
            "channel": "urban_canyon_multiue",
            "attack": "over_report",
            "strength_field": "strength_db",
            "strength_value": 6.0,
            "baseline": "olla",
            "traffic": "urllc_low_rate_udp",
            "mobility": "stationary",
            "seed": 0,
            "num_ues": 4,
        }
        pf_id = scenario_id(allocator="pf", **common)
        rr_id = scenario_id(allocator="round_robin", **common)
        assert pf_id != rr_id


# ---------------------------------------------------------------------------
# ScenarioSpec defaults
# ---------------------------------------------------------------------------


class TestScenarioSpecDefaults:
    def test_default_num_ues_is_one(self) -> None:
        spec = ScenarioSpec(
            tier="A",
            channel_name="awgn",
            channel_cfg={},
            attack_name="null",
            attack_cfg={},
            strength_value=0.0,
            strength_field="shift_db",
            baseline_name="olla",
            baseline_cfg={},
            traffic_name="urllc_low_rate_udp",
            traffic_cfg={},
            mobility_name="stationary",
            mobility_overlay=None,
            seed=0,
            n_slots=200,
            hdf5_compression="gzip",
            output_root="dataset/v1/",
        )
        assert spec.num_ues == 1
        assert spec.allocator is None


# ---------------------------------------------------------------------------
# materialize_sweep
# ---------------------------------------------------------------------------


class TestMultiUEMaterialization:
    def test_no_multiue_block_produces_only_single_ue(self, tmp_path: Path) -> None:
        # A sweep with only tier_a / tier_b -- byte-equivalent to
        # Sprint 7 behaviour.
        configs_root = tmp_path / "configs"
        _write_minimal_configs(configs_root)
        sweep_path = _write_sweep(
            tmp_path,
            {
                "n_slots": 50,
                "output_root": "dataset/test/",
                "hdf5_compression": "gzip",
                "seeds_tier_a": [],
                "seeds_tier_b": [0, 1],
                "mobility_profiles": [{"name": "stationary", "min_speed": 0.0, "max_speed": 0.0}],
                "tier_a": None,
                "tier_b": {
                    "channels": ["awgn"],
                    "attacks": ["null"],
                    "baselines": ["olla"],
                    "traffic": ["urllc_low_rate_udp"],
                    "mobility": ["stationary"],
                },
            },
        )
        sweep_cfg = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
        specs = materialize_sweep(sweep_cfg, configs_root=configs_root)
        # 1 channel * 1 attack * 1 baseline * 1 traffic * 1 mobility * 2 seeds = 2
        assert len(specs) == 2
        assert all(s.num_ues == 1 for s in specs)
        assert all(s.allocator is None for s in specs)

    def test_tier_a_multiue_block_produces_multiue_specs(self, tmp_path: Path) -> None:
        configs_root = tmp_path / "configs"
        _write_minimal_configs(configs_root)
        sweep_path = _write_sweep(
            tmp_path,
            {
                "n_slots": 50,
                "output_root": "dataset/test/",
                "hdf5_compression": "gzip",
                "seeds_tier_a": [],
                "seeds_tier_b": [],
                "seeds_tier_a_multiue": [0, 1],
                "mobility_profiles": [{"name": "stationary", "min_speed": 0.0, "max_speed": 0.0}],
                "tier_a": None,
                "tier_b": None,
                "tier_a_multiue": {
                    "num_ues": 4,
                    "channels": ["urban_canyon_multiue"],
                    "attacks": ["null"],
                    "baselines": ["olla", "salad"],
                    "allocators": ["pf", "round_robin"],
                    "traffic": ["urllc_low_rate_udp"],
                    "mobility": ["stationary"],
                },
            },
        )
        sweep_cfg = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
        specs = materialize_sweep(sweep_cfg, configs_root=configs_root)
        # 1 channel * 2 allocators * 1 attack * 2 baselines * 1 traffic
        # * 1 mobility * 2 seeds = 8
        assert len(specs) == 8
        assert all(s.num_ues == 4 for s in specs)
        assert all(s.allocator in ("pf", "round_robin") for s in specs)
        # All produced specs carry tier="A" (the materializer
        # strips the "_multiue" suffix from the tier name).
        assert all(s.tier == "A" for s in specs)
        # Allocator-stamping cross-product: every (baseline,
        # allocator, seed) combination should appear exactly once
        # for the single channel/attack pair.
        keys = {(s.baseline_name, s.allocator, s.seed) for s in specs}
        assert len(keys) == 8

    def test_seeds_tier_a_multiue_falls_back_to_tier_a(self, tmp_path: Path) -> None:
        # When seeds_tier_a_multiue is absent, the multi-UE block
        # inherits the seeds_tier_a list. This keeps a sweep YAML
        # that adds a tier_a_multiue block without spelling out
        # the seeds materializing instead of crashing.
        configs_root = tmp_path / "configs"
        _write_minimal_configs(configs_root)
        sweep_path = _write_sweep(
            tmp_path,
            {
                "n_slots": 50,
                "output_root": "dataset/test/",
                "hdf5_compression": "gzip",
                "seeds_tier_a": [42, 43, 44],
                "seeds_tier_b": [],
                "mobility_profiles": [{"name": "stationary", "min_speed": 0.0, "max_speed": 0.0}],
                "tier_a": None,
                "tier_b": None,
                "tier_a_multiue": {
                    "num_ues": 4,
                    "channels": ["urban_canyon_multiue"],
                    "attacks": ["null"],
                    "baselines": ["olla"],
                    "allocators": ["pf"],
                    "traffic": ["urllc_low_rate_udp"],
                    "mobility": ["stationary"],
                },
                # seeds_tier_a_multiue omitted -> fallback to seeds_tier_a
            },
        )
        sweep_cfg = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
        specs = materialize_sweep(sweep_cfg, configs_root=configs_root)
        assert len(specs) == 3
        assert sorted(s.seed for s in specs) == [42, 43, 44]

    def test_empty_allocator_list_skips_multiue_block(self, tmp_path: Path) -> None:
        # A multi-UE block with no allocators declared must skip
        # cleanly (no half-built specs leaking through).
        configs_root = tmp_path / "configs"
        _write_minimal_configs(configs_root)
        sweep_path = _write_sweep(
            tmp_path,
            {
                "n_slots": 50,
                "output_root": "dataset/test/",
                "hdf5_compression": "gzip",
                "seeds_tier_a": [],
                "seeds_tier_b": [],
                "seeds_tier_a_multiue": [0],
                "mobility_profiles": [{"name": "stationary", "min_speed": 0.0, "max_speed": 0.0}],
                "tier_a": None,
                "tier_b": None,
                "tier_a_multiue": {
                    "num_ues": 4,
                    "channels": ["urban_canyon_multiue"],
                    "attacks": ["null"],
                    "baselines": ["olla"],
                    "allocators": [],
                    "traffic": ["urllc_low_rate_udp"],
                    "mobility": ["stationary"],
                },
            },
        )
        sweep_cfg = yaml.safe_load(sweep_path.read_text(encoding="utf-8"))
        specs = materialize_sweep(sweep_cfg, configs_root=configs_root)
        assert specs == []

    def test_smoke_sweep_yaml_byte_equivalent_to_sprint7(self) -> None:
        # The repo's own smoke YAML must materialize to exactly
        # the same 12 single-UE specs as Sprint 7 produced.
        from harness.sweep import load_sweep_yaml

        repo_root = Path(__file__).resolve().parents[2]
        sweep_path = repo_root / "configs" / "sweep" / "smoke.yaml"
        if not sweep_path.is_file():
            pytest.skip("repo smoke.yaml not present in test environment")
        sweep_cfg = load_sweep_yaml(sweep_path)
        specs = materialize_sweep(sweep_cfg, configs_root=repo_root / "configs")
        assert len(specs) == 12
        assert all(s.num_ues == 1 for s in specs)
        assert all(s.allocator is None for s in specs)
        # And every scenario_id is byte-equal to the legacy form.
        for s in specs:
            sid_explicit = scenario_id(
                tier=s.tier,
                channel=s.channel_name,
                attack=s.attack_name,
                strength_field=s.strength_field,
                strength_value=s.strength_value,
                baseline=s.baseline_name,
                traffic=s.traffic_name,
                mobility=s.mobility_name,
                seed=s.seed,
            )
            assert s.scenario_id == sid_explicit
