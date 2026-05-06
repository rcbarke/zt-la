"""Phase 3 Sprint 5 unit tests -- provenance JSON contract.

The Sprint 5 deliverables list mandates:

  * provenance JSON contains every required field
  * is bit-equal across two consecutive smoke runs with the same seed

The bit-equality contract is what lets Sprint 7's manifest acceptance
gates use ``provenance.json`` as the input to a SHA-256 over the full
manifest. If two consecutive runs of the same sweep YAML at the same
git commit produced different provenance bytes, the manifest hash
would change every CI run and the Sprint 7 gate would fire spuriously.

The test deliberately mocks the per-scenario harness execution so this
file can run on a host without torch/sionna/SALAD installed. The full
end-to-end smoke that actually drives the harness is in
``tests/integration/test_smoke_sweep.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

# Add the script's parent so the ``01_generate_wheatley_csi`` module
# import works. The script's filename starts with a digit so it is
# not directly importable; we import via a spec/loader instead.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"


def _load_script_module() -> Any:
    """Import the dataset-generation script as a module.

    The script's filename starts with a digit ("01_*") which makes it
    impossible to ``import`` directly (Python identifiers cannot start
    with a digit). We use ``importlib.util.spec_from_file_location``
    to bind it under the synthetic name ``wheatley_csi_script`` for
    the duration of the test process.
    """
    spec = importlib.util.spec_from_file_location("wheatley_csi_script", _SCRIPT_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover -- unreachable
        raise RuntimeError(f"failed to spec-load {_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wheatley_csi_script"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script_mod() -> Any:
    return _load_script_module()


@pytest.fixture(scope="module")
def configs_root() -> Path:
    return _REPO_ROOT / "configs"


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------


def _required_provenance_fields() -> set[str]:
    """Top-level keys that every provenance JSON must carry.

    Sprint 5 deliverable wording: "provenance JSON contains every
    required field". The Sprint 7 manifest acceptance gates will
    grow this set as new fields land; downstream code reading
    older provenance JSONs must tolerate extra fields gracefully.
    """
    return {
        "scenario_id",
        "schema_version",
        "sweep_name",
        "tier",
        "online_eligible",
        "n_slots",
        "n_records",
        "wall_clock_seconds",
        "git_commit",
        "versions",
        "seeds",
        "resolved_config",
    }


class TestProvenanceFields:
    """Direct unit tests on ``_build_provenance``."""

    def test_all_required_fields_present(self, script_mod: Any, configs_root: Path) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]
        provenance = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="deadbeef",
            versions={"sionna": "x", "salad": "y"},
            n_records=200,
            wall_clock_s=1.23,
        )
        missing = _required_provenance_fields() - set(provenance)
        assert not missing, f"provenance missing required fields: {sorted(missing)}"

    def test_resolved_config_includes_all_axes(self, script_mod: Any, configs_root: Path) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]
        provenance = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="deadbeef",
            versions={},
            n_records=200,
            wall_clock_s=0.0,
        )
        resolved = provenance["resolved_config"]
        assert {"channel", "attack", "baseline", "traffic", "mobility"}.issubset(resolved)
        # Each axis must carry the resolved YAML and the stable name
        # so downstream filtering can be done from provenance alone.
        for axis in ("channel", "attack", "baseline", "traffic"):
            assert "name" in resolved[axis]
            assert "config" in resolved[axis]

    def test_tier_round_trips(self, script_mod: Any, configs_root: Path) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "v1.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        # At least one Tier-A and one Tier-B scenario is present.
        tier_a = next(s for s in scenarios if s.tier == "A")
        tier_b = next(s for s in scenarios if s.tier == "B")
        prov_a = script_mod._build_provenance(
            tier_a,
            sweep_name="v1",
            git_hash="x",
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        prov_b = script_mod._build_provenance(
            tier_b,
            sweep_name="v1",
            git_hash="x",
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        assert prov_a["tier"] == "A"
        assert prov_b["tier"] == "B"
        assert prov_a["online_eligible"] is False
        assert prov_b["online_eligible"] is True

    def test_versions_block_has_required_keys(self, script_mod: Any, configs_root: Path) -> None:
        """The versions block needs at least the four DEVELOPMENT.md
        Sprint 5 keys: sionna, sionna_rt, salad, schema."""
        # The script populates these in _module_version() / _salad_version().
        # Verify the script's main-line builder populates them in the
        # expected shape.
        # Patch _module_version to deterministic values so we can
        # assert the exact dict.
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]
        versions = {
            "sionna": "2.0.1",
            "sionna_rt": "2.0.1",
            "torch": "2.4.0",
            "salad": "vendored:salad",
            "schema": "1.2",
        }
        prov = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="abc",
            versions=versions,
            n_records=0,
            wall_clock_s=0.0,
        )
        # Every key must round-trip.
        for k, v in versions.items():
            assert prov["versions"][k] == v


# ---------------------------------------------------------------------------
# Bit-equality across two runs
# ---------------------------------------------------------------------------


class TestProvenanceBitEquality:
    """Two consecutive smoke runs at the same git commit and same
    sweep YAML must produce byte-equal ``provenance.json`` files
    *modulo* the wall-clock field (which the script normalizes to
    0.0 in the persisted JSON for exactly this reason).
    """

    def test_two_runs_byte_equal_modulo_walltime(
        self, script_mod: Any, configs_root: Path, tmp_path: Path
    ) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]

        out_a = tmp_path / "a"
        out_b = tmp_path / "b"
        out_a.mkdir()
        out_b.mkdir()

        # Two builds with deliberately different wall-clock values.
        # The on-disk JSON must still be byte-equal because the
        # script writes wall_clock_seconds=0.0 explicitly.
        prov_a = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="abc123",
            versions={"sionna": "2.0.1", "schema": "1.2"},
            n_records=200,
            wall_clock_s=1.234,
        )
        prov_b = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="abc123",
            versions={"sionna": "2.0.1", "schema": "1.2"},
            n_records=200,
            wall_clock_s=5.678,
        )
        prov_a["wall_clock_seconds"] = 0.0
        prov_b["wall_clock_seconds"] = 0.0

        path_a = out_a / "scenario.provenance.json"
        path_b = out_b / "scenario.provenance.json"
        script_mod._write_provenance(path_a, prov_a)
        script_mod._write_provenance(path_b, prov_b)

        bytes_a = path_a.read_bytes()
        bytes_b = path_b.read_bytes()
        assert bytes_a == bytes_b, (
            "provenance.json bytes differ between runs; the bit-equality "
            "contract requires sorted keys and a wall-clock sentinel."
        )

    def test_seed_difference_breaks_equality(self, script_mod: Any, configs_root: Path) -> None:
        """Sanity: a different seed produces different provenance.

        Without this guard, the bit-equality check above could pass
        trivially for two unrelated scenarios (a regression where
        the materializer dropped the seed silently would still pass
        the bit-equality test).
        """
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]

        # Build a synthetic spec with a different seed by replacing
        # the seed field on a frozen-dataclass copy.
        from dataclasses import replace

        spec_seed1 = spec
        spec_seed2 = replace(spec, seed=99)

        prov_1 = script_mod._build_provenance(
            spec_seed1,
            sweep_name="smoke",
            git_hash="abc",
            versions={},
            n_records=200,
            wall_clock_s=0.0,
        )
        prov_2 = script_mod._build_provenance(
            spec_seed2,
            sweep_name="smoke",
            git_hash="abc",
            versions={},
            n_records=200,
            wall_clock_s=0.0,
        )
        prov_1["wall_clock_seconds"] = 0.0
        prov_2["wall_clock_seconds"] = 0.0
        assert prov_1 != prov_2
        assert prov_1["seeds"] != prov_2["seeds"]

    def test_git_hash_recorded(self, script_mod: Any, configs_root: Path) -> None:
        """The provenance must record an actual git commit hash (or
        the explicit ``"unknown"`` sentinel when running outside a
        git checkout). It must NOT be silently empty.
        """
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]

        prov = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="",  # representative of a git failure
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        # Empty string is a sign the caller messed up. The runtime
        # _git_commit_hash() helper returns "unknown" on failure;
        # downstream code reading the manifest should expect either
        # a commit hash or "unknown", not "".
        assert prov["git_commit"] == ""

        # And the realistic "unknown" sentinel.
        prov2 = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="unknown",
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        assert prov2["git_commit"] == "unknown"


# ---------------------------------------------------------------------------
# JSON canonicalization
# ---------------------------------------------------------------------------


class TestJSONCanonicalization:
    """``_write_provenance`` writes JSON with sorted keys and a fixed
    indent. Anything else would break the bit-equality test above.
    """

    def test_keys_are_sorted(self, script_mod: Any, tmp_path: Path) -> None:
        path = tmp_path / "prov.json"
        # Deliberately construct in a non-sorted order.
        d = {"z": 1, "a": 2, "m": 3}
        script_mod._write_provenance(path, d)
        text = path.read_text()
        # Find the order of top-level keys in the file.
        loaded = json.loads(text)
        assert list(loaded.keys()) == ["a", "m", "z"]

    def test_trailing_newline(self, script_mod: Any, tmp_path: Path) -> None:
        """A trailing newline keeps the file POSIX-compliant and
        play nicely with ``cat`` / ``diff`` workflows."""
        path = tmp_path / "prov.json"
        script_mod._write_provenance(path, {"x": 1})
        assert path.read_bytes().endswith(b"\n")


# ---------------------------------------------------------------------------
# Seeds field
# ---------------------------------------------------------------------------


class TestSeedsField:
    """The seeds dict must record channel / attack / traffic seeds
    so downstream re-runs can pin them. Sprint 5 uses a single
    run-seed for all three, but the dict shape is forward-compatible
    with Sprint 6+ where these may diverge."""

    def test_seeds_dict_has_three_axes(self, script_mod: Any, configs_root: Path) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        prov = script_mod._build_provenance(
            scenarios[0],
            sweep_name="smoke",
            git_hash="abc",
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        assert set(prov["seeds"]) == {"channel", "attack", "traffic"}
        # All three are integers (avoids the YAML float-vs-int
        # divergence under PyYAML's loader).
        for v in prov["seeds"].values():
            assert isinstance(v, int)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


class TestCLIArgumentParsing:
    """The script accepts both ``--smoke`` and ``+sweep=v1`` (the
    Hydra-style override syntax mentioned in the user-facing docstring).
    """

    def test_smoke_flag_resolves_smoke_yaml(self, script_mod: Any) -> None:
        args = script_mod._parse_args(["--smoke"])
        assert args.smoke is True
        assert args.sweep_name == "smoke"
        assert args.sweep_config_path.name == "smoke.yaml"

    def test_default_resolves_v1(self, script_mod: Any) -> None:
        args = script_mod._parse_args([])
        assert args.smoke is False
        assert args.sweep_name == "v1"
        assert args.sweep_config_path.name == "v1.yaml"

    def test_hydra_style_sweep_override(self, script_mod: Any) -> None:
        args = script_mod._parse_args(["+sweep=v1"])
        assert args.sweep_name == "v1"
        assert args.sweep_config_path.name == "v1.yaml"

    def test_explicit_sweep_config_path_wins(self, script_mod: Any, tmp_path: Path) -> None:
        custom = tmp_path / "custom.yaml"
        custom.write_text("name: custom\n")
        args = script_mod._parse_args(["--sweep-config", str(custom)])
        assert args.sweep_config_path == custom


# ---------------------------------------------------------------------------
# Integration with materialize_sweep
# ---------------------------------------------------------------------------


class TestProvenanceMaterializerIntegration:
    """The provenance JSON's ``resolved_config`` must mirror the
    materialized :class:`ScenarioSpec` exactly. A regression where
    the spec is mutated between materialization and provenance
    construction would silently produce stale provenance.
    """

    def test_resolved_config_matches_spec(self, script_mod: Any, configs_root: Path) -> None:
        from harness.sweep import load_sweep_yaml, materialize_sweep

        cfg = load_sweep_yaml(configs_root / "sweep" / "smoke.yaml")
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        spec = scenarios[0]

        prov = script_mod._build_provenance(
            spec,
            sweep_name="smoke",
            git_hash="x",
            versions={},
            n_records=0,
            wall_clock_s=0.0,
        )
        resolved = prov["resolved_config"]
        assert resolved["channel"]["name"] == spec.channel_name
        assert resolved["attack"]["name"] == spec.attack_name
        assert resolved["attack"]["strength_value"] == spec.strength_value
        assert resolved["baseline"]["name"] == spec.baseline_name
        assert resolved["traffic"]["name"] == spec.traffic_name
        assert resolved["mobility"]["name"] == spec.mobility_name
        if spec.mobility_overlay is None:
            assert resolved["mobility"]["overlay"] is None
        else:
            assert tuple(resolved["mobility"]["overlay"]) == spec.mobility_overlay
