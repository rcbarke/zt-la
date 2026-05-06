"""Phase 3 Sprint 5 unit tests -- Hydra sweep materializer.

Covers the materializer's contract from the Sprint 5 deliverables list:

* Reference resolution by file name, including the ``"null"`` quoting
  case (``configs/sweep/v1.yaml`` quotes ``"null"`` so PyYAML keeps
  it as the string ``"null"`` and the materializer resolves
  ``configs/attacks/null.yaml`` whose internal ``name`` field is
  the deliberate divergent ``"null_attack"``).
* Per-attack strength expansion using ``strength_grid`` /
  ``strength_field`` / ``codebook_sweep``.
* Smoke YAML's per-attack ``strength_grid`` override taking
  precedence over the attack YAML's grid.
* Mobility-profile overlay onto channel YAML's ``min_speed`` /
  ``max_speed`` fields, including the AWGN no-overlay branch.
* Run-seed stamping into ``operator.seed`` for HARQ / PMI attacks
  and into ``baseline.seed`` for SALAD baselines.

These tests do NOT require torch / Sionna / SALAD to be installed --
they only exercise YAML resolution and dict mutation. The
integration-level smoke (``test_smoke_sweep.py``) is the one that
actually runs the harness and produces shards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.sweep import (
    SweepLoadError,
    _resolve_attack_entry,
    _stamp_attack_operator,
    _stamp_baseline,
    load_component_yaml,
    load_sweep_yaml,
    materialize_sweep,
    scenario_id,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO_ROOT / "configs"


@pytest.fixture
def configs_root() -> Path:
    """The repo's configs/ directory.

    Tests use the live YAMLs because the materializer's contract
    *is* "resolve the canonical configs"; mocking them would bury
    the very behavior the tests are checking.
    """
    return _CONFIGS


@pytest.fixture
def smoke_cfg() -> dict:
    """Loaded smoke sweep YAML."""
    return load_sweep_yaml(_CONFIGS / "sweep" / "smoke.yaml")


@pytest.fixture
def v1_cfg() -> dict:
    """Loaded v1 sweep YAML."""
    return load_sweep_yaml(_CONFIGS / "sweep" / "v1.yaml")


# ---------------------------------------------------------------------------
# Reference resolution -- the "null" quoting case
# ---------------------------------------------------------------------------


class TestNullAttackResolution:
    """The materializer must resolve the quoted ``"null"`` to
    ``configs/attacks/null.yaml`` whose internal name field is the
    deliberately-divergent ``"null_attack"`` (preventing PyYAML from
    collapsing the bare keyword to Python ``None``).
    """

    def test_null_resolves_to_null_attack_yaml(self, configs_root: Path) -> None:
        cfg = load_component_yaml("attacks", "null", configs_root)
        # The file's internal ``name`` is "null_attack" but the
        # filesystem name is "null" -- and the materializer keys on
        # the filesystem name. This is the documented exception.
        assert cfg["name"] == "null_attack"
        # Sweep-level reference is by file name "null", which the
        # sweep YAML has to quote.
        assert "operator" in cfg

    def test_null_in_smoke_materializes(self, smoke_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(smoke_cfg, configs_root=configs_root)
        nulls = [s for s in scenarios if s.attack_name == "null"]
        assert len(nulls) > 0
        # Every null scenario carries the resolved attack YAML
        # whose internal name is "null_attack" (file-name vs.
        # internal-name divergence).
        for s in nulls:
            assert s.attack_cfg["name"] == "null_attack"
            # And the materializer carries the file-system name
            # (the lookup key) on the spec itself.
            assert s.attack_name == "null"

    def test_null_resolves_in_v1(self, v1_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        nulls = [s for s in scenarios if s.attack_name == "null"]

        # Sprint 8 v1.yaml composition (single-UE block unchanged
        # from Sprint 7):
        #   Tier-A:           4 ch x 1 atk x 3 bl x 2 tr x 2 mob x 1 sd  = 48
        #   Tier-B:           3 ch x 1 atk x 3 bl x 1 tr x 1 mob x 5 sd  = 45
        #                                                        total  = 93
        # The single-UE assertion below is a hard pin -- those axes
        # are the v1 baseline and a drift here is a regression worth
        # surfacing immediately.
        single_ue_nulls = [s for s in nulls if s.num_ues == 1]
        assert len(single_ue_nulls) == 93, (
            f"v1 single-UE null-attack count drifted: got {len(single_ue_nulls)}, "
            f"expected 93. If configs/sweep/v1.yaml's seeds_tier_b or tier_a / "
            f"tier_b axis lists changed, recompute and update this assertion."
        )

        # Multi-UE block: Sprint 8 introduced the tier_a_multiue axes
        # but operators may legitimately customize the (baseline,
        # allocator, seed) lists for their workstation budget. Compute
        # the expected count from the YAML rather than hard-pinning so
        # the assertion does not spuriously fire when the operator
        # adds salad_cqi, drops an allocator, etc. The hard contract
        # we DO want to enforce is the cardinality formula:
        #   n = |channels| x 1(null grid) x |baselines| x |allocators|
        #       x |traffic| x |mobility| x |seeds|
        multiue_nulls = [s for s in nulls if s.num_ues > 1]
        mu_block = v1_cfg.get("tier_a_multiue") or {}
        if mu_block:
            seeds_mu = list(v1_cfg.get("seeds_tier_a_multiue") or v1_cfg.get("seeds_tier_a") or [])
            expected_mu = (
                len(mu_block.get("channels") or [])
                * 1  # null attack has a single-entry strength_grid
                * len(mu_block.get("baselines") or [])
                * len(mu_block.get("allocators") or [])
                * len(mu_block.get("traffic") or [])
                * len(mu_block.get("mobility") or [])
                * len(seeds_mu)
            )
        else:
            expected_mu = 0
        assert len(multiue_nulls) == expected_mu, (
            f"v1 multi-UE null-attack count mismatched the YAML: got "
            f"{len(multiue_nulls)}, computed {expected_mu} from the "
            f"tier_a_multiue block (channels x baselines x allocators x "
            f"traffic x mobility x seeds). If this assertion fails, the "
            f"materializer is double-counting OR the YAML has structurally "
            f"changed -- inspect both before relaxing the check."
        )

        assert len(nulls) == 93 + expected_mu, (
            f"v1 total null-attack count: got {len(nulls)}, expected "
            f"{93 + expected_mu} (93 single-UE + {expected_mu} multi-UE)."
        )

    def test_unquoted_null_would_fail(self, configs_root: Path, tmp_path: Path) -> None:
        """If a sweep YAML wrote ``- null`` (unquoted), PyYAML would
        emit Python ``None`` and the materializer must surface a
        clear error rather than silently dropping the entry.
        """
        bad = tmp_path / "bad.yaml"
        bad.write_text(
            """
name: bad
n_slots: 200
output_root: /tmp/bad/
hdf5_compression: null
seeds_tier_a: []
seeds_tier_b: [0]
mobility_profiles:
  - {name: stationary, min_speed: 0.0, max_speed: 0.0}
tier_a:
  channels: []
  attacks: []
  baselines: []
  traffic: []
  mobility: []
tier_b:
  channels: [awgn]
  # Unquoted null -- PyYAML returns Python None, not "null"
  attacks: [null]
  baselines: [olla]
  traffic: [urllc_low_rate_udp]
  mobility: [stationary]
""".strip()
        )
        cfg = load_sweep_yaml(bad)
        with pytest.raises(SweepLoadError):
            materialize_sweep(cfg, configs_root=configs_root)


# ---------------------------------------------------------------------------
# Strength expansion
# ---------------------------------------------------------------------------


class TestStrengthExpansion:
    """Verify ``strength_grid`` / ``strength_field`` expansion and
    the smoke YAML's per-attack override pathway.
    """

    def test_over_report_default_grid_expands(self, configs_root: Path, tmp_path: Path) -> None:
        """``configs/attacks/over_report.yaml`` declares
        ``strength_grid: [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]`` -- six
        values. A minimal sweep with one channel/baseline/etc. should
        produce six scenarios for over_report.
        """
        sweep = tmp_path / "tiny.yaml"
        sweep.write_text(
            """
name: tiny
n_slots: 200
output_root: /tmp/tiny/
hdf5_compression: null
seeds_tier_a: []
seeds_tier_b: [0]
mobility_profiles:
  - {name: stationary, min_speed: 0.0, max_speed: 0.0}
tier_a: {channels: [], attacks: [], baselines: [], traffic: [], mobility: []}
tier_b:
  channels: [awgn]
  attacks: [over_report]
  baselines: [olla]
  traffic: [urllc_low_rate_udp]
  mobility: [stationary]
""".strip()
        )
        cfg = load_sweep_yaml(sweep)
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        assert len(scenarios) == 6
        # Strength field is "strength_db" for over_report.
        assert {s.strength_field for s in scenarios} == {"strength_db"}
        assert sorted(s.strength_value for s in scenarios) == [
            0.0,
            3.0,
            6.0,
            9.0,
            12.0,
            15.0,
        ]
        # The materializer must have stamped the strength into
        # operator.strength_db so a Hydra-instantiated operator
        # picks it up.
        for s in scenarios:
            assert s.attack_cfg["operator"]["strength_db"] == s.strength_value

    def test_pmi_codebook_sweep_expands(self, configs_root: Path, tmp_path: Path) -> None:
        """``configs/attacks/pmi_randomize.yaml`` declares
        ``codebook_sweep: [type1_2port, type1_4port]``. The
        materializer expands by codebook entry, not strength_grid,
        and uses ``codebook_index`` as the strength_field.
        """
        sweep = tmp_path / "pmi.yaml"
        sweep.write_text(
            """
name: pmi
n_slots: 200
output_root: /tmp/pmi/
hdf5_compression: null
seeds_tier_a: [0]
seeds_tier_b: []
mobility_profiles:
  - {name: stationary, min_speed: 0.0, max_speed: 0.0}
tier_a:
  channels: [cdl_a]
  attacks: [pmi_randomize]
  baselines: [olla]
  traffic: [urllc_low_rate_udp]
  mobility: [stationary]
tier_b: {channels: [], attacks: [], baselines: [], traffic: [], mobility: []}
""".strip()
        )
        cfg = load_sweep_yaml(sweep)
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        assert len(scenarios) == 2
        assert {s.strength_field for s in scenarios} == {"codebook_index"}
        assert sorted(s.strength_value for s in scenarios) == [0, 1]
        # operator.codebook_sizes has been stamped from each entry.
        sizes = {tuple(s.attack_cfg["operator"]["codebook_sizes"]) for s in scenarios}
        assert sizes == {(4, 1), (16, 4)}

    def test_smoke_strength_grid_override_takes_precedence(
        self, smoke_cfg: dict, configs_root: Path
    ) -> None:
        """The smoke YAML overrides ``over_report``'s strength_grid
        to ``[9.0]`` (single element). The materializer must honor
        the override and produce exactly 1 strength per
        (channel, baseline) tuple instead of 6.
        """
        scenarios = materialize_sweep(smoke_cfg, configs_root=configs_root)
        over = [s for s in scenarios if s.attack_name == "over_report"]
        # Smoke YAML's grid for over_report has one element (9.0).
        assert {s.strength_value for s in over} == {9.0}
        # 3 channels x 1 strength x 2 baselines x 1 seed = 6
        assert len(over) == 6


# ---------------------------------------------------------------------------
# Mobility overlay
# ---------------------------------------------------------------------------


class TestMobilityOverlay:
    """Mobility profiles overlay onto the channel YAML's
    ``min_speed``/``max_speed`` fields. AWGN has no such fields and
    skips the overlay.
    """

    def test_awgn_skips_overlay(self, configs_root: Path, tmp_path: Path) -> None:
        sweep = tmp_path / "awgn_ped.yaml"
        sweep.write_text(
            """
name: awgn_ped
n_slots: 200
output_root: /tmp/awgn_ped/
hdf5_compression: null
seeds_tier_a: [0]
seeds_tier_b: []
mobility_profiles:
  - {name: pedestrian_3mps, min_speed: 1.0, max_speed: 3.0}
tier_a:
  channels: [awgn]
  attacks: ["null"]
  baselines: [olla]
  traffic: [urllc_low_rate_udp]
  mobility: [pedestrian_3mps]
tier_b: {channels: [], attacks: [], baselines: [], traffic: [], mobility: []}
""".strip()
        )
        cfg = load_sweep_yaml(sweep)
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        assert len(scenarios) == 1
        s = scenarios[0]
        assert s.channel_name == "awgn"
        # AWGN has no speed knobs -> overlay is None.
        assert s.mobility_overlay is None
        # And the channel_config dict must NOT have grown speed fields.
        inner = s.channel_cfg.get("channel_config", {})
        assert "min_speed" not in inner
        assert "max_speed" not in inner

    def test_tdl_c_overlay_applied(self, configs_root: Path, tmp_path: Path) -> None:
        sweep = tmp_path / "tdl_ped.yaml"
        sweep.write_text(
            """
name: tdl_ped
n_slots: 200
output_root: /tmp/tdl_ped/
hdf5_compression: null
seeds_tier_a: [0]
seeds_tier_b: []
mobility_profiles:
  - {name: pedestrian_3mps, min_speed: 1.0, max_speed: 3.0}
tier_a:
  channels: [tdl_c]
  attacks: ["null"]
  baselines: [olla]
  traffic: [urllc_low_rate_udp]
  mobility: [pedestrian_3mps]
tier_b: {channels: [], attacks: [], baselines: [], traffic: [], mobility: []}
""".strip()
        )
        cfg = load_sweep_yaml(sweep)
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        s = scenarios[0]
        assert s.mobility_overlay == (1.0, 3.0)
        inner = s.channel_cfg["channel_config"]
        assert inner["min_speed"] == 1.0
        assert inner["max_speed"] == 3.0


# ---------------------------------------------------------------------------
# Seed stamping
# ---------------------------------------------------------------------------


class TestSeedStamping:
    """Run seed must be stamped into operator.seed for HARQ / PMI
    attacks and into baseline.seed for SALAD baselines.
    """

    def test_harq_tamper_seed_stamped(self, configs_root: Path, tmp_path: Path) -> None:
        sweep = tmp_path / "harq.yaml"
        sweep.write_text(
            """
name: harq
n_slots: 200
output_root: /tmp/harq/
hdf5_compression: null
seeds_tier_a: []
seeds_tier_b: [42]
mobility_profiles:
  - {name: stationary, min_speed: 0.0, max_speed: 0.0}
tier_a: {channels: [], attacks: [], baselines: [], traffic: [], mobility: []}
tier_b:
  channels: [awgn]
  attacks: [harq_tamper]
  baselines: [salad]
  traffic: [urllc_low_rate_udp]
  mobility: [stationary]
""".strip()
        )
        cfg = load_sweep_yaml(sweep)
        scenarios = materialize_sweep(cfg, configs_root=configs_root)
        # seed=42 must propagate to operator.seed (HARQ Bernoulli)
        # AND to baseline.seed (SALAD probing RNG).
        for s in scenarios:
            assert s.seed == 42
            assert s.attack_cfg["operator"]["seed"] == 42
            assert s.baseline_cfg["seed"] == 42

    def test_olla_baseline_no_seed_field(self, configs_root: Path) -> None:
        """OLLA has no ``seed`` field; the stamp helper is a no-op."""
        olla_cfg = load_component_yaml("baselines", "olla", configs_root)
        assert "seed" not in olla_cfg
        stamped = _stamp_baseline(olla_cfg, seed=99)
        assert "seed" not in stamped


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Two consecutive materializations of the same sweep YAML must
    produce byte-equal lists of :class:`ScenarioSpec` rows.

    This is the foundation the ``test_provenance_roundtrip.py`` gate
    builds on: without deterministic scenario ordering, two CI
    runs would produce non-equal manifests even at the same git
    commit.
    """

    def test_smoke_materializer_is_deterministic(self, smoke_cfg: dict, configs_root: Path) -> None:
        a = materialize_sweep(smoke_cfg, configs_root=configs_root)
        b = materialize_sweep(smoke_cfg, configs_root=configs_root)
        assert a == b
        # Order matters too -- not just set equality.
        assert [s.scenario_id for s in a] == [s.scenario_id for s in b]


# ---------------------------------------------------------------------------
# Helpers and edge cases
# ---------------------------------------------------------------------------


class TestHelpers:
    """Direct unit tests on the materializer's internal helpers."""

    def test_resolve_attack_string_form(self) -> None:
        name, override = _resolve_attack_entry("over_report")
        assert name == "over_report"
        assert override is None

    def test_resolve_attack_dict_form(self) -> None:
        entry = {"name": "over_report", "strength_grid": [9.0]}
        name, override = _resolve_attack_entry(entry)
        assert name == "over_report"
        assert override == {"strength_grid": [9.0]}

    def test_resolve_attack_dict_without_name_errors(self) -> None:
        with pytest.raises(SweepLoadError):
            _resolve_attack_entry({"strength_grid": [1.0]})

    def test_stamp_attack_operator_does_not_mutate_input(self, configs_root: Path) -> None:
        cfg = load_component_yaml("attacks", "over_report", configs_root)
        before = dict(cfg["operator"])
        stamped = _stamp_attack_operator(cfg, 12.0, "strength_db", seed=7)
        # Returned dict has the new value.
        assert stamped["operator"]["strength_db"] == 12.0
        # Input dict's operator block is unchanged.
        assert cfg["operator"] == before

    def test_scenario_id_is_filesystem_safe(self) -> None:
        sid = scenario_id(
            tier="B",
            channel="awgn",
            attack="over_report",
            strength_field="strength_db",
            strength_value=9.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
        )
        # Only [A-Za-z0-9_].
        for ch in sid:
            assert ch.isalnum() or ch == "_", f"scenario_id contains unsafe char {ch!r}: {sid!r}"

    def test_scenario_id_disambiguates_int_vs_float(self) -> None:
        # A float strength of 1.0 vs. an int strength of 1 must
        # produce different IDs because they reach different
        # operators (CSI shift vs. RI shift).
        a = scenario_id(
            tier="A",
            channel="cdl_a",
            attack="ri_inflate",
            strength_field="strength",
            strength_value=1,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
        )
        b = scenario_id(
            tier="A",
            channel="cdl_a",
            attack="over_report",
            strength_field="strength_db",
            strength_value=1.0,
            baseline="olla",
            traffic="urllc_low_rate_udp",
            mobility="stationary",
            seed=0,
        )
        assert a != b


# ---------------------------------------------------------------------------
# v1 sweep cardinality
# ---------------------------------------------------------------------------


class TestV1Sweep:
    """Smoke check on the canonical v1 sweep -- the cardinality
    must match the post-Sprint-5.5 v1.yaml header annotation
    (Tier-A ~1,872 + Tier-B ~1,305 = ~3,177 scenarios) so any
    future axis change to v1.yaml that blows out the budget
    surfaces here.
    """

    def test_v1_cardinality_in_budget(self, v1_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        # Post-Sprint-5.5 v1.yaml header math (configs/sweep/v1.yaml):
        #   Tier-A: 4 ch x 39 (atk,strength) x 3 bl x 2 tr x 2 mob x 1 sd = 1872
        #   Tier-B: 3 ch x 29 (atk,strength) x 3 bl x 1 tr x 1 mob x 5 sd = 1305
        #                                                         total  = 3177
        # We allow +/- 25% wiggle (2400-4000) because each attack
        # YAML carries its own strength_grid and a future tweak to
        # one of those grids should not break the unit test as long
        # as the overall scenario count stays inside the overnight
        # budget envelope.
        n = len(scenarios)
        assert 2400 <= n <= 4000, (
            f"v1 sweep produced {n} scenarios; configs/sweep/v1.yaml "
            f"header annotates ~3,177 (Tier-A ~1,872 + Tier-B ~1,305). "
            f"Either v1.yaml drifted (axis added/removed) or a per-attack "
            f"strength grid changed -- recompute Tier-A x Tier-B and "
            f"update the budget bounds here plus v1.yaml's annotation."
        )

    def test_v1_tier_split(self, v1_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        a = sum(1 for s in scenarios if s.tier == "A")
        b = sum(1 for s in scenarios if s.tier == "B")
        # Tier-A and Tier-B are mutually exclusive (per v1.yaml's
        # inline doc) and their union is the full sweep.
        assert a + b == len(scenarios)
        assert a > b, "Tier-A is the larger tier per v1.yaml's design"

    def test_v1_online_eligible_subset(self, v1_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        # Every Tier-B scenario whose component YAMLs are all
        # online_eligible:true is online-eligible. Tier-A scenarios
        # are never online-eligible.
        tier_a = [s for s in scenarios if s.tier == "A"]
        for s in tier_a:
            assert not s.online_eligible
        tier_b = [s for s in scenarios if s.tier == "B"]
        # The v1 Tier-B grid uses channels (awgn/tdl_c/tdl_d) and
        # traffic (urllc_low_rate_udp) that are all
        # online_eligible:true, so every Tier-B scenario must be
        # online-eligible.
        for s in tier_b:
            assert s.online_eligible, (
                f"Tier-B scenario {s.scenario_id} is not online-eligible "
                f"despite all components being online_eligible:true"
            )


# ---------------------------------------------------------------------------
# ScenarioSpec immutability
# ---------------------------------------------------------------------------


class TestScenarioSpec:
    """ScenarioSpec is frozen so the materializer's output cannot
    be mutated after the fact -- a key part of the byte-equality
    contract test_provenance_roundtrip.py depends on.
    """

    def test_scenario_spec_is_frozen(self, smoke_cfg: dict, configs_root: Path) -> None:
        scenarios = materialize_sweep(smoke_cfg, configs_root=configs_root)
        spec = scenarios[0]
        with pytest.raises((AttributeError, TypeError)):
            spec.seed = 999  # type: ignore[misc] -- frozen dataclass

    def test_scenario_spec_is_hashable(self, smoke_cfg: dict, configs_root: Path) -> None:
        # Frozen dataclasses are hashable iff all fields are
        # hashable. ScenarioSpec contains dicts (channel_cfg,
        # attack_cfg, etc.) which are NOT hashable, so the spec
        # itself is not directly hashable. We assert that the
        # *scenario_id* (a string) is unique across the materialized
        # list, which is the property downstream code actually
        # depends on.
        scenarios = materialize_sweep(smoke_cfg, configs_root=configs_root)
        ids = [s.scenario_id for s in scenarios]
        assert len(ids) == len(set(ids)), "scenario_ids must be unique within a sweep"
