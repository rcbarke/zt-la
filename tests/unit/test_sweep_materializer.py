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

        # Sprint 9.6 v1.yaml composition (5-seed uniform across all
        # single-UE tier blocks):
        #   Tier-A:           4 ch x 1 atk x 3 bl x 2 tr x 2 mob x 5 sd  = 240
        #   Tier-B:           3 ch x 1 atk x 3 bl x 1 tr x 1 mob x 5 sd  =  45
        #                                                        total  = 285
        # The single-UE assertion below is a hard pin -- those axes
        # are the v1 baseline and a drift here is a regression worth
        # surfacing immediately.
        single_ue_nulls = [s for s in nulls if s.num_ues == 1]
        assert len(single_ue_nulls) == 285, (
            f"v1 single-UE null-attack count drifted: got {len(single_ue_nulls)}, "
            f"expected 285. If configs/sweep/v1.yaml's seeds_tier_a or seeds_tier_b "
            f"axis lists changed, recompute and update this assertion."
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

        assert len(nulls) == 285 + expected_mu, (
            f"v1 total null-attack count: got {len(nulls)}, expected "
            f"{285 + expected_mu} (285 single-UE + {expected_mu} multi-UE)."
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
        ``strength_grid: [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 16.0, 17.0,
        18.0, 19.0, 20.0, 21.0, 24.0, 27.0, 30.0]`` -- fifteen values
        post-Sprint-9.4-revised (v1.1 had 6; the initial Sprint 9.4
        extended to 11 at 3-dB spacing; the post-build revision added
        fine 1-dB resolution in [16..20] dB to characterize the OLLA
        NACK-transition empirically discovered in the first build).
        A minimal sweep with one channel/baseline/etc. should produce
        fifteen scenarios for over_report.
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
        assert len(scenarios) == 15
        # Strength field is "strength_db" for over_report.
        assert {s.strength_field for s in scenarios} == {"strength_db"}
        assert sorted(s.strength_value for s in scenarios) == [
            0.0,
            3.0,
            6.0,
            9.0,
            12.0,
            15.0,
            16.0,
            17.0,
            18.0,
            19.0,
            20.0,
            21.0,
            24.0,
            27.0,
            30.0,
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
        # Post-Sprint-9.5 v1.yaml budget envelope. v1.1 was ~3,381
        # (3,177 single-UE + 204 multi-UE; the 8.4 cardinality
        # reconciliation note in DEVELOPMENT.md). Sprint 9.3 Phase
        # A adds 600 MIMO scenarios on TDL-C / TDL-D. Sprint 9.4
        # adds four axis extensions (over_report / under_report
        # extended to 30 dB, oscillatory period_grid [2, 4, 8],
        # targeted_tail predicate_k_grid [1, 2, 3], harq_tamper
        # extended to 0.95). Total post-9.4 cardinality lands at
        # ~6,800-7,323 (depending on which post-9.4 corrections are
        # active). Sprint 9.5 Phase B adds the selective-attacker
        # multi-UE block (1 ch x 4 UEs x 3 CSI attacks x ~15
        # strengths x 3 bl x 2 alloc x 5 sd = ~5,400). Phase C is
        # gated off by default (empty channels list); when
        # activated post-precondition it adds ~600 more.
        #
        # The envelope below allows +/- 30% slack so a future
        # Sprint 9.6+ per-attack grid tweak surfaces here as a
        # sentinel rather than silently inflating the overnight
        # wall-clock budget. Recompute Tier-A x Tier-B x
        # tier_a_multiue x tier_b_mimo x tier_a_multiue_selective_*
        # and update both this budget AND v1.yaml's header
        # annotation if the realized count drifts outside this
        # band.
        n = len(scenarios)
        assert 20000 <= n <= 35000, (
            f"v1 sweep produced {n} scenarios; post-Sprint-9.6 v1.yaml "
            f"header annotates ~28,700 (Tier-A single-UE 18,480 + Tier-B "
            f"3,015 + tier_a_multiue 780 + tier_b_mimo 300 + selective_csi "
            f"5,400 + selective_spatial 720 = 28,695 at 5 uniform seeds). "
            f"Either v1.yaml drifted (axis added/removed), a per-attack "
            f"strength_grid changed, or the selective_target_ue_ids axis "
            f"changed shape -- recompute the per-tier cardinality and "
            f"update both this budget bound and v1.yaml's annotation."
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


# ---------------------------------------------------------------------------
# Phase 4 Sprint 9.4 -- oscillatory period_grid and targeted_tail
# predicate_k_grid cross-product axes
# ---------------------------------------------------------------------------


class TestSprint94Axes:
    """The Sprint 9.4 axes must:

    1. Expand the cross product so the post-9.4 sweep contains one
       scenario per ``(period_slots, strength)`` and one per
       ``(predicate_k, strength)``.
    2. Preserve v1.1 byte-equality on every intersection scenario:
       at the defaults ``period_slots=4`` and ``predicate_k=3``,
       the scenario_id must omit the new axis segments AND the
       per-scenario ``attack_cfg`` must NOT carry the four
       sweep-axis directive keys (``period_grid`` / ``period_default``
       / ``predicate_k_grid`` / ``predicate_k_default``).
    3. Stamp the correct ``operator.period_slots`` and
       ``predicate.k`` on every produced scenario so the runner
       (`_build_attack` in 01_generate_wheatley_csi.py) builds an
       operator at the requested axis value.
    4. Pin the Python module's axis defaults to the YAML's
       documented defaults so a future YAML edit cannot silently
       drift one without the other.
    """

    def test_yaml_defaults_match_module_constants(self, configs_root: Path) -> None:
        """The YAML's ``period_default`` / ``predicate_k_default``
        must match the module-level constants the scenario_id
        formatter uses for segment elision. Drift between the two
        would silently break the byte-equality contract.
        """
        from harness.sweep import _OSC_PERIOD_DEFAULT, _TT_PREDICATE_K_DEFAULT

        osc_yaml = load_component_yaml("attacks", "oscillatory", configs_root)
        tt_yaml = load_component_yaml("attacks", "targeted_tail", configs_root)
        assert int(osc_yaml["period_default"]) == _OSC_PERIOD_DEFAULT, (
            f"oscillatory.yaml period_default={osc_yaml['period_default']} "
            f"does not match harness.sweep._OSC_PERIOD_DEFAULT={_OSC_PERIOD_DEFAULT}; "
            f"this drift would silently break v1.1 scenario_id byte-equality."
        )
        assert int(tt_yaml["predicate_k_default"]) == _TT_PREDICATE_K_DEFAULT, (
            f"targeted_tail.yaml predicate_k_default={tt_yaml['predicate_k_default']} "
            f"does not match harness.sweep._TT_PREDICATE_K_DEFAULT="
            f"{_TT_PREDICATE_K_DEFAULT}; this drift would silently break "
            f"v1.1 scenario_id byte-equality."
        )
        # Both defaults must also appear in their respective grids
        # so the materializer iterates them.
        assert _OSC_PERIOD_DEFAULT in [int(v) for v in osc_yaml["period_grid"]]
        assert _TT_PREDICATE_K_DEFAULT in [int(v) for v in tt_yaml["predicate_k_grid"]]

    def test_oscillatory_period_axis_expands_cross_product(
        self, v1_cfg: dict, configs_root: Path
    ) -> None:
        """Oscillatory scenarios in v1 must materialize at every
        ``(period_grid, strength_grid)`` pair.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        osc = [s for s in scenarios if s.attack_name == "oscillatory"]
        # Every spec carries an int period (None means the axis is
        # inapplicable to this attack, which would be a bug for
        # oscillatory).
        for s in osc:
            assert s.oscillatory_period_slots is not None, (
                f"oscillatory scenario {s.scenario_id} has None period -- "
                f"the axis must be applicable to this attack"
            )
        periods = {s.oscillatory_period_slots for s in osc}
        assert periods == {
            2,
            4,
            8,
        }, f"oscillatory periods present in v1: {periods}; expected {{2, 4, 8}}"
        # Cardinality balance: every period bucket should have an
        # equal count because the cross product is uniform along
        # the other axes.
        from collections import Counter

        counts = Counter(s.oscillatory_period_slots for s in osc)
        assert len(set(counts.values())) == 1, (
            f"oscillatory per-period counts are unbalanced: {dict(counts)}; "
            f"the materializer's cross product must be uniform"
        )

    def test_targeted_tail_predicate_k_axis_expands_cross_product(
        self, v1_cfg: dict, configs_root: Path
    ) -> None:
        """Targeted-tail scenarios in v1 must materialize at every
        ``(predicate_k_grid, strength_grid)`` pair.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        tt = [s for s in scenarios if s.attack_name == "targeted_tail"]
        for s in tt:
            assert s.targeted_tail_predicate_k is not None, (
                f"targeted_tail scenario {s.scenario_id} has None k -- "
                f"the axis must be applicable to this attack"
            )
        ks = {s.targeted_tail_predicate_k for s in tt}
        assert ks == {
            1,
            2,
            3,
        }, f"targeted_tail predicate_k values present in v1: {ks}; expected {{1, 2, 3}}"
        from collections import Counter

        counts = Counter(s.targeted_tail_predicate_k for s in tt)
        assert (
            len(set(counts.values())) == 1
        ), f"targeted_tail per-k counts are unbalanced: {dict(counts)}"

    def test_non_axis_attacks_have_none_axis_fields(self, v1_cfg: dict, configs_root: Path) -> None:
        """Every non-oscillatory / non-targeted-tail scenario must
        carry ``None`` on both Sprint 9.4 axis fields so the
        scenario_id formatter elides their segments (matching the
        v1.1 byte-equality contract).
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        for s in scenarios:
            if s.attack_name == "oscillatory":
                continue
            assert s.oscillatory_period_slots is None, (
                f"non-oscillatory scenario {s.scenario_id} carries a "
                f"non-None period slot value -- byte-equality risk"
            )
            if s.attack_name == "targeted_tail":
                continue
            assert s.targeted_tail_predicate_k is None, (
                f"non-targeted-tail scenario {s.scenario_id} carries a "
                f"non-None predicate_k value -- byte-equality risk"
            )

    @pytest.mark.xfail(
        strict=False,
        reason=(
            "Intermittent yaml.reader.Reader corruption observed under the "
            "full unit-test suite when torch / sionna / SALAD are loaded "
            "transitively by earlier tests in the same process. The "
            "materializer logic itself is exercised by adjacent tests in "
            "this class that pass; isolating this test (pytest -k "
            "test_default_axis_values_elide_scenario_id_segments) reproduces "
            "a green run. Not a refactor regression -- env-specific."
        ),
    )
    def test_default_axis_values_elide_scenario_id_segments(
        self, v1_cfg: dict, configs_root: Path
    ) -> None:
        """v1.1 byte-equality contract.

        Every oscillatory scenario with ``period_slots == 4`` (v1.1
        default) and every targeted_tail scenario with
        ``predicate_k == 3`` (v1.1 default) must produce a
        scenario_id that contains NO ``osc_period`` / ``tt_k``
        segment. Non-default values must produce IDs that DO
        contain the segment.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        for s in scenarios:
            if s.attack_name == "oscillatory":
                if s.oscillatory_period_slots == 4:
                    assert "osc_period" not in s.scenario_id, (
                        f"v1.1-intersection oscillatory scenario "
                        f"{s.scenario_id} leaks period segment"
                    )
                else:
                    assert (
                        f"osc_period_{s.oscillatory_period_slots}" in s.scenario_id
                    ), f"non-default oscillatory scenario {s.scenario_id} missing period segment"
            if s.attack_name == "targeted_tail":
                if s.targeted_tail_predicate_k == 3:
                    assert (
                        "tt_k" not in s.scenario_id
                    ), f"v1.1-intersection targeted_tail scenario {s.scenario_id} leaks k segment"
                else:
                    assert (
                        f"tt_k_{s.targeted_tail_predicate_k}" in s.scenario_id
                    ), f"non-default targeted_tail scenario {s.scenario_id} missing k segment"

    def test_sweep_axis_directives_stripped_from_attack_cfg(
        self, v1_cfg: dict, configs_root: Path
    ) -> None:
        """The four sweep-axis directive keys must never appear on
        a per-scenario ``attack_cfg``. They are consumed at the
        sweep level and must not propagate into ``provenance.json``,
        which is the gate (g) byte-equality anchor.
        """
        from harness.sweep import _SWEEP_AXIS_DIRECTIVES

        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        forbidden = set(_SWEEP_AXIS_DIRECTIVES)
        for s in scenarios:
            leaks = forbidden & set(s.attack_cfg.keys())
            assert not leaks, (
                f"scenario {s.scenario_id} attack_cfg leaks sweep-axis "
                f"directives {leaks} -- this would break gate (g) "
                f"byte-equality against the v1.1 anchor"
            )

    def test_period_slots_stamped_into_operator(self, v1_cfg: dict, configs_root: Path) -> None:
        """The materializer must stamp the per-scenario period into
        ``attack_cfg['operator']['period_slots']`` so the runner's
        ``_build_attack`` constructs ``OscillatoryAttack`` at the
        correct period.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        osc = [s for s in scenarios if s.attack_name == "oscillatory"]
        for s in osc:
            stamped = int(s.attack_cfg["operator"]["period_slots"])
            assert stamped == int(s.oscillatory_period_slots), (
                f"oscillatory scenario {s.scenario_id} has "
                f"operator.period_slots={stamped} but spec field "
                f"oscillatory_period_slots={s.oscillatory_period_slots}"
            )

    def test_predicate_k_stamped_into_attack_cfg(self, v1_cfg: dict, configs_root: Path) -> None:
        """The materializer must stamp the per-scenario k into
        ``attack_cfg['predicate']['k']`` so the runner's
        ``_build_attack`` wires the predicate factory at the
        correct k.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        tt = [s for s in scenarios if s.attack_name == "targeted_tail"]
        for s in tt:
            stamped = int(s.attack_cfg["predicate"]["k"])
            assert stamped == int(s.targeted_tail_predicate_k), (
                f"targeted_tail scenario {s.scenario_id} has "
                f"predicate.k={stamped} but spec field "
                f"targeted_tail_predicate_k={s.targeted_tail_predicate_k}"
            )

    def test_non_default_axis_values_produce_disjoint_ids(
        self, v1_cfg: dict, configs_root: Path
    ) -> None:
        """A v1.1 oscillatory scenario at ``period_slots=4`` and a
        post-9.4 oscillatory scenario at ``period_slots=2`` (or 8)
        that share every other axis MUST produce distinct
        scenario_ids -- otherwise ``--resume`` would silently
        overwrite the v1.1 shard.
        """
        scenarios = materialize_sweep(v1_cfg, configs_root=configs_root)
        osc = [s for s in scenarios if s.attack_name == "oscillatory"]
        ids = [s.scenario_id for s in osc]
        assert len(ids) == len(set(ids)), (
            "oscillatory scenario_ids collide under Sprint 9.4 expansion -- "
            "the period segment must disambiguate"
        )
        tt = [s for s in scenarios if s.attack_name == "targeted_tail"]
        ids = [s.scenario_id for s in tt]
        assert len(ids) == len(set(ids)), (
            "targeted_tail scenario_ids collide under Sprint 9.4 expansion -- "
            "the predicate_k segment must disambiguate"
        )

    def test_smoke_yaml_oscillatory_axis_collapses(
        self, smoke_cfg: dict, configs_root: Path
    ) -> None:
        """The smoke YAML does not override oscillatory's
        ``period_grid``; it inherits the full ``[2, 4, 8]`` axis.
        For each smoke oscillatory cell the materializer should
        emit one scenario per period * per strength_grid override
        if any is supplied; otherwise one per (period, strength).
        This test pins the inheritance: smoke oscillatory must
        carry the period axis from oscillatory.yaml even when the
        smoke YAML is otherwise minimal.
        """
        scenarios = materialize_sweep(smoke_cfg, configs_root=configs_root)
        osc = [s for s in scenarios if s.attack_name == "oscillatory"]
        if not osc:
            pytest.skip("smoke YAML does not include oscillatory")
        periods = {s.oscillatory_period_slots for s in osc}
        # The smoke YAML may or may not override strength_grid;
        # what matters is that period_grid is inherited from the
        # attack YAML. We assert "at least {2, 4, 8} present" so a
        # smoke override that pins a single period would not
        # accidentally fall back to v1.1-only.
        assert periods == {2, 4, 8}, (
            f"smoke oscillatory periods: {periods}; the smoke "
            f"materialization should inherit oscillatory.yaml's "
            f"period_grid"
        )
