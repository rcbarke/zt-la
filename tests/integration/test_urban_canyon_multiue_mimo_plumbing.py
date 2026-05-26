"""Phase 4 Sprint 9.5 Phase C -- urban_canyon_multiue_mimo integration tests.

Pins the runner-side plumbing that wires the new rank-2 RT channel
through the generator and the sweep materializer:

* :func:`_resolve_four_stage_scheduler_args` -- resolves
  ``num_bs_ant`` from the RT channel's TOP-LEVEL YAML field (RT
  channels carry no ``channel_config`` block); a multi-rank RT spec
  must surface ``(policy=trust, num_bs_ant=4, codebook=type1_4port)``.
* :func:`_build_preferred_pmi_cache` -- same top-level ``num_bs_ant``
  resolution feeds the preferred-PMI sidecar regen.
* :func:`_execute_multiue_scenario` -- reads ``num_ut_ant`` /
  ``num_bs_ant`` from the channel YAML and forwards them to
  ``urban_street_canyon_preset`` so the RT scene builds a real 2x4
  channel matrix.
* :func:`materialize_sweep` -- the v1.yaml
  ``tier_a_multiue_selective_spatial`` block is wired to
  ``urban_canyon_multiue_mimo`` and emits the Phase C scenarios.

Every test also pins a REGRESSION arm: the PHY ``channel_config``
path (cdl_a), the rank-1 SISO defaults (urban_canyon_multiue / awgn),
and the untouched rank-1 lockstep / Phase B blocks. The whole design
goal of adding a NEW channel rather than bumping slot 5 is that the
rank-1 channel stays byte-identical, so the regression arms matter
as much as the positive ones.

The tests mock the heavy seams (``run_offline_multiue``, the sidecar
regen, the RT preset) so they run without Sionna / torch / the SALAD
submodule. The four-stage BLER side is covered separately by
``tests/integration/test_harness_rank_propagation.py``.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from harness.sweep import materialize_sweep  # noqa: E402

_CONFIGS_ROOT = _REPO_ROOT / "configs"
_MIMO_CHANNEL = "urban_canyon_multiue_mimo"
_RANK1_CHANNEL = "urban_canyon_multiue"


# ---------------------------------------------------------------------------
# Generator-module import (mirrors test_four_stage_plumbing.py: register in
# sys.modules BEFORE exec_module so the Py3.12 dataclass machinery resolves).
# ---------------------------------------------------------------------------


def _import_generator() -> types.ModuleType:
    name = "generate_wheatley_csi_under_test_ucm_mimo"
    if name in sys.modules:
        return sys.modules[name]
    script_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return mod


@pytest.fixture(scope="module")
def generator() -> types.ModuleType:
    return _import_generator()


# ---------------------------------------------------------------------------
# Synthetic ScenarioSpec (same surface as test_four_stage_plumbing.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SyntheticSpec:
    """Minimum ScenarioSpec surface the runner functions under test read."""

    scenario_id: str
    channel_name: str
    attack_name: str
    baseline_name: str
    traffic_name: str
    mobility_name: str
    seed: int
    strength_value: float
    strength_field: str
    tier: str
    num_ues: int
    allocator: str | None
    n_slots: int
    online_eligible: bool
    channel_cfg: dict[str, Any] = field(default_factory=dict)
    attack_cfg: dict[str, Any] = field(default_factory=dict)
    baseline_cfg: dict[str, Any] = field(default_factory=dict)
    traffic_cfg: dict[str, Any] = field(default_factory=dict)
    mobility_cfg: dict[str, Any] = field(default_factory=dict)
    hdf5_compression: str | None = "gzip"
    oscillatory_period_slots: int | None = None
    targeted_tail_predicate_k: int | None = None
    selective_target_ue_id: int | None = None


def _rt_mimo_spec(**overrides: Any) -> _SyntheticSpec:
    """A urban_canyon_multiue_mimo ri_inflate spec mirroring v1.yaml.

    Antenna geometry lives as TOP-LEVEL channel_cfg fields, the RT
    convention -- there is deliberately no ``channel_config`` block.
    """
    base = _SyntheticSpec(
        scenario_id="test_rt_mimo",
        channel_name=_MIMO_CHANNEL,
        attack_name="ri_inflate",
        baseline_name="olla",
        traffic_name="urllc_low_rate_udp",
        mobility_name="stationary",
        seed=0,
        strength_value=2.0,
        strength_field="strength",
        tier="A",
        num_ues=4,
        allocator="pf",
        n_slots=50,
        online_eligible=False,
        channel_cfg={
            "name": _MIMO_CHANNEL,
            "channel_id": 6,
            "source_family": "rt",
            "scene_preset": "urban_street_canyon",
            "num_vehicle_ues": 4,
            "bs_power_dbm": 46.0,
            "ue_rank": 2,
            "codebook_name": "type1_4port",
            # RT convention: top-level antenna geometry, no
            # channel_config dataclass block.
            "num_ut_ant": 2,
            "num_bs_ant": 4,
            "mean_snr_db_grid": [12.0],
        },
        attack_cfg={"name": "ri_inflate", "strength": 2, "ri_max": 4},
        baseline_cfg={"name": "olla"},
        traffic_cfg={"schedule": {"period": 5, "offset": 0}},
        mobility_cfg={"name": "stationary"},
        selective_target_ue_id=1,
    )
    if overrides:
        from dataclasses import replace

        return replace(base, **overrides)
    return base


def _rank1_rt_spec() -> _SyntheticSpec:
    """A rank-1 urban_canyon_multiue spec: no rank fields, no antenna
    fields -- the SISO defaults path."""
    return _SyntheticSpec(
        scenario_id="test_rank1_rt",
        channel_name=_RANK1_CHANNEL,
        attack_name="over_report",
        baseline_name="olla",
        traffic_name="urllc_low_rate_udp",
        mobility_name="stationary",
        seed=0,
        strength_value=6.0,
        strength_field="strength_db",
        tier="A",
        num_ues=4,
        allocator="pf",
        n_slots=50,
        online_eligible=False,
        channel_cfg={
            "name": _RANK1_CHANNEL,
            "channel_id": 5,
            "source_family": "rt",
            "scene_preset": "urban_street_canyon",
            "num_vehicle_ues": 4,
            "bs_power_dbm": 46.0,
            "mean_snr_db_grid": [12.0],
        },
        attack_cfg={"name": "over_report", "strength_db": 6.0},
        baseline_cfg={"name": "olla"},
        traffic_cfg={"schedule": {"period": 5, "offset": 0}},
        mobility_cfg={"name": "stationary"},
    )


def _cdl_a_spec() -> _SyntheticSpec:
    """A cdl_a spec: PHY channel, antenna geometry INSIDE channel_config
    -- the regression arm for the resolver's dual-source lookup."""
    return _SyntheticSpec(
        scenario_id="test_cdl_a",
        channel_name="cdl_a",
        attack_name="ri_inflate",
        baseline_name="olla",
        traffic_name="urllc_low_rate_udp",
        mobility_name="stationary",
        seed=0,
        strength_value=2.0,
        strength_field="strength",
        tier="A",
        num_ues=1,
        allocator=None,
        n_slots=50,
        online_eligible=False,
        channel_cfg={
            "name": "cdl_a",
            "channel_id": 3,
            "source_family": "phy",
            "ue_rank": 2,
            "codebook_name": "type1_4port",
            "channel_config": {
                "_target_": "channel.sionna_models.CDLConfig",
                "num_bs_ant": 4,
                "num_ut_ant": 2,
            },
            "mean_snr_db_grid": [11.0],
        },
        attack_cfg={"name": "ri_inflate", "strength": 2, "ri_max": 4},
        baseline_cfg={"name": "olla"},
        traffic_cfg={"schedule": {"period": 5, "offset": 0}},
        mobility_cfg={"name": "stationary"},
    )


# ---------------------------------------------------------------------------
# _resolve_four_stage_scheduler_args
# ---------------------------------------------------------------------------


class TestResolveFourStageSchedulerArgsRTMimo:
    """The resolver must read ``num_bs_ant`` from the RT channel's
    top-level YAML field, while the PHY ``channel_config`` path and the
    SISO-default path stay unchanged."""

    def test_rt_mimo_spec_resolves_top_level_num_bs_ant(self, generator: types.ModuleType) -> None:
        """RT MIMO spec -> (rank=2, policy=trust, num_bs_ant=4 from the
        top-level field, codebook=type1_4port, preferred_pmi from cache)."""
        spec = _rt_mimo_spec()
        cache = {_MIMO_CHANNEL: {1: 0, 2: 0, 3: 0, 4: 0}}
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=cache)
        assert args.rank == 2
        assert args.rank_selection_policy == "trust"
        assert args.num_bs_ant == 4
        assert args.codebook_name == "type1_4port"
        assert args.preferred_pmi_per_ri == {1: 0, 2: 0, 3: 0, 4: 0}

    def test_rt_mimo_missing_cache_entry_raises(self, generator: types.ModuleType) -> None:
        """A multi-rank RT spec with no cache hit is a fatal config
        error -- the runner must NOT silently degrade to SISO."""
        spec = _rt_mimo_spec()
        with pytest.raises(RuntimeError, match="preferred-PMI sidecar"):
            generator._resolve_four_stage_scheduler_args(
                spec, preferred_pmi_cache={"other_channel": {1: 0}}
            )

    def test_cdl_a_channel_config_path_unchanged(self, generator: types.ModuleType) -> None:
        """REGRESSION: cdl_a carries ``num_bs_ant`` inside its
        ``channel_config`` block. The top-level-first lookup must still
        fall back to the block and resolve num_bs_ant=4."""
        spec = _cdl_a_spec()
        cache = {"cdl_a": {1: 3, 2: 2, 3: 2, 4: 0}}
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=cache)
        assert args.rank == 2
        assert args.num_bs_ant == 4
        assert args.codebook_name == "type1_4port"

    def test_rank1_rt_spec_returns_siso_defaults(self, generator: types.ModuleType) -> None:
        """REGRESSION: the rank-1 urban_canyon_multiue spec has no
        ``ue_rank`` -- it must collapse to the v1.1 byte-equality SISO
        defaults and never consult the antenna-geometry lookup at all."""
        spec = _rank1_rt_spec()
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=None)
        assert args.rank == 1
        assert args.rank_selection_policy == "ignore_report"
        assert args.num_bs_ant == 1
        assert args.codebook_name == "siso"
        assert args.preferred_pmi_per_ri is None


# ---------------------------------------------------------------------------
# _build_preferred_pmi_cache
# ---------------------------------------------------------------------------


class _FakeSidecar:
    """Stand-in for the PreferredPmiSidecar value type."""

    def __init__(self, preferred_pmi_per_ri: dict[int, int]) -> None:
        self.preferred_pmi_per_ri = preferred_pmi_per_ri


class TestBuildPreferredPmiCacheRTMimo:
    """The preferred-PMI cache builder must hand the RT channel's
    top-level ``num_bs_ant`` to the sidecar regen, skip rank-1 channels,
    and still read the PHY channel's ``channel_config`` num_bs_ant."""

    def test_rt_mimo_passes_top_level_num_bs_ant_to_regen(
        self, generator: types.ModuleType
    ) -> None:
        """The regen call for urban_canyon_multiue_mimo must receive
        num_bs_ant=4 (resolved from the top-level YAML field) and
        codebook_name=type1_4port."""
        captured: list[dict[str, Any]] = []

        def _fake_regen(yaml_path: Any, **kwargs: Any) -> _FakeSidecar:
            captured.append(kwargs)
            return _FakeSidecar({1: 0, 2: 0, 3: 0, 4: 0})

        scenarios = [_rt_mimo_spec()]
        with patch(
            "channel.preferred_precoder.regenerate_preferred_pmi_sidecar_if_stale",
            _fake_regen,
        ):
            cache = generator._build_preferred_pmi_cache(scenarios, configs_root=_CONFIGS_ROOT)
        assert len(captured) == 1
        assert captured[0]["channel_name"] == _MIMO_CHANNEL
        assert captured[0]["num_bs_ant"] == 4
        assert captured[0]["codebook_name"] == "type1_4port"
        assert cache[_MIMO_CHANNEL] == {1: 0, 2: 0, 3: 0, 4: 0}

    def test_rank1_channel_is_skipped(self, generator: types.ModuleType) -> None:
        """REGRESSION: a rank-1 channel (ue_rank absent) must not trigger
        a sidecar regen and must be absent from the cache -- the SISO
        branch of the resolver handles it without a sidecar."""
        captured: list[dict[str, Any]] = []

        def _fake_regen(yaml_path: Any, **kwargs: Any) -> _FakeSidecar:
            captured.append(kwargs)
            return _FakeSidecar({1: 0})

        scenarios = [_rank1_rt_spec()]
        with patch(
            "channel.preferred_precoder.regenerate_preferred_pmi_sidecar_if_stale",
            _fake_regen,
        ):
            cache = generator._build_preferred_pmi_cache(scenarios, configs_root=_CONFIGS_ROOT)
        assert captured == []
        assert _RANK1_CHANNEL not in cache

    def test_cdl_a_still_reads_channel_config_num_bs_ant(self, generator: types.ModuleType) -> None:
        """REGRESSION: the PHY cdl_a path still resolves num_bs_ant=4
        from its ``channel_config`` block."""
        captured: list[dict[str, Any]] = []

        def _fake_regen(yaml_path: Any, **kwargs: Any) -> _FakeSidecar:
            captured.append(kwargs)
            return _FakeSidecar({1: 0, 2: 0, 3: 0, 4: 0})

        scenarios = [_cdl_a_spec()]
        with patch(
            "channel.preferred_precoder.regenerate_preferred_pmi_sidecar_if_stale",
            _fake_regen,
        ):
            generator._build_preferred_pmi_cache(scenarios, configs_root=_CONFIGS_ROOT)
        assert len(captured) == 1
        assert captured[0]["channel_name"] == "cdl_a"
        assert captured[0]["num_bs_ant"] == 4


# ---------------------------------------------------------------------------
# _execute_multiue_scenario antenna-geometry forwarding
# ---------------------------------------------------------------------------


class _PresetCaptured(Exception):
    """Carries the kwargs urban_street_canyon_preset was called with so
    the test can assert on them without running the heavy RT path."""

    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        super().__init__("urban_street_canyon_preset captured")


def _capturing_preset(**kwargs: Any) -> Any:
    raise _PresetCaptured(kwargs)


class TestExecuteMultiueScenarioForwardsAntennaGeometry:
    """``_execute_multiue_scenario`` must read ``num_ut_ant`` /
    ``num_bs_ant`` from the channel YAML and forward them to
    ``urban_street_canyon_preset``. We patch the preset with a capturing
    sentinel that raises before any Sionna code runs."""

    def test_rt_mimo_forwards_2x4_geometry(self, generator: types.ModuleType) -> None:
        """urban_canyon_multiue_mimo declares num_ut_ant=2 / num_bs_ant=4
        -> the preset is called with exactly those, plus the seed-indexed
        trajectory variant and the per-channel BS power."""
        spec = _rt_mimo_spec(seed=3)
        with (
            patch("channel.urban_street_canyon_preset", _capturing_preset),
            pytest.raises(_PresetCaptured) as exc,
        ):
            generator._execute_multiue_scenario(
                spec,
                channel_id=6,
                baseline_id=0,
                attack_label_id=0,
                sigmoid_params=None,
                sched_cfg=None,
                urllc_schedule=None,
            )
        kwargs = exc.value.kwargs
        assert kwargs["num_ut_ant"] == 2
        assert kwargs["num_bs_ant"] == 4
        assert kwargs["num_vehicle_ues"] == 4
        assert kwargs["seed_idx"] == 3
        assert kwargs["bs_power_dbm"] == 46.0

    def test_rank1_channel_forwards_siso_defaults(self, generator: types.ModuleType) -> None:
        """REGRESSION: urban_canyon_multiue carries no antenna fields ->
        the preset must be called with the defaults (num_ut_ant=1,
        num_bs_ant=4), i.e. byte-equivalent to its pre-Phase-C form."""
        spec = _rank1_rt_spec()
        with (
            patch("channel.urban_street_canyon_preset", _capturing_preset),
            pytest.raises(_PresetCaptured) as exc,
        ):
            generator._execute_multiue_scenario(
                spec,
                channel_id=5,
                baseline_id=0,
                attack_label_id=0,
                sigmoid_params=None,
                sched_cfg=None,
                urllc_schedule=None,
            )
        kwargs = exc.value.kwargs
        assert kwargs["num_ut_ant"] == 1
        assert kwargs["num_bs_ant"] == 4
        assert kwargs["num_vehicle_ues"] == 4


# ---------------------------------------------------------------------------
# Sweep materializer wiring
# ---------------------------------------------------------------------------


class TestSweepMaterializerWiring:
    """v1.yaml's ``tier_a_multiue_selective_spatial`` block is wired to
    ``urban_canyon_multiue_mimo``; the rank-1 lockstep / Phase B blocks
    stay on ``urban_canyon_multiue`` and keep their full shard set."""

    @pytest.fixture(scope="class")
    def v1_specs(self) -> list[Any]:
        cfg = yaml.safe_load((_CONFIGS_ROOT / "sweep" / "v1.yaml").read_text())
        return materialize_sweep(cfg, configs_root=_CONFIGS_ROOT)

    def test_phase_c_block_runs_on_mimo_channel(self, v1_specs: list[Any]) -> None:
        """The Phase C spatial block materializes on the rank-2 channel:
        720 selective scenarios (4 UEs x (4 ri_inflate strengths + 2 pmi
        codebook entries) x 3 baselines x 2 allocators x 5 seeds)."""
        mimo = [s for s in v1_specs if s.channel_name == _MIMO_CHANNEL]
        assert len(mimo) == 720, (
            f"expected 720 urban_canyon_multiue_mimo Phase C scenarios, "
            f"got {len(mimo)}; if the strength grids changed, update both "
            f"this assertion and the v1.yaml block header"
        )
        # Every Phase C scenario is a selective-attacker scenario.
        assert all(s.selective_target_ue_id is not None for s in mimo)
        assert all(s.num_ues == 4 for s in mimo)
        assert all(s.tier == "A" for s in mimo)
        # Phase C is the per-UE differentiated RI/PMI block.
        assert {s.attack_name for s in mimo} == {"ri_inflate", "pmi_randomize"}

    def test_rank1_channel_still_fully_materialized(self, v1_specs: list[Any]) -> None:
        """REGRESSION: urban_canyon_multiue still materializes both the
        lockstep block (selective_target_ue_id is None) and the Phase B
        selective-CSI block (selective_target_ue_id set). Adding the
        rank-2 channel must not have removed or altered either."""
        rank1 = [s for s in v1_specs if s.channel_name == _RANK1_CHANNEL]
        lockstep = [s for s in rank1 if s.selective_target_ue_id is None]
        selective = [s for s in rank1 if s.selective_target_ue_id is not None]
        assert len(lockstep) > 0, "rank-1 lockstep block disappeared"
        assert len(selective) > 0, "rank-1 Phase B selective block disappeared"
        # The rank-1 channel keeps its full v1 shard count. Sprint 9.6
        # seed unification (lockstep seeds [0, 1] -> [0..4] for tier_a_multiue;
        # see configs/sweep/v1.yaml header "Sprint 9.6 cardinality bookkeeping")
        # bumped the rank-1 count from the v1.1 value of 5,712 to 6,180:
        # tier_a_multiue 780 lockstep (was 312 at 2 seeds) + 5,400
        # tier_a_multiue_selective_csi = 6,180. The selective_csi block
        # was already at 5 seeds in v1.1, so only the lockstep block
        # scaled.
        assert len(rank1) == 6180, (
            f"urban_canyon_multiue shard count changed from 6180 to "
            f"{len(rank1)} -- the rank-2 channel addition and Sprint 9.6 "
            f"seed unification expect 780 lockstep + 5,400 selective_csi"
        )

    def test_mimo_and_rank1_are_disjoint_channels(self, v1_specs: list[Any]) -> None:
        """The two channels are distinct registry entries: no scenario
        is shared, and both appear in the materialized sweep."""
        names = {s.channel_name for s in v1_specs}
        assert _MIMO_CHANNEL in names
        assert _RANK1_CHANNEL in names

    def test_total_cardinality_in_budget(self, v1_specs: list[Any]) -> None:
        """v1 total stays inside the documented [20_000, 35_000]
        envelope (post-Sprint-9.6 seed unification; was [5000, 16000]
        pre-9.6) that ``test_sweep_materializer.py::TestV1Sweep::
        test_v1_cardinality_in_budget`` pins. Sprint 9.6 bumped
        tier_a single-UE seeds [0] -> [0..4] and tier_a_multiue
        lockstep seeds [0, 1] -> [0..4] so every tier block satisfies
        the universal 5-seed paired-bootstrap methodology stated in
        paper Sec. VI / Sec. VII. Post-9.6 total annotated in
        configs/sweep/v1.yaml: 28,695."""
        assert 20000 <= len(v1_specs) <= 35000
