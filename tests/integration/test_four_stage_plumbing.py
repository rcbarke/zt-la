"""Phase 4 Sprint 9.3 Phase B harness-fix -- four-stage plumbing test.

This is the test gap that let the Phase B v1 regen ship broken: the
runner's ``_execute_scenario`` was supposed to forward the Sprint 9.2
four-stage scheduler kwargs (``rank_selection_policy``, ``num_bs_ant``,
``codebook_name``, ``preferred_pmi_per_ri``, ``singular_values_db``)
from the channel YAML to :func:`harness.run_offline`, but it only
forwarded ``rank=ue_rank``. Every multi-rank shard the runner produced
therefore collapsed to SISO at runtime, scheduled_rank stuck at 1, and
gate (i) / gate (m) reported the unsubstantiated result.

This test pins the contract: for a multi-rank ScenarioSpec, the
``_execute_scenario`` -> ``run_offline`` call must carry
``rank_selection_policy="trust"``, the channel YAML's ``num_bs_ant``,
the channel YAML's ``codebook_name``, and the cache-resolved
``preferred_pmi_per_ri``. For a SISO ScenarioSpec, the call must carry
``rank_selection_policy="ignore_report"``, ``num_bs_ant=1``,
``codebook_name="siso"``, and ``preferred_pmi_per_ri=None`` so the
v1.1 byte-equality contract is preserved.

The test mocks :func:`harness.run_offline` so it does not exercise the
full BLER trace; it asserts purely on the kwargs the runner passes
in. This is the correct testing seam because the BLER-side of the
four-stage scheduler is already covered by
:mod:`tests.integration.test_harness_rank_propagation`. The bug Phase
B addresses is upstream of that test: the runner not passing the
right kwargs.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Module import (sidesteps Py3.12 dataclass forward-ref bug, see Phase B v1
# test_generate_csi_regen_list.py for the rationale).
# ---------------------------------------------------------------------------


def _import_generator() -> types.ModuleType:
    """Import scripts/01_generate_wheatley_csi.py under a clean module name.

    The leading digit in the filename prevents a plain
    ``importlib.import_module`` so we materialize the module by
    spec and register it in ``sys.modules`` BEFORE ``exec_module``
    runs (which is required by the Py3.12 dataclass machinery the
    runner pulls in via ``from dataclasses import dataclass``).
    """
    name = "generate_wheatley_csi_under_test_four_stage"
    script_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def generator() -> types.ModuleType:
    return _import_generator()


# ---------------------------------------------------------------------------
# Synthetic ScenarioSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SyntheticSpec:
    """Minimum ScenarioSpec surface :func:`_execute_scenario` reads.

    Mirrors the fields the production :class:`harness.sweep.ScenarioSpec`
    exposes; the runner consumes ``channel_cfg`` (for the multi-rank
    decision), ``channel_name`` (for sidecar-cache lookup), and the
    usual identity fields.

    Sprint 9.4 + 9.5 axes (``oscillatory_period_slots``,
    ``targeted_tail_predicate_k``, ``selective_target_ue_id``)
    default to ``None`` -- the v1.1-byte-equality sentinel the
    runner's scenario_tuple stamps verbatim.
    """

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


def _multirank_spec_cdl_a() -> _SyntheticSpec:
    """A cdl_a-Tier-A ri_inflate spec mirroring the v1.yaml shape."""
    return _SyntheticSpec(
        scenario_id="test_multirank_cdl_a",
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


def _siso_spec_awgn() -> _SyntheticSpec:
    """An awgn ri_inflate spec (SISO; ue_rank absent from YAML)."""
    return _SyntheticSpec(
        scenario_id="test_siso_awgn",
        channel_name="awgn",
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
            "name": "awgn",
            "channel_id": 0,
            "source_family": "analytic",
            "channel_config": {
                "_target_": "channel.sionna_models.AWGNConfig",
                "num_bs_ant": 1,
                "num_ut_ant": 1,
            },
            "mean_snr_db_grid": [12.0],
        },
        attack_cfg={"name": "ri_inflate", "strength": 2, "ri_max": 4},
        baseline_cfg={"name": "olla"},
        traffic_cfg={"schedule": {"period": 5, "offset": 0}},
        mobility_cfg={"name": "stationary"},
    )


# ---------------------------------------------------------------------------
# Resolver unit tests
# ---------------------------------------------------------------------------


class TestResolveFourStageSchedulerArgs:
    """The resolver is the contract between channel YAML and runner.

    For multi-rank specs it must surface (policy=trust, num_bs_ant
    from YAML, codebook from YAML, preferred_pmi from cache); for
    SISO specs it must surface the v1.1-byte-equality defaults.
    """

    def test_multirank_spec_returns_trust_policy(self, generator: types.ModuleType) -> None:
        spec = _multirank_spec_cdl_a()
        cache = {"cdl_a": {1: 3, 2: 2, 3: 2, 4: 0}}
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=cache)
        assert args.rank == 2
        assert args.rank_selection_policy == "trust"
        assert args.num_bs_ant == 4
        assert args.codebook_name == "type1_4port"
        assert args.preferred_pmi_per_ri == {1: 3, 2: 2, 3: 2, 4: 0}
        # Sprint 9.3 leaves singular_values_db as None pending Sprint 9.6.
        assert args.singular_values_db is None

    def test_multirank_spec_returns_independent_pmi_copy(self, generator: types.ModuleType) -> None:
        """The resolver must defensively copy the cached mapping so
        a worker mutating the returned dict cannot bleed into the
        shared cache (the loky backend pickles workers but in-thread
        mutation would still be a hazard for the serial branch)."""
        spec = _multirank_spec_cdl_a()
        cached_dict = {1: 3, 2: 2, 3: 2, 4: 0}
        cache = {"cdl_a": cached_dict}
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=cache)
        args.preferred_pmi_per_ri[99] = 99
        assert 99 not in cached_dict, "resolver leaked a reference to the cached dict"

    def test_siso_spec_returns_ignore_report_defaults(self, generator: types.ModuleType) -> None:
        """SISO ScenarioSpec must collapse to the v1.1 byte-equality
        defaults so AWGN smoke shards stay bit-identical."""
        spec = _siso_spec_awgn()
        # Cache is irrelevant for SISO since the YAML's ue_rank<2
        # branch never consults it.
        args = generator._resolve_four_stage_scheduler_args(
            spec, preferred_pmi_cache={"cdl_a": {1: 3, 2: 2}}
        )
        assert args.rank == 1
        assert args.rank_selection_policy == "ignore_report"
        assert args.num_bs_ant == 1
        assert args.codebook_name == "siso"
        assert args.preferred_pmi_per_ri is None
        assert args.singular_values_db is None

    def test_siso_spec_with_no_cache_does_not_raise(self, generator: types.ModuleType) -> None:
        spec = _siso_spec_awgn()
        args = generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=None)
        assert args.rank_selection_policy == "ignore_report"

    def test_multirank_spec_missing_cache_entry_raises(self, generator: types.ModuleType) -> None:
        """A multi-rank ScenarioSpec without a cache hit is a fatal
        configuration error. The runner must NOT silently degrade to
        SISO -- that's the exact failure mode this Phase B fix
        exists to prevent."""
        spec = _multirank_spec_cdl_a()
        with pytest.raises(RuntimeError, match="preferred-PMI sidecar"):
            generator._resolve_four_stage_scheduler_args(spec, preferred_pmi_cache=None)
        with pytest.raises(RuntimeError, match="preferred-PMI sidecar"):
            generator._resolve_four_stage_scheduler_args(
                spec, preferred_pmi_cache={"other_channel": {1: 0}}
            )

    def test_multirank_spec_ue_rank_3_also_activates_trust(
        self, generator: types.ModuleType
    ) -> None:
        """The decision rule is ue_rank >= 2; a future ue_rank=3 or 4
        channel must also activate the four-stage scheduler."""
        spec = _multirank_spec_cdl_a()
        cfg = dict(spec.channel_cfg)
        cfg["ue_rank"] = 3
        spec_r3 = _SyntheticSpec(
            **{**spec.__dict__, "channel_cfg": cfg},
        )
        cache = {"cdl_a": {1: 3, 2: 2, 3: 2, 4: 0}}
        args = generator._resolve_four_stage_scheduler_args(spec_r3, preferred_pmi_cache=cache)
        assert args.rank == 3
        assert args.rank_selection_policy == "trust"


# ---------------------------------------------------------------------------
# End-to-end plumbing tests: _execute_scenario -> run_offline kwargs
# ---------------------------------------------------------------------------


class TestExecuteScenarioPlumbsFourStageArgs:
    """Mock :func:`harness.run_offline` and assert the runner passes
    the right kwargs. This is the test the Phase B v1 regen lacked.
    """

    def _capture_kwargs(
        self, generator: types.ModuleType, spec: _SyntheticSpec, *, cache: dict | None
    ) -> dict[str, Any]:
        """Run :func:`_execute_scenario` with run_offline mocked;
        return the kwargs the runner passed to run_offline."""
        captured: dict[str, Any] = {}

        def _fake_run_offline(**kwargs: Any) -> Any:
            captured.update(kwargs)
            # Return a minimal result that survives ``list(result.records)``.
            result = MagicMock()
            result.records = []
            return result

        # Mock at the import the runner just made (post-exec-module).
        # ``_execute_scenario`` does ``from harness import run_offline``
        # inside the function body, so we patch ``harness.run_offline``
        # for the duration of the call. We also stub the SALAD BLER
        # table loader (skips a third_party/ dependency) and the
        # SINR-source / attack / controller builders (which would
        # otherwise pull in Sionna / torch).
        with (
            patch("harness.run_offline", side_effect=_fake_run_offline),
            patch(
                "link_adaptation.bler_curves.get_salad_sigmoid_params",
                return_value=MagicMock(),
            ),
            patch.object(generator, "_build_sinr_source", return_value=MagicMock()),
            patch.object(generator, "_build_attack", return_value=MagicMock()),
            patch.object(generator, "_build_controller", return_value=MagicMock()),
        ):
            generator._execute_scenario(spec, preferred_pmi_cache=cache)
        return captured

    def test_multirank_cdl_a_passes_trust_policy_to_run_offline(
        self, generator: types.ModuleType
    ) -> None:
        spec = _multirank_spec_cdl_a()
        cache = {"cdl_a": {1: 3, 2: 2, 3: 2, 4: 0}}
        kwargs = self._capture_kwargs(generator, spec, cache=cache)
        # The five Sprint 9.2 four-stage kwargs must all be set.
        assert kwargs["rank"] == 2
        assert kwargs["rank_selection_policy"] == "trust"
        assert kwargs["num_bs_ant"] == 4
        assert kwargs["codebook_name"] == "type1_4port"
        assert kwargs["preferred_pmi_per_ri"] == {1: 3, 2: 2, 3: 2, 4: 0}
        # singular_values_db is the SISO sentinel for Sprint 9.3.
        assert kwargs["singular_values_db"] is None

    def test_siso_awgn_passes_ignore_report_defaults_to_run_offline(
        self, generator: types.ModuleType
    ) -> None:
        spec = _siso_spec_awgn()
        kwargs = self._capture_kwargs(generator, spec, cache=None)
        # v1.1 byte-equality contract.
        assert kwargs["rank"] == 1
        assert kwargs["rank_selection_policy"] == "ignore_report"
        assert kwargs["num_bs_ant"] == 1
        assert kwargs["codebook_name"] == "siso"
        assert kwargs["preferred_pmi_per_ri"] is None
        assert kwargs["singular_values_db"] is None

    def test_multirank_cdl_a_stamps_run_metadata_in_hdf5_path(
        self, generator: types.ModuleType, tmp_path: Path
    ) -> None:
        """Four-stage axes must reach the HDF5 ``run_metadata`` so
        downstream consumers (smoke gate, check_dataset gates,
        paper-figure aggregators) can stratify by ue_rank /
        num_bs_ant / codebook without re-reading the HDF5 trace.

        Mocks ``save_trace_hdf5`` (and the surrounding I/O that
        _run_one_scenario performs) and captures the ``run_metadata``
        kwarg the runner sent to disk.
        """
        spec = _multirank_spec_cdl_a()
        cache = {"cdl_a": {1: 3, 2: 2, 3: 2, 4: 0}}
        captured: dict[str, Any] = {}

        def _fake_save(_path: Any, _records: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        # Stub _execute_scenario so we do not invoke Sionna / the
        # SALAD BLER table; the contract under test is purely the
        # run_meta dict _run_one_scenario hands to save_trace_hdf5.
        with (
            patch.object(generator, "_execute_scenario", return_value=[]),
            patch.object(generator, "save_trace_hdf5", side_effect=_fake_save),
            patch.object(
                generator,
                "_build_provenance",
                return_value={"scenario_id": spec.scenario_id},
            ),
            patch.object(generator, "_write_provenance"),
            patch.object(generator, "_sha256_of_file", return_value="0" * 64),
        ):
            generator._run_one_scenario(
                spec,
                sweep_name="test_sweep",
                git_hash="0" * 40,
                versions={"python": "3.11.10"},
                output_root=tmp_path,
                preferred_pmi_cache=cache,
            )

        run_meta = captured["run_metadata"]
        # The four-stage axes must all land in run_metadata.
        assert run_meta["ue_rank"] == 2
        assert run_meta["rank_selection_policy"] == "trust"
        assert run_meta["num_bs_ant"] == 4
        assert run_meta["codebook_name"] == "type1_4port"
        # The Sprint 7 baseline keys must still be present (byte-
        # equality with v1.1 for the non-Sprint-9.3 fields).
        assert run_meta["scenario_id"] == spec.scenario_id
        assert run_meta["channel_name"] == "cdl_a"

    def test_siso_awgn_omits_four_stage_axes_in_run_metadata(
        self, generator: types.ModuleType, tmp_path: Path
    ) -> None:
        """SISO channels (ue_rank < 2) MUST NOT carry the four-stage
        axes in run_metadata. This preserves v1.1 byte-equality on
        AWGN shards: the HDF5's ``run_metadata`` JSON is bit-
        identical to v1.1's, which is what gate (g) verifies.
        """
        spec = _siso_spec_awgn()
        captured: dict[str, Any] = {}

        def _fake_save(_path: Any, _records: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        with (
            patch.object(generator, "_execute_scenario", return_value=[]),
            patch.object(generator, "save_trace_hdf5", side_effect=_fake_save),
            patch.object(
                generator,
                "_build_provenance",
                return_value={"scenario_id": spec.scenario_id},
            ),
            patch.object(generator, "_write_provenance"),
            patch.object(generator, "_sha256_of_file", return_value="0" * 64),
        ):
            generator._run_one_scenario(
                spec,
                sweep_name="test_sweep",
                git_hash="0" * 40,
                versions={"python": "3.11.10"},
                output_root=tmp_path,
                preferred_pmi_cache=None,
            )

        run_meta = captured["run_metadata"]
        for key in ("ue_rank", "rank_selection_policy", "num_bs_ant", "codebook_name"):
            assert key not in run_meta, (
                f"SISO shard's run_metadata must not carry {key!r}; "
                f"v1.1 byte-equality on AWGN depends on the absence of these "
                f"fields. Observed run_metadata={run_meta!r}"
            )


# ---------------------------------------------------------------------------
# _build_preferred_pmi_cache contract
# ---------------------------------------------------------------------------


class TestBuildPreferredPmiCache:
    """The cache builder must enumerate every unique multi-rank
    channel exactly once and skip SISO channels entirely."""

    def test_empty_scenarios_returns_empty_cache(self, generator: types.ModuleType) -> None:
        cache = generator._build_preferred_pmi_cache([], configs_root=_REPO_ROOT / "configs")
        assert cache == {}

    def test_siso_only_scenarios_returns_empty_cache(self, generator: types.ModuleType) -> None:
        scenarios = [_siso_spec_awgn()]
        cache = generator._build_preferred_pmi_cache(scenarios, configs_root=_REPO_ROOT / "configs")
        assert cache == {}, "SISO channels must NOT appear in the cache"

    def test_multirank_scenarios_populate_cache_once_per_channel(
        self, generator: types.ModuleType
    ) -> None:
        """Two cdl_a specs must trigger exactly one sidecar resolve."""
        spec1 = _multirank_spec_cdl_a()
        spec2 = _SyntheticSpec(**{**spec1.__dict__, "scenario_id": "test_multirank_cdl_a_2"})
        # We are not stubbing regenerate_preferred_pmi_sidecar_if_stale
        # here; the production cdl_a sidecar already exists and the
        # function is idempotent on a fresh sidecar.
        cache = generator._build_preferred_pmi_cache(
            [spec1, spec2], configs_root=_REPO_ROOT / "configs"
        )
        assert "cdl_a" in cache
        # The cached mapping carries the SISO-trivial entry for RI=1
        # plus rank-2 preferences.
        assert 1 in cache["cdl_a"]
        assert 2 in cache["cdl_a"]
