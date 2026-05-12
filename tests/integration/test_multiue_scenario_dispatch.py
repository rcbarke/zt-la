"""Integration tests for the Sprint 8 multi-UE scenario dispatch in
``scripts/01_generate_wheatley_csi.py``.

The script's ``_execute_scenario`` is the dispatch hinge: when
``spec.num_ues == 1`` it runs the single-UE legacy path; when
``spec.num_ues > 1`` it builds per-UE bundles and calls
``run_offline_multiue``. These tests pin:

* the byte-equivalence contract (single-UE specs go through the
  legacy path with no behaviour change),
* the per-UE construction (lockstep attack, per-UE controller,
  PF / round-robin allocator selection),
* the schema-1.3 stamping (``allocator_id`` column ends up on
  every record), and
* the validation errors (multi-UE specs with the wrong channel
  family or scene preset are rejected before any heavy
  construction).

The tests use the analytic ``ConstantSinrSource`` shim where
possible to keep them runnable without Sionna. The
``urban_street_canyon_preset`` path is exercised separately by
``tests/integration/test_tier_a_dryrun.py``.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from harness.offline_runner import (
    ConstantSinrSource,
    PeriodicUrllcSchedule,
    ProportionalFairPRBAllocator,
    RoundRobinPRBAllocator,
    SchedulingConfig,
    UEContext,
    run_offline_multiue,
)
from harness.schema import (
    ALLOCATOR_REGISTRY,
    BASELINE_REGISTRY,
    SCHEMA_VERSION,
)


def _have_module(name: str) -> bool:
    """Best-effort module probe (SALAD / sionna may not be installed)."""
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _have_salad_table() -> bool:
    """Probe for the SALAD BLER sigmoid table.

    The table lives in the ``third_party/salad`` git submodule and
    is not always initialized in CI environments. The harness's
    ``get_salad_sigmoid_params`` raises on a missing table, so
    tests that need sigmoid params are guarded behind this helper.
    """
    try:
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    except (FileNotFoundError, ImportError):
        return False
    return True


def _import_csi_report() -> tuple[Any, Any]:
    """Import ``HonestCSIReport``/``HonestCSIReportConfig`` lazily.

    Lives in ``feedback.csi_report``, which has its own optional
    deps; we resolve at call time so a missing package skips the
    test rather than failing at collection.
    """
    from feedback.csi_report import HonestCSIReport, HonestCSIReportConfig

    return HonestCSIReport, HonestCSIReportConfig


# ---------------------------------------------------------------------------
# Schema integration
# ---------------------------------------------------------------------------


class TestSchemaSprint8:
    def test_schema_version_is_at_or_above_1_3(self) -> None:
        # Sprint 8 bumped the schema to 1.3 (the ``allocator_id``
        # column). Sprint 9.2 bumped to 1.4 (the five four-stage
        # scheduler columns). This assertion pins the *floor*: any
        # version at or above 1.3 keeps the allocator_id contract
        # this dispatch test was originally written to anchor. A
        # future sprint that breaks the floor (e.g. removes
        # allocator_id) should fail loudly here.
        major, minor = SCHEMA_VERSION.split(".")
        assert int(major) == 1 and int(minor) >= 3, (
            f"schema_version {SCHEMA_VERSION!r} below the Sprint 8 floor "
            f"(expected major=1, minor>=3)"
        )

    def test_allocator_registry_layout(self) -> None:
        # 0=none, 1=pf, 2=round_robin per the Sprint 8 spec.
        assert ALLOCATOR_REGISTRY[0] == "none"
        assert ALLOCATOR_REGISTRY[1] == "pf"
        assert ALLOCATOR_REGISTRY[2] == "round_robin"

    def test_baseline_registry_includes_pf_and_rr_aliases(self) -> None:
        # Slots 5 / 6 are reserved as aliases so a future
        # PF-as-first-class-scheduler deployment has a stable name.
        assert BASELINE_REGISTRY[5] == "pf"
        assert BASELINE_REGISTRY[6] == "round_robin"


# ---------------------------------------------------------------------------
# Multi-UE runner directly (without going through the script)
# ---------------------------------------------------------------------------


def _make_ue(
    *,
    ue_id: int,
    seed: int,
    sinr_db: float = 10.0,
    attack_factory: Any = None,
    controller_factory: Any = None,
) -> UEContext:
    """Build a UE bundle with an analytic SINR source for testing.

    Avoids Sionna so the test runs in any environment that has
    numpy + the harness module.
    """
    if not _have_module("attacks"):
        pytest.skip("attacks module not importable")
    if controller_factory is None and not _have_module("link_adaptation"):
        pytest.skip("link_adaptation module not importable")

    from attacks import NullAttack
    from link_adaptation.olla import OLLALinkAdapter

    HonestCSIReport, HonestCSIReportConfig = _import_csi_report()
    sinr_source = ConstantSinrSource(sinr_db_const=sinr_db)
    reporter = HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=seed))
    attack = attack_factory() if attack_factory is not None else NullAttack()
    controller = (
        controller_factory()
        if controller_factory is not None
        else OLLALinkAdapter(bler_target=0.1, delta_up=1.0, sinr_eff_init=1.0)
    )
    return UEContext(
        sinr_source=sinr_source,
        reporter=reporter,
        attack=attack,
        controller=controller,
        rank=1,
        ue_id=ue_id,
    )


class TestRunOfflineMultiueDirect:
    def test_record_count_is_n_slots_times_n_ues(self) -> None:
        if not _have_module("attacks") or not _have_module("link_adaptation"):
            pytest.skip("dependencies not installed")
        if not _have_salad_table():
            pytest.skip("third_party/salad submodule not initialized")
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

        ue_contexts = [_make_ue(ue_id=i, seed=i) for i in range(3)]
        sched_cfg = SchedulingConfig()
        result = run_offline_multiue(
            n_slots=10,
            ue_contexts=ue_contexts,
            sigmoid_params=sigmoid,
            sched_cfg=sched_cfg,
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=RoundRobinPRBAllocator(),
            seed=0,
            channel_id=0,
            baseline_id=0,
            attack_label_id=0,
            allocator_id=2,
        )
        # 10 slots * 3 UEs = 30 records.
        assert len(result.records) == 30
        # Every record carries allocator_id=2 (round_robin).
        assert all(r.allocator_id == 2 for r in result.records)
        # Every UE id appears exactly 10 times.
        ue_ids = [r.ue_id for r in result.records]
        assert sorted(ue_ids) == sorted([0] * 10 + [1] * 10 + [2] * 10)

    def test_metadata_carries_allocator_name(self) -> None:
        if not _have_module("attacks") or not _have_module("link_adaptation"):
            pytest.skip("dependencies not installed")
        if not _have_salad_table():
            pytest.skip("third_party/salad submodule not initialized")
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

        ue_contexts = [_make_ue(ue_id=i, seed=i) for i in range(2)]
        result = run_offline_multiue(
            n_slots=5,
            ue_contexts=ue_contexts,
            sigmoid_params=sigmoid,
            sched_cfg=SchedulingConfig(),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=ProportionalFairPRBAllocator(),
            seed=0,
            channel_id=0,
            baseline_id=0,
            attack_label_id=0,
            allocator_id=1,
        )
        assert result.metadata["allocator_id"] == 1
        assert result.metadata["allocator_name"] == "pf"
        assert result.metadata["num_ues"] == 2

    def test_default_allocator_id_is_zero(self) -> None:
        # The single-UE delegation path passes allocator_id=0.
        # When the multi-UE runner is called with allocator_id
        # left at default it stamps the "none" sentinel.
        if not _have_module("attacks") or not _have_module("link_adaptation"):
            pytest.skip("dependencies not installed")
        if not _have_salad_table():
            pytest.skip("third_party/salad submodule not initialized")
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

        ue_contexts = [_make_ue(ue_id=0, seed=0)]
        result = run_offline_multiue(
            n_slots=5,
            ue_contexts=ue_contexts,
            sigmoid_params=sigmoid,
            sched_cfg=SchedulingConfig(),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=RoundRobinPRBAllocator(),
            seed=0,
            channel_id=0,
            baseline_id=0,
            attack_label_id=0,
        )
        assert all(r.allocator_id == 0 for r in result.records)


# ---------------------------------------------------------------------------
# _execute_scenario dispatch (single-UE byte-equivalence + multi-UE branch)
# ---------------------------------------------------------------------------


class TestExecuteScenarioDispatch:
    """Tests that _execute_scenario picks the right branch.

    The single-UE branch is exercised end-to-end by the Sprint 5
    smoke gates. Here we focus on the dispatch logic itself: a
    multi-UE spec with a non-RT channel must raise before any
    heavy construction; a multi-UE spec with mismatched
    num_vehicle_ues must raise; an unsupported scene_preset must
    raise.
    """

    def _make_multiue_spec(
        self,
        *,
        source_family: str = "rt",
        scene_preset: str = "urban_street_canyon",
        num_vehicle_ues: int = 4,
        spec_num_ues: int = 4,
        allocator: str = "pf",
    ) -> Any:
        from harness.sweep import ScenarioSpec

        return ScenarioSpec(
            tier="A",
            channel_name="urban_canyon_multiue",
            channel_cfg={
                "source_family": source_family,
                "scene_preset": scene_preset,
                "num_vehicle_ues": num_vehicle_ues,
            },
            attack_name="null",
            attack_cfg={"operator": {"_target_": "attacks.NullAttack"}},
            strength_value=0.0,
            strength_field="shift_db",
            baseline_name="olla",
            baseline_cfg={
                "_target_": "link_adaptation.OLLALinkAdapter",
                "bler_target": 0.1,
                "delta_up": 1.0,
            },
            traffic_name="urllc_low_rate_udp",
            traffic_cfg={"schedule": {"period": 5, "offset": 0}},
            mobility_name="stationary",
            mobility_overlay=None,
            seed=0,
            n_slots=10,
            hdf5_compression=None,
            output_root="/tmp/test/",
            num_ues=spec_num_ues,
            allocator=allocator,
        )

    def _import_script_module(self) -> Any:
        # The script lives outside the package tree; import via
        # the path-injection that the existing infra tests use.
        # Register the module in sys.modules BEFORE exec so that
        # dataclass annotation resolution (which looks up
        # ``cls.__module__`` to resolve ``KW_ONLY``) does not crash
        # on Python 3.11+ when the script uses
        # ``from __future__ import annotations``.
        import importlib.util
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[2]
        script_path = repo_root / "scripts" / "01_generate_wheatley_csi.py"
        if not script_path.is_file():
            pytest.skip("repo script not present in test environment")
        mod_name = "_sprint8_test_script"
        # Re-use a previously-loaded module if any test in this
        # session already imported it -- exec_module is expensive
        # because the script imports the heavy SALAD / Sionna stack
        # at module load.
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod  # MUST precede exec_module
        try:
            spec.loader.exec_module(mod)
        except Exception:
            # Don't leave a broken half-loaded entry behind.
            sys.modules.pop(mod_name, None)
            raise
        return mod

    def test_rejects_non_rt_source_family(self) -> None:
        if not _have_module("link_adaptation") or not _have_salad_table():
            pytest.skip("link_adaptation / SALAD table not installed")
        mod = self._import_script_module()
        spec = self._make_multiue_spec(source_family="phy")
        with pytest.raises(ValueError, match="source_family"):
            mod._execute_scenario(spec)

    def test_rejects_mismatched_num_vehicle_ues(self) -> None:
        if not _have_module("link_adaptation") or not _have_salad_table():
            pytest.skip("link_adaptation / SALAD table not installed")
        mod = self._import_script_module()
        spec = self._make_multiue_spec(num_vehicle_ues=2, spec_num_ues=4)
        with pytest.raises(ValueError, match="num_vehicle_ues"):
            mod._execute_scenario(spec)

    def test_rejects_unsupported_scene_preset(self) -> None:
        if not _have_module("link_adaptation") or not _have_salad_table():
            pytest.skip("link_adaptation / SALAD table not installed")
        mod = self._import_script_module()
        spec = self._make_multiue_spec(scene_preset="indoor_anechoic")
        # The preset check is BEFORE Sionna gets imported, so the
        # error surfaces on hosts that lack sionna too.
        with (
            patch.object(mod, "urban_street_canyon_preset", create=True),
            pytest.raises(ValueError, match="scene_preset"),
        ):
            mod._execute_scenario(spec)

    def test_rejects_unknown_allocator(self) -> None:
        if not _have_module("link_adaptation") or not _have_salad_table():
            pytest.skip("link_adaptation / SALAD table not installed")
        mod = self._import_script_module()
        spec = self._make_multiue_spec(allocator="bogus_allocator")
        # Mock the channel construction so the allocator branch is
        # actually reached -- this isolates the test to the
        # allocator-resolution code path.
        with (
            patch.object(mod, "urban_street_canyon_preset", create=True),
            patch.object(mod, "SionnaRTSinrSource", create=True),
            pytest.raises(ValueError, match="allocator"),
        ):
            mod._execute_scenario(spec)


# ---------------------------------------------------------------------------
# Lockstep attack convention
# ---------------------------------------------------------------------------


class TestLockstepAttackConvention:
    def test_every_ue_in_multiue_run_carries_attack(self) -> None:
        """Sprint 8 lockstep: every UE's records carry
        ``is_attacked=True`` when the attack operator is non-null.

        This is the property that distinguishes lockstep tampering
        from the single-rogue-UE convention; gate (e) and the
        verifier-training stratification rely on it.
        """
        if not _have_module("attacks") or not _have_module("link_adaptation"):
            pytest.skip("dependencies not installed")
        if not _have_salad_table():
            pytest.skip("third_party/salad submodule not initialized")
        from attacks import OverReportAttack
        from link_adaptation.bler_curves import get_salad_sigmoid_params
        from link_adaptation.olla import OLLALinkAdapter

        HonestCSIReport, HonestCSIReportConfig = _import_csi_report()
        sigmoid = get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)

        # Every UE gets the same attack operator class -- this is
        # what _execute_multiue_scenario does in the script.
        ue_contexts = [
            UEContext(
                sinr_source=ConstantSinrSource(sinr_db_const=10.0),
                reporter=HonestCSIReport(HonestCSIReportConfig(sigma_meas_db=0.0, seed=i)),
                attack=OverReportAttack(strength_db=6.0),
                controller=OLLALinkAdapter(bler_target=0.1, delta_up=1.0, sinr_eff_init=1.0),
                rank=1,
                ue_id=i,
            )
            for i in range(3)
        ]
        result = run_offline_multiue(
            n_slots=10,
            ue_contexts=ue_contexts,
            sigmoid_params=sigmoid,
            sched_cfg=SchedulingConfig(),
            urllc_schedule=PeriodicUrllcSchedule(period=5),
            prb_allocator=RoundRobinPRBAllocator(),
            seed=0,
            channel_id=0,
            baseline_id=0,
            attack_label_id=1,  # over_report
            allocator_id=2,
        )
        # Every record (every UE, every slot) carries is_attacked=True.
        # OverReport with strength_db>0 always sets is_attacked=True.
        is_attacked_arr = np.array([r.is_attacked for r in result.records])
        assert is_attacked_arr.all(), (
            f"Lockstep convention violated: {is_attacked_arr.sum()}/"
            f"{is_attacked_arr.size} records marked attacked"
        )
