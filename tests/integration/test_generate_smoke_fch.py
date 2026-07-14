"""Revision Sprint R0.3 integration tests -- smoke shards carry f_ch.

Sprint R0.3 wires the Sprint R0.2 ``fch_vector(t)`` accessor through
the runner and the generator so every emitted shard carries the six
Block 10 columns per (slot, ue) plus the shard-level ``fch_source``
provenance. The three spec-named tests exercise the REAL generation
path end-to-end on hosts with the full stack (torch + sionna + the
SALAD sigmoid table) -- exactly the coverage the R0.4 Gate-0 script
re-runs -- and pytest-skip elsewhere, following the established
``test_smoke_sweep.py`` convention:

  * ``test_smoke_shard_phy_has_fch_columns`` -- a tiny PHY (tdl_c)
    shard has all six columns present, finite, and
    ``fch_source == "sionna_truth"``.
  * ``test_smoke_shard_rt_has_fch_columns`` -- a tiny RT
    (urban-canyon scene, ``cdl_a_rt``) shard has all six columns
    present and NON-sentinel (selectivity > 0), with
    ``fch_source == "sionna_truth"``. This is the coverage Gate 0
    must include so it cannot go green on PHY-only data.
  * ``test_smoke_shard_rt_multiue_per_ue_block`` -- a multi-UE RT
    (``urban_canyon_multiue``) shard stamps each UE's OWN block into
    that UE's records (per-UE stamping, not a shared row).

The ``TestGeneratorFchThreadingStubbed`` class proves the SAME
generator code path (``_run_one_scenario`` -> ``_execute_scenario``
-> runner -> ``save_trace_hdf5`` -> ``load_trace_hdf5``) on a
numpy-only host by patching exactly the heavy constructors
(``get_salad_sigmoid_params``, ``_build_controller``, the SINR-source
builders) -- the sandbox-provable leg of the sandbox/host split. The
stubs replace only object CONSTRUCTION; every line of R0.3 stamping
code runs for real.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from harness.schema import (  # noqa: E402
    FCH_FIELDS,
    FCH_SENTINELS,
    load_trace_hdf5,
)

# ---------------------------------------------------------------------------
# Skip gates (test_smoke_sweep.py convention)
# ---------------------------------------------------------------------------


def _have_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


_HAVE_TORCH = _have_module("torch")
_HAVE_SIONNA = _HAVE_TORCH and _have_module("sionna")
_HAVE_SIONNA_RT = _HAVE_SIONNA and _have_module("sionna.rt")


def _have_salad_table() -> bool:
    try:
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    except Exception:
        return False
    return True


requires_phy_stack = pytest.mark.skipif(
    not (_HAVE_SIONNA and _have_salad_table()),
    reason="torch/sionna or the SALAD sigmoid table not installed (host-only path)",
)
requires_rt_stack = pytest.mark.skipif(
    not (_HAVE_SIONNA_RT and _have_salad_table()),
    reason="sionna.rt or the SALAD sigmoid table not installed (host-only path)",
)


# ---------------------------------------------------------------------------
# Script-module loader (test_multiue_scenario_dispatch.py idiom)
# ---------------------------------------------------------------------------


def _import_script_module() -> Any:
    script_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    if not script_path.is_file():
        pytest.skip("generator script not present in test environment")
    mod_name = "_r03_fch_smoke_script"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod  # MUST precede exec_module (KW_ONLY resolution)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


# ---------------------------------------------------------------------------
# Spec builders
# ---------------------------------------------------------------------------


def _load_channel_yaml(channel_name: str) -> dict[str, Any]:
    import yaml

    path = _REPO_ROOT / "configs" / "channels" / f"{channel_name}.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh))


def _make_spec(
    *,
    channel_name: str,
    channel_cfg: dict[str, Any],
    output_root: Path,
    n_slots: int = 40,
    num_ues: int = 1,
    allocator: str | None = None,
) -> Any:
    from harness.sweep import ScenarioSpec

    return ScenarioSpec(
        tier="B" if num_ues == 1 else "A",
        channel_name=channel_name,
        channel_cfg=channel_cfg,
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
        n_slots=int(n_slots),
        hdf5_compression=None,
        output_root=str(output_root),
        num_ues=int(num_ues),
        allocator=allocator,
    )


def _run_scenario_to_shard(mod: Any, spec: Any, output_root: Path) -> tuple[list[Any], dict]:
    """Drive ``_run_one_scenario`` and load the emitted shard back.

    Asserts the scenario succeeded (the generator's error-capture
    path returns a summary with ``error`` set instead of raising, so
    a silent failure would otherwise pass a lazy test).
    """
    pmi_cache = None
    if int(spec.channel_cfg.get("ue_rank", 1)) >= 2:
        pmi_cache = mod._build_preferred_pmi_cache([spec], configs_root=_REPO_ROOT / "configs")
    summary = mod._run_one_scenario(
        spec,
        sweep_name="r03_fch_smoke",
        git_hash="test",
        versions={"pytest": "smoke"},
        output_root=output_root,
        preferred_pmi_cache=pmi_cache,
    )
    assert summary["error"] is None, f"scenario failed: {summary['error']}"
    assert summary["shard_path"] is not None
    records, meta = load_trace_hdf5(summary["shard_path"])
    assert len(records) == summary["n_records"] > 0
    return records, meta


def _assert_fch_columns_present_and_finite(records: list[Any]) -> None:
    for r in records:
        for name in FCH_FIELDS:
            value = getattr(r, name)
            assert np.isfinite(float(value)), f"{name} non-finite: {value!r}"


def _sentinel_row() -> tuple[float, ...]:
    return tuple(float(FCH_SENTINELS[name]) for name in FCH_FIELDS)


# ---------------------------------------------------------------------------
# Spec-named tests -- REAL stack (host / Gate-0 path; skip elsewhere)
# ---------------------------------------------------------------------------


class TestGenerateSmokeFch:
    @requires_phy_stack
    def test_smoke_shard_phy_has_fch_columns(self, tmp_path: Path) -> None:
        mod = _import_script_module()
        spec = _make_spec(
            channel_name="tdl_c",
            channel_cfg=_load_channel_yaml("tdl_c"),
            output_root=tmp_path,
        )
        records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        assert meta["schema_version"] == "1.5"
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        _assert_fch_columns_present_and_finite(records)
        # TDL-C is frequency-selective: the shard-level block must not
        # collapse to the flat sentinel on every row.
        assert any(r.sinr_selectivity_std_db > 0.0 for r in records)

    @requires_rt_stack
    def test_smoke_shard_rt_has_fch_columns(self, tmp_path: Path) -> None:
        # cdl_a_rt is the single-UE RT channel on the urban street
        # canyon scene -- the second discard site the R0.2/R0.3 plan
        # exists to cover. Gate 0 cannot go green on PHY-only data.
        mod = _import_script_module()
        spec = _make_spec(
            channel_name="cdl_a_rt",
            channel_cfg=_load_channel_yaml("cdl_a_rt"),
            output_root=tmp_path,
        )
        records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        assert meta["schema_version"] == "1.5"
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        _assert_fch_columns_present_and_finite(records)
        # NON-sentinel gate: the RT urban-canyon geometry is
        # frequency-selective, so selectivity must be strictly
        # positive on the shard (the R0.4 coverage predicate).
        assert any(r.sinr_selectivity_std_db > 0.0 for r in records), (
            "RT shard shipped sentinel-only f_ch -- the scalar-typed "
            "RT cache regression Sprint R0.2/R0.3 guards against"
        )

    @requires_rt_stack
    def test_smoke_shard_rt_multiue_per_ue_block(self, tmp_path: Path) -> None:
        mod = _import_script_module()
        spec = _make_spec(
            channel_name="urban_canyon_multiue",
            channel_cfg=_load_channel_yaml("urban_canyon_multiue"),
            output_root=tmp_path,
            num_ues=4,
            allocator="pf",
        )
        records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        _assert_fch_columns_present_and_finite(records)
        ue_ids = sorted({int(r.ue_id) for r in records})
        assert ue_ids == [0, 1, 2, 3]
        # Per-UE stamping: at a fixed slot, the per-UE blocks must not
        # all be identical across the shard (a shared-row regression
        # would collapse every UE onto UE 0's geometry). The per-UE
        # urban-canyon trajectories are distinct by construction, so
        # at least one slot must show >= 2 distinct blocks.
        by_slot: dict[int, set[tuple[float, ...]]] = {}
        for r in records:
            row = tuple(float(getattr(r, name)) for name in FCH_FIELDS)
            by_slot.setdefault(int(r.slot_idx), set()).add(row)
        assert any(len(rows) >= 2 for rows in by_slot.values()), (
            "every UE carries an identical f_ch block on every slot -- "
            "per-UE stamping is broken (shared-row regression)"
        )


# ---------------------------------------------------------------------------
# Stubbed generator-path tests -- numpy-only (sandbox-provable leg)
# ---------------------------------------------------------------------------


@dataclass
class _MockSigmoidParams:
    center: np.ndarray
    scale: np.ndarray
    mcs_index: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "center":
            return self.center
        if key == "scale":
            return self.scale
        raise KeyError(key)

    @property
    def mcs_min(self) -> int:
        return int(self.mcs_index.min())

    @property
    def mcs_max(self) -> int:
        return int(self.mcs_index.max())


def _mock_sigmoid_params(**kwargs: Any) -> _MockSigmoidParams:
    del kwargs
    return _MockSigmoidParams(
        center=np.linspace(-5.0, 30.0, 28),
        scale=np.full(28, 1.5),
        mcs_index=np.arange(28, dtype=np.int64),
    )


class _MockController:
    def __init__(self) -> None:
        self._params = _mock_sigmoid_params()

    def select_mcs(
        self,
        *,
        num_allocated_re: int,
        sinr_eff_db_reported: float | None,
        harq_feedback: int,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> Any:
        del mcs_table_index, mcs_category, harq_feedback, rank
        if num_allocated_re == 0 or sinr_eff_db_reported is None:
            return self._params.mcs_min
        below = self._params.center <= float(sinr_eff_db_reported)
        if not bool(below.any()):
            return self._params.mcs_min
        return int(self._params.mcs_index[below][-1])


def _stub_block(*, slot: int, ue_id: int) -> np.ndarray:
    """Deterministic non-sentinel block, distinct per (slot, ue)."""
    base = float(ue_id) * 50.0 + float(slot)
    return np.asarray(
        [2.0 + base, -1.0 + base, 5.5 + base, 0.25, 0.5 + base, float(2 + ue_id)],
        dtype=np.float64,
    )


@dataclass
class _StubSelectiveSource:
    """Stands in for a PHY/RT source: non-sentinel deterministic f_ch."""

    ue_id: int = 0
    sinr_db_const: float = 12.0

    def sinr_db(self, t: int) -> float:
        del t
        return float(self.sinr_db_const)

    def fch_vector(self, t: int) -> np.ndarray:
        return _stub_block(slot=int(t), ue_id=int(self.ue_id))

    def reset(self, seed: int | None = None) -> None:
        del seed


class _StubRTSource(_StubSelectiveSource):
    """Constructor-compatible stand-in for ``channel.SionnaRTSinrSource``."""

    def __init__(
        self,
        *,
        scene_config: Any = None,
        resource_grid: Any = None,
        num_slots: int = 0,
        seed: int = 0,
        sinr_config: Any = None,
        ue_id: int = 0,
    ) -> None:
        del scene_config, resource_grid, num_slots, seed, sinr_config
        super().__init__(ue_id=int(ue_id))


class TestGeneratorFchThreadingStubbed:
    """Numpy-only proof of the R0.3 generator threading.

    Patches ONLY heavy object construction (sigmoid table, controller,
    SINR-source builders); the dispatch, runner stamping, HDF5 write /
    read, and ``fch_source`` provenance code all run unmodified.
    """

    def _single_ue_patches(self, mod: Any) -> list[Any]:
        import link_adaptation.bler_curves as blc

        return [
            patch.object(blc, "get_salad_sigmoid_params", _mock_sigmoid_params),
            patch.object(
                mod, "_build_controller", lambda spec, *, sigmoid_params: _MockController()
            ),
            patch.object(
                mod,
                "_build_sinr_source",
                lambda spec, *, np_random_seed: _StubSelectiveSource(ue_id=0),
            ),
        ]

    def test_stub_phy_path_threads_columns_and_provenance(self, tmp_path: Path) -> None:
        mod = _import_script_module()
        channel_cfg = {"source_family": "phy"}  # SISO: no ue_rank -> no PMI cache
        spec = _make_spec(
            channel_name="tdl_c",
            channel_cfg=channel_cfg,
            output_root=tmp_path,
            n_slots=20,
        )
        patches = self._single_ue_patches(mod)
        try:
            for p in patches:
                p.start()
            records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        finally:
            for p in patches:
                p.stop()
        assert meta["schema_version"] == "1.5"
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        for r in records:
            expected = _stub_block(slot=int(r.slot_idx), ue_id=0)
            got = np.asarray([float(getattr(r, name)) for name in FCH_FIELDS], dtype=np.float64)
            np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)
            assert r.sinr_selectivity_std_db > 0.0

    def test_stub_analytic_path_labels_sentinel_provenance(self, tmp_path: Path) -> None:
        # The analytic fallback family must (a) still emit a
        # well-defined block (the exact sentinels) and (b) be labelled
        # ``analytic_sentinel`` -- never ``sionna_truth`` -- so a
        # Gaussian surrogate can never masquerade as measured CFR
        # telemetry (anti-overclaim posture, Part I Sec. 0).
        mod = _import_script_module()
        spec = _make_spec(
            channel_name="awgn",
            channel_cfg={"source_family": "analytic"},
            output_root=tmp_path,
            n_slots=20,
        )
        import link_adaptation.bler_curves as blc

        with (
            patch.object(blc, "get_salad_sigmoid_params", _mock_sigmoid_params),
            patch.object(
                mod, "_build_controller", lambda spec, *, sigmoid_params: _MockController()
            ),
        ):
            records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        assert meta["run_metadata"]["fch_source"] == "analytic_sentinel"
        sentinel = _sentinel_row()
        for r in records:
            got = tuple(float(getattr(r, name)) for name in FCH_FIELDS)
            assert got == sentinel

    def test_stub_rt_multiue_path_stamps_per_ue_blocks(self, tmp_path: Path) -> None:
        mod = _import_script_module()
        import channel as channel_pkg
        import link_adaptation.bler_curves as blc

        spec = _make_spec(
            channel_name="urban_canyon_multiue",
            channel_cfg={
                "source_family": "rt",
                "scene_preset": "urban_street_canyon",
                "num_vehicle_ues": 4,
            },
            output_root=tmp_path,
            n_slots=12,
            num_ues=4,
            allocator="pf",
        )
        with (
            patch.object(blc, "get_salad_sigmoid_params", _mock_sigmoid_params),
            patch.object(
                mod, "_build_controller", lambda spec, *, sigmoid_params: _MockController()
            ),
            patch.object(mod, "_build_default_resource_grid", lambda: object()),
            patch.object(mod, "_build_sinr_config", lambda spec: object()),
            patch.object(channel_pkg, "urban_street_canyon_preset", lambda **kw: object()),
            patch.object(channel_pkg, "SionnaRTSinrSource", _StubRTSource),
        ):
            records, meta = _run_scenario_to_shard(mod, spec, tmp_path)
        assert meta["run_metadata"]["fch_source"] == "sionna_truth"
        assert sorted({int(r.ue_id) for r in records}) == [0, 1, 2, 3]
        for r in records:
            expected = _stub_block(slot=int(r.slot_idx), ue_id=int(r.ue_id))
            got = np.asarray([float(getattr(r, name)) for name in FCH_FIELDS], dtype=np.float64)
            np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)
        # Shared-row regression guard: per-slot blocks differ per UE.
        slot0 = [r for r in records if r.slot_idx == 0]
        assert len(slot0) == 4
        rows = {tuple(float(getattr(r, name)) for name in FCH_FIELDS) for r in slot0}
        assert len(rows) == 4

    def test_resolve_fch_source_rejects_unknown_family(self, tmp_path: Path) -> None:
        mod = _import_script_module()
        spec = _make_spec(
            channel_name="tdl_c",
            channel_cfg={"source_family": "bogus"},
            output_root=tmp_path,
        )
        with pytest.raises(ValueError, match="source_family"):
            mod._resolve_fch_source(spec)
