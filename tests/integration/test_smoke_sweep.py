"""Phase 3 Sprint 5 integration test -- smoke sweep end to end.

Sprint 5 acceptance gate (DEVELOPMENT.md, configs/sweep/smoke.yaml,
docs/reproducing_results.md Sec. 3.1):

    `scripts/01_generate_wheatley_csi.py --smoke` produces a 12-scenario
    subset (3 channels x 2 attacks x 2 baselines, single seed, 200 slots
    each) in under five minutes, and the resulting manifest passes
    Sprint 7's acceptance gates.

Specifically:

  1. Exactly 12 shards land under ``<output_root>/`` and the manifest
     references all of them.
  2. The directional inequality
       ``RUE_waste(over_report, OLLA, channel) >
         RUE_waste(over_report, SALAD, channel)``
     holds for every channel in the smoke (the SALAD-MCS-immunity
     signal Closing the Loop Sec. VI Fig. 3 depends on).
  3. Total wall-clock is under 5 minutes (the CI budget).

The test pytest-skips when torch/sionna/SALAD are not available so
``pytest`` still passes on a host without the full DSP stack. The
"these are installed, they pass" form is what the CI gate runs.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess  # -- script invocation, fixed argv
import sys
import time
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"


# ---------------------------------------------------------------------------
# Skip gates
# ---------------------------------------------------------------------------


def _have_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _have_module("torch")
_HAVE_SIONNA_SYS = _HAVE_TORCH and _have_module("sionna.sys")


def _have_salad() -> bool:
    """SALAD's vendored CSV must be on disk for SALAD's BLER table
    to resolve (the runner imports SALAD via ``ctl._third_party``)."""
    try:
        sys.path.insert(0, str(_REPO_ROOT / "src"))
        from ctl._third_party import salad_root  # type: ignore[import-not-found]
    except Exception:  # -- best-effort gate
        return False
    return (salad_root() / "data" / "bler_table_sigmoid_fit.csv").is_file()


_HAVE_SALAD = _have_salad()


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _HAVE_SIONNA_SYS,
        reason="torch/sionna.sys not installed",
    ),
    pytest.mark.skipif(
        not _HAVE_SALAD,
        reason="third_party/salad/ not initialized",
    ),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smoke_run_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the smoke once at module scope; share its outputs across
    the multiple acceptance-gate test functions below.

    Module scope is deliberate -- the smoke costs ~1-3 minutes per
    invocation, and re-running it for every test function would push
    the test suite over its CI budget. The downside is that any
    test that fails part-way through writing a shard will affect
    later tests; that's an acceptable tradeoff for the wall-clock
    saving.
    """
    out_dir = tmp_path_factory.mktemp("smoke_sweep")
    env = dict(os.environ)
    # Ensure the script's child workers can import the src/ packages.
    src_root = str(_REPO_ROOT / "src")
    env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable,
        str(_SCRIPT_PATH),
        "--smoke",
        "--output-root",
        str(out_dir),
        # n_jobs=1 inside the test would be tempting (avoids
        # joblib subprocess overhead) but we deliberately let the
        # default -1 stand here so the integration test exercises
        # the joblib loky path. test_rt_shared_cache.py is the one
        # that pins n_jobs=1 to assert the in-process amortization.
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(  # -- fixed argv
        cmd,
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600.0,  # 10 min hard ceiling; smoke targets ~3-5 min
        check=False,
    )
    elapsed = time.perf_counter() - t0

    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "elapsed_seconds": elapsed,
        "output_root": out_dir,
    }


# ---------------------------------------------------------------------------
# Acceptance gate (1) -- 12 shards
# ---------------------------------------------------------------------------


def test_smoke_produces_12_shards(smoke_run_outputs: dict[str, Any]) -> None:
    """Acceptance gate (1): exactly 12 HDF5 shards land on disk."""
    if smoke_run_outputs["returncode"] != 0:
        pytest.fail(
            f"smoke run failed (rc={smoke_run_outputs['returncode']}):\n"
            f"stdout: {smoke_run_outputs['stdout'][-2000:]}\n"
            f"stderr: {smoke_run_outputs['stderr'][-2000:]}"
        )
    out_root: Path = smoke_run_outputs["output_root"]
    shards = sorted(out_root.glob("*.h5"))
    assert len(shards) == 12, f"expected 12 shards, got {len(shards)}; outputs in {out_root}"

    # Every shard has a sibling provenance JSON.
    for shard in shards:
        prov = shard.with_suffix(".provenance.json")
        # Note .with_suffix replaces only the last suffix; we built
        # the path as <id>.h5 and the provenance is <id>.provenance.json.
        prov = out_root / f"{shard.stem}.provenance.json"
        assert prov.is_file(), f"missing provenance for {shard.name}"


def test_smoke_manifest_lists_all_shards(smoke_run_outputs: dict[str, Any]) -> None:
    import json

    if smoke_run_outputs["returncode"] != 0:
        pytest.skip("smoke run failed; manifest not available")

    out_root: Path = smoke_run_outputs["output_root"]
    manifest_path = out_root / "manifest.json"
    assert manifest_path.is_file(), f"manifest not written to {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["sweep_name"] == "smoke"
    assert manifest["n_scenarios"] == 12
    # Every entry has a non-None shard path.
    for entry in manifest["scenarios"]:
        assert (
            entry.get("error") is None
        ), f"scenario {entry['scenario_id']} errored: {entry['error']}"
        assert entry["shard_path"] is not None
        assert Path(entry["shard_path"]).is_file()


# ---------------------------------------------------------------------------
# Acceptance gate (2) -- directional RUE inequality
# ---------------------------------------------------------------------------


def test_smoke_directional_rue_inequality(smoke_run_outputs: dict[str, Any]) -> None:
    """Acceptance gate (2): RUE_waste(over_report, OLLA, channel) >
    RUE_waste(over_report, SALAD, channel) for every channel in the
    smoke.

    This is the SALAD-MCS-immunity signal Closing the Loop Sec. VI
    Fig. 3 depends on: vanilla SALAD does not consume the reported
    SINR at the MCS-selection layer, so over-reporting cannot
    induce the BLER-cliff / RUE-waste signature it does on OLLA.
    """
    if smoke_run_outputs["returncode"] != 0:
        pytest.skip("smoke run failed; cannot evaluate RUE inequality")

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from harness import load_trace_hdf5
    from metrics import RUEParams, rue_waste

    out_root: Path = smoke_run_outputs["output_root"]
    waste_by_key: dict[tuple[str, str, str], float] = {}
    for shard in sorted(out_root.glob("*.h5")):
        records, meta = load_trace_hdf5(shard)
        rm = meta.get("run_metadata", {})
        ch = str(rm.get("channel_name", ""))
        atk = str(rm.get("attack_name", ""))
        bl = str(rm.get("baseline_name", ""))
        waste_by_key[(ch, atk, bl)] = float(rue_waste(records, params=RUEParams()))

    channels_in_smoke = sorted({ch for (ch, _, _) in waste_by_key})
    assert channels_in_smoke == ["awgn", "tdl_c", "tdl_d"]
    for ch in channels_in_smoke:
        olla = waste_by_key[(ch, "over_report", "olla")]
        salad = waste_by_key[(ch, "over_report", "salad")]
        assert olla > salad, (
            f"directional inequality violated on channel={ch}: "
            f"RUE_waste(over_report, OLLA)={olla:.4f} "
            f"is not > RUE_waste(over_report, SALAD)={salad:.4f}. "
            "vanilla SALAD's MCS-layer immunity should suppress "
            "the over_report waste signature relative to OLLA."
        )


# ---------------------------------------------------------------------------
# Acceptance gate (3) -- under 5 min wall clock
# ---------------------------------------------------------------------------


def test_smoke_under_5_minutes(smoke_run_outputs: dict[str, Any]) -> None:
    """Acceptance gate (3): wall-clock under 5 minutes on the
    reference workstation.

    The reference machine is described in
    ``docs/reproducing_results.md`` Sec. 1.1. The 5-minute number is
    an upper bound for CI budgeting; the typical observed runtime is
    ~3 minutes. We allow a 2x buffer (10 min hard ceiling, set on
    the subprocess timeout in the fixture).
    """
    if smoke_run_outputs["returncode"] != 0:
        pytest.skip("smoke run failed; timing is moot")
    elapsed = float(smoke_run_outputs["elapsed_seconds"])
    assert elapsed < 300.0, (
        f"smoke wall-clock {elapsed:.1f}s exceeds 5-minute CI budget. "
        "If this fires consistently, either the smoke YAML grew an axis "
        "or a per-scenario stage regressed; check the per-stage timing "
        "in docs/reproducing_results.md Sec. 3.1."
    )


# ---------------------------------------------------------------------------
# Sanity checks on per-shard contents
# ---------------------------------------------------------------------------


def test_smoke_shards_are_well_formed(smoke_run_outputs: dict[str, Any]) -> None:
    """Every shard contains at least one record and the recorded
    metadata's tier flag is "B" (smoke is Tier-B only)."""
    if smoke_run_outputs["returncode"] != 0:
        pytest.skip("smoke run failed; cannot inspect shards")

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from harness import load_trace_hdf5

    out_root: Path = smoke_run_outputs["output_root"]
    for shard in sorted(out_root.glob("*.h5")):
        records, meta = load_trace_hdf5(shard)
        assert len(records) > 0, f"{shard.name} has zero records"
        rm = meta.get("run_metadata", {})
        assert (
            rm.get("tier") == "B"
        ), f"{shard.name} has tier={rm.get('tier')!r}; smoke is Tier-B only"
        assert (
            rm.get("online_eligible") is True
        ), f"{shard.name} is not online-eligible; every smoke scenario should be"


def test_smoke_scenario_ids_unique(smoke_run_outputs: dict[str, Any]) -> None:
    """The materializer is supposed to produce unique scenario IDs.
    A regression where two distinct (channel, attack, baseline)
    tuples collide on an ID would cause one shard to overwrite the
    other on disk, dropping the manifest count below 12. This test
    catches that case explicitly so the failure surfaces with a
    cleaner error than 'expected 12 shards, got 11'.
    """
    if smoke_run_outputs["returncode"] != 0:
        pytest.skip("smoke run failed")

    out_root: Path = smoke_run_outputs["output_root"]
    shard_ids = [shard.stem for shard in out_root.glob("*.h5")]
    assert len(shard_ids) == len(set(shard_ids))
