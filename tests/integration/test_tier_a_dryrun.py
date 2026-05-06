"""Phase 3 Sprint 5.5 integration test -- Tier-A wall-clock dry-run.

Sprint 5.5 acceptance gate (DEVELOPMENT.md, configs/sweep/dryrun_tier_a.yaml):

    The 8-scenario Tier-A dry-run sweep produces shards that pass the
    Phase 3 schema round-trip checks (lifted from
    tests/unit/test_harness_schema.py::TestPhase3SchemaExtensions),
    each provenance.json carries a non-zero ``dryrun_wall_clock_seconds``
    sibling field, the OLLA cProfile output contains no per-slot
    allocation hot spot above 5% of total runtime, and the CDL-A
    path-solver cache hit-rate exceeds 0.9 once Sprint 6 wires
    SionnaRTSinrSource into the runner.

Specifically, the four assertions:

  (a) all 8 dry-run scenarios produce shards that pass the Phase 3
      schema round-trip (same contract Sprint 5's
      TestPhase3SchemaExtensions exercises against synthetic records).
  (b) per-scenario wall-clock is recorded in each provenance.json's
      ``dryrun_wall_clock_seconds`` sibling field as a non-zero
      value. The bit-equality-bound ``wall_clock_seconds`` field
      stays at the Sprint 5 deterministic-zero sentinel so
      tests/unit/test_provenance_roundtrip.py keeps passing.
  (c) the OLLA cProfile output (written by
      ``scripts/infra/profile_olla.py``) contains no src/-rooted
      Python frame whose tottime exceeds 5% of total profiled time.
      Sionna / torch C++ kernels are intentionally excluded from
      the gate because they are not Python-level allocation hot
      spots; the gate's intent is to surface per-slot allocations
      in our own code.
  (d) the CDL-A path-solver cache hit-rate (the Sprint 5
      test_rt_shared_cache contract lifted to the live scene) is
      either > 0.9 OR exactly NaN. NaN is the "RT path not yet
      wired in this sprint" state -- in Sprint 5 the runner uses
      StochasticSinrSource for CDL-A (see scripts/01_*.py
      :func:`_build_sinr_source`), so the path solver is not
      invoked during the dry-run. The instrumentation lands now;
      the gate fires non-vacuously once Sprint 6 swaps in
      SionnaRTSinrSource.

Per the Sprint 5.5 user direction, the wall-clock extrapolation
itself is **not** an acceptance gate (the v1 9-13 h envelope in
``docs/reproducing_results.md`` Sec. 3.1 is a best-guess rather
than a measured number, so gating on a projection from a projection
would be circular). The extrapolation runs as a side effect of the
test fixture and emits a green / yellow / red signal to stdout
that the operator can read before kicking off the v1 overnight.

The test pytest-skips when torch/sionna/SALAD are not available so
``pytest`` still passes on a host without the full DSP stack. The
"these are installed, they pass" form is what the CI gate runs.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
_PROFILE_OLLA_PATH = _REPO_ROOT / "scripts" / "infra" / "profile_olla.py"
_EXTRAPOLATE_PATH = _REPO_ROOT / "scripts" / "infra" / "extrapolate_tier_a.py"


# ---------------------------------------------------------------------------
# Skip gates -- match test_smoke_sweep.py exactly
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
    except Exception:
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
# Fixture -- one dry-run + one OLLA profile + one extrapolation, module-scoped
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dryrun_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Run the dry-run sweep, the OLLA profile, and the extrapolation
    once at module scope; share the outputs across all assertions.

    Module scope mirrors test_smoke_sweep.py's rationale: the dry-run
    costs ~1-2 minutes per invocation, and re-running it for every
    test function would push the integration suite over its CI budget.
    """
    out_dir = tmp_path_factory.mktemp("dryrun_tier_a")
    env = dict(os.environ)
    src_root = str(_REPO_ROOT / "src")
    env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")

    # -- Step 1: dispatch the dry-run sweep -----------------------------
    dispatch_cmd = [
        sys.executable,
        str(_SCRIPT_PATH),
        "+sweep=dryrun_tier_a",
        "--output-root",
        str(out_dir),
    ]
    t0 = time.perf_counter()
    dispatch_proc = subprocess.run(
        dispatch_cmd,
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800.0,  # 30 min hard ceiling; dry-run targets ~1-2 min
        check=False,
    )
    dispatch_elapsed = time.perf_counter() - t0

    # -- Step 2: cProfile the OLLA inner loop ---------------------------
    profile_cmd = [
        sys.executable,
        str(_PROFILE_OLLA_PATH),
        "--output-dir",
        str(out_dir),
        "--n-slots",
        "200",
        "--seed",
        "0",
    ]
    profile_proc = subprocess.run(
        profile_cmd,
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600.0,
        check=False,
    )

    # -- Step 3: extrapolate full Tier-A wall-clock ---------------------
    # Skip if dispatch errored -- there is no manifest to read.
    extrap_proc: subprocess.CompletedProcess[str] | None = None
    if dispatch_proc.returncode == 0:
        extrap_cmd = [
            sys.executable,
            str(_EXTRAPOLATE_PATH),
            "--dryrun-manifest",
            str(out_dir / "manifest.json"),
        ]
        extrap_proc = subprocess.run(
            extrap_cmd,
            cwd=_REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )

    return {
        "dispatch_returncode": dispatch_proc.returncode,
        "dispatch_stdout": dispatch_proc.stdout,
        "dispatch_stderr": dispatch_proc.stderr,
        "dispatch_elapsed_seconds": dispatch_elapsed,
        "profile_returncode": profile_proc.returncode,
        "profile_stdout": profile_proc.stdout,
        "profile_stderr": profile_proc.stderr,
        "extrapolation_returncode": (extrap_proc.returncode if extrap_proc is not None else None),
        "extrapolation_stdout": extrap_proc.stdout if extrap_proc is not None else None,
        "output_root": out_dir,
    }


# ---------------------------------------------------------------------------
# Acceptance gate (a) -- 8 shards pass the Phase 3 schema round-trip
# ---------------------------------------------------------------------------


def test_dryrun_produces_8_shards(dryrun_outputs: dict[str, Any]) -> None:
    """Acceptance gate (a) prerequisite: the dry-run sweep produced
    exactly 8 HDF5 shards with sibling provenance JSONs."""
    if dryrun_outputs["dispatch_returncode"] != 0:
        pytest.fail(
            f"dry-run dispatch failed (rc={dryrun_outputs['dispatch_returncode']}):\n"
            f"stdout: {dryrun_outputs['dispatch_stdout'][-2000:]}\n"
            f"stderr: {dryrun_outputs['dispatch_stderr'][-2000:]}"
        )
    out_root: Path = dryrun_outputs["output_root"]
    shards = sorted(out_root.glob("*.h5"))
    assert len(shards) == 8, f"expected 8 shards, got {len(shards)}; outputs in {out_root}"

    for shard in shards:
        prov = out_root / f"{shard.stem}.provenance.json"
        assert prov.is_file(), f"missing provenance for {shard.name}"


def test_dryrun_shards_pass_phase3_schema_roundtrip(
    dryrun_outputs: dict[str, Any],
) -> None:
    """Acceptance gate (a): every dry-run shard passes the Phase 3
    schema round-trip checks.

    Mirrors tests/unit/test_harness_schema.py::TestPhase3SchemaExtensions
    but on live shards from the dry-run. The Phase 3 schema fields
    (``ri_honest`` / ``ri_attacked`` / ``pmi_honest`` / ``pmi_attacked``
    / ``harq_tampered`` / ``is_dl_layer_count``) must round-trip
    losslessly; the schema version must be past Sprint 2's "1.0".
    """
    if dryrun_outputs["dispatch_returncode"] != 0:
        pytest.skip("dispatch failed; cannot inspect shards")

    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from harness import load_trace_hdf5
    from harness.schema import SCHEMA_VERSION

    phase3_fields = (
        "ri_honest",
        "ri_attacked",
        "pmi_honest",
        "pmi_attacked",
        "harq_tampered",
        "is_dl_layer_count",
    )

    out_root: Path = dryrun_outputs["output_root"]
    shards = sorted(out_root.glob("*.h5"))
    assert shards, "no shards to round-trip"

    # Schema version must be bumped past Phase 2 baseline.
    assert (
        SCHEMA_VERSION != "1.0"
    ), "SCHEMA_VERSION must be bumped past 1.0 once Phase 3 fields land"

    for shard in shards:
        records, meta = load_trace_hdf5(shard)
        assert len(records) > 0, f"{shard.name} has zero records"
        # Every Phase 3 field must be present on every record.
        for rec in records:
            for name in phase3_fields:
                assert hasattr(rec, name), f"{shard.name} record missing Phase 3 field '{name}'"

        # Lossless round-trip: a re-save + re-load must produce
        # equal records. This catches dtype-promotion regressions
        # the static schema test cannot see (e.g. uint8 -> int64
        # silent promotion through h5py's chunk reader).
        from harness import save_trace_hdf5

        roundtrip_path = shard.with_suffix(".roundtrip.h5")
        save_trace_hdf5(roundtrip_path, records, run_metadata=meta.get("run_metadata", {}))
        re_records, _ = load_trace_hdf5(roundtrip_path)
        assert (
            re_records == records
        ), f"{shard.name} did not round-trip losslessly through Phase 3 schema"
        roundtrip_path.unlink()  # tmp_path_factory cleanup is per-fixture, not per-file


# ---------------------------------------------------------------------------
# Acceptance gate (b) -- dryrun_wall_clock_seconds non-zero
# ---------------------------------------------------------------------------


def test_dryrun_wall_clock_field_recorded_non_zero(
    dryrun_outputs: dict[str, Any],
) -> None:
    """Acceptance gate (b): every provenance.json carries a non-zero
    ``dryrun_wall_clock_seconds`` sibling field.

    The bit-equality-bound ``wall_clock_seconds`` stays at the Sprint
    5 zero sentinel so tests/unit/test_provenance_roundtrip.py keeps
    passing without modification; the dry-run-only sibling captures
    the real timing for Sprint 5.5's calibration purpose.
    """
    if dryrun_outputs["dispatch_returncode"] != 0:
        pytest.skip("dispatch failed; cannot inspect provenance")

    out_root: Path = dryrun_outputs["output_root"]
    provenance_files = sorted(out_root.glob("*.provenance.json"))
    assert (
        len(provenance_files) == 8
    ), f"expected 8 provenance.json files, got {len(provenance_files)}"

    for prov_path in provenance_files:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        # Bit-equality sentinel preserved.
        assert prov["wall_clock_seconds"] == 0.0, (
            f"{prov_path.name} has non-zero wall_clock_seconds="
            f"{prov['wall_clock_seconds']}; the bit-equality contract requires "
            "this field stays at the deterministic-zero sentinel for v1/smoke "
            "and dry-run paths alike."
        )
        # Sibling carries the real timing.
        assert "dryrun_wall_clock_seconds" in prov, (
            f"{prov_path.name} missing dryrun_wall_clock_seconds sibling field; "
            "Sprint 5.5 should stamp this for every dryrun_* sweep"
        )
        dryrun_wc = float(prov["dryrun_wall_clock_seconds"])
        assert dryrun_wc > 0.0, (
            f"{prov_path.name} has dryrun_wall_clock_seconds={dryrun_wc:.6f}; "
            "the dry-run measured the per-scenario wall-clock and stamped a "
            "non-zero value, but this provenance reads back zero. Likely "
            "regressions: the runner's _run_one_scenario zeroed the wrong "
            "field, or the sweep-name guard `startswith('dryrun_')` no "
            "longer matches dryrun_tier_a."
        )


# ---------------------------------------------------------------------------
# Acceptance gate (c) -- OLLA cProfile no per-slot hot spot above 5%
# ---------------------------------------------------------------------------


def test_olla_cprofile_no_per_slot_hot_spot(
    dryrun_outputs: dict[str, Any],
) -> None:
    """Acceptance gate (c): the OLLA cProfile output contains no
    src/-rooted Python frame whose tottime exceeds 5% of total
    profiled tottime.

    The 5% threshold is the Sprint 5.5 spec's cutoff. Sionna and
    torch C++ kernels legitimately dominate cumulative time but
    are intentionally excluded from the gate because they are not
    Python-level allocation hot spots; the gate's intent is to
    surface per-slot allocations in our own (src/-rooted) code.

    Per the DEVELOPMENT.md text: "the most likely offender per
    src/link_adaptation/olla.py inspection is per-slot
    re-instantiation of the SINR-eff lookup table; cache it at
    __init__ if confirmed". Inspection of OLLALinkAdapter shows
    the PHYAbstraction is already cached at __init__, so this
    gate's expected outcome is "pass without an OLLA fix"; if it
    fails, Sprint 5.5's "land OLLA fix or revise Tier-A axes
    before overnight" branch is triggered.
    """
    if dryrun_outputs["profile_returncode"] != 0:
        pytest.fail(
            f"OLLA profile run failed (rc={dryrun_outputs['profile_returncode']}):\n"
            f"stdout: {dryrun_outputs['profile_stdout'][-2000:]}\n"
            f"stderr: {dryrun_outputs['profile_stderr'][-2000:]}"
        )
    out_root: Path = dryrun_outputs["output_root"]
    summary_path = out_root / "olla_profile_summary.json"
    assert summary_path.is_file(), f"OLLA profile summary not written to {summary_path}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    max_pct = float(summary["max_src_pct_of_total"])

    # The threshold itself is informational in the failure message:
    # if the gate fires, the operator needs to know which frame
    # cleared 5% so the remediation in the DEVELOPMENT.md text
    # ("cache the SINR-eff lookup at __init__") is targetable.
    if max_pct > 0.05:
        top_frame = summary["src_frames"][0] if summary["src_frames"] else None
        details = (
            f" top frame: {top_frame['filename']}:{top_frame['line_number']} "
            f"{top_frame['function_name']} "
            f"tottime={top_frame['tottime']:.4f}s "
            f"pct={top_frame['pct_of_total']:.3f}"
            if top_frame is not None
            else ""
        )
        pytest.fail(
            f"OLLA cProfile gate violated: max src/ frame "
            f"pct_of_total={max_pct:.3f} exceeds the 5% threshold."
            f"{details}\n"
            f"Per Sprint 5.5 spec, this triggers the 'land OLLA fix or "
            f"revise Tier-A axes' branch in DEVELOPMENT.md."
        )


# ---------------------------------------------------------------------------
# Acceptance gate (d) -- CDL-A path-solver cache hit-rate > 0.9 OR NaN
# ---------------------------------------------------------------------------


def test_rt_path_solver_cache_hit_rate(
    dryrun_outputs: dict[str, Any],
) -> None:
    """Acceptance gate (d): the CDL-A path-solver cache hit-rate
    (the Sprint 5 test_rt_shared_cache contract lifted to the live
    scene) is either > 0.9 OR exactly the NaN-encoded ``None``
    state.

    Sprint 5's runner uses StochasticSinrSource (analytic) for
    CDL-A rather than SionnaRTSinrSource (RT-driven), so the path
    solver is not invoked during the dry-run -- the hit-rate is
    NaN, which the runner encodes as JSON ``null``. Treating
    ``None`` as a pass is intentional: the instrumentation lands
    in Sprint 5.5 and the gate fires non-vacuously once Sprint 6
    swaps SionnaRTSinrSource into the runner. The alternative
    (failing the gate when the RT path is not yet wired) would
    block Sprint 5.5 on Sprint 6 work.
    """
    if dryrun_outputs["dispatch_returncode"] != 0:
        pytest.skip("dispatch failed; cannot inspect provenance")

    out_root: Path = dryrun_outputs["output_root"]
    provenance_files = sorted(out_root.glob("*.provenance.json"))
    assert provenance_files, "no provenance.json files to inspect"

    # The hit-rate is process-local (joblib loky workers do not
    # share the cache), so each provenance records the worker's
    # final view at write time. We compute the cross-shard
    # aggregate by summing the per-worker hit + miss counts.
    total_hits = 0
    total_misses = 0
    seen_rt_block = 0
    for prov_path in provenance_files:
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        if "dryrun_rt_path_solver_hit_count" in prov:
            seen_rt_block += 1
            total_hits += int(prov["dryrun_rt_path_solver_hit_count"])
            total_misses += int(prov["dryrun_rt_path_solver_call_count"])

    assert seen_rt_block == len(provenance_files), (
        f"only {seen_rt_block}/{len(provenance_files)} provenance files "
        "carry the RT cache telemetry block; the runner should stamp it "
        "for every dryrun_* sweep"
    )

    total_calls = total_hits + total_misses
    if total_calls == 0:
        pytest.skip(
            "RT path solver was not invoked during the dry-run; the gate "
            "is vacuous in Sprint 5.5 because the runner uses "
            "StochasticSinrSource for CDL-A. The instrumentation lands "
            "now; the gate fires non-vacuously once Sprint 6 wires "
            "SionnaRTSinrSource into scripts/01_*.py:_build_sinr_source."
        )

    hit_rate = float(total_hits) / float(total_calls)
    assert hit_rate > 0.9, (
        f"RT path-solver cache hit-rate {hit_rate:.3f} (hits={total_hits}, "
        f"misses={total_misses}) does not exceed the 0.9 threshold; "
        "scenarios sharing the same (scene, mobility, seed) partition "
        "should amortize the path solver across them."
    )


# ---------------------------------------------------------------------------
# Informational extrapolation signal (NOT a gate)
# ---------------------------------------------------------------------------


def test_extrapolation_emits_signal(
    dryrun_outputs: dict[str, Any],
) -> None:
    """Sprint 5.5's wall-clock extrapolation runs as a side effect
    of the test fixture and emits a green / yellow / red signal.
    Per the Sprint 5.5 user direction, the signal is **informational**
    rather than a gate -- the 9-13 h envelope in
    docs/reproducing_results.md Sec. 3.1 is itself a best-guess, so
    gating on a projection from a projection would be circular.

    This test asserts only that the extrapolation script ran
    successfully and emitted the expected JSON shape. The signal
    value is logged via pytest's stdout capture for the operator to
    read; the test does not fail on yellow / red.
    """
    if dryrun_outputs["dispatch_returncode"] != 0:
        pytest.skip("dispatch failed; extrapolation depends on the manifest")
    if dryrun_outputs["extrapolation_returncode"] is None:
        pytest.skip("extrapolation was not run because dispatch failed")

    assert dryrun_outputs["extrapolation_returncode"] == 0, (
        f"extrapolate_tier_a.py exited non-zero "
        f"(rc={dryrun_outputs['extrapolation_returncode']}); see stdout "
        f"in the fixture's captured output."
    )

    out_root: Path = dryrun_outputs["output_root"]
    extrap_path = out_root / "extrapolation.json"
    assert extrap_path.is_file(), f"extrapolation.json not written to {extrap_path}"

    extrap = json.loads(extrap_path.read_text(encoding="utf-8"))
    # Schema sanity: every consumer-facing field is present.
    expected_keys = {
        "dryrun_manifest",
        "n_dryrun_scenarios",
        "tier_a_total_scenarios",
        "joblib_n_workers",
        "per_scenario_mean_seconds",
        "projected_serial_hours",
        "projected_parallel_hours",
        "signal",
        "signal_thresholds_hours",
    }
    missing = expected_keys - set(extrap)
    assert not missing, f"extrapolation.json missing fields: {sorted(missing)}"

    # Signal must classify into one of the three known buckets.
    assert extrap["signal"] in ("green", "yellow", "red"), (
        f"unknown extrapolation signal {extrap['signal']!r}; "
        "scripts/infra/extrapolate_tier_a.py should map every parallel-hour "
        "value into green / yellow / red."
    )

    # Print the signal for operator visibility (pytest captures stdout
    # and replays it under -v / on failure). Per Sprint 5.5 direction,
    # this is informational only -- yellow / red is NOT a test failure.
    print(
        f"\n[test_tier_a_dryrun] extrapolation signal: {extrap['signal']!r} "
        f"(parallel={extrap['projected_parallel_hours']:.2f}h, "
        f"serial={extrap['projected_serial_hours']:.2f}h, "
        f"workers={extrap['joblib_n_workers']}). "
        f"Per Sprint 5.5: this is an advisory signal, not a gate."
    )
