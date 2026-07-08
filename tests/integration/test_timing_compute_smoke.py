"""Phase 8 Sprint 8.3 -- compute-envelope driver smoke test.

Exercises ``scripts/08_eval_timing_compute.py`` on the paths that need no
LFS archive and no trained checkpoint:

* the pure stage-report aggregator (:func:`build_stage_report`) and the
  behavioral envelope (:func:`behavioral_envelope_from_decisions`) over
  hand-built inputs -- the torch-free core (Sprint-8.3 DoD);
* the ``--dry-run`` path emits ``timing_compute_metrics.json`` with the
  full disclaimer set, the verifier stage flagged ``oracle_mediated: true``,
  and a byte-identical result across two runs (the determinism contract for
  the synthetic path -- the heavy path's absolute latencies are
  host-dependent by construction, a disclaimer);
* schema agreement: the driver's ``_SLOT_OUTCOME_KEYS`` (duplicated so the
  pure core stays gymnasium-free) matches ``ppo_zt_la.env._SLOT_OUTCOME_KEYS``;
* fail-loud: ``--manifest`` is required unless ``--dry-run``, and only a PPO
  rung with a learned forward can be timed.

The dry-run + pure-core assertions run without torch; the schema-agreement
guard imports the gymnasium-backed env and is skipped in a torch-free /
gymnasium-free shard.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

_DRIVER_PATH = _REPO_ROOT / "scripts" / "08_eval_timing_compute.py"


def _load_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("timing_compute_driver_it", _DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Pure core: build_stage_report
# ---------------------------------------------------------------------------


def test_batched_stage_reports_batched_and_amortized() -> None:
    report = _DRIVER.build_stage_report(
        "feature_extraction",
        [[1000.0, 1100.0], [2000.0]],
        [200, 100],
        oracle_mediated=False,
    )
    assert report["mode"] == "batched_per_scenario"
    assert report["oracle_mediated"] is False
    assert report["batched"]["n"] == 3
    # per-slot amortization divides each scenario group by its own n_slots.
    amortized = report["per_slot_amortized"]
    assert amortized["amortization"] == "per_slot_from_batched"
    # min amortized = 1000ns/200slots = 5ns = 0.005us; max = 2000/100 = 20ns = 0.02us.
    assert amortized["min"] == pytest.approx(0.005)
    assert amortized["max"] == pytest.approx(0.02)


def test_verifier_stage_is_oracle_mediated() -> None:
    report = _DRIVER.build_stage_report("verifier", [[1500.0]], [200], oracle_mediated=True)
    assert report["oracle_mediated"] is True


def test_policy_stage_is_per_slot_no_amortization() -> None:
    report = _DRIVER.build_stage_report(
        "policy",
        [[300.0, 320.0, 310.0]],
        [3],
        oracle_mediated=False,
    )
    assert report["mode"] == "per_slot"
    assert "per_slot" in report
    assert "per_slot_amortized" not in report
    assert report["per_slot"]["n"] == 3


def test_build_stage_report_fail_loud() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.build_stage_report("bogus_stage", [[1.0]], [1], oracle_mediated=False)
    with pytest.raises(_DRIVER.DriverError):
        # mismatched sample-group / n_slots lengths.
        _DRIVER.build_stage_report("verifier", [[1.0]], [1, 2], oracle_mediated=True)
    with pytest.raises(_DRIVER.DriverError):
        # no samples collected.
        _DRIVER.build_stage_report("verifier", [[]], [1], oracle_mediated=True)


# ---------------------------------------------------------------------------
# Pure core: behavioral envelope
# ---------------------------------------------------------------------------


def _decision(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "scheduled": True,
        "nominal": False,
        "probe": False,
        "hold": False,
        "host_mcs": 12,
        "mcs": 12,
        "nominal_rank": 2,
        "rank": 2,
        "rank_cap": 2,
    }
    base.update(kw)
    return base


def test_behavioral_envelope_counts_interventions_and_deltas() -> None:
    decisions = [
        _decision(nominal=True),  # passthrough
        _decision(nominal=False, mcs=9, host_mcs=12),  # bounded shift, |dmcs|=3
        _decision(nominal=False, rank=1, nominal_rank=2, rank_cap=1),  # rank clamp
        _decision(scheduled=False, nominal=False),  # unscheduled -> passthrough
    ]
    env = _DRIVER.behavioral_envelope_from_decisions(decisions)
    assert env["n_slots_total"] == 4
    assert env["n_scheduled"] == 3
    # intervened = scheduled AND not nominal -> decisions 2 and 3.
    assert env["n_intervened"] == 2
    assert env["guard_action_counts"]["passthrough"] == 2
    assert env["guard_action_counts"]["rank_clamp"] == 1
    assert env["guard_action_counts"]["bounded_shift"] == 1
    assert env["quarantine_rank_clamp_rate"] == pytest.approx(0.25)
    # recovery is deferred to Sprint 8.1, referenced not re-derived.
    assert "recovery_time_slots" in env["recovery_behavior_note"]


def test_behavioral_envelope_rejects_empty() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.behavioral_envelope_from_decisions([])


# ---------------------------------------------------------------------------
# Schema agreement guard (duplicated key list must not drift)
# ---------------------------------------------------------------------------


def test_slot_outcome_keys_match_env() -> None:
    pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    from ppo_zt_la.env import _SLOT_OUTCOME_KEYS as env_keys

    assert tuple(_DRIVER._SLOT_OUTCOME_KEYS) == tuple(env_keys)


# ---------------------------------------------------------------------------
# Fail-loud CLI contract
# ---------------------------------------------------------------------------


def test_manifest_required_without_dry_run() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER.main(["--controller", "full_ppo_zt_la"])


def test_only_ppo_rung_can_be_timed() -> None:
    with pytest.raises(_DRIVER.DriverError):
        # A non-PPO controller has no learned forward to time.
        _DRIVER.main(["--manifest", str(_REPO_ROOT), "--controller", "hard_guard"])


# ---------------------------------------------------------------------------
# Dry-run: disclaimers + oracle flag + byte-equality
# ---------------------------------------------------------------------------


def _run_dry(out_dir: Path) -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, str(_DRIVER_PATH), "--dry-run", "--output", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads((out_dir / "timing_compute_metrics.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def test_dry_run_emits_disclaimers_and_oracle_flag(tmp_path: Path) -> None:
    payload = _run_dry(tmp_path / "a")

    # The honesty framing is present verbatim.
    disclaimers = payload["disclaimers"]
    assert isinstance(disclaimers, list) and disclaimers
    blob = " ".join(disclaimers).lower()
    assert "compute_envelope_only" in blob
    assert "not wall-clock slot fidelity" in blob
    assert "live_timing_deferred_to_foresight_acar" in blob
    assert "lolla" in blob

    # The verifier stage carries the oracle-mediation flag; the others do not.
    envelope = payload["compute_envelope"]
    assert envelope["verifier"]["oracle_mediated"] is True
    assert envelope["feature_extraction"]["oracle_mediated"] is False
    assert envelope["policy"]["oracle_mediated"] is False
    assert envelope["policy"]["mode"] == "per_slot"
    assert envelope["verifier"]["mode"] == "batched_per_scenario"

    # emit_summary provenance names Sprint 8.3.
    summary = json.loads((tmp_path / "a" / "emit_summary.json").read_text(encoding="utf-8"))
    assert summary["sprint"] == "8.3"
    assert summary["phase"] == 8


def test_dry_run_is_byte_identical(tmp_path: Path) -> None:
    a = tmp_path / "a" / "timing_compute_metrics.json"
    b = tmp_path / "b" / "timing_compute_metrics.json"
    _run_dry(tmp_path / "a")
    _run_dry(tmp_path / "b")
    # The synthetic dry-run path is deterministic (fixed samples); the metric
    # JSON must be byte-identical (host_provenance is the same host here).
    assert a.read_bytes() == b.read_bytes()
