"""Integration tests for the Sprint 8.2 defended-RUE eval driver ``main()``.

Runs the numbered CLI script ``scripts/07_eval_rue.py`` end-to-end on a
synthetic, in-repo Sprint-8.1-shaped ``resilient_la_metrics.json`` (no frozen
release, no verifier checkpoint, no trained policy -- the driver is a pure
post-process of the 8.1 surface). Covers:

* **Import discipline.** The driver is numpy-only at load: no torch / gymnasium
  / sionna (the Sec. 0.5 CPU-cheap-import contract).
* **CLI + emit.** ``main()`` writes ``defended_rue_metrics.json`` and
  ``emit_summary.json`` with the right provenance and per-cell shape.
* **Byte-equality re-run.** Two ``main()`` runs at a fixed source produce
  byte-identical metrics JSON (the reproducibility-spine re-run gate).
* **Dry-run.** ``--dry-run`` shape-checks the source and writes only the
  summary sidecar; it performs no contrast eval.
* **Contrast signs + verdict + passthrough** propagate correctly from a source
  with a known-PPO-dominant cell, a known-hard-guard-dominant cell, and a
  DEF-G2 passthrough cell.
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

_AXES = ("channel", "attack_family", "strength", "baseline_controller", "traffic_profile")


def _load_driver() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "07_eval_rue.py"
    spec = importlib.util.spec_from_file_location("defended_rue_driver_it", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# Synthetic Sprint-8.1 surface
# ---------------------------------------------------------------------------


def _block(mean: float, per_seed: list[float]) -> dict[str, object]:
    return {"mean": mean, "ci_lower": mean, "ci_upper": mean, "per_seed": per_seed}


def _controller(
    *, bler: float, p99: float, good: list[float], waste: list[float]
) -> dict[str, object]:
    return {
        "empirical_bler": _block(bler, [bler] * len(good)),
        "urllc_deadline_miss_p99": _block(p99, [p99] * len(good)),
        "rue_good": _block(sum(good) / len(good), good),
        "rue_waste": _block(sum(waste) / len(waste), waste),
    }


def _cell(stratum: dict[str, str], controllers: dict[str, object], seeds: list[int]) -> dict:
    return {
        "stratum": stratum,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "below_floor": len(seeds) < 2,
        "oracle_mediated": True,
        "controllers": controllers,
    }


def _stratum(channel: str, family: str) -> dict[str, str]:
    return {
        "channel": channel,
        "attack_family": family,
        "strength": "strength_db=9",
        "baseline_controller": "olla",
        "traffic_profile": "embb_high_rate",
    }


def _key(stratum: dict[str, str]) -> str:
    return "|".join(f"{ax}={stratum[ax]}" for ax in _AXES)


def _write_source(path: Path) -> None:
    seeds = [0, 1, 2]
    # PPO-dominant cell (awgn-like): PPO better on all three axes than guard.
    ppo_win = _stratum("awgn", "oscillatory")
    # hard-guard-dominant cell (fading-like): PPO collapses on BLER/p99.
    guard_win = _stratum("cdl_a", "targeted_tail")
    # passthrough cell: PPO leg equals nominal leg exactly.
    passthrough = _stratum("tdl_d", "cqi_sinr_bias")
    cells = {
        _key(ppo_win): _cell(
            ppo_win,
            {
                "nominal_no_defense": _controller(
                    bler=0.15, p99=0.21, good=[0.30, 0.30, 0.30], waste=[0.25, 0.25, 0.25]
                ),
                "hard_guard": _controller(
                    bler=0.10, p99=0.10, good=[0.22, 0.22, 0.22], waste=[0.05, 0.05, 0.05]
                ),
                "full_ppo_zt_la": _controller(
                    bler=0.02, p99=0.02, good=[0.40, 0.40, 0.40], waste=[0.10, 0.10, 0.10]
                ),
            },
            seeds,
        ),
        _key(guard_win): _cell(
            guard_win,
            {
                "nominal_no_defense": _controller(
                    bler=0.18, p99=0.22, good=[0.20, 0.20, 0.20], waste=[0.30, 0.30, 0.30]
                ),
                "hard_guard": _controller(
                    bler=0.00, p99=0.00, good=[0.23, 0.23, 0.23], waste=[0.05, 0.05, 0.05]
                ),
                "full_ppo_zt_la": _controller(
                    bler=0.78, p99=0.80, good=[0.06, 0.06, 0.06], waste=[0.50, 0.50, 0.50]
                ),
            },
            seeds,
        ),
        _key(passthrough): _cell(
            passthrough,
            {
                "nominal_no_defense": _controller(
                    bler=0.15, p99=0.21, good=[0.27, 0.27, 0.27], waste=[0.30, 0.30, 0.30]
                ),
                "hard_guard": _controller(
                    bler=0.00, p99=0.00, good=[0.22, 0.22, 0.22], waste=[0.05, 0.05, 0.05]
                ),
                "full_ppo_zt_la": _controller(
                    bler=0.15, p99=0.21, good=[0.27, 0.27, 0.27], waste=[0.30, 0.30, 0.30]
                ),
            },
            seeds,
        ),
    }
    payload = {
        "cells": cells,
        "meta": {
            "phase": 8,
            "sprint": "8.1",
            "stratify_by": list(_AXES),
            "controllers": ["nominal_no_defense", "hard_guard", "full_ppo_zt_la"],
            "oracle_mediated": True,
            "theta_trust": 0.47,
            "tau": 0.1,
        },
    }
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Import discipline
# ---------------------------------------------------------------------------


def test_driver_is_numpy_only_at_load() -> None:
    before = set(sys.modules)
    _load_driver()
    newly = set(sys.modules) - before
    for heavy in ("torch", "gymnasium", "sionna"):
        assert not any(m == heavy or m.startswith(heavy + ".") for m in newly)


# ---------------------------------------------------------------------------
# End-to-end main()
# ---------------------------------------------------------------------------


def test_main_emits_metrics_and_summary(tmp_path: Path) -> None:
    src = tmp_path / "resilient_la_metrics.json"
    _write_source(src)
    out = tmp_path / "rq4"
    rc = _DRIVER.main(["--source", str(src), "--output", str(out)])
    assert rc == 0

    metrics = json.loads((out / "defended_rue_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))

    assert summary["task"] == "defended_rue_eval"
    assert summary["sprint"] == "8.2"
    assert summary["n_cells"] == 3
    assert summary["oracle_mediated"] is True

    assert metrics["meta"]["oracle_mediated"] is True
    assert "scope_note" in metrics["meta"]
    ls = metrics["ladder_summary"]
    assert ls["n_cells"] == 3
    assert ls["verdict_counts"]["ppo_dominant"] == 1
    assert ls["verdict_counts"]["hard_guard_dominant"] == 1
    assert ls["verdict_counts"]["tie"] == 1
    assert ls["n_def_g2_passthrough"] == 1


def test_main_contrast_signs_and_verdicts(tmp_path: Path) -> None:
    src = tmp_path / "resilient_la_metrics.json"
    _write_source(src)
    out = tmp_path / "rq4"
    _DRIVER.main(["--source", str(src), "--output", str(out)])
    metrics = json.loads((out / "defended_rue_metrics.json").read_text(encoding="utf-8"))
    cells = metrics["cells"]

    ppo_cell = cells[_key(_stratum("awgn", "oscillatory"))]
    assert ppo_cell["ladder_verdict"]["verdict"] == "ppo_dominant"
    assert ppo_cell["ladder_verdict"]["ladder_choice"] == "full_ppo_zt_la"
    # PPO recovered goodput (0.40 - 0.30 = 0.10) and cut waste (0.25 - 0.10 = 0.15).
    ppo_ct = ppo_cell["contrasts"]["full_ppo_zt_la"]
    assert ppo_ct["delta_rue_good_vs_nominal"]["mean"] == pytest.approx(0.10)
    assert ppo_ct["rue_waste_reduction"]["mean"] == pytest.approx(0.15)

    guard_cell = cells[_key(_stratum("cdl_a", "targeted_tail"))]
    assert guard_cell["ladder_verdict"]["verdict"] == "hard_guard_dominant"
    assert guard_cell["ladder_verdict"]["ladder_choice"] == "hard_guard"
    # The PPO leg is net-harmful here: negative goodput recovery vs nominal.
    assert guard_cell["contrasts"]["full_ppo_zt_la"]["delta_rue_good_vs_nominal"]["mean"] < 0.0

    pass_cell = cells[_key(_stratum("tdl_d", "cqi_sinr_bias"))]
    assert pass_cell["ladder_verdict"]["def_g2_passthrough"] is True
    assert pass_cell["contrasts"]["full_ppo_zt_la"]["delta_rue_good_vs_nominal"]["mean"] == (
        pytest.approx(0.0)
    )


def test_main_byte_identical_rerun(tmp_path: Path) -> None:
    src = tmp_path / "resilient_la_metrics.json"
    _write_source(src)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    _DRIVER.main(["--source", str(src), "--output", str(out_a)])
    _DRIVER.main(["--source", str(src), "--output", str(out_b)])
    a = (out_a / "defended_rue_metrics.json").read_bytes()
    b = (out_b / "defended_rue_metrics.json").read_bytes()
    assert a == b


def test_main_dry_run_writes_only_summary(tmp_path: Path) -> None:
    src = tmp_path / "resilient_la_metrics.json"
    _write_source(src)
    out = tmp_path / "rq4"
    rc = _DRIVER.main(["--source", str(src), "--output", str(out), "--dry-run"])
    assert rc == 0
    assert (out / "emit_summary.json").is_file()
    assert not (out / "defended_rue_metrics.json").exists()
    summary = json.loads((out / "emit_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["n_cells"] == 3


def test_main_dominance_tol_flips_marginal_cell(tmp_path: Path) -> None:
    # A source whose PPO leg beats the guard on goodput but trails by a sub-0.02
    # p99 edge: a tie under strict tol, ppo_dominant once tol covers the edge.
    seeds = [0, 1, 2]
    st = _stratum("awgn", "cqi_sinr_bias")
    cells = {
        _key(st): _cell(
            st,
            {
                "nominal_no_defense": _controller(
                    bler=0.15, p99=0.21, good=[0.34, 0.34, 0.34], waste=[0.25, 0.25, 0.25]
                ),
                "hard_guard": _controller(
                    bler=0.00, p99=0.00, good=[0.22, 0.22, 0.22], waste=[0.05, 0.05, 0.05]
                ),
                "full_ppo_zt_la": _controller(
                    bler=0.008, p99=0.016, good=[0.42, 0.42, 0.42], waste=[0.10, 0.10, 0.10]
                ),
            },
            seeds,
        )
    }
    src = tmp_path / "resilient_la_metrics.json"
    src.write_text(
        json.dumps(
            {"cells": cells, "meta": {"sprint": "8.1", "stratify_by": list(_AXES)}},
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out_strict = tmp_path / "strict"
    out_tol = tmp_path / "tol"
    _DRIVER.main(["--source", str(src), "--output", str(out_strict), "--dominance-tol", "0.0"])
    _DRIVER.main(["--source", str(src), "--output", str(out_tol), "--dominance-tol", "0.02"])
    strict = json.loads((out_strict / "defended_rue_metrics.json").read_text(encoding="utf-8"))
    tol = json.loads((out_tol / "defended_rue_metrics.json").read_text(encoding="utf-8"))
    assert strict["cells"][_key(st)]["ladder_verdict"]["verdict"] == "tie"
    assert tol["cells"][_key(st)]["ladder_verdict"]["verdict"] == "ppo_dominant"


def test_main_rejects_lfs_pointer_source(tmp_path: Path) -> None:
    src = tmp_path / "resilient_la_metrics.json"
    src.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 9\n", encoding="utf-8"
    )
    with pytest.raises(_DRIVER.DriverError, match="Git-LFS pointer"):
        _DRIVER.main(["--source", str(src), "--output", str(tmp_path / "o")])


def test_cli_subprocess_smoke(tmp_path: Path) -> None:
    # The script is runnable as a process (argparse + sys.path bootstrap intact).
    src = tmp_path / "resilient_la_metrics.json"
    _write_source(src)
    out = tmp_path / "rq4"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "07_eval_rue.py"),
            "--source",
            str(src),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "defended_rue_metrics.json").is_file()
