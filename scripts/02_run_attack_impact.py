"""Phase 4 -- Attack-impact analysis driver.

Replay-only entry point. Loads the frozen Wheatley-CSI v1 release
archive, verifies its integrity end-to-end, and dispatches to the
Phase-4 attack-impact module for the requested gate / metric subset.

Sprint coverage
---------------
This script is the cumulative driver for Sprints 1-7 of Phase 4. The
CLI surface is stable across sprints; each sprint only adds dispatch
arms inside the function body. Sprint 1 lands the smoke path that
re-runs Phase-3 ``check_dataset.gate_a_boccuzzi_rue`` and
``gate_b_directional_signatures`` against the frozen release and
emits the smoke summary.

Sprint-1 acceptance behaviour
-----------------------------
``scripts/02_run_attack_impact.py --manifest <release_or_manifest> --smoke``

* Loads the frozen release archive (or a manifest.json directly)
  via :func:`attacks.impact.replay.load_frozen_release`.
* Runs Phase-3 gate (a) and gate (b) by delegating to
  ``check_dataset`` so the numerical anchors (``rue_sched=0.4091``,
  CI95 ``[0.4056, 0.4130]``, 3-channel directional pass) are bit-equal.
* Writes a ``smoke_summary.json`` to the output directory carrying:
  the loaded release's identity (manifest_sha256, sweep_name,
  git_commit, frozen_at); the gate (a) result with mean / lower /
  upper / per-seed table; the gate (b) result with per-channel CI
  table; and the bootstrap parameters used (``n_resamples=4096`` for
  the smoke path, matching ``check_dataset._BOOTSTRAP_N``).
* Exits 0 iff both gates pass (or self-skip cleanly), 1 if either
  failed, 2 on a release-loader error.

Wall-clock budget: under 60 s on the i9-14900K + RTX 4090 reference
workstation. Phase 4 is CPU-bound; this script does not allocate any
GPU resources.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# -- src/ + scripts/infra on path so we can import attacks.impact and ------
# -- check_dataset without ``pip install -e .``. Mirrors the convention -----
# -- in scripts/infra/check_dataset.py and freeze_v1_release.py. -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


# Sprint-1 smoke path uses the Sprint-7 bootstrap sample count
# (``check_dataset._BOOTSTRAP_N == 4096``) so the gate-(a) and gate-(b)
# numerical anchors are reproduced bit-for-bit. Phase-4 metric tables
# in Sprints 2-5 use the CLI-exposed default of 5000.
_SMOKE_BOOTSTRAP_N: int = 4096
_DEFAULT_BOOTSTRAP_N: int = 5000
_DEFAULT_CI_LEVEL: float = 0.95
_DEFAULT_SEED: int = 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 attack-impact analysis driver. Replays the frozen "
            "Wheatley-CSI v1 release archive and emits per-cell metric "
            "tables, paired-bootstrap CI contrasts, and the paper Fig. 3a "
            "/ 3d inputs. Sprint 1 lands the smoke path that reproduces "
            "Phase-3 gate (a) and gate (b) values from the frozen release."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help=(
            "Path to the frozen release archive "
            "(wheatley_csi_v1__<short-sha>.json) or directly to the "
            "frozen manifest.json. The loader auto-detects which by "
            "inspecting the JSON shape."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output directory for emitted JSON tables. Defaults to "
            "results/rq1/ in the repo root."
        ),
    )
    parser.add_argument(
        "--gates",
        type=str,
        default="",
        help=(
            "Comma-separated subset of Phase-4 gates to run "
            "(g1,g2,g3). Sprint 1 only consumes --smoke; --gates is "
            "carried as a stable CLI surface for Sprint 7."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Smoke mode (Sprint 1): reproduce Phase-3 gate (a) "
            "rue_sched and gate (b) directional CI from the frozen "
            "release and emit a smoke_summary.json. Uses "
            f"n_resamples={_SMOKE_BOOTSTRAP_N} to bit-match Phase-3 "
            "gate values."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=_DEFAULT_SEED,
        help=(
            "Bootstrap seed override. Smoke mode ignores this for the "
            "gate-(a)/gate-(b) reproduction (those use the Sprint-7 "
            "rng_seed=0/1/2 anchors); Sprints 2-5 metric tables honor it."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=_DEFAULT_BOOTSTRAP_N,
        help=(
            f"Bootstrap resample count for Phase-4 metric tables. "
            f"Default {_DEFAULT_BOOTSTRAP_N}. Smoke mode forces "
            f"{_SMOKE_BOOTSTRAP_N} for bit-equality with Phase-3 gates."
        ),
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=_DEFAULT_CI_LEVEL,
        help=f"Percentile CI level. Default {_DEFAULT_CI_LEVEL}.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Smoke dispatch (Sprint 1)
# ---------------------------------------------------------------------------


def _gate_result_to_dict(result: Any) -> dict[str, Any]:
    """Serialize a ``check_dataset.GateResult`` into a JSON-safe dict.

    ``GateResult`` is a frozen dataclass, but its ``details`` dict may
    contain numpy scalars (``float64``) which are not JSON-serializable
    out of the box. We coerce numerics to ``float`` / ``int`` here so
    the smoke summary is portable.
    """
    coerced_details: dict[str, Any] = {}
    for k, v in (result.details or {}).items():
        coerced_details[k] = _jsonify(v)
    return {
        "name": result.name,
        "passed": bool(result.passed),
        "skipped": bool(result.skipped),
        "message": result.message,
        "details": coerced_details,
    }


def _jsonify(v: Any) -> Any:
    """Coerce a value to a JSON-serializable type. Recursively handles
    dicts, lists, and tuples; numpy scalars become Python floats/ints.
    """
    # numpy is not always imported; fall back to duck-typing.
    if hasattr(v, "item") and not isinstance(v, (bytes | str)):
        try:
            return v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, dict):
        return {str(k): _jsonify(x) for k, x in v.items()}
    if isinstance(v, (list | tuple)):
        return [_jsonify(x) for x in v]
    if isinstance(v, (int | float | str | bool)) or v is None:
        return v
    # Last-resort string coercion for unusual types.
    return str(v)


def _run_smoke(release: Any, *, output_dir: Path) -> tuple[bool, dict[str, Any]]:
    """Dispatch to ``check_dataset`` gates against a loaded release.

    Returns ``(all_passed, summary_dict)``. ``all_passed`` is True iff
    both gate (a) and gate (b) reported passed (or skipped cleanly).
    """
    import check_dataset

    manifest = release.manifest
    manifest_dir = release.manifest_dir

    t_start = time.perf_counter()
    gate_a = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=manifest_dir)
    t_gate_a = time.perf_counter() - t_start
    gate_b = check_dataset.gate_b_directional_signatures(manifest, manifest_dir=manifest_dir)
    t_gate_b = time.perf_counter() - t_start - t_gate_a

    summary: dict[str, Any] = {
        "phase": 4,
        "sprint": 1,
        "mode": "smoke",
        "release": {
            "release_path": str(release.release_path),
            "manifest_path": str(release.manifest_path),
            "manifest_sha256": release.manifest_sha256,
            "manifest_short_sha": release.short_sha,
            "sweep_name": release.sweep_name,
            "schema_version": release.schema_version,
            "git_commit": release.git_commit,
            "n_scenarios": release.n_scenarios,
            "frozen_at": release.frozen_at,
        },
        "bootstrap": {
            "n_resamples": _SMOKE_BOOTSTRAP_N,
            "ci_level": _DEFAULT_CI_LEVEL,
        },
        "gates": {
            "a_boccuzzi_rue": _gate_result_to_dict(gate_a),
            "b_directional_signatures": _gate_result_to_dict(gate_b),
        },
        "wall_clock_seconds": {
            "gate_a": float(t_gate_a),
            "gate_b": float(t_gate_b),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "smoke_summary.json"
    out_path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    # Pass condition: both gates either passed or self-skipped (the
    # smoke path against a partial / synthetic manifest can self-skip
    # gate (a) when fewer than ``_GATE_A_MIN_SHARDS`` AWGN+OLLA+null
    # shards are present; that is not a failure).
    a_ok = bool(gate_a.passed) or bool(gate_a.skipped)
    b_ok = bool(gate_b.passed) or bool(gate_b.skipped)
    all_passed = a_ok and b_ok

    print(f"[02_run_attack_impact] release={release.short_sha} sweep={release.sweep_name}")
    print(f"  [{'PASS' if a_ok else 'FAIL'}] gate (a) " f"a_boccuzzi_rue: {gate_a.message}")
    print(
        f"  [{'PASS' if b_ok else 'FAIL'}] gate (b) " f"b_directional_signatures: {gate_b.message}"
    )
    print(f"[02_run_attack_impact] smoke_summary -> {out_path}")
    return all_passed, summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Resolve the output directory. The Sprint-1 default is
    # ``<repo>/results/rq1/`` so artifacts live next to the gate
    # reports the validate_phase4.sh entry point will eventually
    # consume.
    output_dir = (args.output or (_REPO_ROOT / "results" / "rq1")).resolve()

    # Defer the import so that ``--help`` works without h5py / numpy.
    from attacks.impact.replay import (
        FrozenReleaseError,
        FrozenReleaseIntegrityError,
        FrozenReleaseLFSPointerError,
        load_frozen_release,
    )

    try:
        release = load_frozen_release(args.manifest)
    except FrozenReleaseLFSPointerError as exc:
        print(f"[02_run_attack_impact] LFS pointer detected: {exc}", file=sys.stderr)
        return 2
    except FrozenReleaseIntegrityError as exc:
        print(f"[02_run_attack_impact] integrity check failed: {exc}", file=sys.stderr)
        return 2
    except FrozenReleaseError as exc:
        print(f"[02_run_attack_impact] release loader error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"[02_run_attack_impact] {exc}", file=sys.stderr)
        return 2

    if args.smoke:
        all_passed, _ = _run_smoke(release, output_dir=output_dir)
        return 0 if all_passed else 1

    # Sprints 2-7 dispatch arms land here in subsequent commits.
    # For Sprint 1 the only supported execution mode is --smoke; a
    # bare invocation should print a clear message rather than fail
    # silently.
    if args.gates:
        print(
            "[02_run_attack_impact] --gates dispatch is not yet wired in Sprint 1. "
            "Sprint 7 will land the g1/g2/g3 gate runners. For Sprint 1, "
            "use --smoke to reproduce Phase-3 gate (a) and gate (b) values.",
            file=sys.stderr,
        )
        return 2
    print(
        "[02_run_attack_impact] no execution mode selected. Pass --smoke to "
        "run the Sprint-1 gate-reproduction path. --gates g1,g2,g3 dispatch "
        "is reserved for Sprint 7.",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
