"""Phase 3 Sprint 7 -- v1 build preflight workflow.

Runs the final pre-v1 verification chain so the user can build
the full v1 dataset with confidence. The chain:

1. **Smoke regeneration**: re-run
   ``scripts/01_generate_wheatley_csi.py --smoke`` and verify the
   12 provenance.json files are byte-equal against an anchor
   directory of Sprint-5-tagged provenance JSONs (gate (g) of
   ``check_dataset.py``). Captures the live smoke manifest at
   ``dataset/wheatley_csi/manifests/smoke/manifest.json``.
2. **Tier-A dryrun**: re-run
   ``scripts/01_generate_wheatley_csi.py +sweep=dryrun_tier_a
   --n-jobs 1`` to confirm the RT path-solver cache amortizes
   under the v1.yaml-equivalent code path.
3. **Smoke gate sweep**: run ``check_dataset.py`` over the smoke
   manifest with the bit-equality anchor wired in. The smoke
   manifest is a 12-scenario subset of v1, so most Sprint 7
   gates will skip; gate (f) (manifest checksum) and gate (g)
   (bit equality) fire on the smoke regardless of v1's
   eventual cardinality.

Exit codes
----------
* ``0`` -- every step succeeded; the user is cleared to build v1
* ``1`` -- one or more steps failed; v1 build is gated until the
  failure is fixed

The script does not invoke the v1 build itself; that remains a
manual step so the user can pick the right ``--n-jobs`` and
output directory for their machine. The closing log line of a
green preflight prints the exact v1 build command the user
should run next.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class StepResult:
    name: str
    ok: bool
    detail: str = ""
    artifact_path: Path | None = None


def _run(cmd: list[str], *, cwd: Path) -> tuple[int, str, str]:
    """Run a subprocess and capture stdout/stderr. Inherits the
    parent environment intentionally so torch/sionna pick up the
    user's wheatley-csi venv.
    """
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def step_smoke_regen(*, repo_root: Path, generator_script: Path) -> StepResult:
    """Re-run the smoke sweep. Output lands at
    ``dataset/wheatley_csi/manifests/smoke/`` per the smoke YAML's
    ``output_root``.
    """
    cmd = [sys.executable, str(generator_script), "--smoke"]
    rc, out, err = _run(cmd, cwd=repo_root)
    smoke_dir = repo_root / "dataset" / "wheatley_csi" / "manifests" / "smoke"
    manifest_path = smoke_dir / "manifest.json"
    ok = rc == 0 and manifest_path.is_file()
    detail = f"returncode={rc}"
    if not ok:
        tail = (out + err).splitlines()[-30:]
        detail += "\n" + "\n".join(tail)
    return StepResult(
        name="smoke_regen",
        ok=ok,
        detail=detail,
        artifact_path=manifest_path if ok else None,
    )


def step_tier_a_dryrun(*, repo_root: Path, generator_script: Path, output_root: Path) -> StepResult:
    """Re-run the Tier-A dryrun under --n-jobs 1 (deterministic RT
    cache hit-rate) to confirm the v1 code path's RT scenes are
    wired correctly.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(generator_script),
        "+sweep=dryrun_tier_a",
        "--output-root",
        str(output_root),
        "--n-jobs",
        "1",
    ]
    rc, out, err = _run(cmd, cwd=repo_root)
    manifest_path = output_root / "manifest.json"
    ok = rc == 0 and manifest_path.is_file()
    detail = f"returncode={rc}"
    if not ok:
        tail = (out + err).splitlines()[-30:]
        detail += "\n" + "\n".join(tail)
    return StepResult(
        name="tier_a_dryrun",
        ok=ok,
        detail=detail,
        artifact_path=manifest_path if ok else None,
    )


def step_multiue_dryrun(
    *,
    repo_root: Path,
    generator_script: Path,
    output_root: Path,
) -> StepResult:
    """Sprint 8: 2-scenario multi-UE dryrun.

    Runs ``configs/sweep/dryrun_multiue.yaml`` -- a 1 channel x 1
    attack x 1 baseline x 2 allocator x 1 traffic x 1 mobility x
    1 seed = 2 scenarios subset of the multi-UE block in
    ``configs/sweep/v1.yaml``. Confirms:

    * the Sprint 8 multi-UE dispatch path in
      ``scripts/01_generate_wheatley_csi.py::_execute_scenario``
      works end-to-end,
    * per-UE attack / controller / reporter construction does
      not have aliasing bugs,
    * the schema-1.3 ``allocator_id`` column round-trips through
      HDF5 cleanly,
    * the manifest's ``scenario_tuple`` carries ``num_ues=4`` and
      ``allocator in {pf, round_robin}`` so gate (e) can fire
      against the dryrun manifest if invoked.

    Wall-clock budget: ~30 s on the i9-14900K + RTX 4090 reference
    workstation. Negligible relative to the ~7-11 hour v1 budget;
    the dryrun is meant to surface multi-UE bugs that would
    otherwise not show until after several hours of single-UE
    Tier-A and Tier-B work has already burned.
    """
    output_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(generator_script),
        "+sweep=dryrun_multiue",
        "--output-root",
        str(output_root),
        "--n-jobs",
        "1",
    ]
    rc, out, err = _run(cmd, cwd=repo_root)
    manifest_path = output_root / "manifest.json"
    ok = rc == 0 and manifest_path.is_file()
    detail = f"returncode={rc}"
    if not ok:
        tail = (out + err).splitlines()[-30:]
        detail += "\n" + "\n".join(tail)
    return StepResult(
        name="multiue_dryrun",
        ok=ok,
        detail=detail,
        artifact_path=manifest_path if ok else None,
    )


_SMOKE_GATES_BASE = "f"
"""Gates from check_dataset.py that are meaningful on the smoke manifest.

Gate (f) (manifest checksum) is the only one whose contract holds at the
smoke's 12-scenario / 1-seed scale. Gates (a), (c), (d), (e) all need
multi-seed or multi-tier mass that smoke deliberately doesn't produce
(see configs/sweep/smoke.yaml), and gate (b) is exercised separately by
the smoke's own RUE-waste inequality test. Gate (g) (bit equality) joins
this list when the caller supplies --bit-equality-anchor; that's the
``+ ",g"`` branch in step_check_smoke_dataset.

Without this filter, gate (a) fails on a degenerate 1-sample bootstrap
because the smoke produces exactly 1 Tier-B AWGN+OLLA+null shard, well
below the bootstrap CI's statistical floor.
"""


def step_check_smoke_dataset(
    *,
    repo_root: Path,
    smoke_manifest: Path,
    check_script: Path,
    bit_equality_anchor: Path | None,
) -> StepResult:
    """Run check_dataset.py against the smoke manifest. The smoke
    is a 12-scenario subset, so most Sprint 7 gates would either skip
    or fire on insufficient data; we restrict to gate (f) (manifest
    checksum) and optionally (g) (bit equality, when an anchor is
    supplied). See ``_SMOKE_GATES_BASE`` for the rationale.
    """
    gates = _SMOKE_GATES_BASE
    if bit_equality_anchor is not None:
        gates = gates + ",g"
    cmd = [
        sys.executable,
        str(check_script),
        str(smoke_manifest),
        "--gates",
        gates,
    ]
    if bit_equality_anchor is not None:
        cmd.extend(["--bit-equality-anchor", str(bit_equality_anchor)])
    rc, out, err = _run(cmd, cwd=repo_root)
    ok = rc == 0
    tail = (out + err).splitlines()[-40:]
    return StepResult(
        name="check_smoke_dataset",
        ok=ok,
        detail=f"returncode={rc}\n" + "\n".join(tail),
        artifact_path=smoke_manifest.parent / "check_dataset_report.json",
    )


def _print_step(step: StepResult) -> None:
    tag = "OK" if step.ok else "FAIL"
    print(f"[preflight_v1] [{tag}] {step.name}")
    if step.detail:
        for line in step.detail.splitlines():
            print(f"    {line}")
    if step.artifact_path is not None:
        print(f"    artifact: {step.artifact_path}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "v1 build preflight: smoke regen + Tier-A dryrun + "
            "check_dataset on the smoke. Run this before the v1 "
            "sweep; it is the gate the user crosses to start the "
            "long v1 wall-clock."
        )
    )
    parser.add_argument(
        "--bit-equality-anchor",
        type=Path,
        default=None,
        help=(
            "Optional directory of Sprint-5-tagged provenance.json "
            "files. When supplied, gate (g) of check_dataset fires "
            "on the smoke manifest."
        ),
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip step 1 (smoke regeneration). Step 3 will still run if a smoke manifest is on disk.",
    )
    parser.add_argument(
        "--skip-dryrun",
        action="store_true",
        help="Skip step 2 (Tier-A dryrun). Useful if it just ran in CI.",
    )
    parser.add_argument(
        "--skip-multiue-dryrun",
        action="store_true",
        help=(
            "Skip step 2b (Sprint 8 multi-UE dryrun). Useful if "
            "the multi-UE block is not changing in this iteration."
        ),
    )
    parser.add_argument(
        "--dryrun-output-root",
        type=Path,
        default=None,
        help=(
            "Where the Tier-A dryrun should write its 12 shards. "
            "Default: dataset/wheatley_csi/manifests/dryrun_tier_a/."
        ),
    )
    parser.add_argument(
        "--multiue-dryrun-output-root",
        type=Path,
        default=None,
        help=(
            "Where the Sprint 8 multi-UE dryrun should write its 2 "
            "shards. Default: "
            "dataset/wheatley_csi/manifests/dryrun_multiue/."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo_root = _REPO_ROOT
    generator_script = repo_root / "scripts" / "01_generate_wheatley_csi.py"
    check_script = repo_root / "scripts" / "infra" / "check_dataset.py"
    smoke_manifest = (
        repo_root / "dataset" / "wheatley_csi" / "manifests" / "smoke" / "manifest.json"
    )
    dryrun_output_root = args.dryrun_output_root or (
        repo_root / "dataset" / "wheatley_csi" / "manifests" / "dryrun_tier_a"
    )
    multiue_dryrun_output_root = args.multiue_dryrun_output_root or (
        repo_root / "dataset" / "wheatley_csi" / "manifests" / "dryrun_multiue"
    )

    if not generator_script.is_file():
        print(f"[preflight_v1] generator script not found: {generator_script}", file=sys.stderr)
        return 1
    if not check_script.is_file():
        print(f"[preflight_v1] check_dataset script not found: {check_script}", file=sys.stderr)
        return 1
    if shutil.which(sys.executable) is None:  # pragma: no cover -- defensive
        print(f"[preflight_v1] python interpreter not found: {sys.executable}", file=sys.stderr)
        return 1

    steps: list[StepResult] = []

    if not args.skip_smoke:
        steps.append(step_smoke_regen(repo_root=repo_root, generator_script=generator_script))
    else:
        steps.append(
            StepResult(
                name="smoke_regen",
                ok=smoke_manifest.is_file(),
                detail=(
                    "--skip-smoke; using existing smoke manifest"
                    if smoke_manifest.is_file()
                    else "no smoke manifest on disk"
                ),
                artifact_path=smoke_manifest if smoke_manifest.is_file() else None,
            )
        )

    if not args.skip_dryrun:
        steps.append(
            step_tier_a_dryrun(
                repo_root=repo_root,
                generator_script=generator_script,
                output_root=dryrun_output_root,
            )
        )

    if not args.skip_multiue_dryrun:
        steps.append(
            step_multiue_dryrun(
                repo_root=repo_root,
                generator_script=generator_script,
                output_root=multiue_dryrun_output_root,
            )
        )

    if smoke_manifest.is_file():
        steps.append(
            step_check_smoke_dataset(
                repo_root=repo_root,
                smoke_manifest=smoke_manifest,
                check_script=check_script,
                bit_equality_anchor=args.bit_equality_anchor,
            )
        )
    else:
        steps.append(
            StepResult(
                name="check_smoke_dataset",
                ok=False,
                detail="smoke manifest not present; cannot run check_dataset",
            )
        )

    for step in steps:
        _print_step(step)

    if all(s.ok for s in steps):
        v1_build_cmd = (
            "python scripts/01_generate_wheatley_csi.py +sweep=v1\n"
            "python scripts/infra/check_dataset.py "
            "dataset/wheatley_csi/manifests/v1/manifest.json\n"
            "python scripts/infra/freeze_v1_release.py "
            "dataset/wheatley_csi/manifests/v1/manifest.json"
        )
        print("[preflight_v1] preflight green; cleared for v1 build:")
        for line in v1_build_cmd.splitlines():
            print(f"    {line}")
        return 0
    print("[preflight_v1] preflight red; v1 build gated until failures are fixed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
