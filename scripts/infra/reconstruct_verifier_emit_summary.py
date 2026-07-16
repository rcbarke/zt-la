#!/usr/bin/env python3
"""Reconstruct results/checkpoints/verifier/emit_summary.json from sidecars.

Sprint R3.3 incident recovery: scripts/03_train_verifier.py writes ONE
emit_summary.json at the checkpoint root per invocation, so the sibling
harq_hist{5,10,20} training runs (and the full_fusion retrain after the
checkpoint-stem collision) each overwrote the previous summary. Nothing
load-bearing was lost -- every field a ``trained[]`` entry carries lives in
the per-checkpoint sidecars, which are intact and current:

  * ``<stem>.provenance.json``  -- name, ablation, config_hash, best_epoch,
    best_metric, oracle_mediated, history (n_epochs_run), dataset_short_sha,
    git_commit (Sprint 5.3 byte-stable provenance anchor)
  * ``<stem>.calibration.json`` -- frozen theta_trust and the calibration
    operating point's false_accept_rate / false_reject_rate (Sprint 5.4)

This script rebuilds a single summary covering EVERY detector on disk
(main six-ablation grid plus the R1.4 hist siblings), entry-for-entry in the
same shape 03 emits, and stamps it ``"reconstructed": true``. Fields that
exist only at dispatch time (the --config path, --ablation arg, --seeds arg,
split provenance, wall clock) are unrecoverable across multiple invocations
and are recorded as such rather than guessed.

Byte-stable: sorted keys, indent 2, trailing newline, no timestamps -- two
runs against the same checkpoint tree produce identical bytes.

Usage:
  python3 scripts/infra/reconstruct_verifier_emit_summary.py            # write
  python3 scripts/infra/reconstruct_verifier_emit_summary.py --dry-run  # print
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CHECKPOINT_ROOT = _REPO_ROOT / "results" / "checkpoints" / "verifier"


class ReconstructError(RuntimeError):
    """Fail-loud sidecar inconsistency."""


def _parse_stem(stem: str) -> tuple[str, str, int]:
    """Split ``<name>__<ablation>__seed<k>`` (name/ablation carry single _)."""
    tokens = stem.split("__")
    if len(tokens) < 3 or not tokens[-1].startswith("seed"):
        raise ReconstructError(f"unparseable checkpoint stem: {stem!r}")
    try:
        seed = int(tokens[-1][len("seed") :])
    except ValueError as exc:
        raise ReconstructError(f"unparseable seed in stem: {stem!r}") from exc
    ablation = tokens[-2]
    name = "__".join(tokens[:-2])
    if not name or not ablation:
        raise ReconstructError(f"empty name/ablation in stem: {stem!r}")
    return name, ablation, seed


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReconstructError(f"unreadable sidecar {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReconstructError(f"sidecar {path} is not a JSON object")
    return payload


def _entry_from_sidecars(prov_path: Path) -> dict[str, Any]:
    stem = prov_path.name[: -len(".provenance.json")]
    name, ablation, seed = _parse_stem(stem)
    prov = _read_json(prov_path)

    # Fail-loud cross-checks: the stem is the filesystem contract, the
    # provenance payload is the training-time record; they must agree.
    for key, expect in (("name", name), ("ablation", ablation)):
        got = prov.get(key)
        if got != expect:
            raise ReconstructError(f"{prov_path.name}: provenance {key}={got!r} != stem {expect!r}")

    checkpoint_path = prov_path.with_name(stem + ".pt")
    calibration_path = prov_path.with_name(stem + ".calibration.json")
    if not checkpoint_path.is_file():
        raise ReconstructError(f"{stem}: provenance present but checkpoint missing")
    if not calibration_path.is_file():
        raise ReconstructError(
            f"{stem}: calibration sidecar missing; checkpoint is not Phase-6-usable"
        )
    cal = _read_json(calibration_path)
    op = cal.get("operating_point")
    if not isinstance(op, dict):
        raise ReconstructError(f"{calibration_path.name}: no operating_point block")

    history = prov.get("history")
    n_epochs_run = len(history) if isinstance(history, list) else prov.get("n_epochs_run")

    # Mirror scripts/03_train_verifier.py trained[] entry field-for-field:
    # the ten training fields plus the five _freeze_operating_point fields.
    return {
        "ablation": ablation,
        "name": name,
        "seed": seed,
        "config_hash": prov.get("config_hash"),
        "best_epoch": prov.get("best_epoch"),
        "best_metric": prov.get("best_metric"),
        "oracle_mediated": cal.get("oracle_mediated", prov.get("oracle_mediated")),
        "n_epochs_run": n_epochs_run,
        "checkpoint_path": str(checkpoint_path),
        "provenance_path": str(prov_path),
        "calibration_path": str(calibration_path),
        "theta_trust": cal.get("theta_trust"),
        "false_accept_rate": op.get("false_accept_rate"),
        "false_reject_rate": op.get("false_reject_rate"),
        # reconstruction-only provenance (not in 03's live entries):
        "dataset_short_sha": prov.get("dataset_short_sha"),
        "git_commit": prov.get("git_commit"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=_DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default <checkpoint-root>/emit_summary.json).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print, do not write.")
    args = parser.parse_args()

    root = args.checkpoint_root
    if not root.is_dir():
        print(f"error: checkpoint root not found: {root}", file=sys.stderr)
        return 2

    prov_paths = sorted(root.glob("*/*.provenance.json"))
    if not prov_paths:
        print(f"error: no *.provenance.json sidecars under {root}", file=sys.stderr)
        return 2

    try:
        trained = [_entry_from_sidecars(p) for p in prov_paths]
    except ReconstructError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    trained.sort(key=lambda e: (e["name"], e["ablation"], e["seed"]))

    shas = sorted({e["dataset_short_sha"] for e in trained})
    commits = sorted({e["git_commit"] for e in trained})
    if len(shas) != 1:
        print(
            f"error: mixed dataset_short_sha across sidecars: {shas}; refusing to "
            "aggregate detectors trained against different releases.",
            file=sys.stderr,
        )
        return 1

    seeds_per_name: dict[str, int] = {}
    for e in trained:
        seeds_per_name[e["name"]] = seeds_per_name.get(e["name"], 0) + 1

    summary: dict[str, Any] = {
        "phase": 5,
        "sprint": "5.3",
        "task": "verifier_training",
        "reconstructed": True,
        "reconstructed_from": "provenance+calibration sidecars (Sprint R3.3 recovery)",
        "git_commit": commits[0] if len(commits) == 1 else None,
        "git_commits_present": commits,
        "dataset_short_sha": shas[0],
        "data_path": "hdf5",
        "config": None,
        "ablation_arg": None,
        "seeds": None,
        "seeds_per_name": seeds_per_name,
        "dry_run": False,
        "split": None,
        "trained": trained,
        "wall_clock_s": None,
        "unrecoverable_dispatch_fields": [
            "config",
            "ablation_arg",
            "seeds",
            "split",
            "wall_clock_s",
        ],
        "n_detectors": len(trained),
    }

    text = json.dumps(summary, sort_keys=True, indent=2) + "\n"
    out = args.output if args.output is not None else root / "emit_summary.json"
    if args.dry_run:
        sys.stdout.write(text)
        print(f"[reconstruct] DRY RUN: {len(trained)} detector(s); would write {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        f"[reconstruct] {len(trained)} detector(s) across {len(seeds_per_name)} "
        f"config name(s) -> {out}"
    )
    for name in sorted(seeds_per_name):
        print(f"  {name}: {seeds_per_name[name]} seed(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
