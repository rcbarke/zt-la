"""Phase 5 Sprint 5.3 -- data_samples verifier-feature preview inspector.

A hardcoded, zero-required-argument local pre-processing script (the
``scripts/infra/`` convention: one-shot, no CLI flag surface beyond a couple
of optional path overrides). Run it on your machine, where the real
``data_samples/*.json`` vignettes are materialized (the repo carries only
LFS pointers), to confirm the Sprint 5.3 loader -> feature -> bundle path
end-to-end against real data before touching the 28,695-scenario HDF5
archive.

What it does
------------
1. Walks every materialized ``data_samples/*.json`` vignette preview.
2. Runs each through ``dataset.wheatley_csi.loaders.load_sample_from_vignette``
   (which reuses the single ``verifier.features.build_verifier_features``
   front end -- the same code the trainer uses).
3. Stacks them into a ``FeatureBundle`` and prints a per-vignette table
   (n_slots, inferred attack operator, is_attacked, oracle_mediated,
   degraded features) plus the bundle-level provenance (positive rate,
   feature width, any_oracle_mediated).
4. Writes a byte-stable ``data_samples/verifier_preview_report.json`` (or a
   caller-supplied path) so the report can be diffed across runs.

It never reads HDF5, never needs torch, and never mutates the dataset. LFS
pointer stubs are reported and skipped with a clear remediation hint rather
than crashing the walk, so a partially-pulled ``data_samples/`` still yields
a report for whatever is materialized.

Usage
-----

.. code-block:: bash

    # from the repo root, with data_samples/ pulled via git lfs:
    python scripts/infra/inspect_data_samples_features.py

    # or point at an explicit directory / output path:
    python scripts/infra/inspect_data_samples_features.py \\
        --vignette-dir data_samples \\
        --output results/rq2/verifier_preview_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# -- repo root + src/ on path so we can import both the src packages -------
# -- (verifier.*) and the repo-root dataset package (dataset.wheatley_csi). --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.loaders import (
    LoaderError,
    ScenarioSample,
    build_bundle,
    load_sample_from_vignette,
)

from harness.schema import ATTACK_LABEL_REGISTRY

_ATTACK_TO_LABEL_ID: dict[str, int] = {name: idx for idx, name in ATTACK_LABEL_REGISTRY.items()}

#: The report this script writes. Excluded from the vignette glob so a
#: second run does not ingest its own output (which carries no
#: ``verifier_features`` block and would crash the feature builder).
_REPORT_FILENAME = "verifier_preview_report.json"


def _infer_attack_from_stem(stem: str) -> str:
    """Longest registry-operator prefix of ``stem``; ``"null"`` if none.

    Mirrors ``scripts/03_train_verifier.py::_infer_attack_from_stem``; used as
    the fallback when a vignette carries no ``metadata.vignette_spec.attack``.
    """
    candidates = sorted(
        (name for name in _ATTACK_TO_LABEL_ID if name != "null" and stem.startswith(name)),
        key=len,
        reverse=True,
    )
    return candidates[0] if candidates else "null"


def _resolve_attack(record: dict[str, Any], stem: str) -> str:
    """Resolve the attack operator for a vignette record.

    Prefers the ground truth the real vignette carries
    (``metadata.vignette_spec.attack``); falls back to the filename-stem
    prefix for previews that predate the metadata block. An operator not in
    the registry (or absent) resolves to the stem inference.
    """
    meta = record.get("metadata")
    if isinstance(meta, dict):
        spec = meta.get("vignette_spec")
        if isinstance(spec, dict):
            attack = spec.get("attack")
            if isinstance(attack, str) and attack in _ATTACK_TO_LABEL_ID:
                return attack
    return _infer_attack_from_stem(stem)


def _is_vignette_record(record: Any) -> bool:
    """True iff ``record`` looks like a vignette (carries a features block).

    Guards against ingesting non-vignette JSON that happens to sit in the
    directory (most importantly this script's own report file), which has no
    ``verifier_features`` block and would otherwise crash the feature builder.
    """
    return isinstance(record, dict) and (
        isinstance(record.get("verifier_features"), dict)
        or "sinr_reconstructed_db_attacked" in record
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect data_samples/*.json verifier-feature previews: load each "
            "through the Sprint 5.3 loader/feature front end, stack into a "
            "FeatureBundle, and emit a byte-stable report. Local pre-processing "
            "step (the repo ships only LFS pointers)."
        )
    )
    parser.add_argument(
        "--vignette-dir",
        type=Path,
        default=_REPO_ROOT / "data_samples",
        help="Directory of data_samples/*.json vignette previews (default data_samples/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Report output path. Defaults to results/rq2/verifier_preview_report.json."),
    )
    parser.add_argument(
        "--window",
        type=int,
        default=10,
        help="Causal feature window (must match the training config; default 10).",
    )
    return parser.parse_args(argv)


def _load_one(path: Path, *, window: int) -> tuple[ScenarioSample | None, dict[str, Any]]:
    """Load one vignette; return (sample_or_None, per_vignette_report_row)."""
    stem = path.stem
    row: dict[str, Any] = {"vignette": stem}

    # Read once so we can (a) skip non-vignette JSON and (b) label from the
    # vignette's own metadata rather than guessing from the filename.
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        row["status"] = "skipped"
        row["reason"] = f"unreadable JSON: {exc}"
        return None, row

    if not _is_vignette_record(record):
        row["status"] = "skipped"
        row["reason"] = "not a vignette (no verifier_features block)"
        return None, row

    attack = _resolve_attack(record, stem)
    is_attacked = 0 if attack == "null" else 1
    label_id = _ATTACK_TO_LABEL_ID.get(attack, 0)
    row["attack"] = attack
    row["is_attacked"] = is_attacked

    try:
        sample = load_sample_from_vignette(
            record,
            scenario_id=stem,
            attack=attack,
            is_attacked=is_attacked,
            attack_label_id=label_id,
            window=window,
        )
    except LoaderError as exc:
        row["status"] = "skipped"
        row["reason"] = str(exc)
        return None, row
    row["status"] = "ok"
    row["n_slots"] = sample.n_slots
    row["oracle_mediated"] = sample.oracle_mediated
    row["degraded_features"] = list(sample.features.degraded_features)
    return sample, row


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    vdir: Path = args.vignette_dir
    if not vdir.is_dir():
        print(f"error: vignette dir not found: {vdir}", file=sys.stderr)
        return 2

    files = sorted(p for p in vdir.glob("*.json") if p.is_file() and p.name != _REPORT_FILENAME)
    if not files:
        print(f"error: no *.json vignettes under {vdir}", file=sys.stderr)
        return 1

    samples: list[ScenarioSample] = []
    rows: list[dict[str, Any]] = []
    for path in files:
        sample, row = _load_one(path, window=args.window)
        rows.append(row)
        if sample is not None:
            samples.append(sample)

    # Per-vignette table to stdout.
    print(f"scanned {len(files)} vignette file(s) under {vdir}")
    for row in rows:
        if row["status"] == "ok":
            print(
                f"  [ok]   {row['vignette']:44s} "
                f"attack={row['attack']:14s} "
                f"is_attacked={row['is_attacked']} "
                f"n_slots={row['n_slots']:4d} "
                f"oracle={row['oracle_mediated']!s:5s} "
                f"degraded={len(row['degraded_features'])}"
            )
        else:
            print(f"  [skip] {row['vignette']:44s} {row['reason']}")

    report: dict[str, Any] = {
        "phase": 5,
        "sprint": "5.3",
        "task": "data_samples_verifier_preview_inspect",
        "vignette_dir": str(vdir),
        "window": args.window,
        "n_files": len(files),
        "n_loaded": len(samples),
        "n_skipped": len(files) - len(samples),
        "vignettes": rows,
    }

    if samples:
        bundle = build_bundle(samples, window=args.window)
        report["bundle"] = bundle.provenance()
        print(
            "\nbundle: "
            f"n_slots={bundle.n_slots} "
            f"n_scenarios={bundle.n_scenarios} "
            f"n_features={bundle.n_features} "
            f"positive_rate={bundle.positive_rate:.4f} "
            f"any_oracle_mediated={bundle.any_oracle_mediated}"
        )
        if bundle.positive_rate in (0.0, 1.0):
            print(
                "  note: all vignettes are one class "
                f"(positive_rate={bundle.positive_rate:.1f}). The nine mechanism "
                "vignettes are all attacked legs; add null/honest previews (or "
                "train on the HDF5 replay path) for a two-class detector."
            )
    else:
        report["bundle"] = None
        print("\nno vignettes loaded (all LFS pointers?). Run 'git lfs pull' first.")

    # Default the report OUTSIDE the scanned dir so a subsequent run never
    # ingests it as a vignette. (The glob + _is_vignette_record guard also
    # protect against a caller who deliberately writes it back into vdir.)
    out_path: Path = (
        args.output
        if args.output is not None
        else (_REPO_ROOT / "results" / "rq2" / _REPORT_FILENAME)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(f"\nreport -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
