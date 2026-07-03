"""Sprint 6.3 -- diagnose the harq_tamper authority-gating label gap.

Run locally against the frozen Wheatley-CSI v1.2 release (the LFS archive
is not in the repo). Confirms, per harq_tamper shard:

* ``is_attacked`` is all-False (the operator is a CSI-side no-op, so the
  injector's report-perturbation flag never fires);
* the per-slot ``harq_tampered`` column exists and its firing density is
  consistent with the shard's ``p_flip`` (binomial expectation over the
  HARQ-bearing slots);
* the Sprint-6.3 label union (``is_attacked OR harq_tampered``) produces
  the positive counts the RQ2-G1b gate requires.

Also reports, for every other attack family, the fraction of shards whose
labels would change under the union (expected: zero -- ``harq_tampered``
fires only under harq_tamper and composite chains that include it).

Usage
-----
    python scripts/infra/diagnose_harq_labels.py \
        --manifest dataset/wheatley_csi/manifests/v1/manifest.json \
        [--limit-per-family 25] [--output results/logs/harq_label_diagnosis.json]

Exit codes: 0 = column present and densities coherent; 1 = the
``harq_tampered`` column is missing or incoherent (the label fix cannot
land without a dataset-side remediation); 2 = inputs unresolved.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.splits import attack_family

from attacks.impact.replay import FrozenReleaseError, load_frozen_release
from harness.schema import load_trace_hdf5


def _scenario_tuple(entry: dict[str, Any]) -> dict[str, Any]:
    tup = entry.get("scenario_tuple", {})
    return tup if isinstance(tup, dict) else {}


def _shard_labels(shard_path: Path) -> dict[str, np.ndarray]:
    records, _metadata = load_trace_hdf5(shard_path)
    is_attacked = np.asarray([bool(r.is_attacked) for r in records], dtype=bool)
    harq_tampered = np.asarray(
        [bool(getattr(r, "harq_tampered", False)) for r in records], dtype=bool
    )
    return {"is_attacked": is_attacked, "harq_tampered": harq_tampered}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--limit-per-family",
        type=int,
        default=25,
        help="Max shards sampled per attack family (deterministic head).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "results" / "logs" / "harq_label_diagnosis.json",
    )
    args = parser.parse_args(argv)

    try:
        release = load_frozen_release(args.manifest)
    except FrozenReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    per_family: dict[str, list[dict[str, Any]]] = {}
    for entry in release.manifest["scenarios"]:
        if entry.get("error") is not None:
            continue
        tup = _scenario_tuple(entry)
        attack = str(tup.get("attack", ""))
        if not attack:
            continue
        fam = attack_family(attack)
        bucket = per_family.setdefault(fam, [])
        if len(bucket) >= args.limit_per_family:
            continue
        bucket.append(entry)

    report: dict[str, Any] = {"task": "harq_label_diagnosis", "families": {}}
    column_missing = 0
    incoherent = 0

    for fam in sorted(per_family):
        rows: list[dict[str, Any]] = []
        for entry in per_family[fam]:
            tup = _scenario_tuple(entry)
            shard_path = release.resolve_shard_path(entry)
            try:
                cols = _shard_labels(shard_path)
            except (OSError, KeyError, AttributeError) as exc:
                rows.append({"scenario": entry.get("scenario_id"), "error": str(exc)})
                column_missing += 1
                continue
            is_attacked = cols["is_attacked"]
            harq = cols["harq_tampered"]
            union = is_attacked | harq
            row: dict[str, Any] = {
                "scenario": entry.get("scenario_id"),
                "attack": tup.get("attack"),
                "strength": tup.get("strength"),
                "n_slots": int(is_attacked.size),
                "n_is_attacked": int(is_attacked.sum()),
                "n_harq_tampered": int(harq.sum()),
                "n_union_positive": int(union.sum()),
            }
            if fam == "harq_tamper":
                p_flip = tup.get("strength")
                try:
                    p = float(str(p_flip).rpartition("=")[-1] if "=" in str(p_flip) else p_flip)
                except (TypeError, ValueError):
                    p = None
                row["p_flip"] = p
                if p is not None and p > 0.0:
                    density = harq.sum() / max(is_attacked.size, 1)
                    row["harq_tampered_density"] = round(float(density), 6)
                    # HARQ fires only on HARQ-bearing slots; allow a wide
                    # binomial band around p over all slots.
                    coherent = 0.0 < density <= p * 1.5 + 0.05
                    row["density_coherent_with_p_flip"] = bool(coherent)
                    if not coherent:
                        incoherent += 1
                if int(is_attacked.sum()) != 0:
                    row["note"] = "unexpected: is_attacked fired on a harq_tamper leg"
            rows.append(row)
        report["families"][fam] = rows

    harq_rows = report["families"].get("harq_tamper", [])
    n_gain = sum(
        1
        for r in harq_rows
        if isinstance(r.get("n_union_positive"), int)
        and r["n_union_positive"] > r.get("n_is_attacked", 0)
    )
    report["summary"] = {
        "harq_shards_sampled": len(harq_rows),
        "harq_shards_gaining_positives_under_union": n_gain,
        "shards_missing_column_or_unreadable": column_missing,
        "harq_shards_density_incoherent": incoherent,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"full diagnosis -> {args.output}")

    if column_missing or incoherent:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
