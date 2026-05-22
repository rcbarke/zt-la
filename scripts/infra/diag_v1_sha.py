#!/usr/bin/env python3
"""Phase ASR Analysis -- v1 release SHA reconciliation diagnostic.

Run from the repo root:
    python scripts/diag_v1_sha.py

Reports:
  1. The on-disk manifest.json's recorded manifest_sha256 (the "in-manifest
     stamp") and the recomputed un-stamped digest (the value
     freeze_v1_release.py would write today). They should agree; if they
     don't, the manifest was edited after freeze and must be re-frozen.
  2. Every release archive in dataset/wheatley_csi/manifests/v1/release/
     with the SHA it records, the short SHA encoded in its filename, and
     whether it agrees with the on-disk manifest.
  3. A reconciled verdict naming the value the release archive and
     paper text should converge on.

Sprint 11 cleanup
-----------------
The pre-Sprint-11 helper also pinned the dataset SHA into
``tests/integration/v1_release_anchor.json``. That indirection has
been removed; the live manifest is now the single source of truth
and the test harness globs the release directory to discover the
current archive. The ANCHOR-file section of this report is preserved
only as a backwards-compat probe -- if the anchor file is present in
your tree, this diagnostic still reports its contents; if it is
absent (the post-Sprint-11 normal), the section is silently skipped.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


# Walk up from this file to find the repo root (works whether run as
# scripts/diag_v1_sha.py or via python -c '...').
def _find_repo_root() -> Path:
    here = Path(__file__).resolve() if "__file__" in globals() else Path.cwd()
    for p in [here, *here.parents]:
        if (p / "dataset" / "wheatley_csi" / "manifests" / "v1").is_dir():
            return p
    return Path.cwd()


REPO_ROOT = _find_repo_root()
MANIFEST_DIR = REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1"
MANIFEST = MANIFEST_DIR / "manifest.json"
RELEASE_DIR = MANIFEST_DIR / "release"
ANCHOR = REPO_ROOT / "tests" / "integration" / "v1_release_anchor.json"

FREEZE_KEYS = ("frozen", "frozen_at", "manifest_sha256")


def hash_unstamped(manifest_dict: dict) -> str:
    """Strip the three freeze-stamping keys, re-serialize with the
    canonical JSON formatting, then SHA-256. Mirrors the un-stamped
    digest freeze_v1_release.py computes BEFORE stamping the manifest.
    """
    stripped = {k: v for k, v in manifest_dict.items() if k not in FREEZE_KEYS}
    raw = json.dumps(stripped, sort_keys=True, indent=2) + "\n"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def main() -> int:
    print("=" * 72)
    print("Phase ASR Analysis -- v1 release SHA reconciliation")
    print(f"repo root: {REPO_ROOT}")
    print("=" * 72)

    # [1] On-disk manifest.json
    print(f"\n[1] On-disk manifest at {MANIFEST}")
    if not MANIFEST.is_file():
        print(f"    MISSING -- {MANIFEST} does not exist")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    in_manifest_sha = manifest.get("manifest_sha256")
    recomputed = hash_unstamped(manifest)
    internally_consistent = in_manifest_sha == recomputed
    print(f"    in-manifest    manifest_sha256 : {in_manifest_sha}")
    print(f"    recomputed     un-stamped sha  : {recomputed}")
    print(f"    internally consistent          : {internally_consistent}")
    print(f"    frozen flag                    : {manifest.get('frozen')!r}")
    print(f"    frozen_at                      : {manifest.get('frozen_at')!r}")
    print(f"    schema_version                 : {manifest.get('schema_version')!r}")
    print(f"    n_scenarios                    : {manifest.get('n_scenarios')!r}")
    if in_manifest_sha:
        print(f"    short sha (first 12)           : {in_manifest_sha[:12]}")

    # [2] Release archives
    print(f"\n[2] Release archives in {RELEASE_DIR}")
    if not RELEASE_DIR.is_dir():
        print("    MISSING -- release dir does not exist")
        archives: list[Path] = []
    else:
        archives = sorted(RELEASE_DIR.glob("wheatley_csi_v1__*.json"))
        if not archives:
            print("    NONE FOUND")
    for arc in archives:
        arc_doc = json.loads(arc.read_text(encoding="utf-8"))
        arc_sha = arc_doc.get("manifest_sha256")
        arc_short_from_name = arc.stem.split("__")[-1]
        arc_short_from_sha = (arc_sha or "")[:12]
        matches_on_disk = arc_sha == in_manifest_sha
        print(f"    {arc.name}")
        print(f"        recorded manifest_sha256        : {arc_sha}")
        print(f"        filename-encoded short          : {arc_short_from_name}")
        print(f"        first 12 of recorded            : {arc_short_from_sha}")
        print(f"        agrees with on-disk manifest    : {matches_on_disk}")

    # [3] Anchor file (Sprint 11 cleanup: optional backwards-compat probe).
    if ANCHOR.is_file():
        print(f"\n[3] Anchor file at {ANCHOR}")
        anchor_doc = json.loads(ANCHOR.read_text(encoding="utf-8"))
        anchor_short = anchor_doc.get("current_release_short_sha")
        print(f"    current_release_short_sha      : {anchor_short!r}")
        if anchor_short:
            arc_path = RELEASE_DIR / f"wheatley_csi_v1__{anchor_short}.json"
            if arc_path.is_file():
                arc_doc = json.loads(arc_path.read_text(encoding="utf-8"))
                arc_sha = arc_doc.get("manifest_sha256")
                print(f"    archive at anchor short SHA exists; recorded SHA: {arc_sha}")
                print(f"    agrees with on-disk manifest   : {arc_sha == in_manifest_sha}")
            else:
                print(f"    archive at anchor short SHA does NOT exist: {arc_path.name}")

    # [4] Verdict
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    if not internally_consistent:
        print("  PROBLEM: on-disk manifest's internal SHA stamp does not")
        print("  match the recomputed un-stamped digest. The manifest was")
        print("  edited after the last freeze. Re-run:")
        print("    bash scripts/infra/validate_v1.sh --mode close-phase  # or equivalent")
        print("  to re-freeze before the anchor can be rotated.")
        return 2

    current_short = in_manifest_sha[:12]
    print(f"  Current v1 un-stamped SHA          : {in_manifest_sha}")
    print(f"  Current v1 short SHA               : {current_short}")
    print()
    print("  To converge, two surfaces must reference the value above:")
    print()
    print("  (a) dataset/wheatley_csi/manifests/v1/release/")
    expected_archive = f"wheatley_csi_v1__{current_short}.json"
    archive_paths = [a.name for a in archives]
    if expected_archive in archive_paths:
        print(f"      a release archive named {expected_archive} EXISTS.")
    else:
        print(f"      a release archive named {expected_archive} is MISSING --")
        print("      run scripts/infra/freeze_v1_release.py to create it.")
    print()
    print("  (b) Paper Section II / Implementation Status / Section X")
    print(f"      'frozen at short SHA {current_short}'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
