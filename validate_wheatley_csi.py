#!/usr/bin/env python3
"""Validate the local Wheatley-CSI v1 inventory from the repository root."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("dataset/wheatley_csi/manifests/v1")
EXPECTED = 28695
REPORT = Path("wheatley_csi_validation.json")
LFS = b"version https://git-lfs.github.com/spec/v1"
HDF5 = b"\x89HDF\r\n\x1a\n"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checksums", action="store_true", help="Verify all shard SHA-256 checksums (slower)"
    )
    args = parser.parse_args()

    if not ROOT.is_dir():
        print(f"ERROR: {ROOT} not found. Run from the repository root.")
        return 2

    h5, provenance, other_json = {}, {}, []
    duplicates, invalid, manifest_errors, checksum_errors = [], [], [], []
    h5_count = json_count = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        name = path.name
        if path.suffix.lower() in {".h5", ".hdf5", ".hd5"}:
            h5_count += 1
            index, sid = h5, path.stem
        elif name.endswith(".provenance.json"):
            json_count += 1
            index, sid = provenance, name[: -len(".provenance.json")]
        elif path.suffix.lower() == ".json":
            json_count += 1
            other_json.append(path)
            continue
        else:
            continue
        if sid in index:
            duplicates.append(f"{index[sid]} | {path}")
        else:
            index[sid] = path

    try:
        manifest = json.loads((ROOT / "manifest.json").read_text())
        entries = manifest["scenarios"]
        counts = Counter(e["scenario_id"] for e in entries)
        expected_ids = set(counts)
        if manifest.get("manifest_format_version") != "v1":
            manifest_errors.append("Unexpected manifest format version")
        if manifest.get("n_scenarios") != EXPECTED or len(entries) != EXPECTED:
            manifest_errors.append("Manifest scenario count differs from 28,695")
        if len(expected_ids) != EXPECTED:
            manifest_errors.append("Manifest unique scenario count differs from 28,695")
        manifest_errors.extend(
            f"Duplicate manifest ID: {sid}" for sid, count in counts.items() if count > 1
        )
        manifest_errors.extend(
            f"Generation error: {e['scenario_id']}" for e in entries if e.get("error") is not None
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        expected_ids, entries = set(), []
        manifest_errors.append(f"Cannot read manifest (possibly Git LFS): {exc}")

    missing_h5 = sorted(expected_ids - h5.keys())
    missing_json = sorted(expected_ids - provenance.keys())
    unexpected_h5 = sorted(h5.keys() - expected_ids) if expected_ids else []
    unexpected_json = sorted(provenance.keys() - expected_ids) if expected_ids else []

    print("Checking file signatures and JSON contents...", flush=True)
    for path in h5.values():
        try:
            with path.open("rb") as f:
                header = f.read(64)
            if header.startswith(LFS):
                raise ValueError("Git LFS pointer")
            if not header.startswith(HDF5):
                raise ValueError("Missing HDF5 signature or empty file")
        except (OSError, ValueError) as exc:
            invalid.append(f"{path}: {exc}")

    for path in list(provenance.values()) + other_json:
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if path.name.endswith(".provenance.json"):
                sid = path.name[: -len(".provenance.json")]
                if not isinstance(data, dict) or data.get("scenario_id") != sid:
                    raise ValueError("Provenance scenario_id mismatch")
        except (OSError, ValueError) as exc:
            invalid.append(f"{path}: {exc}")

    if args.checksums:
        print("Verifying SHA-256 checksums...", flush=True)
        for i, entry in enumerate(entries, 1):
            sid = entry["scenario_id"]
            if sid in h5:
                try:
                    if sha256(h5[sid]) != entry.get("shard_sha256"):
                        checksum_errors.append(sid)
                except OSError:
                    checksum_errors.append(sid)
            if i % 1000 == 0:
                print(f"  {i:,}/{len(entries):,}", flush=True)

    paired = h5.keys() & provenance.keys()
    matched = paired & expected_ids
    issues = {
        "missing_hdf5": missing_h5,
        "missing_provenance": missing_json,
        "unexpected_hdf5": unexpected_h5,
        "unexpected_provenance": unexpected_json,
        "hdf5_without_provenance": sorted(h5.keys() - provenance.keys()),
        "provenance_without_hdf5": sorted(provenance.keys() - h5.keys()),
        "duplicates": duplicates,
        "invalid_files": invalid,
        "manifest_errors": manifest_errors,
        "checksum_errors": checksum_errors,
    }
    summary = {
        "Expected scenarios": EXPECTED,
        "Unique manifest scenarios": len(expected_ids),
        "Total HDF5 files": h5_count,
        "Unique HDF5 scenarios": len(h5),
        "Total JSON files": json_count,
        "Unique provenance scenarios": len(provenance),
        "Administrative JSON files": len(other_json),
        "Paired scenarios": len(paired),
        "Manifest-matched pairs": len(matched),
    }
    passed = len(matched) == EXPECTED and not any(issues.values())
    print("\n" + "=" * 60)
    print("WHEATLEY-CSI v1 DATASET VALIDATION")
    print("=" * 60)
    for label, count in summary.items():
        print(f"{label:35} {count:>10,}")
    print(f"{'Paired inventory coverage':35} {100*len(matched)/EXPECTED:>9.2f}%")
    print("-" * 60)
    for label, items in issues.items():
        print(f"{label:35} {len(items):>10,}")
    print(f"SHA-256 verification: {'enabled' if args.checksums else 'not requested'}")
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    REPORT.write_text(
        json.dumps(
            {
                "passed": passed,
                "checksums_enabled": args.checksums,
                "summary": summary,
                "issues": issues,
                "administrative_json": [str(p) for p in other_json],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Detailed report: {REPORT}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
