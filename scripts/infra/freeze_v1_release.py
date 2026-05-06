"""Phase 3 Sprint 7 -- freeze a Wheatley-CSI manifest as v1.

Marks a manifest as frozen by stamping ``frozen=true``,
``frozen_at`` (ISO-8601 UTC timestamp), and ``manifest_sha256``
into the manifest JSON, then writes a release archive at
``<manifest_dir>/release/wheatley_csi_v1__<short-sha>.json`` that
is the canonical input for every downstream Phase 5 / Phase 7 /
Phase 9 run.

The freeze is gated on a green ``check_dataset.py`` run: this
script refuses to stamp anything if any gate failed, and refuses
to overwrite an already-frozen manifest unless ``--force`` is
passed.

Order of operations
-------------------
1. Load the manifest and assert ``manifest_format_version == "v1"``.
2. Re-run ``check_dataset.run_all_gates`` (or read an existing
   report at ``check_dataset_report.json``) and assert no
   non-skipped gate failed.
3. Compute SHA-256 of the manifest's *current* on-disk bytes
   (before stamping). This is the digest the release archive
   carries. Stamping changes the bytes by definition, so the
   "manifest_sha256 of the un-stamped manifest" is the stable
   anchor downstream phases bind to.
4. Add ``frozen``, ``frozen_at``, ``manifest_sha256`` to the
   manifest and re-write it sorted-keys.
5. Write the release archive next to the manifest, containing
   the un-stamped digest, the freeze timestamp, the original
   manifest path, the schema version, the sweep name, and a
   gate summary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# -- src/ + scripts/ on path so we can import check_dataset's helpers -------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))


def _sha256_of_bytes(b: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(b)
    return digest.hexdigest()


def _short_sha(full_sha: str, *, length: int = 12) -> str:
    return full_sha[:length]


def _utcnow_iso() -> str:
    return dt.datetime.now(tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gate_summary_from_results(results: list[Any]) -> dict[str, Any]:
    """Build a {gate_name: {passed, skipped, message}} summary."""
    out: dict[str, Any] = {}
    for r in results:
        out[r.name] = {
            "passed": bool(r.passed),
            "skipped": bool(r.skipped),
            "message": str(r.message),
        }
    return out


def freeze_manifest(
    manifest_path: Path,
    *,
    force: bool = False,
    bit_equality_anchor: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Stamp the manifest as frozen and write the release archive.

    Returns ``(release_archive_path, freeze_info_dict)``.

    Raises
    ------
    ValueError
        If the manifest is already frozen and ``force`` is False,
        or if any non-skipped gate failed in the freshly-run
        check, or if the manifest format version is wrong.
    FileNotFoundError
        If the manifest file does not exist.
    """
    import check_dataset

    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    raw_bytes = manifest_path.read_bytes()
    manifest = json.loads(raw_bytes.decode("utf-8"))
    fmt = manifest.get("manifest_format_version")
    if fmt != "v1":
        raise ValueError(f"freeze_v1_release: expected manifest_format_version='v1', got {fmt!r}")

    if manifest.get("frozen") is True and not force:
        raise ValueError(
            "manifest already frozen; pass --force to re-stamp "
            f"(frozen_at={manifest.get('frozen_at')})"
        )

    # Re-run the gates fresh. This is intentional: a stale
    # check_dataset_report.json from a prior run could falsely
    # bless a manifest that has since been mutated.
    results, _ = check_dataset.run_all_gates(
        manifest_path,
        bit_equality_anchor=bit_equality_anchor,
    )
    fails = [r for r in results if not r.passed and not r.skipped]
    if fails:
        names = [r.name for r in fails]
        raise ValueError(f"freeze_v1_release: refusing to freeze; gates failed: {names}")

    # Hash the un-stamped bytes -- this is the digest the release
    # archive records. Downstream phases bind to this digest, so
    # it must be computed before mutation.
    pre_stamp_sha = _sha256_of_bytes(raw_bytes)
    frozen_at = _utcnow_iso()

    manifest["frozen"] = True
    manifest["frozen_at"] = frozen_at
    manifest["manifest_sha256"] = pre_stamp_sha

    new_text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    manifest_path.write_text(new_text, encoding="utf-8")

    release_dir = manifest_path.parent / "release"
    release_dir.mkdir(parents=True, exist_ok=True)
    release_archive = release_dir / f"wheatley_csi_v1__{_short_sha(pre_stamp_sha)}.json"
    release_payload = {
        "release_tag": "wheatley_csi_v1",
        "manifest_format_version": "v1",
        "manifest_sha256": pre_stamp_sha,
        "manifest_short_sha": _short_sha(pre_stamp_sha),
        "frozen_at": frozen_at,
        "schema_version": manifest.get("schema_version"),
        "sweep_name": manifest.get("sweep_name"),
        "git_commit": manifest.get("git_commit"),
        "n_scenarios": manifest.get("n_scenarios"),
        "manifest_path": str(manifest_path),
        "gate_summary": _gate_summary_from_results(results),
    }
    release_archive.write_text(
        json.dumps(release_payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )

    return release_archive, release_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze a green Wheatley-CSI manifest as v1: stamps "
            "frozen=true / frozen_at / manifest_sha256, writes a "
            "release archive. Refuses to run if any gate failed."
        )
    )
    parser.add_argument("manifest", type=Path, help="Path to the v1 manifest.json.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-stamp an already-frozen manifest (advanced; for re-cuts only).",
    )
    parser.add_argument(
        "--bit-equality-anchor",
        type=Path,
        default=None,
        help="Forwarded to check_dataset for gate (g). Optional.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest_path = args.manifest.resolve()
    try:
        archive, payload = freeze_manifest(
            manifest_path,
            force=args.force,
            bit_equality_anchor=args.bit_equality_anchor,
        )
    except FileNotFoundError as exc:
        print(f"[freeze_v1_release] {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[freeze_v1_release] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[freeze_v1_release] unexpected error: {exc}", file=sys.stderr)
        return 2

    print(
        f"[freeze_v1_release] frozen sweep={payload['sweep_name']} "
        f"manifest_sha256={payload['manifest_short_sha']} "
        f"at={payload['frozen_at']}"
    )
    print(f"[freeze_v1_release] release archive: {archive}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
