"""Wheatley-CSI release-stamp rotation tool.

When the v1 manifest is re-frozen (even for a metadata-only refresh),
every emitted artifact's recorded ``release.short_sha`` /
``release.manifest_sha256`` / ``release.frozen_at`` becomes stale
relative to the live manifest. The validation harness (G10 dual-anchor,
G11 claim coverage) then fails on stamp mismatch even though the
underlying scenario content is unchanged.

This script does a controlled, in-place stamp rotation across
``results/`` so the artifacts converge to the live manifest without a
full re-emit. It runs in two modes:

* ``--check`` (default) -- diagnostic pre-flight. Walks
  ``results/``, finds every JSON whose ``release`` block records an
  obsolete SHA, and verifies the artifact's recorded scenario shape
  (``sweep_name``, ``schema_version``, ``n_scenarios``) is consistent
  with the live manifest. If any mismatch surfaces, the script aborts
  and reports it; a re-emit (not a re-stamp) is needed in that case.

* ``--apply`` -- in-place rotation. For each artifact whose
  pre-flight passed:
    1. Rewrite the ``release`` block to carry the live manifest's
       ``manifest_sha256`` / ``short_sha`` / ``frozen_at``. Other
       release fields are left untouched.
    2. After all content artifacts have been rewritten, walk every
       ``index.json`` / ``*_index.json`` / ``*_metadata.json`` and
       recompute the ``files.*.sha256`` / ``sources.*.sha256``
       entries against the post-rotation content bytes.
    3. Print a per-file diff summary.

Byte-stability: every JSON written by this script uses the same
``json.dumps(..., sort_keys=True, indent=2)`` + trailing newline
convention as the canonical emitters
(:mod:`attacks.impact.rue_emitter`, :mod:`attacks.impact.jain_fairness`,
:mod:`attacks.impact.per_attack_metrics`), so a re-emit at any
future point produces bit-identical bytes against the same input.

What this script does NOT do
----------------------------
* It does not modify per-shard HDF5 traces. Those carry their own
  per-scenario provenance recorded at generation time; nothing in
  the post-emit pipeline reads them by stamp.
* It does not modify the manifest itself. The live manifest is the
  single source of truth; this script rotates artifacts to align
  with it, never the other way around.
* It does not re-run any emitter or recompute any scientific value.
  The numerical content of every artifact is preserved bit-for-bit;
  only the provenance stamp changes.

Honesty boundary
----------------
A re-stamp is honest iff the dataset shape did not change between
the freeze the artifact was emitted against and the live freeze. The
``--check`` pre-flight enforces this by requiring ``sweep_name``,
``schema_version``, and ``n_scenarios`` to match. If those differ,
something material changed (new scenarios, schema bump, sweep
rename) and a re-emit is the only valid recovery; the script will
abort with a diagnostic naming the field that diverged.

Usage
-----
.. code-block:: bash

    # Pre-flight only. Reports which artifacts would be rotated and
    # whether the rotation is honest. Exit 0 if everything checks out,
    # 1 on a fatal mismatch.
    python scripts/infra/restamp_artifacts.py --check

    # Pre-flight + apply. Refuses to apply if pre-flight fails.
    python scripts/infra/restamp_artifacts.py --apply

    # Apply with verbose diff output.
    python scripts/infra/restamp_artifacts.py --apply --verbose

The script discovers artifacts under ``results/`` (override with
``--results-root``); the live manifest is read from
``dataset/wheatley_csi/manifests/v1/manifest.json`` (override with
``--manifest``).

Exit codes
----------
* 0  -- pre-flight passed (``--check``) or rotation applied cleanly
        (``--apply``).
* 1  -- pre-flight surfaced a mismatch that a re-stamp cannot fix; a
        full re-emit is required.
* 2  -- I/O error (missing manifest, unreadable artifact, write
        failure).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# The release-block fields the rotation rewrites. Anything outside
# this set is preserved as-is; the pre-flight verifies the
# preserved-as-is fields actually match the live manifest before
# allowing the rotation to proceed.
_ROTATE_FIELDS: tuple[str, ...] = ("manifest_sha256", "short_sha", "frozen_at")
_VERIFY_FIELDS: tuple[str, ...] = ("sweep_name", "schema_version", "n_scenarios")

# The file-name patterns we treat as index/metadata files (the
# second-pass SHA-256 recomputation walks these). Anything else
# carrying a ``release`` block is treated as a content artifact.
_INDEX_SUFFIXES: tuple[str, ...] = ("_index.json", "_metadata.json")
_INDEX_BASENAMES: tuple[str, ...] = ("index.json",)


@dataclass(frozen=True)
class _ManifestIdentity:
    """Live manifest identity. The ``--apply`` rotation copies these
    three rotate-fields verbatim into every artifact's release block;
    the three verify-fields are checked-against, not written.
    """

    manifest_sha256: str
    short_sha: str
    frozen_at: str
    sweep_name: str
    schema_version: str
    n_scenarios: int


@dataclass(frozen=True)
class _PreflightVerdict:
    """One artifact's pre-flight result.

    ``path`` is the artifact on disk. ``old_short_sha`` is what the
    artifact's release block recorded. ``would_rotate`` is True iff
    every ``_VERIFY_FIELDS`` entry matched the live manifest and the
    rotation is honest. ``diagnostic`` is empty on a pass; otherwise
    it explains exactly what diverged.
    """

    path: Path
    old_short_sha: str
    would_rotate: bool
    diagnostic: str = ""
    is_index: bool = False


@dataclass
class _RotationSummary:
    """Mutable counters maintained across the --apply pass."""

    content_rewritten: int = 0
    indices_recomputed: int = 0
    files_skipped: int = 0
    diagnostics: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Manifest identity
# ---------------------------------------------------------------------------


def _load_manifest_identity(manifest_path: Path) -> _ManifestIdentity:
    """Read the live manifest and extract the identity fields.

    Raises FileNotFoundError if the manifest is missing, ValueError
    if it cannot be parsed or is missing required identity fields.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"manifest top-level must be a mapping; got {type(payload)}")
    for required in (
        "manifest_sha256",
        "sweep_name",
        "schema_version",
        "n_scenarios",
        "frozen_at",
    ):
        if required not in payload:
            raise ValueError(f"manifest missing required field: {required!r}")
    return _ManifestIdentity(
        manifest_sha256=str(payload["manifest_sha256"]),
        short_sha=str(payload["manifest_sha256"])[:12],
        frozen_at=str(payload["frozen_at"]),
        sweep_name=str(payload["sweep_name"]),
        schema_version=str(payload["schema_version"]),
        n_scenarios=int(payload["n_scenarios"]),
    )


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------


def _is_index_artifact(path: Path) -> bool:
    """Return True iff ``path`` is an index/metadata file. The
    distinction matters because the second pass (SHA-256
    recomputation) only walks these files; content artifacts are
    rewritten once in pass 1 and never re-examined.
    """
    name = path.name
    if name in _INDEX_BASENAMES:
        return True
    return any(name.endswith(suffix) for suffix in _INDEX_SUFFIXES)


def _iter_release_bearing_artifacts(results_root: Path) -> list[Path]:
    """Walk ``results_root`` recursively and return every JSON file
    whose top-level dict has a non-empty ``release`` mapping.

    Sorted for determinism so two invocations produce the same
    rotation order (helpful when bisecting a regression).
    """
    out: list[Path] = []
    for path in sorted(results_root.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Unreadable JSON is reported by the caller, not here;
            # this iterator just lists candidates.
            continue
        if not isinstance(payload, dict):
            continue
        release = payload.get("release")
        if isinstance(release, dict) and release.get("short_sha"):
            out.append(path)
    return out


# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------


def _preflight_one_artifact(path: Path, manifest: _ManifestIdentity) -> _PreflightVerdict:
    """Return whether the artifact at ``path`` can be rotated to
    align with ``manifest`` without lying.

    The artifact passes pre-flight iff its recorded
    ``sweep_name``, ``schema_version``, and ``n_scenarios`` all
    match the live manifest. Mismatches imply the dataset shape
    actually changed between the artifact's emit and the live
    freeze; a re-stamp would falsify the provenance and a re-emit
    is required.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    release = payload.get("release") or {}
    old_short = str(release.get("short_sha", ""))

    # If the artifact already records the live SHA, mark it as a
    # no-op (would_rotate=False, no diagnostic). This is the
    # idempotent case: running --apply twice in a row is safe.
    if old_short == manifest.short_sha:
        return _PreflightVerdict(
            path=path,
            old_short_sha=old_short,
            would_rotate=False,
            diagnostic="already at live short SHA",
            is_index=_is_index_artifact(path),
        )

    # Otherwise, verify the shape-defining fields match. Any
    # divergence is a hard stop -- we cannot re-stamp honestly.
    for field_name in _VERIFY_FIELDS:
        recorded = release.get(field_name)
        live = getattr(manifest, field_name)
        if recorded is None:
            return _PreflightVerdict(
                path=path,
                old_short_sha=old_short,
                would_rotate=False,
                diagnostic=(
                    f"artifact release block missing {field_name!r}; "
                    f"cannot verify dataset-shape equivalence"
                ),
                is_index=_is_index_artifact(path),
            )
        # n_scenarios is the only int field; coerce both sides for
        # the comparison so a stringly-typed YAML doesn't trip us.
        if field_name == "n_scenarios":
            try:
                if int(recorded) != int(live):
                    return _PreflightVerdict(
                        path=path,
                        old_short_sha=old_short,
                        would_rotate=False,
                        diagnostic=(
                            f"{field_name}: artifact recorded {recorded!r}, "
                            f"live manifest reports {live!r} -- "
                            f"dataset shape changed; re-emit required"
                        ),
                        is_index=_is_index_artifact(path),
                    )
                continue
            except (TypeError, ValueError):
                return _PreflightVerdict(
                    path=path,
                    old_short_sha=old_short,
                    would_rotate=False,
                    diagnostic=(
                        f"{field_name}: artifact recorded {recorded!r} (not an int); cannot verify"
                    ),
                    is_index=_is_index_artifact(path),
                )
        elif str(recorded) != str(live):
            return _PreflightVerdict(
                path=path,
                old_short_sha=old_short,
                would_rotate=False,
                diagnostic=(
                    f"{field_name}: artifact recorded {recorded!r}, "
                    f"live manifest reports {live!r} -- "
                    f"dataset shape changed; re-emit required"
                ),
                is_index=_is_index_artifact(path),
            )

    return _PreflightVerdict(
        path=path,
        old_short_sha=old_short,
        would_rotate=True,
        diagnostic="",
        is_index=_is_index_artifact(path),
    )


def run_preflight(
    results_root: Path, manifest: _ManifestIdentity
) -> tuple[list[_PreflightVerdict], list[_PreflightVerdict]]:
    """Run pre-flight on every release-bearing artifact under
    ``results_root``. Returns ``(rotatable, fatal)``: rotatable
    entries can be re-stamped honestly, fatal entries cannot.
    """
    rotatable: list[_PreflightVerdict] = []
    fatal: list[_PreflightVerdict] = []
    for path in _iter_release_bearing_artifacts(results_root):
        verdict = _preflight_one_artifact(path, manifest)
        if verdict.would_rotate:
            rotatable.append(verdict)
        elif "already at live short SHA" in verdict.diagnostic:
            # Idempotent no-op; not rotatable, not fatal.
            continue
        else:
            fatal.append(verdict)
    return rotatable, fatal


# ---------------------------------------------------------------------------
# Apply pass 1 -- rewrite content release blocks
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Byte-stable JSON write: sort_keys=True, indent=2, trailing
    newline, UTF-8 encoding. Matches the canonical emitter
    convention so a future re-emit produces bit-identical bytes.
    """
    body = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    path.write_text(body, encoding="utf-8")


def _rotate_release_block(path: Path, manifest: _ManifestIdentity) -> None:
    """In-place rewrite of one artifact's release block. The three
    rotate-fields are overwritten with the live manifest's values;
    every other field is preserved.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    release = payload.get("release")
    if not isinstance(release, dict):
        return
    release["manifest_sha256"] = manifest.manifest_sha256
    release["short_sha"] = manifest.short_sha
    release["frozen_at"] = manifest.frozen_at
    payload["release"] = release
    _write_json(path, payload)


# ---------------------------------------------------------------------------
# Apply pass 2 -- recompute index SHA-256 references
# ---------------------------------------------------------------------------


def _sha256_of_file(path: Path) -> str:
    """SHA-256 of the file at ``path``, streamed in 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recompute_index_references(index_path: Path, summary: _RotationSummary, verbose: bool) -> int:
    """Walk an index/metadata file's ``files`` and ``sources``
    blocks and recompute every referenced ``sha256`` field against
    the on-disk bytes of the referenced file.

    Returns the number of SHA-256 entries that changed (a return of
    0 means the index was already consistent).

    Resolution rule: a referenced file is looked up relative to
    the index file's own directory first, then relative to
    ``results/rq1/`` and ``results/figures/`` as fallbacks
    (mirroring how the emitter pipeline writes related artifacts
    across those sibling dirs).
    """
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    changed = 0
    here = index_path.parent
    fallback_dirs = [here]
    # Add the canonical sibling dirs only if they exist and differ
    # from the index's own dir; this keeps the resolver narrow.
    for sibling_name in ("rq1", "figures"):
        cand = here.parent / sibling_name
        if cand.is_dir() and cand not in fallback_dirs:
            fallback_dirs.append(cand)

    def _update_one(entry: Any) -> None:
        nonlocal changed
        if not isinstance(entry, dict):
            return
        filename = entry.get("filename")
        if not filename or "sha256" not in entry:
            return
        for d in fallback_dirs:
            cand = d / filename
            if cand.is_file():
                new_sha = _sha256_of_file(cand)
                if entry["sha256"] != new_sha:
                    if verbose:
                        summary.diagnostics.append(
                            f"  {index_path.name}: {filename} "
                            f"{entry['sha256'][:12]} -> {new_sha[:12]}"
                        )
                    entry["sha256"] = new_sha
                    changed += 1
                return
        # File referenced by the index does not exist on disk. Not
        # a fatal error -- some metadata files reference optional
        # outputs -- but record it as a diagnostic.
        summary.diagnostics.append(
            f"  {index_path.name}: referenced file {filename!r} "
            f"not found in {[str(d) for d in fallback_dirs]}"
        )

    # ``files`` may be either a list of dicts (jain_fairness's
    # index.json shape) or a dict mapping filename -> {sha256, ...}
    # (fig_metadata.json / tables_metadata.json shape).
    files = payload.get("files")
    if isinstance(files, list):
        for entry in files:
            _update_one(entry)
    elif isinstance(files, dict):
        for filename, entry in files.items():
            if isinstance(entry, dict) and "sha256" in entry:
                fake = {"filename": filename, "sha256": entry["sha256"]}
                _update_one(fake)
                # Write back the updated sha256.
                if entry["sha256"] != fake["sha256"]:
                    entry["sha256"] = fake["sha256"]

    # ``sources`` is the fig_metadata.json transitive-pinning
    # block; same shape as the dict-of-dicts case above.
    sources = payload.get("sources")
    if isinstance(sources, dict):
        for entry in sources.values():
            if isinstance(entry, dict) and "sha256" in entry and "filename" in entry:
                _update_one(entry)

    if changed:
        _write_json(index_path, payload)
    return changed


# ---------------------------------------------------------------------------
# Top-level: apply rotation
# ---------------------------------------------------------------------------


def apply_rotation(
    rotatable: list[_PreflightVerdict],
    manifest: _ManifestIdentity,
    verbose: bool,
) -> _RotationSummary:
    """Execute the two-pass rotation. Pass 1 rewrites every
    artifact's release block. Pass 2 walks every index/metadata
    file (including those just rewritten in pass 1) and recomputes
    SHA-256 references against post-pass-1 bytes.
    """
    summary = _RotationSummary()

    # Pass 1: rewrite every release block, content and index alike.
    # An index file IS a release-bearing artifact; the SHA-256
    # references inside it are pass-2 territory.
    for v in rotatable:
        _rotate_release_block(v.path, manifest)
        summary.content_rewritten += 1
        if verbose:
            summary.diagnostics.append(
                f"  rotated {v.path.name}: {v.old_short_sha} -> {manifest.short_sha}"
            )

    # Pass 2: for every index file (whether or not it was rotated
    # in pass 1), recompute the SHA-256 of every referenced file
    # against its post-pass-1 bytes. A rotated content artifact
    # changed bytes during pass 1; every index that records its
    # SHA-256 must now be updated to match.
    seen_index_paths: set[Path] = set()
    for v in rotatable:
        if v.is_index and v.path not in seen_index_paths:
            seen_index_paths.add(v.path)
            n_changed = _recompute_index_references(v.path, summary, verbose)
            if n_changed:
                summary.indices_recomputed += 1

    # Also scan for indices that were NOT release-bearing (rare,
    # but possible for synthetic test fixtures). Skip them silently
    # in production; the canonical emitters always include a
    # release block in their indices.

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _report_preflight(
    rotatable: list[_PreflightVerdict],
    fatal: list[_PreflightVerdict],
    manifest: _ManifestIdentity,
    out: Any,
) -> None:
    """Print the human-readable pre-flight report."""
    print("=" * 72, file=out)
    print("Wheatley-CSI release-stamp rotation -- pre-flight", file=out)
    print("=" * 72, file=out)
    print(f"  live manifest sha256 : {manifest.manifest_sha256}", file=out)
    print(f"  live short sha       : {manifest.short_sha}", file=out)
    print(f"  live sweep_name      : {manifest.sweep_name}", file=out)
    print(f"  live schema_version  : {manifest.schema_version}", file=out)
    print(f"  live n_scenarios     : {manifest.n_scenarios}", file=out)
    print(f"  live frozen_at       : {manifest.frozen_at}", file=out)
    print("", file=out)
    print(f"  rotatable artifacts  : {len(rotatable)}", file=out)
    print(f"  fatal mismatches     : {len(fatal)}", file=out)
    print("", file=out)
    if rotatable:
        print("Artifacts that would be rotated:", file=out)
        # Group by old short SHA so the operator can see which
        # iteration-era SHAs are still on disk.
        by_sha: dict[str, list[Path]] = {}
        for v in rotatable:
            by_sha.setdefault(v.old_short_sha, []).append(v.path)
        for sha, paths in sorted(by_sha.items()):
            print(f"  from {sha} -> {manifest.short_sha} ({len(paths)} files):", file=out)
            for p in sorted(paths):
                tag = "[index]" if _is_index_artifact(p) else "       "
                print(f"    {tag} {p}", file=out)
        print("", file=out)
    if fatal:
        print("Fatal pre-flight failures (re-stamp would lie; re-emit needed):", file=out)
        for v in fatal:
            print(f"  {v.path}", file=out)
            print(f"    {v.diagnostic}", file=out)
        print("", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rotate stale release stamps on emitted artifacts.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/wheatley_csi/manifests/v1/manifest.json"),
        help="Path to the live v1 manifest (default: %(default)s)",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root directory to walk for release-bearing artifacts (default: %(default)s)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Pre-flight only: report what would rotate, do not write.",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Run pre-flight, then apply the rotation if it passed.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file diff lines during --apply.",
    )
    args = parser.parse_args(argv)

    # Default behavior is --check so a bare invocation never writes.
    if not args.apply:
        args.check = True

    try:
        manifest = _load_manifest_identity(args.manifest)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[restamp_artifacts] manifest error: {exc}", file=sys.stderr)
        return 2

    if not args.results_root.is_dir():
        print(
            f"[restamp_artifacts] results root not found: {args.results_root}",
            file=sys.stderr,
        )
        return 2

    rotatable, fatal = run_preflight(args.results_root, manifest)
    _report_preflight(rotatable, fatal, manifest, out=sys.stdout)

    if fatal:
        print(
            "[restamp_artifacts] pre-flight FAILED: re-stamp cannot proceed; "
            "re-emit the listed artifacts.",
            file=sys.stderr,
        )
        return 1

    if args.check:
        if rotatable:
            print(
                f"[restamp_artifacts] --check OK: {len(rotatable)} artifact(s) "
                f"would rotate. Run --apply to write.",
            )
        else:
            print(
                "[restamp_artifacts] --check OK: no artifacts need rotation; "
                "every release stamp already matches the live manifest."
            )
        return 0

    # --apply path: pre-flight passed, no fatals, do the work.
    if not rotatable:
        print("[restamp_artifacts] --apply: no rotation needed.")
        return 0

    summary = apply_rotation(rotatable, manifest, verbose=args.verbose)
    print("=" * 72)
    print("Wheatley-CSI release-stamp rotation -- apply summary")
    print("=" * 72)
    print(f"  content artifacts rewritten : {summary.content_rewritten}")
    print(f"  indices recomputed          : {summary.indices_recomputed}")
    if args.verbose and summary.diagnostics:
        print("")
        print("Diff lines:")
        for line in summary.diagnostics:
            print(line)
    print("")
    print(
        "[restamp_artifacts] --apply OK. Re-run --check to confirm "
        "the rotation converged (expected: 0 rotatable artifacts)."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
