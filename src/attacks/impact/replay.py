"""Phase 4 Sprint 1 -- Frozen-release loader and paired-leg iterator.

This module is the foundation of every Phase-4 result table. It loads
the frozen Wheatley-CSI v1 release archive (produced by
``scripts/infra/freeze_v1_release.py`` at the close of Phase 3),
verifies its integrity end-to-end, and exposes a typed iterator that
yields paired ``(null leg, attacked leg)`` HDF5 column dicts so
downstream sprints can compute per-cell metrics without re-reading
the manifest on every call.

Invariants enforced by the loader
---------------------------------
The Phase-3 freeze flow is::

    1. ``01_generate_wheatley_csi.py`` writes manifest.json with
       sort_keys=True, indent=2, trailing newline. No frozen flag.
    2. Acceptance gates (a)-(g) run green via check_dataset.py.
    3. ``freeze_v1_release.py`` hashes the un-stamped manifest bytes,
       stamps {frozen, frozen_at, manifest_sha256} into the manifest,
       re-writes it (same JSON formatting), and writes a release
       archive at <manifest_dir>/release/wheatley_csi_v1__<short>.json
       carrying the un-stamped digest.

To verify a release archive at Phase-4 load time we therefore:

* Open the release archive and assert ``release_tag == "wheatley_csi_v1"``,
  ``manifest_format_version == "v1"``, and ``manifest_sha256`` is set.
* Locate the sibling manifest at ``release_path.parent.parent / "manifest.json"``.
* Read the manifest and assert ``frozen is True`` and the in-manifest
  ``manifest_sha256`` matches the release archive's claim. (These two
  values must agree because ``freeze_v1_release.py`` writes them
  from the same ``pre_stamp_sha`` local.)
* Re-derive the un-stamped manifest bytes by removing the three
  freeze-stamping keys and re-serializing with the same JSON
  formatting (``sort_keys=True, indent=2``, trailing newline).
  Hash the result and assert it matches the recorded digest.

The third step is the strict one: it catches manifest mutations
that do not touch the freeze metadata (e.g., a scenario inserted or
edited after freeze), which would otherwise pass a syntactic check.

Smoke-mode: manifest-only path
------------------------------
For the smoke gate that re-runs Phase-3 ``check_dataset.gate_a`` /
``gate_b`` against the frozen release, the loader also accepts a
direct path to ``manifest.json`` (bypassing the release archive).
This is purely a developer convenience for environments where the
release archive directory was not propagated; the loader still
asserts ``frozen is True`` and the in-manifest digest verification.
The test suite uses this path against a synthetic v1-shaped manifest
that the test builds from scratch in ``tmp_path``.

LFS-pointer handling
--------------------
The repo's ``dataset/wheatley_csi/manifests/v1/`` files may be
``git-lfs`` pointer stubs (3 lines: ``version``, ``oid sha256:...``,
``size``) on a fresh clone. The loader detects this case explicitly
and raises a ``FrozenReleaseLFSPointerError`` with a clear remediation
message rather than producing a confusing JSON-parse failure. Phase-4
acceptance tests check for this error type and self-skip when the
LFS payload is not on disk.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import numpy as np

__all__ = [
    "FREEZE_STAMPING_KEYS",
    "FrozenRelease",
    "FrozenReleaseError",
    "FrozenReleaseIntegrityError",
    "FrozenReleaseLFSPointerError",
    "PairedLegResult",
    "iter_paired_legs",
    "load_frozen_release",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


FREEZE_STAMPING_KEYS: tuple[str, ...] = ("frozen", "frozen_at", "manifest_sha256")
"""Keys added by ``freeze_v1_release.freeze_manifest`` after the
un-stamped digest is computed. To recover the un-stamped bytes from
the on-disk stamped manifest we strip exactly these keys and re-emit
with the same JSON formatting."""

_EXPECTED_RELEASE_TAG: str = "wheatley_csi_v1"
_EXPECTED_MANIFEST_FORMAT_VERSION: str = "v1"

# Regex anchor for an LFS pointer file. The git-lfs spec puts
# ``version https://git-lfs.github.com/spec/v1`` on line 1; we just
# check that the first 32 bytes look like the pointer header so the
# loader can give a directed error instead of failing in json.loads.
_LFS_POINTER_HEADER_RE = re.compile(rb"^version\s+https://git-lfs\.github\.com/spec/")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class FrozenReleaseError(ValueError):
    """Base class for every Phase-4 frozen-release loader error."""


class FrozenReleaseIntegrityError(FrozenReleaseError):
    """The release archive or its sibling manifest failed integrity
    verification. Raised when the manifest's recomputed digest does
    not match the digest recorded in the release archive, or when
    the in-manifest ``manifest_sha256`` disagrees with the release
    archive's claim, or when ``frozen`` is not ``True`` on the
    on-disk manifest.
    """


class FrozenReleaseLFSPointerError(FrozenReleaseError):
    """The release archive or sibling manifest is a git-lfs pointer
    stub rather than the real JSON payload. Distinct subclass so the
    Phase-4 acceptance tests can self-skip cleanly when ``git lfs
    pull`` has not run on a fresh clone.
    """


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenRelease:
    """A successfully-loaded, integrity-verified Wheatley-CSI v1 release.

    Attributes
    ----------
    release_path
        Absolute path to the release archive JSON
        (``wheatley_csi_v1__<short-sha>.json``). May be the empty path
        if the loader was invoked directly on a manifest.json (smoke
        / convenience path).
    manifest_path
        Absolute path to the sibling ``manifest.json`` whose
        scenarios this release indexes.
    manifest_dir
        Directory holding the manifest. All shard paths in
        :attr:`manifest`'s scenarios resolve relative to this
        directory when the recorded ``shard_path`` is not absolute.
    manifest_sha256
        SHA-256 of the *un-stamped* manifest bytes (i.e., before
        ``freeze_v1_release.py`` added the three freeze-stamping
        keys). This is the stable digest every downstream phase
        binds to.
    short_sha
        First 12 hex characters of :attr:`manifest_sha256`. Matches
        the release archive's filename suffix.
    sweep_name
        Sweep identifier carried on the manifest (typically ``"v1"``;
        a synthetic test fixture may use ``"smoke"`` etc.).
    schema_version
        Per-record HDF5 schema version. Independent of the manifest
        format version.
    git_commit
        Full git SHA at which the manifest was generated. Stamped by
        ``01_generate_wheatley_csi.py`` and propagated through freeze.
    n_scenarios
        Total scenario count claimed by the manifest. The loader
        does not verify this against the manifest's ``scenarios``
        list length (that is gate (f)'s responsibility); it carries
        the number for downstream telemetry.
    frozen_at
        ISO-8601 UTC timestamp at which the manifest was frozen.
    manifest
        The full manifest dict, including the ``scenarios`` list.
        Carried in memory so the paired-leg iterator can index over
        it without re-reading the file.
    release_payload
        The release archive's JSON payload, or ``None`` when the
        loader was invoked on a direct manifest path.
    """

    release_path: Path
    manifest_path: Path
    manifest_dir: Path
    manifest_sha256: str
    short_sha: str
    sweep_name: str
    schema_version: str
    git_commit: str
    n_scenarios: int
    frozen_at: str
    manifest: dict[str, Any] = field(repr=False)
    release_payload: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def scenarios(self) -> list[dict[str, Any]]:
        """The manifest's ``scenarios`` list. Returned as-is (not
        copied) so downstream readers must treat it as immutable.
        """
        return list(self.manifest.get("scenarios", []))

    def resolve_shard_path(self, scenario_entry: dict[str, Any]) -> Path:
        """Resolve a scenario entry's ``shard_path`` to an absolute
        path. Mirrors the convention used in
        ``check_dataset._select_shards`` callers: relative paths are
        resolved against :attr:`manifest_dir` *by basename* (the
        recorded path may be an absolute path captured at generation
        time on a different machine).
        """
        recorded = Path(scenario_entry["shard_path"])
        if recorded.is_absolute():
            return recorded
        return self.manifest_dir / recorded.name


@dataclass(frozen=True)
class PairedLegResult:
    """One ``(null leg, attacked leg)`` pair for a fixed channel,
    baseline, and seed.

    Both legs share the upstream RNG state by construction (the
    sweep-grid generator emits the seed once and runs the
    null-attack and the under-test attack from the same pre-traffic
    initialization), which is the property that justifies feeding
    per-cell metric differences directly into a percentile bootstrap
    rather than a paired-permutation test.

    Attributes
    ----------
    channel
        Channel model identifier (``"awgn"``, ``"tdl_c"`` etc.).
    baseline
        Link-adaptation controller identifier (``"olla"``,
        ``"salad"``, ``"salad_cqi"``).
    seed
        Run seed shared by both legs.
    attack
        Non-null attack identifier on the attacked leg.
    null_columns
        Dict-of-numpy-arrays form of the null-leg HDF5 shard. Loaded
        once via ``check_dataset._load_shard_columns`` so downstream
        consumers do not pay repeated h5py costs.
    attacked_columns
        Same form, for the attacked leg.
    null_shard_path
        Absolute path to the null-leg shard. Useful for diagnostic
        messages that point reviewers at the offending file.
    attacked_shard_path
        Same, for the attacked leg.
    """

    channel: str
    baseline: str
    seed: int
    attack: str
    null_columns: dict[str, np.ndarray]
    attacked_columns: dict[str, np.ndarray]
    null_shard_path: Path
    attacked_shard_path: Path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_json_strict(path: Path) -> dict[str, Any]:
    """Read a JSON file, with a directed error if it is an LFS pointer.

    The repo carries dataset/manifest paths under git-lfs. On a fresh
    clone without ``git lfs pull``, the file is a 3-line ASCII pointer
    stub. Without this check the caller would see a confusing
    ``json.JSONDecodeError`` two stack frames deep; with it, the
    Phase-4 acceptance tests can detect the missing-LFS state and
    self-skip.
    """
    if not path.is_file():
        raise FileNotFoundError(f"frozen release loader: file not found: {path}")
    raw = path.read_bytes()
    head = raw[:64]
    if _LFS_POINTER_HEADER_RE.match(head):
        raise FrozenReleaseLFSPointerError(
            f"file at {path} is a git-lfs pointer stub; run 'git lfs pull' "
            f"to fetch the real payload"
        )
    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise FrozenReleaseError(f"failed to parse JSON at {path}: {exc}") from exc


def _sha256_of_bytes(b: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(b)
    return digest.hexdigest()


def _short_sha(full_sha: str, *, length: int = 12) -> str:
    return full_sha[:length]


def _unstamped_manifest_bytes(stamped: dict[str, Any]) -> bytes:
    """Recover the un-stamped manifest bytes from the on-disk stamped
    manifest dict.

    The freeze flow is::

        pre_stamp_sha = sha256(raw_bytes)
        manifest['frozen'] = True
        manifest['frozen_at'] = ...
        manifest['manifest_sha256'] = pre_stamp_sha
        write(json.dumps(manifest, sort_keys=True, indent=2) + '\\n')

    Both the un-stamped writer (``01_generate_wheatley_csi._write_manifest``)
    and the post-stamp writer (``freeze_v1_release.freeze_manifest``)
    serialize with the same ``sort_keys=True, indent=2`` formatting and
    a trailing newline, so removing the three stamping keys and
    re-serializing with the same options yields the original bytes.
    """
    stripped = {k: v for k, v in stamped.items() if k not in FREEZE_STAMPING_KEYS}
    return (json.dumps(stripped, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _validate_release_payload(payload: dict[str, Any], *, source: Path) -> None:
    """Assert the release archive carries the keys we expect."""
    tag = payload.get("release_tag")
    if tag != _EXPECTED_RELEASE_TAG:
        raise FrozenReleaseError(
            f"release archive at {source} has release_tag={tag!r}; "
            f"expected {_EXPECTED_RELEASE_TAG!r}"
        )
    fmt = payload.get("manifest_format_version")
    if fmt != _EXPECTED_MANIFEST_FORMAT_VERSION:
        raise FrozenReleaseError(
            f"release archive at {source} has manifest_format_version={fmt!r}; "
            f"expected {_EXPECTED_MANIFEST_FORMAT_VERSION!r}"
        )
    for key in ("manifest_sha256", "schema_version", "sweep_name", "git_commit", "frozen_at"):
        if key not in payload:
            raise FrozenReleaseError(f"release archive at {source} missing required key: {key!r}")


def _validate_stamped_manifest(
    manifest: dict[str, Any],
    *,
    source: Path,
    expected_sha256: str | None,
) -> str:
    """Assert the on-disk manifest is frozen and integrity-verified.

    Returns the un-stamped digest read from the manifest's
    ``manifest_sha256`` field after asserting it agrees with
    ``expected_sha256`` (when supplied) and that re-hashing the
    un-stamped bytes recovers the same digest.
    """
    if manifest.get("manifest_format_version") != _EXPECTED_MANIFEST_FORMAT_VERSION:
        raise FrozenReleaseError(
            f"manifest at {source} has manifest_format_version="
            f"{manifest.get('manifest_format_version')!r}; "
            f"expected {_EXPECTED_MANIFEST_FORMAT_VERSION!r}"
        )
    if manifest.get("frozen") is not True:
        raise FrozenReleaseIntegrityError(
            f"manifest at {source} is not frozen (frozen={manifest.get('frozen')!r}); "
            f"run scripts/infra/freeze_v1_release.py first"
        )
    in_manifest_sha = manifest.get("manifest_sha256")
    if not isinstance(in_manifest_sha, str) or len(in_manifest_sha) != 64:
        raise FrozenReleaseIntegrityError(
            f"manifest at {source} has malformed manifest_sha256="
            f"{in_manifest_sha!r}; expected 64 hex chars"
        )
    if expected_sha256 is not None and in_manifest_sha != expected_sha256:
        raise FrozenReleaseIntegrityError(
            f"manifest at {source} manifest_sha256={in_manifest_sha!r} disagrees "
            f"with release archive's recorded {expected_sha256!r}"
        )
    recomputed = _sha256_of_bytes(_unstamped_manifest_bytes(manifest))
    if recomputed != in_manifest_sha:
        raise FrozenReleaseIntegrityError(
            f"manifest at {source} fails un-stamped digest verification: "
            f"recorded={in_manifest_sha!r}, recomputed={recomputed!r}. "
            f"This indicates the manifest was edited after freeze, or the "
            f"un-stamped formatting (sort_keys=True, indent=2, trailing newline) "
            f"is no longer in lockstep between the generator and the freezer."
        )
    return in_manifest_sha


# ---------------------------------------------------------------------------
# Public API: load_frozen_release
# ---------------------------------------------------------------------------


def load_frozen_release(release_path: Path) -> FrozenRelease:
    """Load a Wheatley-CSI v1 release archive and verify its integrity.

    ``release_path`` may point to:

    * The release archive JSON
      (``<manifest_dir>/release/wheatley_csi_v1__<short-sha>.json``).
      The function reads the archive, locates the sibling
      ``manifest.json`` at ``release_path.parent.parent /
      "manifest.json"``, and verifies both ends.
    * The frozen ``manifest.json`` directly. This is the smoke /
      convenience path used by tests and developer flows where the
      release archive directory was not propagated. The function
      verifies the manifest in isolation; ``release_payload`` is
      ``None`` on the returned :class:`FrozenRelease`.

    Either way, the loader enforces every Phase-3 freeze invariant
    end-to-end: format-version match, frozen flag, in-manifest digest
    well-formed, sibling-archive vs in-manifest digest agreement,
    and the un-stamped re-hash round-trip.

    Raises
    ------
    FileNotFoundError
        If the supplied path does not exist, or (for the release
        archive case) if the sibling manifest cannot be located.
    FrozenReleaseLFSPointerError
        If either file is a git-lfs pointer stub rather than its
        real JSON payload.
    FrozenReleaseIntegrityError
        If any of the freeze invariants fail.
    FrozenReleaseError
        On other release-archive-format violations (missing keys,
        wrong release_tag, wrong manifest_format_version).
    """
    release_path = Path(release_path).resolve()
    if not release_path.is_file():
        raise FileNotFoundError(f"frozen release loader: file not found: {release_path}")

    # Decide whether we are looking at a release archive or a
    # manifest.json directly. A release archive carries a top-level
    # ``release_tag`` key; a manifest carries ``scenarios``. We dispatch
    # off the parsed-JSON shape rather than the filename so a
    # tester-renamed copy still routes correctly.
    payload = _read_json_strict(release_path)
    if "release_tag" in payload:
        return _load_from_release_archive(release_path, payload)
    if "scenarios" in payload:
        return _load_from_manifest_direct(release_path, payload)
    raise FrozenReleaseError(
        f"file at {release_path} is neither a v1 release archive "
        f"(missing 'release_tag') nor a v1 manifest (missing 'scenarios')"
    )


def _load_from_release_archive(
    release_path: Path,
    payload: dict[str, Any],
) -> FrozenRelease:
    """Release-archive arm of :func:`load_frozen_release`."""
    _validate_release_payload(payload, source=release_path)
    expected_sha = str(payload["manifest_sha256"])

    # ``freeze_v1_release.py`` writes the release archive at
    # ``<manifest_dir>/release/<archive>.json``, so the manifest
    # is one directory up from the release archive's parent.
    manifest_path = (release_path.parent.parent / "manifest.json").resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"sibling manifest not found at {manifest_path} "
            f"(expected next to release directory of {release_path})"
        )
    manifest = _read_json_strict(manifest_path)
    in_manifest_sha = _validate_stamped_manifest(
        manifest,
        source=manifest_path,
        expected_sha256=expected_sha,
    )

    return FrozenRelease(
        release_path=release_path,
        manifest_path=manifest_path,
        manifest_dir=manifest_path.parent,
        manifest_sha256=in_manifest_sha,
        short_sha=_short_sha(in_manifest_sha),
        sweep_name=str(manifest.get("sweep_name", "")),
        schema_version=str(manifest.get("schema_version", "")),
        git_commit=str(manifest.get("git_commit", "")),
        n_scenarios=int(manifest.get("n_scenarios", 0)),
        frozen_at=str(payload.get("frozen_at", manifest.get("frozen_at", ""))),
        manifest=manifest,
        release_payload=payload,
    )


def _load_from_manifest_direct(
    manifest_path: Path,
    manifest: dict[str, Any],
) -> FrozenRelease:
    """Manifest-direct arm of :func:`load_frozen_release`."""
    in_manifest_sha = _validate_stamped_manifest(
        manifest,
        source=manifest_path,
        expected_sha256=None,
    )
    return FrozenRelease(
        release_path=Path(""),
        manifest_path=manifest_path,
        manifest_dir=manifest_path.parent,
        manifest_sha256=in_manifest_sha,
        short_sha=_short_sha(in_manifest_sha),
        sweep_name=str(manifest.get("sweep_name", "")),
        schema_version=str(manifest.get("schema_version", "")),
        git_commit=str(manifest.get("git_commit", "")),
        n_scenarios=int(manifest.get("n_scenarios", 0)),
        frozen_at=str(manifest.get("frozen_at", "")),
        manifest=manifest,
        release_payload=None,
    )


# ---------------------------------------------------------------------------
# Public API: iter_paired_legs
# ---------------------------------------------------------------------------


def _select_scenarios(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Filter the release's scenarios by ``(channel, attack, baseline)``
    and, optionally, by ``strength_value``.

    Errored scenarios (``error != None``) are excluded. The Phase-4
    paired-leg iterator demands both legs be uncorrupted; an errored
    null leg or attacked leg disqualifies the seed for the
    corresponding pair. ``tier`` is *not* a filter here -- a Phase-4
    metric table that wants only Tier-B should filter the iterator's
    output downstream, since the iterator is also used by Phase-4
    Sprint 4 / 5 cells that span tiers.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    The Phase-3 form of this helper filtered only by
    ``(channel, attack, baseline)``. When the manifest contains
    multiple strengths per ``(channel, attack, baseline, seed)``
    -- which it does for every multi-strength attack in v1 --
    the downstream ``setdefault``-based seed bucketing in
    :func:`iter_paired_legs` collapsed all 6 strengths down to a
    single shard per seed. With manifest order sorted lexicographically
    by ``scenario_id``, ``setdefault`` (first-write-wins) picked the
    ``strength_value == 0.0`` shard -- which is the no-op leg, indistinguishable
    from ``null`` up to numerical precision. Every "attack" measurement
    on the v1 release was therefore reading the no-op leg.

    The strength filter is opt-in (default ``None`` preserves Phase-3
    behavior for the smoke gates that rely on it). All Phase-4
    impact emitters pass ``strength_value`` explicitly.

    Parameters
    ----------
    strength_value
        If non-None, retain only scenarios whose
        ``scenario_tuple.strength_value`` equals this value within
        ``strength_tol``. Float comparison is done with an absolute
        tolerance to defend against ``yaml.safe_load`` quantization
        (e.g., 0.1 parsed as the nearest binary fraction).
    strength_tol
        Absolute tolerance for the strength match. Default ``1e-9``
        is safe for every v1 strength grid (the closest pair of
        distinct values is ``0.05`` vs ``0.10``, a gap of 0.05).
    """
    out: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != channel:
            continue
        if tup.get("attack") != attack:
            continue
        if tup.get("baseline") != baseline:
            continue
        if strength_value is not None:
            try:
                sv = float(tup.get("strength_value"))
            except (TypeError, ValueError):
                continue
            if abs(sv - float(strength_value)) > float(strength_tol):
                continue
        out.append(entry)
    return out


def _load_shard_columns(shard_path: Path) -> dict[str, np.ndarray]:
    """Read an HDF5 shard into a dict-of-columns. Mirrors
    ``check_dataset._load_shard_columns``; lifted here so Phase-4
    modules do not have to reach into ``scripts/infra``.

    h5py and numpy imports are local so the module is importable on
    hosts without h5py.
    """
    import h5py
    import numpy as np

    columns: dict[str, np.ndarray] = {}
    with h5py.File(shard_path, "r") as f:
        for name in f:
            dset = f[name]
            if hasattr(dset, "shape"):
                columns[name] = np.array(dset[:], copy=True)
    return columns


def iter_paired_legs(
    release: FrozenRelease,
    *,
    channel: str,
    attack: str,
    baseline: str,
    null_attack: str = "null",
    strength_value: float | None = None,
    null_strength_value: float | None = None,
    strength_tol: float = 1e-9,
) -> Iterator[PairedLegResult]:
    """Yield ``(null leg, attacked leg)`` pairs for a fixed cell.

    For each seed where both the null-leg and the attacked-leg shard
    exist for the supplied ``(channel, baseline)``, this loads both
    shards into dict-of-columns form and yields one
    :class:`PairedLegResult`. Seeds that appear on only one leg are
    skipped silently; this matches the Sprint-7 ``check_dataset``
    convention where partial seed coverage degrades to a smaller
    bootstrap sample rather than a hard failure.

    Pairs are yielded in ascending seed order so the resulting
    per-seed difference vectors are deterministically ordered, which
    is required for bit-stable bootstrap CIs across runs.

    Sprint 7-RCA-B1: strength filter
    --------------------------------
    ``strength_value`` filters the attacked leg by the matching
    scenario_tuple field. ``null_strength_value`` filters the null
    leg; defaults to ``0.0`` (the canonical no-op null leg in every
    v1 attack YAML) when ``strength_value`` is supplied. Both default
    to ``None`` for backward compatibility with smoke gates that
    pre-filter scenarios at the manifest layer; new Phase-4 callers
    pass ``strength_value`` explicitly.

    Parameters
    ----------
    release
        Loaded release archive.
    channel
        Channel filter (e.g. ``"awgn"``, ``"tdl_c"``).
    attack
        Attack filter for the *attacked* leg (e.g. ``"over_report"``,
        ``"oscillatory"``).
    baseline
        Link-adaptation controller filter (e.g. ``"olla"``).
    null_attack
        Attack identifier for the null leg. Defaults to ``"null"``;
        exposed as a parameter only because future sprints may want
        to use a non-null reference leg (e.g. a defended baseline)
        and the iterator's contract is otherwise identical.
    strength_value
        If non-None, restrict the attacked leg to scenarios whose
        ``strength_value`` matches this value (within
        ``strength_tol``). The Phase-4 emitters always pass this
        explicitly so multi-strength cells are not collapsed.
    null_strength_value
        Strength filter for the null leg. If
        ``strength_value is not None`` and this is ``None``, defaults
        to ``0.0`` (the canonical null grid value in every v1
        ``configs/attacks/<name>.yaml``).
    strength_tol
        Absolute tolerance for the strength filter comparisons.

    Yields
    ------
    PairedLegResult
        One per matched seed. Both legs' columns are eagerly loaded
        from disk; for very large shards this is expensive but the
        Phase-4 sprint budget tolerates it (the dominant cost is the
        bootstrap CI evaluation, not h5py I/O).
    """
    if strength_value is not None and null_strength_value is None:
        null_strength_value = 0.0

    null_entries = _select_scenarios(
        release,
        channel=channel,
        attack=null_attack,
        baseline=baseline,
        strength_value=null_strength_value,
        strength_tol=strength_tol,
    )
    attacked_entries = _select_scenarios(
        release,
        channel=channel,
        attack=attack,
        baseline=baseline,
        strength_value=strength_value,
        strength_tol=strength_tol,
    )

    null_by_seed: dict[int, dict[str, Any]] = {}
    for entry in null_entries:
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        # If the same (channel, attack, baseline, seed) appears more
        # than once (it should not, but the gen-script does not enforce
        # this), prefer the first stable-sorted entry. Manifests are
        # already sorted by scenario_id at write time, so iteration
        # order is deterministic.
        null_by_seed.setdefault(int(seed), entry)

    attacked_by_seed: dict[int, dict[str, Any]] = {}
    for entry in attacked_entries:
        seed = entry.get("scenario_tuple", {}).get("seed")
        if seed is None:
            continue
        attacked_by_seed.setdefault(int(seed), entry)

    common_seeds = sorted(set(null_by_seed) & set(attacked_by_seed))
    for seed in common_seeds:
        null_entry = null_by_seed[seed]
        attacked_entry = attacked_by_seed[seed]
        null_path = release.resolve_shard_path(null_entry)
        attacked_path = release.resolve_shard_path(attacked_entry)
        if not null_path.is_file() or not attacked_path.is_file():
            # One of the shards is missing on disk. Skip the seed
            # rather than error out, so a partial replay against an
            # incomplete LFS checkout still produces useful output
            # for the seeds that *are* present.
            continue
        yield PairedLegResult(
            channel=channel,
            baseline=baseline,
            seed=seed,
            attack=attack,
            null_columns=_load_shard_columns(null_path),
            attacked_columns=_load_shard_columns(attacked_path),
            null_shard_path=null_path,
            attacked_shard_path=attacked_path,
        )
