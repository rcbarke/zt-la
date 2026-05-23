"""Phase ASR Analysis Sprint D -- vignette coverage attestation.

This module is the Sprint D inverse-coverage check that closes
Phase ASR Analysis. It mirrors the Sprint 10 Phase D.3 discipline
of :mod:`validation.claim_coverage` (G11) but at the vignette
layer:

* **Forward check.** Every entry in
  ``configs/paper/vignettes.yaml`` has a ``paper_claim_id`` that
  resolves in ``configs/paper/claim_anchor_map.yaml``. Orphan
  vignettes do not accumulate.

* **Inverse check.** Every claim in ``claim_anchor_map.yaml`` with
  ``mechanism_required: true`` is referenced by at least one
  non-supplementary vignette. Dead claims do not accumulate.

Both checks must pass for Phase ASR Analysis to close
(``validate_v1.sh --mode close-phase-asr``).

Public surface
--------------
* :func:`check_vignette_coverage` -- run both checks; returns a
  :class:`VignetteCoverageResult` carrying ``passed``, per-claim
  verdicts, per-vignette verdicts, and the byte-stable JSON
  payload the CLI writes to ``data_samples/vignette_coverage.json``.

* :func:`write_coverage_payload` -- serialize the payload to disk
  with the same byte-stable convention as the Sprint B / Sprint C
  artifacts (``sort_keys=True``, ``indent=2``, trailing newline).

* :func:`main` -- CLI entry point. Emits the report and returns
  exit code 0 on pass, 1 on failure.

Schema
------
The emitted JSON carries ``schema_version: "asr_vig.v1"`` (matching
the vignette registry and the Sprint B / Sprint C artifact
schemas). The file is byte-stable; ASR-G5 asserts byte-equal
re-emit on a second run. No SHA-256 sidecar is computed: per the
PEER_REVIEW Sprint D house rules, the v1 dataset manifest is the
only crypto anchor; per-artifact integrity is verified by
byte-equal re-emit.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_CLAIM_ANCHOR_MAP_PATH",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_VIGNETTE_REGISTRY_PATH",
    "SCHEMA_VERSION",
    "ClaimCoverageVerdict",
    "VignetteCoverageResult",
    "VignetteCoverageVerdict",
    "build_coverage_payload",
    "check_vignette_coverage",
    "main",
    "write_coverage_payload",
]


SCHEMA_VERSION: str = "asr_vig.v1"
"""Schema version stamped into the emitted JSON. Matches the
vignette registry and the Sprint B / Sprint C artifact schemas.
Bumped on any column-set / metadata-block / numerology /
scheduling-abstraction change."""

# Default workstation paths. The CLI accepts overrides; the
# library entry points take Path arguments.
DEFAULT_VIGNETTE_REGISTRY_PATH: Path = Path("configs/paper/vignettes.yaml")
DEFAULT_CLAIM_ANCHOR_MAP_PATH: Path = Path("configs/paper/claim_anchor_map.yaml")
DEFAULT_OUTPUT_PATH: Path = Path("data_samples/vignette_coverage.json")


# ---------------------------------------------------------------------------
# Verdict dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VignetteCoverageVerdict:
    """Per-vignette forward-coverage verdict.

    Attributes
    ----------
    vignette_id
        Stable identifier from the registry.
    paper_claim_id
        The claim the vignette references.
    supplementary
        Whether the vignette is marked supplementary in the
        registry. Carried through to the emitted JSON so the
        Sprint D close-condition (ASR-G4 exempts supplementary
        vignettes) reasoning is visible.
    claim_resolved
        True iff ``paper_claim_id`` resolves to a claim in
        ``claim_anchor_map.yaml``. Orphan vignettes have
        ``claim_resolved=False``.
    """

    vignette_id: str
    paper_claim_id: str
    supplementary: bool
    claim_resolved: bool


@dataclass(frozen=True)
class ClaimCoverageVerdict:
    """Per-claim inverse-coverage verdict.

    Only claims with ``mechanism_required: true`` are enumerated
    here; the rest are excluded from the inverse check by design
    (the spec default is False).

    Attributes
    ----------
    claim_id
        Stable identifier from the claim-anchor map.
    section
        Paper section label (e.g. ``"VII.A"``).
    mechanism_required
        Always True for entries in this list (the field is filtered
        upstream). Carried explicitly so the emitted JSON is
        self-describing without cross-reference to the source YAML.
    referencing_vignettes
        Tuple of ``(vignette_id, supplementary)`` pairs that
        reference this claim. Sorted by ``vignette_id`` for stable
        diff.
    n_non_supplementary_vignettes
        Count of referencing vignettes with ``supplementary=False``.
        The inverse-coverage check passes for a claim iff this
        count is >= 1.
    passed
        Inverse-coverage verdict for this claim. True iff at least
        one non-supplementary vignette references it.
    """

    claim_id: str
    section: str
    mechanism_required: bool
    referencing_vignettes: tuple[tuple[str, bool], ...]
    n_non_supplementary_vignettes: int
    passed: bool


@dataclass(frozen=True)
class VignetteCoverageResult:
    """Top-level Sprint D coverage result.

    Attributes
    ----------
    passed
        Joint AND across the forward and inverse checks.
    forward_passed
        True iff every vignette resolves to a registered claim.
    inverse_passed
        True iff every claim with ``mechanism_required: true`` has
        at least one non-supplementary vignette.
    vignette_verdicts
        Per-vignette forward verdicts, sorted by ``vignette_id``.
    claim_verdicts
        Per-claim inverse verdicts, restricted to claims with
        ``mechanism_required: true`` and emitted in claim-anchor
        YAML order (paper-section order).
    payload
        The byte-stable JSON payload that
        ``data_samples/vignette_coverage.json`` carries. Built once
        at result-construction time so the CLI does not re-walk
        the verdict lists.
    """

    passed: bool
    forward_passed: bool
    inverse_passed: bool
    vignette_verdicts: tuple[VignetteCoverageVerdict, ...]
    claim_verdicts: tuple[ClaimCoverageVerdict, ...]
    payload: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# YAML loader (deliberately small; the validation package keeps its
# external surface minimal)
# ---------------------------------------------------------------------------


def _load_yaml_mapping(path: Path, *, label: str) -> dict[str, Any]:
    """Parse a YAML file whose root must be a mapping.

    Raises
    ------
    FileNotFoundError
        When the file is missing.
    ValueError
        When the YAML is unparseable or the root is not a mapping.
    """
    # Local import: ``yaml`` is in the project requirements but
    # the validation package otherwise has no heavy deps, so we
    # keep the import lazy to make the module usable in
    # environments that don't have PyYAML installed (e.g. lint-only
    # CI runs).
    import yaml  # type: ignore[import-untyped]

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{label} at {path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"{label} at {path} top-level must be a mapping; got {type(data).__name__}"
        )
    return data


# ---------------------------------------------------------------------------
# Top-level check
# ---------------------------------------------------------------------------


def check_vignette_coverage(
    *,
    vignette_registry_path: Path,
    claim_anchor_map_path: Path,
) -> VignetteCoverageResult:
    """Run the Sprint D coverage check end-to-end.

    Parameters
    ----------
    vignette_registry_path
        Path to ``configs/paper/vignettes.yaml`` (or equivalent
        test fixture).
    claim_anchor_map_path
        Path to ``configs/paper/claim_anchor_map.yaml`` (or
        equivalent test fixture).

    Returns
    -------
    VignetteCoverageResult
        With ``passed`` set to the joint AND of the forward and
        inverse checks. The test harness consumes the per-vignette
        and per-claim verdict lists; the orchestrator consumes
        ``passed`` plus the summary counters.
    """
    registry_doc = _load_yaml_mapping(vignette_registry_path, label="vignette registry")
    claim_doc = _load_yaml_mapping(claim_anchor_map_path, label="claim-anchor map")

    vignettes_raw = registry_doc.get("vignettes")
    if not isinstance(vignettes_raw, list):
        raise ValueError(
            f"vignette registry at {vignette_registry_path} must carry a "
            f"top-level 'vignettes:' list; got {type(vignettes_raw).__name__}"
        )

    claims_raw = claim_doc.get("claims")
    if not isinstance(claims_raw, list):
        raise ValueError(
            f"claim-anchor map at {claim_anchor_map_path} must carry a "
            f"top-level 'claims:' list; got {type(claims_raw).__name__}"
        )

    # Build claim_id -> claim_entry map from the claim-anchor map.
    # Last-write-wins on duplicate claim_ids (the Phase 4 Sprint 3
    # rue_emitter lesson; the Sprint A registry loader is the
    # canonical place where duplicate-detection raises, so here we
    # just take the last entry rather than re-validate).
    claim_index: dict[str, dict[str, Any]] = {}
    for entry in claims_raw:
        if not isinstance(entry, dict):
            continue
        cid = entry.get("claim_id")
        if not isinstance(cid, str) or not cid:
            continue
        claim_index[cid] = entry

    # Forward check: every vignette's paper_claim_id resolves.
    # Build the claim_id -> [(vignette_id, supplementary)] inverse
    # map along the way.
    vignette_verdicts_list: list[VignetteCoverageVerdict] = []
    claim_to_vignettes: dict[str, list[tuple[str, bool]]] = {}
    forward_passed = True
    for entry in vignettes_raw:
        if not isinstance(entry, dict):
            continue
        vid = str(entry.get("vignette_id", ""))
        pcid = str(entry.get("paper_claim_id", ""))
        supp = bool(entry.get("supplementary", False))
        resolved = pcid in claim_index and bool(pcid)
        if not resolved:
            forward_passed = False
        vignette_verdicts_list.append(
            VignetteCoverageVerdict(
                vignette_id=vid,
                paper_claim_id=pcid,
                supplementary=supp,
                claim_resolved=resolved,
            )
        )
        if resolved:
            claim_to_vignettes.setdefault(pcid, []).append((vid, supp))

    # Inverse check: every claim with ``mechanism_required: true``
    # has at least one non-supplementary vignette. Strict ``is True``
    # comparison so only literal YAML ``true`` triggers the check;
    # missing or ``false`` flags are excluded by design (the spec
    # default is False).
    claim_verdicts_list: list[ClaimCoverageVerdict] = []
    inverse_passed = True
    for entry in claims_raw:
        if not isinstance(entry, dict):
            continue
        cid = entry.get("claim_id")
        if not isinstance(cid, str) or not cid:
            continue
        if entry.get("mechanism_required") is not True:
            continue
        section = str(entry.get("section", ""))
        refs = sorted(claim_to_vignettes.get(cid, []), key=lambda p: p[0])
        n_non_supp = sum(1 for _, s in refs if not s)
        claim_passed = n_non_supp >= 1
        if not claim_passed:
            inverse_passed = False
        claim_verdicts_list.append(
            ClaimCoverageVerdict(
                claim_id=cid,
                section=section,
                mechanism_required=True,
                referencing_vignettes=tuple(refs),
                n_non_supplementary_vignettes=n_non_supp,
                passed=claim_passed,
            )
        )

    # Sort vignette verdicts by vignette_id for stable diff in the
    # emitted JSON. Claim verdicts stay in claim_anchor YAML order
    # (paper-section order is intentional and human-friendly).
    vignette_verdicts_list.sort(key=lambda v: v.vignette_id)

    vignette_verdicts = tuple(vignette_verdicts_list)
    claim_verdicts = tuple(claim_verdicts_list)
    passed = forward_passed and inverse_passed
    payload = build_coverage_payload(
        passed=passed,
        forward_passed=forward_passed,
        inverse_passed=inverse_passed,
        vignette_verdicts=vignette_verdicts,
        claim_verdicts=claim_verdicts,
    )
    return VignetteCoverageResult(
        passed=passed,
        forward_passed=forward_passed,
        inverse_passed=inverse_passed,
        vignette_verdicts=vignette_verdicts,
        claim_verdicts=claim_verdicts,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# Payload builder + serializer
# ---------------------------------------------------------------------------


def build_coverage_payload(
    *,
    passed: bool,
    forward_passed: bool,
    inverse_passed: bool,
    vignette_verdicts: tuple[VignetteCoverageVerdict, ...],
    claim_verdicts: tuple[ClaimCoverageVerdict, ...],
) -> dict[str, Any]:
    """Build the byte-stable JSON payload from the verdict tuples.

    The payload shape is the Sprint D cross-reference report: one
    entry per claim with the list of vignettes referencing it; one
    entry per vignette with the claim it refers to; ``supplementary``
    flag carried through.
    """
    claims_block: list[dict[str, Any]] = [
        {
            "claim_id": cv.claim_id,
            "section": cv.section,
            "mechanism_required": bool(cv.mechanism_required),
            "n_non_supplementary_vignettes": int(cv.n_non_supplementary_vignettes),
            "passed": bool(cv.passed),
            "referencing_vignettes": [
                {"vignette_id": vid, "supplementary": bool(supp)}
                for vid, supp in cv.referencing_vignettes
            ],
        }
        for cv in claim_verdicts
    ]

    vignettes_block: list[dict[str, Any]] = [
        {
            "vignette_id": vv.vignette_id,
            "paper_claim_id": vv.paper_claim_id,
            "supplementary": bool(vv.supplementary),
            "claim_resolved": bool(vv.claim_resolved),
        }
        for vv in vignette_verdicts
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "passed": bool(passed),
        "forward_passed": bool(forward_passed),
        "inverse_passed": bool(inverse_passed),
        "n_vignettes": len(vignette_verdicts),
        "n_claims_requiring_vignette": len(claim_verdicts),
        "claims": claims_block,
        "vignettes": vignettes_block,
    }


def write_coverage_payload(payload: dict[str, Any], output_path: Path) -> None:
    """Write the payload as byte-stable JSON to ``output_path``.

    Convention matches the Sprint B / Sprint C artifacts:
    ``sort_keys=True``, ``indent=2``, trailing newline. ASR-G5
    asserts byte-equal re-emit against this serialization. No
    SHA-256 sidecar is emitted (per the PEER_REVIEW Sprint D
    house rules: the v1 dataset manifest is the only crypto
    anchor in the phase).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    output_path.write_text(encoded, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _emit_diagnostics(result: VignetteCoverageResult, *, quiet: bool) -> None:
    """Print per-verdict diagnostics to stdout/stderr."""
    if not result.forward_passed:
        for v in result.vignette_verdicts:
            if not v.claim_resolved:
                print(
                    f"[vignette_coverage] FAIL orphan vignette {v.vignette_id!r} "
                    f"references missing claim {v.paper_claim_id!r}",
                    file=sys.stderr,
                )
    elif not quiet:
        for v in result.vignette_verdicts:
            print(f"[vignette_coverage] PASS vignette {v.vignette_id} -> {v.paper_claim_id}")

    if not result.inverse_passed:
        for c in result.claim_verdicts:
            if not c.passed:
                print(
                    f"[vignette_coverage] FAIL dead claim {c.claim_id!r} ({c.section}): "
                    f"mechanism_required=true but no non-supplementary vignette "
                    f"references it (n_non_supplementary_vignettes="
                    f"{c.n_non_supplementary_vignettes})",
                    file=sys.stderr,
                )
    elif not quiet:
        for c in result.claim_verdicts:
            print(
                f"[vignette_coverage] PASS claim {c.claim_id} ({c.section}): "
                f"{c.n_non_supplementary_vignettes} non-supplementary vignette(s)"
            )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns exit code 0 on Sprint D coverage pass, 1 on failure.
    """
    parser = argparse.ArgumentParser(
        description="Sprint D vignette coverage attestation",
    )
    parser.add_argument(
        "--vignette-registry",
        type=Path,
        default=DEFAULT_VIGNETTE_REGISTRY_PATH,
        help="Path to vignettes.yaml (default: %(default)s)",
    )
    parser.add_argument(
        "--claim-anchor-map",
        type=Path,
        default=DEFAULT_CLAIM_ANCHOR_MAP_PATH,
        help="Path to claim_anchor_map.yaml (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for vignette_coverage.json (default: %(default)s)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run the check but do not write the output JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-verdict PASS lines; only print failures and the summary.",
    )
    args = parser.parse_args(argv)

    try:
        result = check_vignette_coverage(
            vignette_registry_path=args.vignette_registry,
            claim_anchor_map_path=args.claim_anchor_map,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[vignette_coverage] ERROR {exc}", file=sys.stderr)
        return 1

    if not args.check_only:
        try:
            write_coverage_payload(result.payload, args.output)
        except OSError as exc:
            print(
                f"[vignette_coverage] ERROR writing {args.output}: {exc}",
                file=sys.stderr,
            )
            return 1

    _emit_diagnostics(result, quiet=args.quiet)

    summary = (
        f"[vignette_coverage] summary: "
        f"{len(result.vignette_verdicts)} vignettes, "
        f"{len(result.claim_verdicts)} mechanism_required claims, "
        f"forward={'ok' if result.forward_passed else 'fail'}, "
        f"inverse={'ok' if result.inverse_passed else 'fail'}"
    )
    if result.passed:
        print(summary)
        return 0
    print(summary, file=sys.stderr)
    return 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
