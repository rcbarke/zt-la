"""Phase 4 Sprint 10 Phase D.3 / G11 -- claim-coverage attestation.

This module implements the G11 gate: every numerical claim the
paper Section III or Section VI makes must resolve to a key path
in ``results/figures/discussion_metrics.json`` whose value is
finite (not ``None``, not ``"n/a"``, not NaN). The claim-anchor
ledger lives in :data:`DEFAULT_CLAIM_ANCHOR_MAP_PATH`
(``configs/paper/claim_anchor_map.yaml``). The gate also enforces
the inverse: every named entry under
``discussion_metrics.headline_findings`` and
``discussion_metrics.notable_rue_waste_signatures`` must be
referenced by at least one claim in the YAML, so dead values do
not accumulate.

Public surface
--------------
* :func:`load_claim_anchor_map` -- parse the YAML.
* :func:`resolve_anchor_path` -- dotted-path resolver into a dict.
* :func:`check_claim_coverage` -- run the gate. Returns a
  :class:`G11Result` carrying ``passed``, per-claim verdicts, and
  the inverse-coverage verdict. The orchestrator
  (``scripts/infra/validate_asr.sh``) consumes the result via the
  small CLI :func:`main` below; the test harness consumes the
  function directly.

YAML schema
-----------
See ``configs/paper/claim_anchor_map.yaml`` for the full schema
and editing guidance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_CLAIM_ANCHOR_MAP_PATH",
    "DEFAULT_DISCUSSION_METRICS_PATH",
    "ClaimVerdict",
    "G11Result",
    "check_claim_coverage",
    "load_claim_anchor_map",
    "main",
    "resolve_anchor_path",
]


# Default workstation paths. The CLI accepts overrides; the
# library entry points take Path arguments.
#
# discussion_metrics.json is written by 11_make_paper_artifacts.py
# into its --output-dir, which is results/rq1/ in the canonical
# pipeline (the same directory as rue_table.json and the
# per_attack_metrics/ subtree). The validate_asr.sh G11 step always
# passes an explicit --discussion-metrics path resolved across
# results/rq1/ then results/figures/, so this default only matters
# for a bare ``python -m validation.claim_coverage`` invocation
# from the repo root.
DEFAULT_CLAIM_ANCHOR_MAP_PATH: Path = Path("configs/paper/claim_anchor_map.yaml")
DEFAULT_DISCUSSION_METRICS_PATH: Path = Path("results/rq1/discussion_metrics.json")


@dataclass(frozen=True)
class ClaimVerdict:
    """Per-claim G11 verdict.

    Attributes
    ----------
    claim_id
        Stable identifier from the YAML.
    section
        Paper section label (e.g. ``"III.B"``).
    anchor_key_path
        Dotted path that was resolved.
    passed
        Overall verdict for this claim. Set to True for skipped
        claims so the joint AND in :class:`G11Result` does not
        block on forward-declared entries; ``skipped`` is the
        distinguishing flag.
    resolved_value
        The actual value the path resolved to. ``None`` when the
        path did not resolve, or when the claim was skipped.
    failure_reason
        Human-readable diagnostic when ``passed`` is False;
        empty string otherwise.
    skipped
        True iff the claim carries ``mechanism_required: false`` in
        the YAML. Skipped claims do not contribute to ``n_failed``
        and do not have their ``anchor_key_path`` resolved; they
        are the forward-declared entries whose emitter has not
        landed yet.
    """

    claim_id: str
    section: str
    anchor_key_path: str
    passed: bool
    resolved_value: Any = None
    failure_reason: str = ""
    skipped: bool = False


@dataclass(frozen=True)
class G11Result:
    """Top-level G11 result.

    Attributes
    ----------
    passed
        Joint AND across every non-skipped claim verdict and the
        inverse-coverage verdict. Skipped claims do not block.
    n_claims
        Total number of claims in the YAML, including skipped.
    n_passed, n_failed
        Per-claim counts. ``n_skipped`` is reported separately so
        the summary reads as ``passed/failed/skipped`` and the
        operator can distinguish "the gate fired and passed" from
        "the gate was bypassed by a flag".
    n_skipped
        Count of claims marked ``mechanism_required: false`` in
        the YAML. These are forward-declared entries; Sprint D
        flips the flag to True once the emitter lands.
    verdicts
        Per-claim :class:`ClaimVerdict` list, in YAML order.
    inverse_coverage_passed
        True when every named entry in
        ``discussion_metrics.headline_findings`` is referenced by at
        least one claim.
    inverse_coverage_unreferenced
        Names that are present in the discussion-metrics dict but
        absent from the claim-anchor YAML. Sorted for stable diff.
    """

    passed: bool
    n_claims: int
    n_passed: int
    n_failed: int
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    inverse_coverage_passed: bool = True
    inverse_coverage_unreferenced: list[str] = field(default_factory=list)
    n_skipped: int = 0


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------


def load_claim_anchor_map(path: Path) -> dict[str, Any]:
    """Parse the claim-anchor YAML.

    Raises ``FileNotFoundError`` if the file is missing,
    ``ValueError`` if the YAML cannot be parsed or does not carry a
    ``claims`` list.
    """
    # Local import: ``yaml`` is in the project requirements but
    # this module otherwise has no external deps, so we keep the
    # import lazy to make the module usable in environments that
    # don't have PyYAML installed (e.g. lint-only CI runs).
    import yaml  # type: ignore[import-untyped]

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"claim_anchor_map.yaml not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"claim_anchor_map.yaml is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"claim_anchor_map.yaml top-level must be a mapping; got {type(data)}")
    if "claims" not in data or not isinstance(data["claims"], list):
        raise ValueError("claim_anchor_map.yaml must carry a top-level ``claims:`` list")
    return data


# ---------------------------------------------------------------------------
# Path resolver
# ---------------------------------------------------------------------------


def resolve_anchor_path(payload: dict[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dotted path into a nested dict / list structure.

    Returns ``(resolved, value)`` where ``resolved`` is True iff
    every path segment dereferences successfully. List indices are
    supported when a segment is an integer literal
    (``"foo.0.bar"``); dict keys are matched verbatim otherwise.

    Examples::

        resolve_anchor_path(d, "headline_findings.mimo_ri_inflate_spatial_saturation.waste_share_mean_across_baselines_pct")
        resolve_anchor_path(d, "notable_rue_waste_signatures.0.waste_share_of_sched_pct")
    """
    cur: Any = payload
    for segment in path.split("."):
        if isinstance(cur, dict):
            if segment not in cur:
                return False, None
            cur = cur[segment]
            continue
        if isinstance(cur, list):
            try:
                idx = int(segment)
            except ValueError:
                return False, None
            if idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
            continue
        return False, None
    return True, cur


# ---------------------------------------------------------------------------
# Per-claim verification
# ---------------------------------------------------------------------------


def _is_finite_scalar(value: Any) -> bool:
    """Return True iff ``value`` is a finite numeric scalar.

    Booleans are accepted (they are valid finite scalars). Strings,
    None, NaN, +/-inf, dicts, and lists are rejected.
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False
    return False


def _verify_claim(
    claim: dict[str, Any],
    discussion: dict[str, Any],
) -> ClaimVerdict:
    """Run G11 verification on one claim entry.

    Verification order:

    0. Skip gate. When the claim carries ``mechanism_required: false``,
       return a verdict with ``passed=True`` and ``skipped=True``
       without consulting the anchor_key_path. Use for forward-
       declared Section III / VI claims whose emitter has not yet
       landed.
    0b. Sprint D delegation. When the claim's anchor_key_path starts
       with ``vignette_coverage.``, return a SKIP verdict. Those
       claims are verified by :mod:`validation.vignette_coverage`
       (Sprint D's inverse-coverage check), not by G11. The Sprint
       VII headline-claim block in claim_anchor_map.yaml uses this
       delegation: ``mechanism_required: true`` triggers Sprint D's
       requirement, while the ``vignette_coverage.*`` anchor path
       routes G11 around the claim so the two gates stay orthogonal.
    1. Path resolution. If the path does not resolve, the claim
       fails with ``unresolved_path``.
    2. Existence check on container values. When the resolved value
       is a list or a dict, the claim passes iff the container is
       non-empty (no ``expected_band`` is applicable). The
       expected_band check is skipped for containers.
    3. Scalar finiteness. When the resolved value is a scalar, it
       must be finite (passes :func:`_is_finite_scalar`).
    4. Expected band. When ``expected_band: [lower, upper]`` is set
       and the value is numeric, the value must fall inside the
       band inclusively.
    5. Expected regime values. When ``expected_regime_values: [...]``
       is set and the value is a string, the string must be a
       member of the list.

    Missing optional fields are not failures: the absence of an
    ``expected_band`` simply skips the band check.
    """
    claim_id = str(claim.get("claim_id", "<unknown>"))
    section = str(claim.get("section", ""))
    path = str(claim.get("anchor_key_path", ""))

    # Step 0 -- mechanism_required gate. The flag defaults to True
    # so existing claims without the flag continue to be verified
    # exactly as before; only entries that explicitly opt out are
    # skipped. The skip is a pass (it doesn't block G11), but
    # carries ``skipped=True`` so the summary distinguishes
    # bypassed claims from genuinely-passing ones.
    if claim.get("mechanism_required") is False:
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=True,
            failure_reason="",
            skipped=True,
        )

    # Step 0b -- Sprint D delegation. Claims whose anchor lives in
    # data_samples/vignette_coverage.json (the Sprint D inverse-
    # coverage artifact) are not G11's territory; their verification
    # flows through :mod:`validation.vignette_coverage` instead.
    # G11 SKIPs them so the orchestrator's two-gate composition
    # (G11 + Sprint D) stays orthogonal. After Sprint D lands, the
    # Section VII headline claims in claim_anchor_map.yaml carry
    # ``mechanism_required: true`` (Sprint D requires a vignette)
    # together with an anchor_key_path starting with
    # ``vignette_coverage.`` (G11 routes around). This branch makes
    # that composition consistent.
    if path.startswith("vignette_coverage."):
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=True,
            failure_reason="anchor delegated to Sprint D vignette_coverage check",
            skipped=True,
        )

    if not path:
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path="",
            passed=False,
            failure_reason="claim is missing anchor_key_path",
        )

    resolved, value = resolve_anchor_path(discussion, path)
    if not resolved:
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=False,
            failure_reason=f"unresolved_path: '{path}' did not dereference in discussion_metrics",
        )

    # Container values: pass iff non-empty (existence check only).
    if isinstance(value, list | dict):
        if not value:
            return ClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason="empty_container: list/dict has zero elements",
            )
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=True,
            resolved_value=f"<{type(value).__name__} of length {len(value)}>",
        )

    # String anchors: regime / label values.
    if isinstance(value, str):
        expected_regimes = claim.get("expected_regime_values")
        if isinstance(expected_regimes, list):
            if value not in expected_regimes:
                return ClaimVerdict(
                    claim_id=claim_id,
                    section=section,
                    anchor_key_path=path,
                    passed=False,
                    resolved_value=value,
                    failure_reason=(f"regime_out_of_set: '{value}' not in {expected_regimes}"),
                )
            return ClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=True,
                resolved_value=value,
            )
        # No regime band -- a bare string is acceptable only as an
        # existence anchor when expected_regime_values is set. Bare
        # strings without that field are reported as failures so
        # the YAML does not silently accept paper-text labels that
        # were meant to be numerical.
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=False,
            resolved_value=value,
            failure_reason=(
                "string_without_regime_set: anchor resolves to a string but the YAML "
                "did not declare expected_regime_values; either the path is wrong or "
                "the claim should set expected_regime_values"
            ),
        )

    # Numeric scalar anchors.
    if not _is_finite_scalar(value):
        return ClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=False,
            resolved_value=value,
            failure_reason=(
                f"non_finite_scalar: resolved value is {value!r} "
                f"(type {type(value).__name__}); G11 requires a finite scalar"
            ),
        )

    band = claim.get("expected_band")
    if isinstance(band, list) and len(band) == 2:
        try:
            lo = float(band[0])
            hi = float(band[1])
        except (TypeError, ValueError):
            return ClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason=f"expected_band_not_numeric: {band!r}",
            )
        if isinstance(value, bool):  # noqa: SIM108 (clearer as if/else than ternary)
            # Booleans pass through scalar finiteness but the band
            # check is meaningless. Treat True as 1, False as 0
            # so the YAML can encode "this claim is a bool" with
            # band [0, 1] if it wants explicit assertion.
            v = 1.0 if value else 0.0
        else:
            v = float(value)
        if v < lo or v > hi:
            return ClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason=(f"value_out_of_band: {v} not in [{lo}, {hi}]"),
            )

    return ClaimVerdict(
        claim_id=claim_id,
        section=section,
        anchor_key_path=path,
        passed=True,
        resolved_value=value,
    )


# ---------------------------------------------------------------------------
# Inverse coverage
# ---------------------------------------------------------------------------


def _inverse_coverage(
    discussion: dict[str, Any],
    claims: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Return ``(passed, unreferenced_names)`` for inverse coverage.

    Walks ``discussion["headline_findings"]`` (which is a dict whose
    keys are named findings) and asserts every key is referenced by
    at least one claim's ``anchor_key_path``. A claim is considered
    a reference iff its path begins with
    ``headline_findings.<name>`` for the given name.

    Note: we deliberately do NOT enforce inverse coverage on the
    deduped ``notable_rue_waste_signatures`` list -- those entries
    are not stable per-archive (the deduped triples shift when
    waste shares move). Existence is enforced by one or more
    claims pointing at the list root; per-entry coverage is not
    required.
    """
    headline = discussion.get("headline_findings") or {}
    if not isinstance(headline, dict):
        return True, []
    referenced: set[str] = set()
    for claim in claims:
        path = str(claim.get("anchor_key_path", ""))
        if not path.startswith("headline_findings."):
            continue
        tail = path[len("headline_findings.") :]
        if not tail:
            continue
        # The first segment after "headline_findings." names the
        # finding the claim references.
        name = tail.split(".", 1)[0]
        referenced.add(name)
    unreferenced = sorted(set(headline.keys()) - referenced)
    return (not unreferenced), unreferenced


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------


def check_claim_coverage(
    *,
    discussion_metrics_path: Path,
    claim_anchor_map_path: Path,
) -> G11Result:
    """Run the G11 gate end-to-end.

    Parameters
    ----------
    discussion_metrics_path
        Path to ``results/figures/discussion_metrics.json`` (or
        equivalent test fixture).
    claim_anchor_map_path
        Path to ``configs/paper/claim_anchor_map.yaml`` (or
        equivalent test fixture).

    Returns
    -------
    G11Result
        With ``passed`` set to the joint AND of every per-claim
        verdict and the inverse-coverage verdict. A test harness
        consumes the per-claim list; the orchestrator consumes
        ``passed`` plus the summary counters.
    """
    anchor_data = load_claim_anchor_map(claim_anchor_map_path)
    claims = list(anchor_data.get("claims", []))

    discussion_path = Path(discussion_metrics_path).resolve()
    if not discussion_path.is_file():
        raise FileNotFoundError(f"discussion_metrics.json not found: {discussion_path}")
    discussion = json.loads(discussion_path.read_text(encoding="utf-8"))
    if not isinstance(discussion, dict):
        raise ValueError(
            f"discussion_metrics.json top-level must be a mapping; got {type(discussion)}"
        )

    verdicts: list[ClaimVerdict] = [_verify_claim(claim, discussion) for claim in claims]

    # Three-way count: passed (genuinely passing), failed (any
    # non-skipped verdict that didn't pass), skipped (mechanism_required:
    # false). The joint gate is (n_failed == 0) AND inverse_coverage,
    # so skipped claims don't block; they're just bookkeeping for the
    # operator.
    n_skipped = sum(1 for v in verdicts if v.skipped)
    n_passed = sum(1 for v in verdicts if v.passed and not v.skipped)
    n_failed = sum(1 for v in verdicts if not v.passed)

    inv_ok, unref = _inverse_coverage(discussion, claims)
    passed = (n_failed == 0) and inv_ok

    return G11Result(
        passed=passed,
        n_claims=len(verdicts),
        n_passed=n_passed,
        n_failed=n_failed,
        verdicts=verdicts,
        inverse_coverage_passed=inv_ok,
        inverse_coverage_unreferenced=unref,
        n_skipped=n_skipped,
    )


# ---------------------------------------------------------------------------
# CLI entry point (for validate_asr.sh)
# ---------------------------------------------------------------------------


def _format_verdict_line(v: ClaimVerdict) -> str:
    """One-line render for stderr diagnostics.

    Status is one of PASS / FAIL / SKIP. SKIP corresponds to either
    a ``mechanism_required: false`` entry (forward-declared claim
    whose emitter has not landed yet) or a claim whose
    ``anchor_key_path`` starts with ``vignette_coverage.`` (Sprint
    D's territory).
    """
    if v.skipped:
        status = "SKIP"
        reason = v.failure_reason or "mechanism_required=false"
    elif v.passed:
        status = "PASS"
        reason = "ok"
    else:
        status = "FAIL"
        reason = v.failure_reason or "(no reason recorded)"
    return f"[G11] {status} {v.claim_id} ({v.section}) {v.anchor_key_path}: {reason}"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns exit code 0 on G11 pass, 1 on failure.
    """
    parser = argparse.ArgumentParser(
        description="G11 claim-coverage attestation",
    )
    parser.add_argument(
        "--discussion-metrics",
        type=Path,
        default=DEFAULT_DISCUSSION_METRICS_PATH,
        help="Path to discussion_metrics.json (default: %(default)s)",
    )
    parser.add_argument(
        "--claim-anchor-map",
        type=Path,
        default=DEFAULT_CLAIM_ANCHOR_MAP_PATH,
        help="Path to claim_anchor_map.yaml (default: %(default)s)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-claim PASS lines; only print FAILs and the summary.",
    )
    args = parser.parse_args(argv)

    try:
        result = check_claim_coverage(
            discussion_metrics_path=args.discussion_metrics,
            claim_anchor_map_path=args.claim_anchor_map,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[G11] ERROR {exc}", file=sys.stderr)
        return 1

    for v in result.verdicts:
        if not v.passed:
            # Genuine failures always go to stderr.
            print(_format_verdict_line(v), file=sys.stderr)
        elif v.skipped:
            # Skipped lines are informational; route to stdout
            # in verbose mode, suppress in quiet mode.
            if not args.quiet:
                print(_format_verdict_line(v))
        elif not args.quiet:
            print(_format_verdict_line(v))

    if not result.inverse_coverage_passed:
        print(
            "[G11] FAIL inverse_coverage: unreferenced headline_findings entries: "
            + ", ".join(result.inverse_coverage_unreferenced),
            file=sys.stderr,
        )

    summary = (
        f"[G11] summary: {result.n_passed}/{result.n_claims} claims passed, "
        f"{result.n_failed} failed, {result.n_skipped} skipped, "
        f"inverse_coverage={'ok' if result.inverse_coverage_passed else 'fail'}"
    )
    if result.passed:
        print(summary)
        return 0
    print(summary, file=sys.stderr)
    return 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
