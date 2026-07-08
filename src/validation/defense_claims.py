"""Phase 8 Sprint 8.4 -- DEF-G5 defense claim-coverage core (pure).

The Sprint-8.4 spec extends ``configs/paper/claim_anchor_map.yaml`` with
a top-level ``defense_claims:`` list whose ``anchor_key_path`` entries
resolve into ``defense_metrics.json`` (Section V defense sentences).
This module is the pure verification core for those claims; Sprint 8.5
wires :func:`check_defense_claim_coverage` into ``validate_defense.sh``
as the DEF-G5 gate. It is deliberately parallel to -- and independent
of -- the G11 machinery in :mod:`validation.claim_coverage`: G11 keeps
reading only the ``claims:`` list against ``discussion_metrics.json``,
so adding ``defense_claims:`` cannot perturb the frozen ASR gates.

Checks
------
1. Every defense claim's ``anchor_key_path`` resolves in the defense
   metrics dict (dotted paths; list indices supported via
   :func:`validation.claim_coverage.resolve_anchor_path`).
2. Resolved scalars are finite (bools and non-empty strings pass;
   ``None`` / NaN / ``"n/a"`` fail); containers pass iff non-empty.
3. ``expected_band: [lo, hi]`` holds inclusively when set and the value
   is numeric (bands are skipped when ``enforce_bands=False`` -- the
   structural mode the Sprint-8.4 unit tests run on synthetic metrics).
4. Inverse coverage: every key under
   ``headline_defense_findings`` is referenced by at least one defense
   claim (no dead values -- the Sprint-8.4 mandate). The
   ``notable_rue_reduction_signatures`` list only needs one claim at
   its root (entries are not stable per-archive, mirroring the G11
   treatment of ``notable_rue_waste_signatures``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from validation.claim_coverage import resolve_anchor_path

__all__ = [
    "DefenseClaimResult",
    "DefenseClaimVerdict",
    "check_defense_claim_coverage",
    "load_defense_claims",
]

_HEADLINE_BLOCK = "headline_defense_findings"


@dataclass(frozen=True)
class DefenseClaimVerdict:
    """Per-claim DEF-G5 verdict (mirrors the G11 ClaimVerdict shape)."""

    claim_id: str
    section: str
    anchor_key_path: str
    passed: bool
    resolved_value: Any = None
    failure_reason: str = ""


@dataclass(frozen=True)
class DefenseClaimResult:
    """DEF-G5 result: per-claim verdicts + inverse coverage."""

    passed: bool
    n_claims: int
    n_passed: int
    n_failed: int
    verdicts: list[DefenseClaimVerdict] = field(default_factory=list)
    inverse_coverage_passed: bool = True
    inverse_coverage_unreferenced: list[str] = field(default_factory=list)


def load_defense_claims(path: Path) -> list[dict[str, Any]]:
    """Parse the ``defense_claims:`` list out of the claim-anchor YAML.

    Raises ``FileNotFoundError`` when the YAML is absent and
    ``ValueError`` when it parses but carries no ``defense_claims``
    list (the Sprint-8.4 extension is mandatory once the defense
    artifacts exist -- a silent empty list would let dead values hide).
    """
    import yaml

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"claim_anchor_map.yaml not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"claim_anchor_map.yaml is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"claim_anchor_map.yaml top-level must be a mapping; got {type(data)}")
    claims = data.get("defense_claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError(
            "claim_anchor_map.yaml must carry a non-empty top-level "
            "``defense_claims:`` list (Sprint 8.4 extension)."
        )
    return [dict(c) for c in claims]


def _is_passing_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return math.isfinite(float(value))
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in ("n/a", "nan", "none")
    return False


def _verify_defense_claim(
    claim: dict[str, Any],
    metrics: dict[str, Any],
    *,
    enforce_bands: bool,
) -> DefenseClaimVerdict:
    claim_id = str(claim.get("claim_id", "<unknown>"))
    section = str(claim.get("section", ""))
    path = str(claim.get("anchor_key_path", ""))
    if not path:
        return DefenseClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path="",
            passed=False,
            failure_reason="claim is missing anchor_key_path",
        )
    resolved, value = resolve_anchor_path(metrics, path)
    if not resolved:
        return DefenseClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=False,
            failure_reason=(f"unresolved_path: '{path}' did not dereference in defense_metrics"),
        )
    if isinstance(value, list | dict):
        if not value:
            return DefenseClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason="empty_container: anchor resolved to an empty list/dict",
            )
        return DefenseClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=True,
            resolved_value=f"<container: n={len(value)}>",
        )
    if not _is_passing_scalar(value):
        return DefenseClaimVerdict(
            claim_id=claim_id,
            section=section,
            anchor_key_path=path,
            passed=False,
            resolved_value=value,
            failure_reason=f"non_finite_value: {value!r}",
        )
    band = claim.get("expected_band")
    if enforce_bands and isinstance(band, list | tuple) and len(band) == 2:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return DefenseClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason=f"band_on_non_numeric: {value!r} vs band {band!r}",
            )
        lo, hi = float(band[0]), float(band[1])
        v = float(value)
        if not (lo <= v <= hi):
            return DefenseClaimVerdict(
                claim_id=claim_id,
                section=section,
                anchor_key_path=path,
                passed=False,
                resolved_value=value,
                failure_reason=f"value_out_of_band: {v} not in [{lo}, {hi}]",
            )
    return DefenseClaimVerdict(
        claim_id=claim_id,
        section=section,
        anchor_key_path=path,
        passed=True,
        resolved_value=value,
    )


def _inverse_coverage(
    metrics: dict[str, Any],
    claims: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    headline = metrics.get(_HEADLINE_BLOCK) or {}
    if not isinstance(headline, dict):
        return True, []
    referenced: set[str] = set()
    for claim in claims:
        path = str(claim.get("anchor_key_path", ""))
        prefix = _HEADLINE_BLOCK + "."
        if not path.startswith(prefix):
            continue
        tail = path[len(prefix) :]
        if tail:
            referenced.add(tail.split(".", 1)[0])
    unreferenced = sorted(set(headline.keys()) - referenced)
    return (not unreferenced), unreferenced


def check_defense_claim_coverage(
    *,
    defense_metrics_path: Path,
    claim_anchor_map_path: Path,
    enforce_bands: bool = True,
) -> DefenseClaimResult:
    """Run the DEF-G5 defense claim-coverage check end-to-end.

    ``enforce_bands=False`` runs the structural mode (paths resolve,
    values finite, no dead findings) that the Sprint-8.4 unit tests
    exercise on synthetic metrics; the Sprint-8.5 gate runs the default
    banded mode against the real ``defense_metrics.json``.
    """
    claims = load_defense_claims(claim_anchor_map_path)
    metrics_path = Path(defense_metrics_path).resolve()
    if not metrics_path.is_file():
        raise FileNotFoundError(f"defense_metrics.json not found: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError(f"defense_metrics.json top-level must be a mapping; got {type(metrics)}")

    verdicts = [
        _verify_defense_claim(claim, metrics, enforce_bands=enforce_bands) for claim in claims
    ]
    n_passed = sum(1 for v in verdicts if v.passed)
    n_failed = len(verdicts) - n_passed
    inv_ok, unref = _inverse_coverage(metrics, claims)
    return DefenseClaimResult(
        passed=(n_failed == 0) and inv_ok,
        n_claims=len(verdicts),
        n_passed=n_passed,
        n_failed=n_failed,
        verdicts=verdicts,
        inverse_coverage_passed=inv_ok,
        inverse_coverage_unreferenced=unref,
    )
