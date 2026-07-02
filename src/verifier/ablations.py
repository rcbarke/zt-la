"""Verifier feature-ablation grid (Phase 5 Sprint 5.2).

The manuscript Sec. VI promises a six-cell feature-ablation grid over the
Zero-Trust CSI Verifier's Mixture-of-Experts detector: each ablation
trains and evaluates *the same architecture* with the non-selected expert
inputs zeroed/dropped, so the grid isolates which gNB-observable evidence
stream carries which part of the detection signal. This module is the
single source of truth for that grid.

Ablation set
------------
The five single-stream ablations plus the fused detector (``OFFLINE_DEFENSE.md``
Sprint 5.2, manuscript Sec. VI "reported-feedback only / HARQ/BLER only /
channel-reference only / four-stage spatial plausibility only /
OLLA/SALAD-state only / full fusion"):

===========================  =====================  =========================
Canonical ablation name      Active evidence stream MoE expert consuming it
===========================  =====================  =========================
``reported_only``            ``reported``           ``ReportedExpert``
``harq_only``                ``harq_bler``          ``HarqBlerExpert``
``srs_dmrs_only``            ``channel_ref``        ``ChannelRefExpert``
``four_stage_spatial_only``  ``four_stage_spatial`` ``SpatialPlausibilityExpert``
``olla_salad_state_only``    ``controller_state``   ``ControllerStateExpert``
``full_fusion``              all five               all five experts
===========================  =====================  =========================

Naming discipline
-----------------
Several repo documents use slightly different labels for the same cell
(``configs/verifier/README.md`` writes ``fused``; the package docstring
writes ``channel-ref-only`` / ``controller-state-only``). :data:`ABLATION_ALIASES`
maps every such label to the canonical name so a config file and a gate
that spell the same ablation differently still resolve to one cell.

Oracle provenance
-----------------
``srs_dmrs_only`` and ``four_stage_spatial_only`` (and therefore
``full_fusion``) consume :data:`verifier.features.ORACLE_MEDIATED_STREAMS`
evidence; :func:`is_oracle_mediated` reports this so the Phase-6 eval can
stamp ``oracle_mediated: true`` on exactly those cells (RQ2-G4). The three
report-/HARQ-/controller-only ablations are *not* oracle-mediated and give
Foresight a non-oracle detection baseline to diff its cuSense run against.

Purity
------
Pure numpy + the torch-free :mod:`verifier.features` contract. Importing
this module must not pull in torch (``OFFLINE_DEFENSE.md`` Sec. 0.5); the
torch-backed detector lives in :mod:`verifier.models` and consumes these
masks at construction time.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from verifier.features import (
    FEATURE_NAMES,
    FEATURE_STREAMS,
    ORACLE_MEDIATED_STREAMS,
)

__all__ = [
    "ABLATION_ALIASES",
    "ABLATION_NAMES",
    "FEATURE_ABLATIONS",
    "STREAM_ORDER",
    "ablation_provenance",
    "active_streams",
    "apply_feature_mask",
    "feature_mask",
    "is_oracle_mediated",
    "resolve_ablation",
    "stream_active_mask",
]


#: Canonical evidence-stream order. Derived from the insertion order of
#: :data:`verifier.features.FEATURE_STREAMS` so the expert index used by
#: the Sprint 5.2 gating network, the per-expert score vector, and the
#: :func:`stream_active_mask` boolean all share one ordering. Never
#: reorder without bumping the verifier checkpoint contract (it fixes the
#: state-dict expert-key order).
STREAM_ORDER: tuple[str, ...] = tuple(FEATURE_STREAMS.keys())


#: Canonical ablation name -> active evidence streams (in
#: :data:`STREAM_ORDER`). ``full_fusion`` activates every stream; each
#: single-stream ablation activates exactly one.
FEATURE_ABLATIONS: dict[str, tuple[str, ...]] = {
    "reported_only": ("reported",),
    "harq_only": ("harq_bler",),
    "srs_dmrs_only": ("channel_ref",),
    "four_stage_spatial_only": ("four_stage_spatial",),
    "olla_salad_state_only": ("controller_state",),
    "full_fusion": STREAM_ORDER,
}


#: Non-canonical spellings used elsewhere in the repo/manuscript, mapped
#: to their canonical :data:`FEATURE_ABLATIONS` key. Lets a config file
#: (``fused``) and a gate (``full_fusion``) resolve to the same cell.
ABLATION_ALIASES: dict[str, str] = {
    "fused": "full_fusion",
    "full": "full_fusion",
    "all": "full_fusion",
    "reported_feedback_only": "reported_only",
    "harq_bler_only": "harq_only",
    "harq_and_bler_only": "harq_only",
    "channel_ref_only": "srs_dmrs_only",
    "channel_reference_only": "srs_dmrs_only",
    "controller_state_only": "olla_salad_state_only",
    "olla_state_only": "olla_salad_state_only",
    "salad_state_only": "olla_salad_state_only",
}


#: Canonical ablation names in a stable, deterministic order (single
#: streams in :data:`STREAM_ORDER`, then ``full_fusion``). This is the
#: outer-axis order the Sprint 5.3 training driver and Phase-6 eval grid
#: iterate over.
ABLATION_NAMES: tuple[str, ...] = (
    "srs_dmrs_only",
    "four_stage_spatial_only",
    "reported_only",
    "harq_only",
    "olla_salad_state_only",
    "full_fusion",
)


def _validate_registry() -> None:
    """Fail loud on a malformed registry (import-time structural check).

    Guards the three invariants the downstream MoE and gates assume:
    the streams partition :data:`FEATURE_NAMES` exactly (disjoint +
    covering), every ablation references only known streams, and
    ``full_fusion`` activates the whole partition. Raised as a
    ``RuntimeError`` rather than a bare ``assert`` so ``python -O`` cannot
    strip the check.
    """
    covered: list[str] = [f for s in STREAM_ORDER for f in FEATURE_STREAMS[s]]
    if sorted(covered) != sorted(FEATURE_NAMES):
        raise RuntimeError(
            "verifier.ablations: FEATURE_STREAMS does not partition FEATURE_NAMES; "
            f"covered={sorted(covered)!r} names={sorted(FEATURE_NAMES)!r}"
        )
    if len(covered) != len(set(covered)):
        raise RuntimeError("verifier.ablations: evidence streams overlap (not disjoint)")
    for name, streams in FEATURE_ABLATIONS.items():
        unknown = [s for s in streams if s not in FEATURE_STREAMS]
        if unknown:
            raise RuntimeError(
                f"verifier.ablations: ablation {name!r} references unknown stream(s) {unknown!r}"
            )
    if set(FEATURE_ABLATIONS["full_fusion"]) != set(STREAM_ORDER):
        raise RuntimeError("verifier.ablations: full_fusion must activate every stream")


_validate_registry()


def resolve_ablation(name: str) -> str:
    """Return the canonical ablation name for ``name`` (resolving aliases).

    Raises
    ------
    KeyError
        If ``name`` is neither a canonical name nor a known alias.
    """
    if name in FEATURE_ABLATIONS:
        return name
    if name in ABLATION_ALIASES:
        return ABLATION_ALIASES[name]
    known = sorted(set(FEATURE_ABLATIONS) | set(ABLATION_ALIASES))
    raise KeyError(f"unknown ablation {name!r}; known: {known!r}")


def active_streams(name: str) -> tuple[str, ...]:
    """Active evidence streams for ``name``, ordered by :data:`STREAM_ORDER`."""
    streams = set(FEATURE_ABLATIONS[resolve_ablation(name)])
    return tuple(s for s in STREAM_ORDER if s in streams)


def stream_active_mask(name: str, *, stream_order: tuple[str, ...] = STREAM_ORDER) -> np.ndarray:
    """Boolean ``(n_streams,)`` mask over ``stream_order``: active experts.

    Element ``k`` is ``True`` iff expert/stream ``stream_order[k]`` is
    selected by ablation ``name``. This is the per-expert gate mask the
    Sprint 5.2 :class:`verifier.models.ZTCSIVerifier` forward pass uses to
    force inactive experts' mixing weights to zero before renormalizing.
    """
    active = set(active_streams(name))
    return np.array([s in active for s in stream_order], dtype=bool)


def feature_mask(name: str) -> np.ndarray:
    """Boolean ``(n_features,)`` mask over :data:`FEATURE_NAMES`.

    Element ``j`` is ``True`` iff feature ``FEATURE_NAMES[j]`` belongs to
    an active stream under ablation ``name``. Feeding this to
    :func:`apply_feature_mask` implements the manuscript's
    "non-selected expert inputs zeroed/dropped" for the numpy-side
    feature matrix (the torch detector applies the equivalent tensor mask).
    """
    active = set(active_streams(name))
    active_features = {f for s in active for f in FEATURE_STREAMS[s]}
    return np.array([f in active_features for f in FEATURE_NAMES], dtype=bool)


def apply_feature_mask(matrix: np.ndarray, name: str, *, copy: bool = True) -> np.ndarray:
    """Zero the columns of ``matrix`` outside ablation ``name``'s streams.

    Parameters
    ----------
    matrix
        ``(..., n_features)`` feature array in :data:`FEATURE_NAMES`
        column order (e.g. :attr:`verifier.features.FeatureVector.matrix`).
    name
        Ablation name (canonical or alias).
    copy
        When ``True`` (default) operate on a copy; the input is never
        mutated. When ``False`` the caller asserts it owns ``matrix``.

    Returns
    -------
    np.ndarray
        ``matrix`` with non-selected feature columns set to ``0.0``.

    Raises
    ------
    ValueError
        If ``matrix``'s last axis is not ``len(FEATURE_NAMES)``.
    """
    arr = np.asarray(matrix)
    if arr.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(
            f"apply_feature_mask: last axis is {arr.shape[-1]}, expected {len(FEATURE_NAMES)} "
            f"(FEATURE_NAMES order)"
        )
    keep = feature_mask(name)
    out = arr.copy() if copy else arr
    out[..., ~keep] = 0.0
    return out


def is_oracle_mediated(name: str) -> bool:
    """Whether ablation ``name`` consumes any oracle-mediated evidence.

    ``True`` iff an active stream is in
    :data:`verifier.features.ORACLE_MEDIATED_STREAMS`
    (``srs_dmrs_only`` / ``four_stage_spatial_only`` / ``full_fusion``).
    The Phase-6 eval stamps ``oracle_mediated`` from this so Foresight's
    cuSense run has a concrete per-cell diff target (RQ2-G4).
    """
    active = set(active_streams(name))
    return any(s in active for s in ORACLE_MEDIATED_STREAMS)


def ablation_provenance(name: str) -> dict[str, Any]:
    """JSON-serializable provenance block for an ablation cell.

    Sort-friendly plain types (``str`` / ``bool`` / list) so a driver can
    dump it with ``sort_keys=True`` into a byte-stable emit summary.
    """
    canonical = resolve_ablation(name)
    streams = active_streams(canonical)
    features = [f for s in streams for f in FEATURE_STREAMS[s]]
    return {
        "ablation": canonical,
        "requested_name": name,
        "active_streams": list(streams),
        "active_features": features,
        "n_active_streams": len(streams),
        "n_active_features": len(features),
        "oracle_mediated": is_oracle_mediated(canonical),
    }
