"""Phase ASR Analysis Sprint A -- vignette registry loader.

Loads ``configs/paper/vignettes.yaml`` into a list of frozen
:class:`VignetteSpec` records, validates each spec against the
frozen v1 release archive, and cross-references every
``paper_claim_id`` against
``configs/paper/claim_anchor_map.yaml``.

Validation is the entire job of this module
-------------------------------------------
Sprint A's job is to refuse a registry whose entries do not
resolve to real (channel, attack, strength, baseline, seed) tuples
in the materialized v1 cube. The Sprint B emitter must not see a
bogus spec; Sprint D's coverage check must not see an orphan
claim. Both gates fire here first.

Three classes of failure raise distinct exceptions:

1. :class:`VignetteRegistryFormatError` -- the YAML is
   syntactically malformed, missing required fields, or carries
   unknown fields. Fires on file load before any v1 lookup.
2. :class:`VignetteRegistryClaimError` -- a spec's
   ``paper_claim_id`` does not resolve in
   ``claim_anchor_map.yaml``. Fires after the YAML loads, before
   the v1 manifest is consulted.
3. :class:`VignetteRegistryCellError` -- a spec's selector does
   not match any scenario in the frozen v1 release. Fires last,
   when the manifest is consulted.

Schema version
--------------
The YAML carries ``schema_version: "asr_vig.v1"``. Any
column-set, metadata-block, numerology, scheduling-abstraction,
or verifier-features-block change bumps this version (Sprint B
will assert against the dispatched-emit table). For Sprint A,
the loader only requires the major-version match
(``asr_vig.v1``); patch-level bumps within ``asr_vig.v1.X`` are
forward-compatible.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint A -- deliverable
  spec.
* :mod:`attacks.impact.replay` -- the ``FrozenRelease`` and
  scenario-lookup machinery this module composes with.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from attacks.impact.replay import FrozenRelease

__all__ = [
    "EXPECTED_SCHEMA_MAJOR",
    "OPTIONAL_VIGNETTE_FIELDS",
    "REQUIRED_VIGNETTE_FIELDS",
    "VignetteRegistryCellError",
    "VignetteRegistryClaimError",
    "VignetteRegistryError",
    "VignetteRegistryFormatError",
    "VignetteSpec",
    "find_vignette_scenario_entry",
    "load_vignette_registry",
]


# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------


EXPECTED_SCHEMA_MAJOR: str = "asr_vig.v1"
"""Major schema version every vignette YAML must declare."""


REQUIRED_VIGNETTE_FIELDS: frozenset[str] = frozenset(
    {
        "vignette_id",
        "paper_claim_id",
        "paper_figure_ref",
        "channel",
        "attack",
        "strength_field",
        "strength_value",
        "baseline",
        "seed",
        "selective_target_ue_id",
        "mechanism_predicate",
        "predicate_params",
        "caption_short",
        "supplementary",
    }
)
"""Every field a :class:`VignetteSpec` requires. Extra fields
beyond this set (and :data:`OPTIONAL_VIGNETTE_FIELDS`) raise a
format error so a typo cannot silently ignore a setting."""


OPTIONAL_VIGNETTE_FIELDS: frozenset[str] = frozenset(
    {
        "tier",
        "allocator",
        "traffic",
        "mobility",
        "operator_params",
    }
)
"""Optional disambiguator fields. The v1 cube has scenarios that
share ``(channel, attack, strength_field, strength_value,
baseline, seed, selective_target_ue_id)`` but differ in
``tier`` (A vs B), ``allocator`` (pf vs round_robin on multi-UE),
``traffic`` (urllc_low_rate_udp vs embb_saturating in Tier-A
SISO), ``mobility`` (stationary vs mobile_3kmh in Tier-A SISO),
or in operator-specific parameter axes that appear directly in
``scenario_tuple`` (``oscillatory_period_slots`` for the
oscillatory family, ``targeted_tail_predicate_k`` for the
targeted_tail family, future families likewise). Each spec may
pin any subset of these to force a unique manifest match; the
matcher applies each non-``None`` filter in turn. Specs that pin
none of them rely on the underlying cell being unambiguous (true
for synthetic test releases; usually false on the production v1
release).

The ``operator_params`` field is a free-form dict whose keys are
scenario_tuple field names and whose values are the matching
target. This lets future operator-specific axes piggy-back on the
disambiguator mechanism without a YAML-schema bump."""


_STRENGTH_TOL: float = 1e-9
"""Float-equality tolerance for ``strength_value`` matching. Matches
:func:`attacks.impact.replay._select_scenarios` default."""


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VignetteRegistryError(ValueError):
    """Base class for every vignette-registry loader error."""


class VignetteRegistryFormatError(VignetteRegistryError):
    """The registry YAML is malformed, missing required fields, or
    carries unknown fields."""


class VignetteRegistryClaimError(VignetteRegistryError):
    """A vignette's ``paper_claim_id`` does not resolve in the
    claim-anchor map."""


class VignetteRegistryCellError(VignetteRegistryError):
    """A vignette's selector does not match any scenario in the
    frozen v1 release archive."""


# ---------------------------------------------------------------------------
# VignetteSpec dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VignetteSpec:
    """One row of the vignette registry.

    Mirrors :file:`configs/paper/vignettes.yaml` field-for-field.
    Frozen so callers cannot mutate a spec post-validation;
    Sprint B's emitter and Sprint C's figure script accept
    immutable specs by contract.

    Attributes
    ----------
    vignette_id
        Snake-case stable identifier. Used as the filesystem
        basename for the Sprint B JSON
        (``data_samples/<vignette_id>.json``) and the Sprint C
        SVG/PDF/PNG (``data_samples/figures/<vignette_id>.svg``
        etc.). Stable across iterations -- a renumbered or
        renamed vignette gets a fresh ID, not a recycled one,
        so the bit-equality contract of Sprint B/C/G5 holds.
    paper_claim_id
        Cross-reference to the ``claim_id`` in
        ``configs/paper/claim_anchor_map.yaml``. Validated at
        registry load time.
    paper_figure_ref
        Cross-reference to paper Fig. 6 / Fig. 7 panel for the
        four catalog vignettes (e.g. ``"Fig 6a"``,
        ``"Fig 7b"``); ``None`` for vignettes that exist as
        mechanism evidence only.
    channel, attack, strength_field, strength_value, baseline,
    seed, selective_target_ue_id
        Selector tuple that resolves to exactly one scenario in
        the materialized v1 cube. ``selective_target_ue_id`` is
        ``None`` for single-UE and lockstep multi-UE scenarios
        and an integer in ``[0, num_ues)`` for selective-attacker
        multi-UE scenarios.
    mechanism_predicate
        Dispatch key into the Sprint B
        ``vignette_emit.py`` predicate table. Sprint A only
        validates that the string is non-empty; the dispatch
        table's coverage gate fires in Sprint B.
    predicate_params
        Per-vignette predicate threshold overrides. Free-form
        dict; Sprint B's predicate dispatchers consume the
        relevant keys. Default values live in the dispatch table
        so a vignette with no overrides may carry ``{}``.
    caption_short
        One-sentence ASCII summary the Sprint C figure script
        stamps into the SVG metadata block.
    supplementary
        ``True`` for vignettes the team review carries as
        appendix evidence rather than print in the paper; Sprint
        B's ASR-G4 gate excludes supplementary vignettes from
        the close-condition.
    """

    vignette_id: str
    paper_claim_id: str
    paper_figure_ref: str | None
    channel: str
    attack: str
    strength_field: str
    strength_value: float
    baseline: str
    seed: int
    selective_target_ue_id: int | None
    mechanism_predicate: str
    predicate_params: dict[str, Any] = field(default_factory=dict)
    caption_short: str = ""
    supplementary: bool = False
    # ---- Phase ASR Analysis Sprint B disambiguators ---------------
    # The v1 cube has scenarios that share the selector tuple above
    # but differ in tier (A vs B), allocator (pf vs round_robin on
    # multi-UE), traffic (urllc_low_rate_udp vs embb_saturating in
    # Tier-A SISO), or mobility (stationary vs mobile_3kmh in Tier-A
    # SISO). ``operator_params`` is a free-form dict for additional
    # operator-specific axes inside ``scenario_tuple`` (e.g.
    # ``oscillatory_period_slots``, ``targeted_tail_predicate_k``).
    # Each spec field is applied as a filter only when non-None /
    # non-empty.
    tier: str | None = None
    allocator: str | None = None
    traffic: str | None = None
    mobility: str | None = None
    operator_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation. Used by the Sprint B
        emitter to stamp the spec into every artifact's
        ``metadata.vignette_spec`` block."""
        return {
            "vignette_id": str(self.vignette_id),
            "paper_claim_id": str(self.paper_claim_id),
            "paper_figure_ref": (
                None if self.paper_figure_ref is None else str(self.paper_figure_ref)
            ),
            "channel": str(self.channel),
            "attack": str(self.attack),
            "strength_field": str(self.strength_field),
            "strength_value": float(self.strength_value),
            "baseline": str(self.baseline),
            "seed": int(self.seed),
            "selective_target_ue_id": (
                None if self.selective_target_ue_id is None else int(self.selective_target_ue_id)
            ),
            "mechanism_predicate": str(self.mechanism_predicate),
            "predicate_params": _jsonable_predicate_params(self.predicate_params),
            "caption_short": str(self.caption_short),
            "supplementary": bool(self.supplementary),
            "tier": None if self.tier is None else str(self.tier),
            "allocator": None if self.allocator is None else str(self.allocator),
            "traffic": None if self.traffic is None else str(self.traffic),
            "mobility": None if self.mobility is None else str(self.mobility),
            "operator_params": _jsonable_predicate_params(self.operator_params),
        }


def _jsonable_predicate_params(params: dict[str, Any]) -> dict[str, Any]:
    """Coerce a predicate_params dict into JSON-serializable form.

    Numeric values become Python ``int`` or ``float``; string
    values are passed through. The Sprint B emitter writes JSON
    with ``sort_keys=True``; this helper guarantees a stable
    byte representation across reruns.
    """
    out: dict[str, Any] = {}
    for k, v in dict(params).items():
        if isinstance(v, bool):
            out[str(k)] = bool(v)
        elif isinstance(v, int):
            out[str(k)] = int(v)
        elif isinstance(v, float):
            out[str(k)] = float(v)
        elif isinstance(v, str):
            out[str(k)] = str(v)
        elif v is None:
            out[str(k)] = None
        else:
            raise VignetteRegistryFormatError(
                f"predicate_params['{k}'] has unsupported type "
                f"{type(v).__name__} (value={v!r}); supported types are "
                "int, float, str, bool, None"
            )
    return out


# ---------------------------------------------------------------------------
# Claim-anchor map loader (lazy single-pass)
# ---------------------------------------------------------------------------


def _load_claim_ids(claim_anchor_map_path: Path) -> set[str]:
    """Return the set of ``claim_id`` strings from the anchor map.

    The anchor map is consulted exactly once per loader call.
    The full anchor map is not parsed into a dataclass here;
    only the ``claim_id`` set is needed for the registry's
    cross-reference check.
    """
    if not claim_anchor_map_path.is_file():
        raise VignetteRegistryFormatError(
            f"claim_anchor_map.yaml not found at {claim_anchor_map_path}"
        )
    raw = claim_anchor_map_path.read_text(encoding="utf-8")
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise VignetteRegistryFormatError(
            f"failed to parse claim_anchor_map at {claim_anchor_map_path}: {exc}"
        ) from exc
    if not isinstance(doc, dict):
        raise VignetteRegistryFormatError(
            f"claim_anchor_map root at {claim_anchor_map_path} must be a mapping; "
            f"got {type(doc).__name__}"
        )
    claims = doc.get("claims", [])
    if not isinstance(claims, list):
        raise VignetteRegistryFormatError(
            f"claim_anchor_map 'claims' at {claim_anchor_map_path} must be a list; "
            f"got {type(claims).__name__}"
        )
    out: set[str] = set()
    for i, entry in enumerate(claims):
        if not isinstance(entry, dict):
            raise VignetteRegistryFormatError(
                f"claim_anchor_map entry [{i}] must be a mapping; got {type(entry).__name__}"
            )
        cid = entry.get("claim_id")
        if not isinstance(cid, str) or not cid:
            raise VignetteRegistryFormatError(
                f"claim_anchor_map entry [{i}] missing or empty 'claim_id'"
            )
        out.add(cid)
    return out


# ---------------------------------------------------------------------------
# YAML parsing -> VignetteSpec
# ---------------------------------------------------------------------------


def _parse_vignette_entry(
    raw: dict[str, Any],
    *,
    source: Path,
    index: int,
) -> VignetteSpec:
    """Build a :class:`VignetteSpec` from one YAML entry.

    Validates that the entry contains exactly
    :data:`REQUIRED_VIGNETTE_FIELDS` (no missing, no extra) and
    that each field has the expected type. Raises
    :class:`VignetteRegistryFormatError` with a directed message
    on any mismatch.
    """
    if not isinstance(raw, dict):
        raise VignetteRegistryFormatError(
            f"vignettes[{index}] in {source} must be a mapping; got {type(raw).__name__}"
        )
    keys = set(raw.keys())
    missing = REQUIRED_VIGNETTE_FIELDS - keys
    extra = keys - REQUIRED_VIGNETTE_FIELDS - OPTIONAL_VIGNETTE_FIELDS
    if missing or extra:
        problems: list[str] = []
        if missing:
            problems.append(f"missing fields {sorted(missing)!r}")
        if extra:
            problems.append(f"unknown fields {sorted(extra)!r}")
        raise VignetteRegistryFormatError(f"vignettes[{index}] in {source}: {'; '.join(problems)}")

    # Per-field type coercion with directed errors.
    def _require_str(field_name: str) -> str:
        v = raw[field_name]
        if not isinstance(v, str) or not v:
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a non-empty string; got {v!r}"
            )
        return v

    def _opt_str(field_name: str) -> str | None:
        v = raw[field_name]
        if v is None:
            return None
        if not isinstance(v, str):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a "
                f"string or null; got {type(v).__name__}"
            )
        return v

    def _require_number(field_name: str) -> float:
        v = raw[field_name]
        # PyYAML parses ``9`` as int and ``9.0`` as float; both are
        # valid here. ``True``/``False`` are ints in Python so we
        # screen them out.
        if isinstance(v, bool) or not isinstance(v, (int | float)):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a "
                f"number; got {type(v).__name__}"
            )
        return float(v)

    def _require_int(field_name: str) -> int:
        v = raw[field_name]
        if isinstance(v, bool) or not isinstance(v, int):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be an "
                f"int; got {type(v).__name__}"
            )
        return int(v)

    def _opt_int(field_name: str) -> int | None:
        v = raw[field_name]
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be an "
                f"int or null; got {type(v).__name__}"
            )
        return int(v)

    def _require_bool(field_name: str) -> bool:
        v = raw[field_name]
        if not isinstance(v, bool):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a "
                f"bool; got {type(v).__name__}"
            )
        return bool(v)

    def _require_dict(field_name: str) -> dict[str, Any]:
        v = raw[field_name]
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a "
                f"mapping; got {type(v).__name__}"
            )
        return dict(v)

    vignette_id = _require_str("vignette_id")
    paper_claim_id = _require_str("paper_claim_id")
    paper_figure_ref = _opt_str("paper_figure_ref")
    channel = _require_str("channel")
    attack = _require_str("attack")
    strength_field = _require_str("strength_field")
    strength_value = _require_number("strength_value")
    baseline = _require_str("baseline")
    seed = _require_int("seed")
    selective_target_ue_id = _opt_int("selective_target_ue_id")
    mechanism_predicate = _require_str("mechanism_predicate")
    predicate_params = _jsonable_predicate_params(_require_dict("predicate_params"))
    caption_short = _opt_str("caption_short") or ""
    supplementary = _require_bool("supplementary")

    # Optional disambiguator fields (Sprint B). Each is read with
    # ``raw.get`` rather than ``raw[name]`` so an omitted YAML key
    # falls through cleanly to None; an explicit ``null`` is also
    # treated as "do not filter on this field".
    def _opt_str_with_default(field_name: str) -> str | None:
        v = raw.get(field_name)
        if v is None:
            return None
        if not isinstance(v, str):
            raise VignetteRegistryFormatError(
                f"vignettes[{index}].{field_name} in {source} must be a "
                f"string or null; got {type(v).__name__}"
            )
        return v

    tier = _opt_str_with_default("tier")
    allocator = _opt_str_with_default("allocator")
    traffic = _opt_str_with_default("traffic")
    mobility = _opt_str_with_default("mobility")

    # operator_params: optional dict for operator-specific
    # scenario_tuple axes (e.g. oscillatory_period_slots,
    # targeted_tail_predicate_k). Empty/missing means "no extra
    # filter".
    raw_op_params = raw.get("operator_params")
    if raw_op_params is None:
        operator_params: dict[str, Any] = {}
    elif isinstance(raw_op_params, dict):
        operator_params = _jsonable_predicate_params(raw_op_params)
    else:
        raise VignetteRegistryFormatError(
            f"vignettes[{index}].operator_params in {source} must be a "
            f"mapping or null; got {type(raw_op_params).__name__}"
        )

    return VignetteSpec(
        vignette_id=vignette_id,
        paper_claim_id=paper_claim_id,
        paper_figure_ref=paper_figure_ref,
        channel=channel,
        attack=attack,
        strength_field=strength_field,
        strength_value=strength_value,
        baseline=baseline,
        seed=seed,
        selective_target_ue_id=selective_target_ue_id,
        mechanism_predicate=mechanism_predicate,
        predicate_params=predicate_params,
        caption_short=caption_short,
        supplementary=supplementary,
        tier=tier,
        allocator=allocator,
        traffic=traffic,
        mobility=mobility,
        operator_params=operator_params,
    )


# ---------------------------------------------------------------------------
# Scenario lookup against the frozen release
# ---------------------------------------------------------------------------


def find_vignette_scenario_entry(
    release: FrozenRelease,
    spec: VignetteSpec,
) -> dict[str, Any]:
    """Return the single manifest scenario entry that matches ``spec``.

    The selector tuple (channel, attack, strength_field,
    strength_value, baseline, seed, selective_target_ue_id) must
    resolve to exactly one non-errored scenario in the v1
    manifest. Multiple matches or zero matches both raise
    :class:`VignetteRegistryCellError` with a directed message.

    Returned entry is the raw manifest dict (mirrors the form
    consumed by :mod:`attacks.impact.replay`). Sprint A uses this
    only to attest the spec resolves; Sprint B uses it to read
    ``slot_count`` and resolve the shard path.

    Errored scenarios (``error != None``) are skipped (mirrors
    ``replay._select_scenarios``); an errored shard cannot serve
    as a vignette because the JSON it would attest is empty.
    """
    matches: list[dict[str, Any]] = []
    for entry in release.manifest.get("scenarios", []):
        if entry.get("error") is not None:
            continue
        # Top-level ``tier`` filter (Phase ASR Analysis Sprint B).
        # ``tier`` lives on the manifest entry itself, not inside
        # ``scenario_tuple`` (mirrors the convention in
        # :mod:`attacks.impact.per_attack_metrics`).
        if spec.tier is not None and entry.get("tier") != spec.tier:
            continue
        tup = entry.get("scenario_tuple", {})
        if tup.get("channel") != spec.channel:
            continue
        if tup.get("attack") != spec.attack:
            continue
        if tup.get("baseline") != spec.baseline:
            continue
        # Strength field name must match (e.g. "strength_db" vs
        # "amplitude_db" vs "p_flip"). The generator stamps the
        # field name into scenario_tuple; if a spec names the wrong
        # field for an attack, this catches it.
        if tup.get("strength_field") != spec.strength_field:
            continue
        try:
            sv = float(tup.get("strength_value"))
        except (TypeError, ValueError):
            continue
        if abs(sv - float(spec.strength_value)) > _STRENGTH_TOL:
            continue
        if int(tup.get("seed", -1)) != int(spec.seed):
            continue
        sel = tup.get("selective_target_ue_id")
        # Normalize None / missing to None for the comparison.
        sel_norm = None if sel is None else int(sel)
        spec_sel = None if spec.selective_target_ue_id is None else int(spec.selective_target_ue_id)
        if sel_norm != spec_sel:
            continue
        # Disambiguator filters (Phase ASR Analysis Sprint B).
        # ``allocator`` / ``traffic`` / ``mobility`` live inside
        # ``scenario_tuple``. Each filter applies only when the
        # spec pins a non-None value.
        if spec.allocator is not None and tup.get("allocator") != spec.allocator:
            continue
        if spec.traffic is not None and tup.get("traffic") != spec.traffic:
            continue
        if spec.mobility is not None and tup.get("mobility") != spec.mobility:
            continue
        # Operator-specific parameter filters (e.g.
        # ``oscillatory_period_slots``, ``targeted_tail_predicate_k``).
        # Each (key, value) pair in ``operator_params`` must match
        # the same key in ``scenario_tuple``. Applied to the attacked
        # leg only; the null leg's ``scenario_tuple`` carries ``null``
        # for these fields by convention, so the null-leg matcher
        # (:func:`vignette_loader._filter_null_candidates`) does not
        # apply this filter.
        op_param_mismatch = False
        for op_key, op_val in spec.operator_params.items():
            if tup.get(op_key) != op_val:
                op_param_mismatch = True
                break
        if op_param_mismatch:
            continue
        matches.append(entry)

    if not matches:
        raise VignetteRegistryCellError(
            f"vignette {spec.vignette_id!r} does not resolve in the v1 "
            f"manifest: no scenario matches "
            f"(channel={spec.channel!r}, attack={spec.attack!r}, "
            f"strength_field={spec.strength_field!r}, "
            f"strength_value={spec.strength_value!r}, "
            f"baseline={spec.baseline!r}, seed={spec.seed!r}, "
            f"selective_target_ue_id={spec.selective_target_ue_id!r})"
        )
    if len(matches) > 1:
        raise VignetteRegistryCellError(
            f"vignette {spec.vignette_id!r} ambiguous in the v1 manifest: "
            f"{len(matches)} scenarios match the selector tuple. "
            f"The generator's scenario_id construction should make every "
            f"selector tuple unique; this indicates a manifest defect."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Public API: load_vignette_registry
# ---------------------------------------------------------------------------


def load_vignette_registry(
    registry_path: Path,
    *,
    claim_anchor_map_path: Path,
    release: FrozenRelease | None = None,
) -> list[VignetteSpec]:
    """Load and validate the vignette registry.

    Three-stage validation:

    1. Parse the YAML, check the schema version, build a
       :class:`VignetteSpec` per entry. Raises
       :class:`VignetteRegistryFormatError` on any malformed entry.
    2. Cross-reference every spec's ``paper_claim_id`` against
       the claim-anchor map. Raises
       :class:`VignetteRegistryClaimError` on a dangling reference.
    3. If ``release`` is non-None, resolve every spec's selector
       tuple to a manifest entry via
       :func:`find_vignette_scenario_entry`. Raises
       :class:`VignetteRegistryCellError` on a missing or ambiguous
       match.

    Parameters
    ----------
    registry_path
        Path to ``configs/paper/vignettes.yaml``.
    claim_anchor_map_path
        Path to ``configs/paper/claim_anchor_map.yaml``. Consulted
        for the ``paper_claim_id`` cross-reference check.
    release
        Optional frozen release. When None, only stages 1 and 2
        fire; the caller is responsible for stage 3. This is the
        seam Sprint B's emitter uses to load the registry once
        and then iterate over specs.

    Returns
    -------
    list[VignetteSpec]
        Validated specs, in YAML order. Duplicate ``vignette_id``
        values raise :class:`VignetteRegistryFormatError`.
    """
    if not registry_path.is_file():
        raise VignetteRegistryFormatError(f"vignette registry not found at {registry_path}")
    raw = registry_path.read_text(encoding="utf-8")
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise VignetteRegistryFormatError(
            f"failed to parse vignette registry at {registry_path}: {exc}"
        ) from exc
    if not isinstance(doc, dict):
        raise VignetteRegistryFormatError(
            f"vignette registry root at {registry_path} must be a mapping; got {type(doc).__name__}"
        )
    schema_version = doc.get("schema_version", "")
    if not isinstance(schema_version, str) or not schema_version.startswith(EXPECTED_SCHEMA_MAJOR):
        raise VignetteRegistryFormatError(
            f"vignette registry {registry_path} schema_version "
            f"{schema_version!r} must start with "
            f"{EXPECTED_SCHEMA_MAJOR!r}"
        )
    entries_raw = doc.get("vignettes", [])
    if not isinstance(entries_raw, list):
        raise VignetteRegistryFormatError(
            f"vignette registry {registry_path} 'vignettes' must be a list; "
            f"got {type(entries_raw).__name__}"
        )
    if not entries_raw:
        raise VignetteRegistryFormatError(
            f"vignette registry {registry_path} 'vignettes' list is empty; "
            f"at least one vignette must be declared"
        )

    # Stage 1: format
    specs: list[VignetteSpec] = []
    seen_ids: set[str] = set()
    for i, entry in enumerate(entries_raw):
        spec = _parse_vignette_entry(entry, source=registry_path, index=i)
        if spec.vignette_id in seen_ids:
            raise VignetteRegistryFormatError(
                f"vignette registry {registry_path} has duplicate "
                f"vignette_id {spec.vignette_id!r} at index {i}"
            )
        seen_ids.add(spec.vignette_id)
        specs.append(spec)

    # Stage 2: claim cross-reference
    claim_ids = _load_claim_ids(claim_anchor_map_path)
    for spec in specs:
        if spec.paper_claim_id not in claim_ids:
            raise VignetteRegistryClaimError(
                f"vignette {spec.vignette_id!r} references paper_claim_id "
                f"{spec.paper_claim_id!r} which is not declared in "
                f"{claim_anchor_map_path}"
            )

    # Stage 3: v1 cube cross-reference (optional)
    if release is not None:
        for spec in specs:
            # Side effect only -- the entry itself is not returned
            # by load_vignette_registry; the loader's job is to
            # refuse off-cube specs.
            find_vignette_scenario_entry(release, spec)

    return specs
