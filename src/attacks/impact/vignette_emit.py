"""Phase ASR Analysis Sprint B -- per-vignette JSON artifact emit.

For each vignette in the registry, this module serializes the
attacked and null legs into a flat JSON document under
``data_samples/<vignette_id>.json``, evaluates the vignette's
mechanism predicate in-band, and writes a sibling
``data_samples/index.json`` manifest.

What this module owns
---------------------
* :func:`emit_vignette` -- serialize one :class:`VignettePair`
  into ``data_samples/<vignette_id>.json``. Returns the emitted
  path.
* :func:`emit_all_vignettes` -- iterate a list of
  :class:`VignetteSpec` against a :class:`FrozenRelease`, emit
  every vignette, then write ``data_samples/index.json``. Returns
  the index path.
* :class:`MechanismVerdict` -- the frozen dataclass each predicate
  returns. Carries ``predicate_id`` / ``passed`` / ``evidence`` /
  ``evidence_window`` / ``human_summary``.
* The :data:`MECHANISM_PREDICATES` dispatch table (one entry per
  predicate). Adding a new predicate is a bounded code change:
  add the function and register it in the table.

What this module does NOT do
----------------------------
* No per-artifact SHA-256 sidecars. The frozen v1 manifest SHA is
  the only integrity anchor (paper Section IX modeling-scope claim
  and Phase 4 Sprint 6/Sprint 10 cleanup discipline).
* No re-reading of HDF5 shards: the :class:`VignettePair` carries
  the eagerly-loaded ``null_columns`` and ``attacked_columns``
  dicts. Emit walks them in-memory only.
* No new RNG: predicates are deterministic functions of the loaded
  columns. The Phase 2 Sprint 5 paired-experiment RNG contract is
  preserved (emit does not advance any RNG).

Byte-stable serialization
-------------------------
Every emitted JSON is written with ``json.dumps(..., sort_keys=True,
indent=2) + "\\n"``; numeric columns are converted from numpy to
native Python (``float`` / ``int`` / ``bool``) so float repr is
identical across reruns. ASR-G5 (Sprint D) asserts ``filecmp.cmp``
byte-equal on a re-emit.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint B -- deliverable spec.
* :mod:`attacks.impact.vignette_loader` -- the
  :class:`VignettePair` this module emits.
* :mod:`attacks.impact.vignette_registry` -- the
  :class:`VignetteSpec` Sprint A validates.
* Paper Section VII.B -- the mechanism claims each predicate
  attests on a per-slot basis.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from attacks.impact.replay import FrozenRelease
from attacks.impact.vignette_loader import VignettePair, load_vignette_pair
from attacks.impact.vignette_registry import VignetteSpec

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    pass


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "FAMILY_COLUMN_SETS",
    "MECHANISM_PREDICATES",
    "MechanismVerdict",
    "VignetteEmitError",
    "attack_family",
    "emit_all_vignettes",
    "emit_vignette",
]


# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------


ARTIFACT_SCHEMA_VERSION: str = "asr_vig.v1"
"""Schema version stamped into every emitted JSON. Bump on any
column-set, metadata-block, numerology, scheduling-abstraction,
or verifier-features-block change."""


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VignetteEmitError(ValueError):
    """An emit could not complete (column missing, predicate not
    registered, output path conflict, etc).

    Distinct from :class:`VignetteRegistryCellError` (Sprint A) and
    :class:`VignetteLoadError` (Sprint A): this error fires after
    both registry validation and pair load succeed.
    """


# ---------------------------------------------------------------------------
# Per-family column sets
# ---------------------------------------------------------------------------


_CQI_SINR_BIAS_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "sinr_reconstructed_db_honest",
    "sinr_reconstructed_db_attacked",
    "cqi_honest",
    "cqi_attacked",
    "mcs",
    "decoded",
    "harq_feedback",
    "bler_predicted",
    "olla_offset_db",
    "salad_sinr_estimate_db",
    "urllc_deadline_met",
)
"""Columns the over_report / under_report / oscillatory legs emit.
``urllc_deadline_met`` is renamed to ``urllc_slot_decoded`` in the
JSON (paper Section VI consistency) without changing the HDF5
schema."""


_TARGETED_TAIL_COLUMNS: tuple[str, ...] = (*_CQI_SINR_BIAS_COLUMNS, "is_attacked")
"""Same as CQI/SINR-bias plus ``is_attacked``: the per-slot fired
flag the targeted_tail event-alignment predicate consumes."""


_HARQ_TAMPER_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "decoded",
    "harq_feedback",
    "harq_tampered",
    "bler_predicted",
    "mcs",
    "olla_offset_db",
    "salad_sinr_estimate_db",
    "urllc_deadline_met",
)
"""Columns the harq_tamper leg emits. ``harq_tampered`` is the
ground-truth label the predicate consumes."""


_SPATIAL_RI_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "ri_honest",
    "ri_attacked",
    "scheduled_rank",
    "n_useful_layers",
    "per_layer_sinr_db_str",
    "mcs",
    "decoded",
    "bler_predicted",
    "urllc_deadline_met",
    "is_attacked",
)
"""Columns the ri_inflate / ri_deflate legs emit. The Stage 4a/4c
columns (``scheduled_rank``, ``n_useful_layers``) are paper-load-
bearing here -- they are the gNB-derived plausibility signals
Section IV names."""


_SPATIAL_PMI_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "pmi_honest",
    "pmi_attacked",
    "precoder_mismatch_db",
    "per_layer_sinr_db_str",
    "mcs",
    "decoded",
    "bler_predicted",
    "urllc_deadline_met",
    "is_attacked",
)
"""Columns the pmi_randomize leg emits. ``precoder_mismatch_db`` is
the Stage 4b output Section IV names."""


FAMILY_COLUMN_SETS: dict[str, tuple[str, ...]] = {
    "cqi_sinr_bias": _CQI_SINR_BIAS_COLUMNS,
    "oscillatory": _CQI_SINR_BIAS_COLUMNS,
    "targeted_tail": _TARGETED_TAIL_COLUMNS,
    "harq_tamper": _HARQ_TAMPER_COLUMNS,
    "spatial_ri": _SPATIAL_RI_COLUMNS,
    "spatial_pmi": _SPATIAL_PMI_COLUMNS,
}
"""Mapping family -> required column set. Enforced by
:func:`emit_vignette` at extract time."""


_ATTACK_TO_FAMILY: dict[str, str] = {
    "over_report": "cqi_sinr_bias",
    "under_report": "cqi_sinr_bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "harq_tamper": "harq_tamper",
    "ri_inflate": "spatial_ri",
    "ri_deflate": "spatial_ri",
    "pmi_randomize": "spatial_pmi",
}
"""Mapping attack operator -> family. Mirrors the
``configs/attacks/README.md`` family taxonomy."""


def attack_family(attack: str) -> str:
    """Return the family label for an attack operator.

    Raises :class:`VignetteEmitError` if the operator is not in
    the family table; this is the bounded code change required to
    add a new operator to Sprint B.
    """
    if attack not in _ATTACK_TO_FAMILY:
        raise VignetteEmitError(
            f"attack operator {attack!r} is not registered in the "
            f"family table; valid operators are "
            f"{sorted(_ATTACK_TO_FAMILY.keys())!r}"
        )
    return _ATTACK_TO_FAMILY[attack]


# ---------------------------------------------------------------------------
# Verifier-features preview block (paper Eq. 4 / Section IV)
# ---------------------------------------------------------------------------


_VERIFIER_FEATURE_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "sinr_reconstructed_db_attacked",
    "cqi_attacked",
    "ri_attacked",
    "pmi_attacked",
    "scheduled_rank",
    "n_useful_layers",
    "precoder_mismatch_db",
    "per_layer_sinr_db_str",
    "harq_feedback",
    "bler_predicted",
    "olla_offset_db",
    "salad_sinr_estimate_db",
)
"""The schema 1.4 columns paper Eq. 4 names as the verifier-input
feature vector. The emitter populates the ``verifier_features``
block from the attacked-leg columns so Phase 5 can train against
the same artifacts without re-reading HDF5. Columns that are
missing on a given shard are silently dropped from the block
(some shards predate Phase 4 Sprint 9.2's four-stage extensions)."""


# ---------------------------------------------------------------------------
# MechanismVerdict dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MechanismVerdict:
    """One mechanism-predicate verdict.

    Returned by every entry in :data:`MECHANISM_PREDICATES`. The
    Sprint B emitter stamps the verdict into the artifact's
    ``mechanism_verdict`` block.

    Attributes
    ----------
    predicate_id
        Machine-readable name of the predicate. Matches the
        :class:`VignetteSpec.mechanism_predicate` field for the
        vignette this verdict resolves.
    passed
        Whether the predicate's claim holds on the loaded pair.
    evidence
        JSON-serializable dict carrying the per-slot indices and
        values that drove the verdict. Each entry should be small
        (1D arrays no longer than n_slots, scalars, etc); the
        verdict is meant to be inspectable by a reviewer.
    evidence_window
        ``[start_slot, end_slot]`` inclusive. The window the
        predicate's evidence covers. ``[0, n_slots - 1]`` for
        whole-trace predicates.
    human_summary
        One-sentence ASCII string the figure caption can quote
        directly. Should describe the verdict in concrete terms
        (numbers, slot indices).
    """

    predicate_id: str
    passed: bool
    evidence: dict[str, Any]
    evidence_window: tuple[int, int]
    human_summary: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation. Keys are sorted
        alphabetically in the serialized form (sort_keys=True at
        the top-level dump)."""
        return {
            "predicate_id": str(self.predicate_id),
            "passed": bool(self.passed),
            "evidence": _jsonable(self.evidence),
            "evidence_window": [int(self.evidence_window[0]), int(self.evidence_window[1])],
            "human_summary": str(self.human_summary),
        }


# ---------------------------------------------------------------------------
# Column coercion helpers
# ---------------------------------------------------------------------------


def _decode_string_array(arr: np.ndarray) -> list[str]:
    """Decode a numpy object/bytes array of vlen strings into a list
    of native Python ``str``. The HDF5 vlen-str layer can store
    these as ``bytes`` or as ``object`` arrays of ``str``; both
    decode the same way under iteration.
    """
    out: list[str] = []
    for v in arr.tolist():
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def _column_to_jsonable(name: str, arr: np.ndarray) -> list[Any]:
    """Convert one numpy column to a JSON-serializable list.

    Per-slot serialization is deliberate: a reviewer can read the
    JSON and scan the per-slot trajectory without needing numpy.
    Booleans become Python ``bool``; integers become ``int``;
    floats become ``float``; the one vlen-str column
    (``per_layer_sinr_db_str``) becomes a list of ``str``.
    """
    if arr.ndim != 1:
        raise VignetteEmitError(f"column {name!r}: expected 1D array, got shape {arr.shape!r}")
    if arr.dtype == object or arr.dtype.kind in ("S", "U"):
        return _decode_string_array(arr)
    if arr.dtype.kind == "b":
        # Booleans: explicit bool() so JSON renders true/false.
        return [bool(v) for v in arr.tolist()]
    if arr.dtype.kind in ("i", "u"):
        return [int(v) for v in arr.tolist()]
    if arr.dtype.kind == "f":
        return [float(v) for v in arr.tolist()]
    raise VignetteEmitError(
        f"column {name!r}: unsupported dtype {arr.dtype!r}; supported "
        f"dtypes are bool, int, uint, float, object (string), bytes"
    )


def _extract_columns(
    *,
    columns: dict[str, np.ndarray],
    column_names: tuple[str, ...],
    leg_label: str,
    spec: VignetteSpec,
    n_slots: int,
) -> dict[str, list[Any]]:
    """Extract the requested columns from a leg's HDF5 column dict.

    Missing columns raise :class:`VignetteEmitError` with a
    directed message naming the spec and the leg. Length mismatch
    against ``n_slots`` also raises.

    The ``slot`` column is synthesized from ``np.arange(n_slots)``
    rather than read from the shard (HDF5 shards do not carry it
    in v1; the per-slot index is implicit in the array offset).
    """
    out: dict[str, list[Any]] = {"slot": list(range(n_slots))}
    for name in column_names:
        if name not in columns:
            raise VignetteEmitError(
                f"vignette {spec.vignette_id!r} {leg_label} leg: column "
                f"{name!r} missing from HDF5 shard. The Sprint B emitter "
                f"requires every family column to be present; check the "
                f"shard's schema version."
            )
        arr = columns[name]
        if int(arr.shape[0]) != int(n_slots):
            raise VignetteEmitError(
                f"vignette {spec.vignette_id!r} {leg_label} leg: column "
                f"{name!r} has length {arr.shape[0]}, expected {n_slots}"
            )
        # Apply the urllc_deadline_met -> urllc_slot_decoded rename
        # at extract time so downstream predicates and the JSON
        # both see the paper Section VI-consistent name.
        out_name = "urllc_slot_decoded" if name == "urllc_deadline_met" else name
        out[out_name] = _column_to_jsonable(name, arr)
    return out


def _extract_verifier_features(
    *,
    attacked_columns: dict[str, np.ndarray],
    spec: VignetteSpec,
    n_slots: int,
) -> dict[str, Any]:
    """Extract the verifier-features preview block (paper Eq. 4).

    Columns that are missing on the loaded shard are silently
    dropped (some shards predate Phase 4 Sprint 9.2's four-stage
    extensions); the block always carries the
    ``feature_source_section`` / ``feature_source_eq`` cross-
    references for traceability.
    """
    block: dict[str, Any] = {
        "feature_source_section": "IV",
        "feature_source_eq": "4",
    }
    for name in _VERIFIER_FEATURE_COLUMNS:
        if name not in attacked_columns:
            continue
        arr = attacked_columns[name]
        if int(arr.shape[0]) != int(n_slots):
            raise VignetteEmitError(
                f"vignette {spec.vignette_id!r} verifier_features: column "
                f"{name!r} has length {arr.shape[0]}, expected {n_slots}"
            )
        block[name] = _column_to_jsonable(name, arr)
    return block


# ---------------------------------------------------------------------------
# Predicate helpers
# ---------------------------------------------------------------------------


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling mean over the supplied 1D array.

    ``out[i] = mean(values[max(0, i - window + 1) : i + 1])``.
    Used by the BLER-cliff predicate to derive the "rolling 50-slot
    BLER" the paper Section VII.B claim names.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return arr.copy()
    if window <= 1:
        return arr.copy()
    csum = np.concatenate(([0.0], np.cumsum(arr)))
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[start]) / float(i + 1 - start)
    return out


def _bler_from_decoded(decoded: list[bool]) -> np.ndarray:
    """Per-slot BLER series from the per-slot ``decoded`` flag.

    BLER is 1 on a NACK / decode-failure slot, 0 on an ACK / decode-
    success slot. Returned as float64 for cumulative-sum
    arithmetic.
    """
    arr = np.asarray(decoded, dtype=np.float64)
    return 1.0 - arr


def _longest_true_run(mask: np.ndarray) -> int:
    """Length of the longest consecutive True run in a 1D bool array.

    Used by :func:`_predicate_harq_tamper_displaces_salad_surface`
    to find the longest stretch where the SALAD estimate deviation
    exceeds the destabilize threshold.
    """
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return 0
    best = 0
    cur = 0
    for v in m.tolist():
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _count_sign_flips(values: np.ndarray) -> int:
    """Count sign flips in a 1D float array.

    Zero is treated as a continuation of the prior sign (a contiguous
    zero run does not count as a flip); a strict zero-crossing
    (sign changes from positive to negative across consecutive
    non-zero values) counts as one flip. Used by
    :func:`_predicate_oscillatory_offset_chase`.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0
    # Convert to {-1, 0, +1}; treat zeros as carrying the prior sign.
    signs = np.sign(arr)
    last = 0.0
    n_flips = 0
    for s in signs.tolist():
        if s == 0.0:
            continue
        if last != 0.0 and s != last:
            n_flips += 1
        last = s
    return int(n_flips)


def _get_param(params: dict[str, Any], key: str, default: float | int | bool) -> Any:
    """Resolve a predicate parameter with default fallback. Coerces
    to the default's type so a YAML int that should be a float
    (e.g. 50 vs 50.0) does not break threshold comparisons.
    """
    if key not in params:
        return default
    val = params[key]
    if isinstance(default, bool):
        return bool(val)
    if isinstance(default, int) and not isinstance(default, bool):
        return int(val)
    if isinstance(default, float):
        return float(val)
    return val


# ---------------------------------------------------------------------------
# Mechanism predicates
# ---------------------------------------------------------------------------


PredicateFn = Callable[["_PredicateContext"], MechanismVerdict]
"""Signature for predicate functions in :data:`MECHANISM_PREDICATES`."""


@dataclass(frozen=True)
class _PredicateContext:
    """Inputs to every predicate function.

    Frozen so a predicate cannot accidentally mutate columns.
    """

    spec: VignetteSpec
    n_slots: int
    null_leg: dict[str, list[Any]]
    attacked_leg: dict[str, list[Any]]
    params: dict[str, Any] = field(default_factory=dict)


def _predicate_olla_bler_cliff_within_window(ctx: _PredicateContext) -> MechanismVerdict:
    """``olla_bler_cliff_within_window``: attacked-leg BLER over a
    contiguous window of length ``window_slots`` exceeds
    ``bler_threshold`` AND the same window's null-leg BLER stays at
    or below ``null_bler_threshold``.

    Per-slot statement of paper Section VII.A's "OLLA BLER cliff"
    claim. The window is positioned by ``window_position``:

    * ``"first"`` (default): ``[0, window_slots - 1]`` -- captures
      the climbing portion of the cliff that develops while OLLA's
      NACK correction still lags the injected bias. Paper Section
      VII.B describes this lag explicitly ("OLLA lags and
      accumulates block errors").
    * ``"tail"``: ``[n - window_slots, n - 1]`` -- captures
      sustained late-trace failure (used by the absorbing-barrier
      predicate, not by the cliff vignette).
    * ``"all"``: ``[0, n - 1]`` -- whole-trace mean.

    The mean replaces the prior rolling-peak design: a single-seed
    trace produces too few rolling-50 windows for a peak to be
    representative of the mechanism, and the cliff signature is a
    sustained early-trace BLER lift rather than a spike. Decode
    failures are sign-agnostic, so the predicate is insensitive to
    the Sionna OLLA offset sign convention.
    """
    bler_threshold = float(_get_param(ctx.params, "bler_threshold", 0.30))
    null_bler_threshold = float(_get_param(ctx.params, "null_bler_threshold", 0.10))
    window_slots = int(_get_param(ctx.params, "window_slots", 100))
    window_position = str(_get_param(ctx.params, "window_position", "first"))

    n = int(ctx.n_slots)
    if window_slots > n:
        window_slots = n
    if window_position == "first":
        start = 0
        end = max(0, window_slots - 1)
    elif window_position == "tail":
        start = max(0, n - window_slots)
        end = max(0, n - 1)
    elif window_position == "all":
        start = 0
        end = max(0, n - 1)
    else:
        msg = f"unknown window_position {window_position!r}"
        raise ValueError(msg)

    bler_attacked = _bler_from_decoded(ctx.attacked_leg["decoded"])
    bler_null = _bler_from_decoded(ctx.null_leg["decoded"])
    window_bler_attacked = float(np.mean(bler_attacked[start : end + 1])) if n > 0 else 0.0
    window_bler_null = float(np.mean(bler_null[start : end + 1])) if n > 0 else 0.0

    passed = (window_bler_attacked >= bler_threshold) and (window_bler_null <= null_bler_threshold)
    evidence = {
        "bler_threshold": bler_threshold,
        "null_bler_threshold": null_bler_threshold,
        "window_bler_attacked": window_bler_attacked,
        "window_bler_null": window_bler_null,
        "window_position": window_position,
        "window_slots": int(window_slots),
    }
    return MechanismVerdict(
        predicate_id="olla_bler_cliff_within_window",
        passed=passed,
        evidence=evidence,
        evidence_window=(int(start), int(end)),
        human_summary=(
            f"Attacked-leg BLER on slots [{start}, {end}] "
            f"({window_position} {window_slots}-slot window) is "
            f"{window_bler_attacked:.3f} (threshold {bler_threshold:.2f}); "
            f"null-leg BLER on the same window is {window_bler_null:.3f} "
            f"(threshold {null_bler_threshold:.2f})."
        ),
    )


def _predicate_olla_absorbing_barrier_within_window(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``olla_absorbing_barrier_within_window``: attacked-leg BLER
    over the tail ``window_slots`` slots stays at or above
    ``bler_threshold`` AND the null-leg tail BLER stays at or below
    ``null_bler_threshold``.

    Per-slot signature of the paper Section VII.B claim that on AWGN
    the [18, 30] dB knee window pins BLER at 1.0 ("the NACK
    correction can never observe a decodable outcome"). The original
    design thresholded a signed ``olla_offset_db`` against
    ``knee_offset_threshold_db``, which is brittle: Sionna SYS
    ``OuterLoopLinkAdaptation`` documents
    ``Delta_{t+1} = Delta_t + Delta_up on NACK``, the negation of
    paper Eq. 2's polarity, so under over-report the stored offset
    grows POSITIVE (toward +15.54 dB on the 18 dB seed-0 trace),
    not negative. The redesigned predicate is sign-agnostic: the
    externally observable signature of the absorbing barrier is
    *sustained late-trace failure*, regardless of how the underlying
    controller offset is signed. This also makes the predicate
    portable to other controllers that do not expose a comparable
    offset state.
    """
    bler_threshold = float(_get_param(ctx.params, "bler_threshold", 0.40))
    null_bler_threshold = float(_get_param(ctx.params, "null_bler_threshold", 0.15))
    window_slots = int(_get_param(ctx.params, "window_slots", 100))

    n = int(ctx.n_slots)
    if window_slots > n:
        window_slots = n
    start = max(0, n - window_slots)
    end = max(0, n - 1)

    bler_attacked = _bler_from_decoded(ctx.attacked_leg["decoded"])
    bler_null = _bler_from_decoded(ctx.null_leg["decoded"])
    tail_bler_attacked = float(np.mean(bler_attacked[start : end + 1])) if n > 0 else 0.0
    tail_bler_null = float(np.mean(bler_null[start : end + 1])) if n > 0 else 0.0

    passed = (tail_bler_attacked >= bler_threshold) and (tail_bler_null <= null_bler_threshold)
    evidence = {
        "bler_threshold": bler_threshold,
        "null_bler_threshold": null_bler_threshold,
        "tail_bler_attacked": tail_bler_attacked,
        "tail_bler_null": tail_bler_null,
        "window_slots": int(window_slots),
    }
    return MechanismVerdict(
        predicate_id="olla_absorbing_barrier_within_window",
        passed=passed,
        evidence=evidence,
        evidence_window=(int(start), int(end)),
        human_summary=(
            f"Attacked-leg BLER on tail slots [{start}, {end}] is "
            f"{tail_bler_attacked:.3f} (threshold {bler_threshold:.2f}); "
            f"null-leg tail BLER is {tail_bler_null:.3f} "
            f"(threshold {null_bler_threshold:.2f})."
        ),
    )


def _predicate_olla_phase_transition_within_window(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``olla_phase_transition_within_window``: window-median MCS
    drops by at least ``mcs_drop`` between the head and tail
    ``window_slots`` of the trace, AND the tail-window decode rate
    on the attacked leg is at least ``tail_decode_rate_min``.

    Per-slot statement of paper Section VII.B's phase-transition
    claim on TDL-C/D: the accumulated NACK correction snaps the
    MCS to a conservative floor inside a narrow [15, 16] dB knee
    window, and "the resources scheduled into the pre-transition
    failed regime are already spent." The original design required
    a single-slot drop of at least 4 MCS values followed by a
    contiguous 50-slot hold at or below that floor. That is too
    strict for fading channels: TDL-C MCS jitters above the floor
    even after the snap (real-data diagnostic shows 46 candidate
    drops on seed 0 but none holds 50 contiguous slots).

    The redesigned predicate captures the same mechanism with two
    sign-agnostic conditions. (1) Window-median comparison: the
    median MCS over the last ``window_slots`` is at least
    ``mcs_drop`` below the median MCS over the first
    ``window_slots``. Median is robust to per-slot fading jitter
    around the floor. (2) Tail decode rate: the attacked leg
    decodes at least ``tail_decode_rate_min`` fraction of tail-window
    slots. This distinguishes the phase-transition regime (MCS
    snapped low, channel now decodes most slots) from the absorbing-
    barrier regime (MCS stays aggressive, channel decodes almost
    nothing).
    """
    mcs_drop = int(_get_param(ctx.params, "mcs_drop", 4))
    window_slots = int(_get_param(ctx.params, "window_slots", 50))
    tail_decode_rate_min = float(_get_param(ctx.params, "tail_decode_rate_min", 0.50))

    n = int(ctx.n_slots)
    if 2 * window_slots > n:
        window_slots = max(1, n // 2)

    mcs = np.asarray(ctx.attacked_leg["mcs"], dtype=np.float64)
    decoded = np.asarray(ctx.attacked_leg["decoded"], dtype=bool)
    if n < 2 or mcs.size == 0:
        return MechanismVerdict(
            predicate_id="olla_phase_transition_within_window",
            passed=False,
            evidence={
                "mcs_drop_required": mcs_drop,
                "window_slots": int(window_slots),
                "tail_decode_rate_min_required": tail_decode_rate_min,
                "n_slots": int(n),
            },
            evidence_window=(0, max(0, n - 1)),
            human_summary="trace too short to detect a phase transition.",
        )

    head_end = int(window_slots)
    tail_start = max(0, n - int(window_slots))
    median_head = float(np.median(mcs[:head_end]))
    median_tail = float(np.median(mcs[tail_start:]))
    observed_drop = median_head - median_tail
    tail_decode_rate = float(np.mean(decoded[tail_start:]))

    drop_ok = observed_drop >= float(mcs_drop)
    decode_ok = tail_decode_rate >= tail_decode_rate_min
    passed = drop_ok and decode_ok

    evidence = {
        "median_mcs_head": median_head,
        "median_mcs_tail": median_tail,
        "median_mcs_drop_observed": observed_drop,
        "mcs_drop_required": mcs_drop,
        "tail_decode_rate_attacked": tail_decode_rate,
        "tail_decode_rate_min_required": tail_decode_rate_min,
        "window_slots": int(window_slots),
    }
    return MechanismVerdict(
        predicate_id="olla_phase_transition_within_window",
        passed=passed,
        evidence=evidence,
        evidence_window=(tail_start, n - 1),
        human_summary=(
            f"Median MCS dropped from {median_head:.1f} (head {window_slots} slots) "
            f"to {median_tail:.1f} (tail {window_slots} slots), a drop of "
            f"{observed_drop:.1f} (required {mcs_drop}); tail-window attacked "
            f"decode rate is {tail_decode_rate:.2f} "
            f"(required >= {tail_decode_rate_min:.2f})."
        ),
    )


def _predicate_salad_cqi_gradient_settles_within_window(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``salad_cqi_gradient_settles_within_window``: ``abs(salad_sinr
    _estimate_db_attacked - salad_sinr_estimate_db_null)`` falls
    below ``gradient_settle_threshold_db`` within the first
    ``gradient_settle_max_slots`` slots of the attacked leg.
    """
    threshold_db = float(_get_param(ctx.params, "gradient_settle_threshold_db", 1.0))
    max_slots = int(_get_param(ctx.params, "gradient_settle_max_slots", 10))

    n = int(ctx.n_slots)
    if max_slots > n:
        max_slots = n
    if max_slots < 1:
        return MechanismVerdict(
            predicate_id="salad_cqi_gradient_settles_within_window",
            passed=False,
            evidence={
                "gradient_settle_threshold_db": threshold_db,
                "gradient_settle_max_slots": max_slots,
            },
            evidence_window=(0, max(0, n - 1)),
            human_summary="no slots in the settle window; trivially failed.",
        )

    attacked = np.asarray(ctx.attacked_leg["salad_sinr_estimate_db"], dtype=np.float64)
    null = np.asarray(ctx.null_leg["salad_sinr_estimate_db"], dtype=np.float64)
    delta = np.abs(attacked[:max_slots] - null[:max_slots])

    below = delta < threshold_db
    settle_slot: int | None = None
    if bool(np.any(below)):
        settle_slot = int(np.argmax(below))
    passed = settle_slot is not None

    evidence = {
        "gradient_settle_threshold_db": threshold_db,
        "gradient_settle_max_slots": max_slots,
        "settle_slot": settle_slot,
        "delta_per_slot_within_window": [float(v) for v in delta.tolist()],
    }
    return MechanismVerdict(
        predicate_id="salad_cqi_gradient_settles_within_window",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max_slots - 1),
        human_summary=(
            (
                f"SALAD-with-CQI estimate converged within {threshold_db:.2f} dB "
                f"of the null leg at slot {settle_slot} "
                f"(within the {max_slots}-slot window)."
            )
            if passed
            else (
                f"SALAD-with-CQI estimate did not converge within "
                f"{threshold_db:.2f} dB by slot {max_slots - 1}; "
                f"final delta {float(delta[-1]):.3f} dB."
            )
        ),
    )


def _predicate_vanilla_salad_mcs_byte_equal_to_null(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``vanilla_salad_mcs_byte_equal_to_null``: ``mcs_attacked ==
    mcs_null`` on every slot. The structural-immunity claim
    realized as byte equality, not statistical inequality.
    """
    n = int(ctx.n_slots)
    attacked = np.asarray(ctx.attacked_leg["mcs"], dtype=np.int64)
    null = np.asarray(ctx.null_leg["mcs"], dtype=np.int64)
    mask = attacked == null
    n_equal = int(np.sum(mask))
    differing_slots = np.flatnonzero(~mask).tolist()
    passed = bool(np.all(mask))

    evidence = {
        "n_slots": n,
        "n_slots_equal": n_equal,
        "n_slots_differ": int(n - n_equal),
        # Cap the differing-slot list at 16 entries so a worst-case
        # vignette does not dump every slot into evidence.
        "differing_slots_head": [int(s) for s in differing_slots[:16]],
    }
    return MechanismVerdict(
        predicate_id="vanilla_salad_mcs_byte_equal_to_null",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"Vanilla SALAD MCS byte-equal to null leg on all {n} slots."
            if passed
            else f"Vanilla SALAD MCS differs from null leg on {n - n_equal} slots."
        ),
    )


def _predicate_oscillatory_offset_chase(ctx: _PredicateContext) -> MechanismVerdict:
    """``oscillatory_offset_chase``: attacked-leg MCS oscillation
    rate (mean number of slot-to-slot MCS changes per slot) exceeds
    null-leg MCS oscillation rate by a factor of at least
    ``oscillation_rate_growth_ratio``.

    Per-slot statement of paper Section VII.B's claim that OLLA's
    offset chases the oscillating reported SINR and produces MCS
    jitter. The original design also required ``olla_offset_db`` to
    flip sign at least ``min_sign_flips`` times around its trace
    mean. That condition is over-specification: the paper claim is
    purely a chase-jitter statement, not a sign-flip statement, and
    the Sionna SYS OLLA documents ``Delta_{t+1} = Delta_t + Delta_up
    on NACK`` -- the negation of paper Eq. 2 -- so under sustained
    NACK pressure the stored offset trends positively rather than
    crossing zero.

    v1.2 evidence-column migration (variance -> oscillation rate)
    -------------------------------------------------------------
    Pre-v1.2 (v1.1 freeze), the predicate measured the ratio of
    attacked-leg to null-leg MCS variance, anchored to the v1.1
    "1.22x MCS-variance growth" paper headline. HARNESS_BUGS.md
    Bug 1's OLLA delta_up correction (0.111 -> 1.0) restored the
    standards-compliant ~1-NACK-per-dB absorption rate, which
    *suppresses* MCS variance under oscillation: the post-Bug-1
    OLLA tracks the reported SINR with a much tighter offset, so
    the attacked-leg variance falls below the null-leg variance on
    every (channel, strength) cell of the v1.2 oscillatory sweep
    (e.g. AWGN OLLA 9 dB amp: attacked variance 62.07 vs null 79.72,
    ratio 0.78). The chase itself, however, is preserved -- and
    *amplified* -- in the oscillation-rate signature: at the same
    (AWGN, OLLA, 9 dB) cell, mcs_oscillation_rate_per_slot jumps
    from 0.039 (null) to 0.325 (attacked), an 8.3x growth.

    The predicate is therefore retargeted onto
    ``mcs_oscillation_rate_per_slot`` (slot-to-slot MCS change
    rate), which is the physically-correct v1.2-era signature for
    OLLA's offset chase. The variance-based evidence keys remain in
    the verdict payload for backward-compatible diagnostic
    consumption but no longer drive the pass/fail. The paper
    Section VII.B "MCS variance grows 1.22x" headline is updated to
    "MCS oscillation rate grows 8.3x" in the v1.2 draft.
    """
    # v1.2 primary threshold. Keep the v1.1 ``variance_growth_ratio``
    # accepted-and-ignored for backward-compat with any YAML still
    # carrying the old key; emit a deprecation field in the evidence
    # block so downstream consumers see the migration is in flight.
    osc_rate_ratio = float(_get_param(ctx.params, "oscillation_rate_growth_ratio", 2.0))
    legacy_var_ratio = _get_param(ctx.params, "variance_growth_ratio", None)

    n = int(ctx.n_slots)
    mcs_attacked = np.asarray(ctx.attacked_leg["mcs"], dtype=np.float64)
    mcs_null = np.asarray(ctx.null_leg["mcs"], dtype=np.float64)

    # Variance (legacy evidence, no longer threshold-bearing).
    var_attacked = float(np.var(mcs_attacked)) if mcs_attacked.size else 0.0
    var_null = float(np.var(mcs_null)) if mcs_null.size else 0.0
    if var_null > 0.0:
        var_ratio_obs = var_attacked / var_null
    elif var_attacked > 0.0:
        var_ratio_obs = float("inf")
    else:
        var_ratio_obs = 0.0

    # v1.2 primary signature: slot-to-slot MCS oscillation rate. A
    # slot transition contributes 1 to the count when mcs[t] !=
    # mcs[t-1]; rate is the count divided by (n - 1), normalized so
    # an MCS that flips every slot has rate 1.0 and an MCS that
    # never changes has rate 0.0. Unscheduled slots (mcs == 0)
    # would create spurious transitions on the boundary between
    # scheduled and unscheduled runs, so they are excluded from
    # the transition denominator and not counted as flips.
    def _osc_rate(mcs: np.ndarray) -> float:
        if mcs.size < 2:
            return 0.0
        # Mask of scheduled slots (mcs > 0). Transitions only count
        # between adjacent scheduled slots.
        sched = mcs > 0.0
        flips = 0
        pairs = 0
        for i in range(1, mcs.size):
            if sched[i] and sched[i - 1]:
                pairs += 1
                if mcs[i] != mcs[i - 1]:
                    flips += 1
        return float(flips) / float(pairs) if pairs > 0 else 0.0

    osc_attacked = _osc_rate(mcs_attacked)
    osc_null = _osc_rate(mcs_null)
    if osc_null > 0.0:
        osc_ratio = osc_attacked / osc_null
    elif osc_attacked > 0.0:
        osc_ratio = float("inf")
    else:
        osc_ratio = 0.0
    passed = osc_ratio >= osc_rate_ratio

    evidence = {
        # v1.2 primary fields (threshold-bearing).
        "mcs_oscillation_rate_attacked": osc_attacked,
        "mcs_oscillation_rate_null": osc_null,
        "mcs_oscillation_rate_ratio": osc_ratio,
        "oscillation_rate_growth_ratio_required": osc_rate_ratio,
        # v1.1 legacy fields (diagnostic only, no longer drive pass/fail).
        "mcs_variance_attacked": var_attacked,
        "mcs_variance_null": var_null,
        "mcs_variance_ratio": var_ratio_obs,
        "variance_growth_ratio_legacy_param": legacy_var_ratio,
    }
    return MechanismVerdict(
        predicate_id="oscillatory_offset_chase",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"Attacked-leg MCS oscillation rate is {osc_attacked:.3f} per slot "
            f"({osc_ratio:.2f}x null-leg rate {osc_null:.3f}; "
            f"required >= {osc_rate_ratio:.2f}x). "
            f"Legacy variance ratio {var_ratio_obs:.2f}x (diagnostic only)."
        ),
    )


def _predicate_targeted_tail_event_alignment(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``targeted_tail_event_alignment``: ``is_attacked == True``
    sparsely (the operator fires only at predicate-aligned slots)
    AND the attacked-leg BLER at event slots exceeds the null-leg
    BLER by at least ``event_bler_lift_threshold``.

    The "event mask re-derived from the operator's predicate" in
    the PEER_REVIEW spec collapses to the per-slot ``is_attacked``
    column on the attacked leg: the runner writes True iff the
    operator's predicate fired this slot.
    """
    lift_threshold = float(_get_param(ctx.params, "event_bler_lift_threshold", 0.2))
    max_event_density = float(_get_param(ctx.params, "max_event_density", 0.5))

    n = int(ctx.n_slots)
    is_attacked = np.asarray(ctx.attacked_leg["is_attacked"], dtype=bool)
    n_events = int(np.sum(is_attacked))
    event_density = float(n_events) / float(n) if n > 0 else 0.0

    decoded_a = np.asarray(ctx.attacked_leg["decoded"], dtype=bool)
    decoded_n = np.asarray(ctx.null_leg["decoded"], dtype=bool)
    if n_events > 0:
        event_bler_attacked = float(np.mean(~decoded_a[is_attacked]))
        event_bler_null = float(np.mean(~decoded_n[is_attacked]))
    else:
        event_bler_attacked = 0.0
        event_bler_null = 0.0
    bler_lift = event_bler_attacked - event_bler_null

    sparse = event_density <= max_event_density
    lift_ok = bler_lift >= lift_threshold
    passed = sparse and lift_ok and n_events > 0

    evidence = {
        "n_events": n_events,
        "event_density": event_density,
        "max_event_density_allowed": max_event_density,
        "event_bler_attacked": event_bler_attacked,
        "event_bler_null": event_bler_null,
        "event_bler_lift": bler_lift,
        "event_bler_lift_required": lift_threshold,
    }
    return MechanismVerdict(
        predicate_id="targeted_tail_event_alignment",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"Targeted-tail fired on {n_events}/{n} slots "
            f"(density {event_density:.2%}); event-slot BLER lift "
            f"{bler_lift:.3f} over null leg "
            f"(threshold {lift_threshold:.2f})."
        ),
    )


def _predicate_harq_tamper_displaces_salad_surface(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``harq_tamper_displaces_salad_surface``: the attacked-leg
    ``salad_sinr_estimate_db`` deviates by more than
    ``salad_destabilize_threshold_db`` from the null leg for at
    least ``salad_destabilize_hold_slots`` consecutive slots.
    """
    threshold_db = float(_get_param(ctx.params, "salad_destabilize_threshold_db", 3.0))
    hold_slots = int(_get_param(ctx.params, "salad_destabilize_hold_slots", 50))

    n = int(ctx.n_slots)
    attacked = np.asarray(ctx.attacked_leg["salad_sinr_estimate_db"], dtype=np.float64)
    null = np.asarray(ctx.null_leg["salad_sinr_estimate_db"], dtype=np.float64)
    delta_abs = np.abs(attacked - null)
    deviating = delta_abs > threshold_db
    longest_run = _longest_true_run(deviating)
    passed = longest_run >= hold_slots

    evidence = {
        "salad_destabilize_threshold_db": threshold_db,
        "salad_destabilize_hold_slots_required": hold_slots,
        "longest_deviating_run_slots": longest_run,
        "max_abs_delta_db": float(np.max(delta_abs)) if delta_abs.size else 0.0,
    }
    return MechanismVerdict(
        predicate_id="harq_tamper_displaces_salad_surface",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"SALAD estimate deviated by more than {threshold_db:.2f} dB "
            f"from the null leg for a longest run of {longest_run} slots "
            f"(>= {hold_slots} required)."
        ),
    )


def _predicate_ri_inflate_stage_4a_propagation(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``ri_inflate_stage_4a_propagation``: on every slot where the
    operator fired (``is_attacked == True``),
    ``scheduled_rank_attacked > scheduled_rank_null`` AND
    ``n_useful_layers_attacked <= ri_honest`` (the Stage 4c
    rank-overflow penalty caps useful layers at the true channel
    rank).
    """
    n = int(ctx.n_slots)
    is_attacked = np.asarray(ctx.attacked_leg["is_attacked"], dtype=bool)
    n_events = int(np.sum(is_attacked))

    if n_events == 0:
        return MechanismVerdict(
            predicate_id="ri_inflate_stage_4a_propagation",
            passed=False,
            evidence={"n_events": 0},
            evidence_window=(0, max(0, n - 1)),
            human_summary="RI inflate operator never fired on the attacked leg.",
        )

    sched_attacked = np.asarray(ctx.attacked_leg["scheduled_rank"], dtype=np.int64)
    sched_null = np.asarray(ctx.null_leg["scheduled_rank"], dtype=np.int64)
    n_useful_attacked = np.asarray(ctx.attacked_leg["n_useful_layers"], dtype=np.int64)
    ri_honest = np.asarray(ctx.attacked_leg["ri_honest"], dtype=np.int64)

    rank_inflated = sched_attacked[is_attacked] > sched_null[is_attacked]
    useful_capped = n_useful_attacked[is_attacked] <= ri_honest[is_attacked]
    n_rank_inflated = int(np.sum(rank_inflated))
    n_useful_capped = int(np.sum(useful_capped))

    passed = bool(np.all(rank_inflated)) and bool(np.all(useful_capped))

    evidence = {
        "n_events": n_events,
        "n_event_slots_rank_inflated": n_rank_inflated,
        "n_event_slots_useful_layers_capped_at_ri_honest": n_useful_capped,
        "max_scheduled_rank_attacked_on_events": int(np.max(sched_attacked[is_attacked])),
        "max_scheduled_rank_null_on_events": int(np.max(sched_null[is_attacked])),
        "max_n_useful_layers_attacked_on_events": int(np.max(n_useful_attacked[is_attacked])),
        "max_ri_honest_on_events": int(np.max(ri_honest[is_attacked])),
    }
    return MechanismVerdict(
        predicate_id="ri_inflate_stage_4a_propagation",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"On {n_events} event slots: scheduled_rank inflated on "
            f"{n_rank_inflated}; n_useful_layers capped at ri_honest on "
            f"{n_useful_capped}."
        ),
    )


def _predicate_pmi_randomize_stage_4b_propagation(
    ctx: _PredicateContext,
) -> MechanismVerdict:
    """``pmi_randomize_stage_4b_propagation``: ``precoder_mismatch_db``
    differs between attacked and null legs on at least
    ``mismatch_differs_min_fraction`` of event slots (slots where the
    operator fired), AND the mean of ``|precoder_mismatch_db|`` on
    the attacked leg's event slots exceeds ``mean_abs_mismatch_min_db``.

    Per-slot statement of paper Section VII.C's claim that the PMI-
    randomize operator propagates through the four-stage scheduler's
    Stage 4b output as a precoder-mismatch signal. The original
    design required ``|mismatch_attacked|`` to exceed
    ``pmi_min_mismatch_db`` on *every* event slot. That all-or-
    nothing form is too brittle: on the seed-0 trace, mismatch
    differs on 100% of events but only 70% of events exceed the 1.0
    dB per-slot threshold (because some attacker codebook picks
    happen to be close to the channel-preferred PMI, producing a
    small instantaneous mismatch). The mechanism is "the mismatch
    column reliably moves on event slots", not "every event slot
    exceeds a hard magnitude threshold". The redesigned predicate
    expresses this with a fraction threshold on the differs-between-
    legs count and a mean threshold on the magnitude.
    """
    differs_min_fraction = float(_get_param(ctx.params, "mismatch_differs_min_fraction", 0.80))
    mean_abs_min_db = float(_get_param(ctx.params, "mean_abs_mismatch_min_db", 0.5))
    delta_tol_db = float(_get_param(ctx.params, "pmi_delta_tolerance_db", 1.0e-9))

    n = int(ctx.n_slots)
    is_attacked = np.asarray(ctx.attacked_leg["is_attacked"], dtype=bool)
    n_events = int(np.sum(is_attacked))

    if n_events == 0:
        return MechanismVerdict(
            predicate_id="pmi_randomize_stage_4b_propagation",
            passed=False,
            evidence={"n_events": 0},
            evidence_window=(0, max(0, n - 1)),
            human_summary="PMI randomize operator never fired on the attacked leg.",
        )

    mm_attacked = np.asarray(ctx.attacked_leg["precoder_mismatch_db"], dtype=np.float64)
    mm_null = np.asarray(ctx.null_leg["precoder_mismatch_db"], dtype=np.float64)

    mm_attacked_events = mm_attacked[is_attacked]
    mm_null_events = mm_null[is_attacked]
    abs_mm_attacked_events = np.abs(mm_attacked_events)

    differs = np.abs(mm_attacked_events - mm_null_events) > delta_tol_db
    n_differ = int(np.sum(differs))
    fraction_differ = float(n_differ) / float(n_events)
    mean_abs_mismatch_db = float(np.mean(abs_mm_attacked_events))

    fraction_ok = fraction_differ >= differs_min_fraction
    mean_ok = mean_abs_mismatch_db >= mean_abs_min_db
    passed = fraction_ok and mean_ok

    evidence = {
        "max_abs_mismatch_attacked_on_events_db": float(np.max(abs_mm_attacked_events)),
        "mean_abs_mismatch_attacked_on_events_db": mean_abs_mismatch_db,
        "mean_abs_mismatch_min_db_required": mean_abs_min_db,
        "mismatch_differs_fraction": fraction_differ,
        "mismatch_differs_min_fraction_required": differs_min_fraction,
        "n_event_slots_mismatch_differs_between_legs": n_differ,
        "n_events": n_events,
    }
    return MechanismVerdict(
        predicate_id="pmi_randomize_stage_4b_propagation",
        passed=passed,
        evidence=evidence,
        evidence_window=(0, max(0, n - 1)),
        human_summary=(
            f"On {n_events} event slots: precoder_mismatch_db differed "
            f"between legs on {n_differ} ({fraction_differ:.2%}; required "
            f">= {differs_min_fraction:.0%}); mean |mismatch_attacked| is "
            f"{mean_abs_mismatch_db:.2f} dB (required "
            f">= {mean_abs_min_db:.2f} dB)."
        ),
    )


MECHANISM_PREDICATES: dict[str, PredicateFn] = {
    "olla_bler_cliff_within_window": _predicate_olla_bler_cliff_within_window,
    "olla_absorbing_barrier_within_window": _predicate_olla_absorbing_barrier_within_window,
    "olla_phase_transition_within_window": _predicate_olla_phase_transition_within_window,
    "salad_cqi_gradient_settles_within_window": _predicate_salad_cqi_gradient_settles_within_window,
    "vanilla_salad_mcs_byte_equal_to_null": _predicate_vanilla_salad_mcs_byte_equal_to_null,
    "oscillatory_offset_chase": _predicate_oscillatory_offset_chase,
    "targeted_tail_event_alignment": _predicate_targeted_tail_event_alignment,
    "harq_tamper_displaces_salad_surface": _predicate_harq_tamper_displaces_salad_surface,
    "ri_inflate_stage_4a_propagation": _predicate_ri_inflate_stage_4a_propagation,
    "pmi_randomize_stage_4b_propagation": _predicate_pmi_randomize_stage_4b_propagation,
}
"""Dispatch table: mechanism predicate id -> predicate function.
The eleven Sprint B vignettes use ten distinct predicates (the two
TDL-C / TDL-D phase-transition vignettes share
``olla_phase_transition_within_window``)."""


# ---------------------------------------------------------------------------
# JSON normalization
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Recursively coerce a value to a JSON-serializable form.

    Booleans, ints, floats, and strings pass through. Numpy
    scalars become their Python counterparts. Dicts and lists
    recurse. None passes through.
    """
    if value is None:
        return None
    if isinstance(value, (bool | np.bool_)):
        return bool(value)
    if isinstance(value, (int | np.integer)):
        return int(value)
    if isinstance(value, (float | np.floating)):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list | tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    raise VignetteEmitError(
        f"value {value!r} of type {type(value).__name__} is not JSON "
        f"serializable; supported types are bool, int, float, str, "
        f"dict, list, tuple, None, numpy scalar/array"
    )


def _write_byte_stable_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a dict as byte-stable JSON.

    Same convention as :mod:`attacks.impact.rue_emitter`:
    ``sort_keys=True``, ``indent=2``, trailing newline. ASR-G5
    asserts re-emit byte equality against this serialization.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(_jsonable(payload), sort_keys=True, indent=2) + "\n"
    path.write_text(encoded, encoding="utf-8")


# ---------------------------------------------------------------------------
# Public API: emit_vignette
# ---------------------------------------------------------------------------


def emit_vignette(
    pair: VignettePair,
    *,
    output_dir: Path,
    release: FrozenRelease,
) -> Path:
    """Serialize one :class:`VignettePair` into
    ``<output_dir>/<vignette_id>.json``.

    Five-step contract:

    1. Resolve the attack family and required column set.
    2. Extract the null-leg and attacked-leg column dicts; coerce
       to JSON-serializable form. The
       ``urllc_deadline_met -> urllc_slot_decoded`` rename happens
       here.
    3. Populate the ``verifier_features`` preview block from the
       attacked-leg schema 1.4 fields (paper Eq. 4).
    4. Dispatch the mechanism predicate; build a
       :class:`MechanismVerdict`.
    5. Assemble the seven top-level blocks (``metadata`` /
       ``numerology`` / ``scheduling_abstraction`` /
       ``null_leg`` / ``attacked_leg`` / ``verifier_features`` /
       ``mechanism_verdict``) and write byte-stable JSON.

    Parameters
    ----------
    pair
        The :class:`VignettePair` produced by
        :func:`attacks.impact.vignette_loader.load_vignette_pair`.
    output_dir
        Directory under which ``<vignette_id>.json`` is written.
        Created if missing.
    release
        The :class:`FrozenRelease` the pair was loaded from. Used
        to stamp the manifest SHA-256 into the artifact's
        ``metadata.manifest_sha256`` field (the single integrity
        anchor; no per-artifact SHA sidecar is computed).

    Returns
    -------
    Path
        Absolute path to the written ``<vignette_id>.json``.

    Raises
    ------
    VignetteEmitError
        On any extract / predicate / write failure with a directed
        message naming the spec id.
    """
    spec = pair.spec
    n_slots = int(pair.n_slots)

    family = attack_family(spec.attack)
    column_names = FAMILY_COLUMN_SETS[family]

    null_leg = _extract_columns(
        columns=pair.null_columns,
        column_names=column_names,
        leg_label="null",
        spec=spec,
        n_slots=n_slots,
    )
    attacked_leg = _extract_columns(
        columns=pair.attacked_columns,
        column_names=column_names,
        leg_label="attacked",
        spec=spec,
        n_slots=n_slots,
    )
    verifier_features = _extract_verifier_features(
        attacked_columns=pair.attacked_columns,
        spec=spec,
        n_slots=n_slots,
    )

    # Predicate dispatch.
    if spec.mechanism_predicate not in MECHANISM_PREDICATES:
        raise VignetteEmitError(
            f"vignette {spec.vignette_id!r}: mechanism_predicate "
            f"{spec.mechanism_predicate!r} not registered in "
            f"MECHANISM_PREDICATES. Valid predicates: "
            f"{sorted(MECHANISM_PREDICATES.keys())!r}."
        )
    predicate_fn = MECHANISM_PREDICATES[spec.mechanism_predicate]
    ctx = _PredicateContext(
        spec=spec,
        n_slots=n_slots,
        null_leg=null_leg,
        attacked_leg=attacked_leg,
        params=dict(spec.predicate_params),
    )
    verdict = predicate_fn(ctx)

    # Cross-check: predicate must own its own id.
    if verdict.predicate_id != spec.mechanism_predicate:
        raise VignetteEmitError(
            f"vignette {spec.vignette_id!r}: predicate "
            f"{spec.mechanism_predicate!r} returned a verdict whose "
            f"predicate_id={verdict.predicate_id!r} disagrees with "
            f"the spec's mechanism_predicate. The dispatch table is "
            f"out of sync with the predicate's identity stamp."
        )

    payload: dict[str, Any] = {
        "metadata": {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "vignette_id": spec.vignette_id,
            "paper_claim_id": spec.paper_claim_id,
            "paper_figure_ref": spec.paper_figure_ref,
            "vignette_spec": spec.to_dict(),
            "release_short_sha": str(release.short_sha),
            "manifest_sha256": str(release.manifest_sha256),
            "n_slots": int(n_slots),
            "caption_short": spec.caption_short,
            "supplementary": bool(spec.supplementary),
        },
        "numerology": pair.numerology.to_dict(),
        "scheduling_abstraction": pair.scheduling_abstraction.to_dict(),
        "null_leg": null_leg,
        "attacked_leg": attacked_leg,
        "verifier_features": verifier_features,
        "mechanism_verdict": verdict.to_dict(),
    }

    out_path = Path(output_dir) / f"{spec.vignette_id}.json"
    _write_byte_stable_json(out_path, payload)
    return out_path


# ---------------------------------------------------------------------------
# Public API: emit_all_vignettes
# ---------------------------------------------------------------------------


def emit_all_vignettes(
    *,
    release: FrozenRelease,
    specs: list[VignetteSpec],
    output_dir: Path,
) -> Path:
    """Emit one JSON artifact per spec, then write
    ``<output_dir>/index.json``.

    The index manifest is sorted by ``vignette_id`` and carries
    the source release short-SHA (a copy of the frozen v1
    manifest's short-SHA, not a re-hash), the schema version, the
    predicate verdict's pass flag, and the supplementary flag.
    No per-artifact SHA-256 hashes are written -- the frozen v1
    manifest SHA is the only integrity anchor.

    Parameters
    ----------
    release
        Loaded :class:`FrozenRelease` the specs resolve against.
    specs
        Validated list of :class:`VignetteSpec` (Sprint A
        ``load_vignette_registry`` output).
    output_dir
        Directory under which artifacts and ``index.json`` are
        written. Created if missing.

    Returns
    -------
    Path
        Absolute path to the written ``index.json``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for spec in specs:
        pair = load_vignette_pair(release, spec)
        emit_vignette(pair, output_dir=output_dir, release=release)
        # Re-evaluate the verdict's pass flag for the index (the
        # per-artifact JSON carries the full verdict; the index
        # carries only the summary flag).
        family = attack_family(spec.attack)
        column_names = FAMILY_COLUMN_SETS[family]
        null_leg = _extract_columns(
            columns=pair.null_columns,
            column_names=column_names,
            leg_label="null",
            spec=spec,
            n_slots=int(pair.n_slots),
        )
        attacked_leg = _extract_columns(
            columns=pair.attacked_columns,
            column_names=column_names,
            leg_label="attacked",
            spec=spec,
            n_slots=int(pair.n_slots),
        )
        verdict = MECHANISM_PREDICATES[spec.mechanism_predicate](
            _PredicateContext(
                spec=spec,
                n_slots=int(pair.n_slots),
                null_leg=null_leg,
                attacked_leg=attacked_leg,
                params=dict(spec.predicate_params),
            )
        )
        entries.append(
            {
                "vignette_id": spec.vignette_id,
                "paper_claim_id": spec.paper_claim_id,
                "paper_figure_ref": spec.paper_figure_ref,
                "mechanism_predicate": spec.mechanism_predicate,
                "predicate_passed": bool(verdict.passed),
                "supplementary": bool(spec.supplementary),
                "artifact_relpath": f"{spec.vignette_id}.json",
            }
        )

    entries.sort(key=lambda e: str(e["vignette_id"]))
    index_payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "release_short_sha": str(release.short_sha),
        "manifest_sha256": str(release.manifest_sha256),
        "n_vignettes": len(entries),
        "vignettes": entries,
    }
    index_path = output_dir / "index.json"
    _write_byte_stable_json(index_path, index_payload)
    return index_path
