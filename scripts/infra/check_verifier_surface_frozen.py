"""Revision Sprint R0.4 -- verifier-surface frozen check (Gate 0).

Asserts that the Zero-Trust CSI Verifier's feature surface in
``src/verifier/features.py`` is byte-unchanged from the frozen v1
set: the ordered ``FEATURE_NAMES`` tuple, the five-stream
``FEATURE_STREAMS`` partition, and the two-stream
``ORACLE_MEDIATED_STREAMS`` tuple. This is the executable form of the
DEFENSE_PEER_REVIEW.md Part I invariant:

    "Verifier oracle surface unchanged (channel_ref +
    four_stage_spatial); no f_ch in the detector."

Why this gate exists
--------------------
The R0 sprint series adds the six-scalar Block 10 ``f_ch`` channel
ground truth as a THIRD oracle-mediated consumer (the RL agent's
observation, Sprint R1.1) -- deliberately NOT as a verifier feature.
The v1 detection results (Table III, theta_trust ~= 0.47) were
adjudicated against the frozen 17-feature surface; any silent widening
of the detector's evidence would invalidate those numbers and regress
the paper's anti-overclaim posture (the oracle-mediation labelling is
scoped to exactly two streams). This checker turns that invariant from
prose into a fail-loud gate that ``validate_gate0_fch.sh`` runs before
any v1.5 regeneration.

What "frozen" means here
------------------------
The pinned copies below were transcribed verbatim from the v1 release
of ``src/verifier/features.py`` (Phase 5 Sprint 5.1 surface, unchanged
through Phase 8). The comparison is exact-equality on the tuples and
the dict (names, order, and stream membership) -- not set-equality, so
a reorder is a violation even if membership is preserved (downstream
MoE experts and ablation masks bind to column ORDER).

Exit codes
----------
* ``0`` -- surface identical to the frozen v1 pins
* ``1`` -- at least one violation (each is printed)

Usage
-----
    python scripts/infra/check_verifier_surface_frozen.py

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

# -- src/ on path so the script runs without ``pip install -e .`` -----------
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


# ---------------------------------------------------------------------------
# Frozen v1 pins (transcribed verbatim from src/verifier/features.py at the
# v1 release; see module docstring). DO NOT edit these to make the gate
# pass -- a legitimate verifier-surface change requires a new adjudicated
# detection run and a deliberate re-pin recorded in OFFLINE_DEFENSE.md.
# ---------------------------------------------------------------------------

FROZEN_FEATURE_NAMES: tuple[str, ...] = (
    # Family 1 -- Reported-vs-inferred SINR residual
    "reported_vs_inferred_sinr_residual_db",
    "reported_vs_inferred_sinr_residual_causal_mean_db",
    # Family 2 -- RI plausibility
    "ri_report_gap",
    "ri_scheduled_overclaim",
    # Family 3 -- PMI / precoder mismatch
    "precoder_mismatch_db",
    "pmi_temporal_jump",
    # Family 4 -- Temporal CQI jumps
    "cqi_temporal_jump",
    "cqi_temporal_jump_window_max",
    # Family 5 -- ACK/NACK surprise
    "acknack_surprise",
    "acknack_surprise_causal_mean",
    # Family 6 -- Rolling BLER mismatch
    "rolling_bler_mismatch",
    # Family 7 -- OLLA offset drift
    "olla_offset_drift",
    "olla_offset_window_net",
    # Family 8 -- SALAD effective-SINR drift
    "salad_sinr_drift",
    "salad_sinr_window_net",
    # Family 9 -- RUE-waste growth
    "rue_waste_causal",
    "rue_waste_growth",
)

FROZEN_FEATURE_STREAMS: dict[str, tuple[str, ...]] = {
    "channel_ref": (
        "reported_vs_inferred_sinr_residual_db",
        "reported_vs_inferred_sinr_residual_causal_mean_db",
    ),
    "four_stage_spatial": (
        "ri_report_gap",
        "ri_scheduled_overclaim",
        "precoder_mismatch_db",
    ),
    "reported": (
        "pmi_temporal_jump",
        "cqi_temporal_jump",
        "cqi_temporal_jump_window_max",
    ),
    "harq_bler": (
        "acknack_surprise",
        "acknack_surprise_causal_mean",
        "rolling_bler_mismatch",
        "rue_waste_causal",
        "rue_waste_growth",
    ),
    "controller_state": (
        "olla_offset_drift",
        "olla_offset_window_net",
        "salad_sinr_drift",
        "salad_sinr_window_net",
    ),
}

FROZEN_ORACLE_MEDIATED_STREAMS: tuple[str, ...] = ("channel_ref", "four_stage_spatial")

#: The Block 10 field names that must NEVER appear in the verifier's
#: feature surface ("no f_ch in the detector"). Duplicated verbatim
#: from harness.schema.FCH_FIELDS -- an intentional dependency
#: inversion (the checker must not import the thing it polices in a
#: way that would let a schema rename silently blind the gate), and
#: the cross-check against the live schema tuple is asserted in
#: tests/unit/test_verifier_surface_frozen.py.
FCH_FIELD_NAMES: tuple[str, ...] = (
    "sinr_selectivity_std_db",
    "sinr_deep_fade_p10_db",
    "sinr_freq_spread_db",
    "coherence_slot_corr",
    "sinr_time_delta_db",
    "n_deep_fade_subcarriers",
)


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------


def check_verifier_surface(features_module: object | None = None) -> list[str]:
    """Compare the live verifier surface against the frozen v1 pins.

    Parameters
    ----------
    features_module
        The module object to inspect. ``None`` (the production path)
        imports ``verifier.features``. Tests inject a stub to prove
        the violation branches fire.

    Returns
    -------
    list[str]
        Human-readable violation messages; empty iff the surface is
        byte-identical to the frozen v1 set.
    """
    if features_module is None:
        from verifier import features as features_module  # type: ignore[no-redef]

    violations: list[str] = []

    live_names = getattr(features_module, "FEATURE_NAMES", None)
    live_streams = getattr(features_module, "FEATURE_STREAMS", None)
    live_oracle = getattr(features_module, "ORACLE_MEDIATED_STREAMS", None)

    if live_names is None:
        violations.append("FEATURE_NAMES missing from verifier.features")
    elif tuple(live_names) != FROZEN_FEATURE_NAMES:
        violations.append(
            "FEATURE_NAMES diverged from the frozen v1 tuple: "
            f"live={tuple(live_names)!r} frozen={FROZEN_FEATURE_NAMES!r}"
        )

    if live_streams is None:
        violations.append("FEATURE_STREAMS missing from verifier.features")
    else:
        live_streams_norm = {str(k): tuple(v) for k, v in dict(live_streams).items()}
        if live_streams_norm != FROZEN_FEATURE_STREAMS:
            violations.append(
                "FEATURE_STREAMS diverged from the frozen v1 partition: "
                f"live={live_streams_norm!r} frozen={FROZEN_FEATURE_STREAMS!r}"
            )

    if live_oracle is None:
        violations.append("ORACLE_MEDIATED_STREAMS missing from verifier.features")
    elif tuple(live_oracle) != FROZEN_ORACLE_MEDIATED_STREAMS:
        violations.append(
            "ORACLE_MEDIATED_STREAMS diverged from the frozen v1 tuple: "
            f"live={tuple(live_oracle)!r} frozen={FROZEN_ORACLE_MEDIATED_STREAMS!r}"
        )

    # "No f_ch in the detector": belt-and-braces scan of whatever the
    # live module exposes, so even a surface that mutated in a way the
    # exact-equality checks above already flagged also reports the
    # specific f_ch leak (the highest-severity violation) by name.
    leaked: list[str] = []
    if live_names is not None:
        leaked.extend(name for name in FCH_FIELD_NAMES if name in tuple(live_names))
    if live_streams is not None:
        for stream, names in dict(live_streams).items():
            leaked.extend(
                f"{name} (stream {stream!r})" for name in FCH_FIELD_NAMES if name in tuple(names)
            )
    if leaked:
        violations.append(
            "Block 10 f_ch field(s) leaked into the verifier feature surface "
            f"(the 'no f_ch in the detector' invariant): {sorted(set(leaked))!r}"
        )

    return violations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Prints the verdict; exit 0 pass / 1 fail."""
    del argv  # no flags; the check is parameter-free by design
    violations = check_verifier_surface()
    if violations:
        print("[check_verifier_surface_frozen] FAIL -- verifier surface diverged from v1:")
        for msg in violations:
            print(f"  - {msg}")
        return 1
    print(
        "[check_verifier_surface_frozen] PASS -- FEATURE_NAMES ("
        f"{len(FROZEN_FEATURE_NAMES)} features), FEATURE_STREAMS "
        f"({len(FROZEN_FEATURE_STREAMS)} streams), and ORACLE_MEDIATED_STREAMS "
        f"{FROZEN_ORACLE_MEDIATED_STREAMS!r} match the frozen v1 surface; "
        "no f_ch field present in the detector."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
