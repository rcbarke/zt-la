"""Revision Sprint R0.4 unit tests -- the verifier surface is frozen.

Pins the exact v1 verifier feature surface (``FEATURE_NAMES``, the
five-stream ``FEATURE_STREAMS`` partition, and the two-stream
``ORACLE_MEDIATED_STREAMS`` tuple) so any Sprint R0/R1 change that
widens or reorders the detector's evidence fails loud BEFORE a v1.5
regeneration. This is the executable "no f_ch in the detector"
invariant: the RL agent's Block 10 observation (Sprint R1.1) is a
deliberate third oracle-mediated consumer; the verifier is not.

The spec-named tests (``test_oracle_streams_unchanged``,
``test_feature_streams_unchanged``) pin the tuples with literals
duplicated HERE, independent of both ``verifier.features`` and the
checker script, so a coordinated edit of module + checker cannot
silently move the goalposts -- all three copies must agree.

The remaining tests exercise ``check_verifier_surface_frozen.py``
itself: it must pass on the live module, and its violation branches
must fire on stub modules that rename, reorder, widen, or leak an
``f_ch`` field into the surface.

Torch-free, sionna-free; runs identically in sandbox and on host.
ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from harness.schema import FCH_FIELDS  # noqa: E402
from verifier.features import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_STREAMS,
    ORACLE_MEDIATED_STREAMS,
)

# ---------------------------------------------------------------------------
# The frozen v1 pins (third independent copy -- see module docstring)
# ---------------------------------------------------------------------------

_V1_FEATURE_NAMES: tuple[str, ...] = (
    "reported_vs_inferred_sinr_residual_db",
    "reported_vs_inferred_sinr_residual_causal_mean_db",
    "ri_report_gap",
    "ri_scheduled_overclaim",
    "precoder_mismatch_db",
    "pmi_temporal_jump",
    "cqi_temporal_jump",
    "cqi_temporal_jump_window_max",
    "acknack_surprise",
    "acknack_surprise_causal_mean",
    "rolling_bler_mismatch",
    "olla_offset_drift",
    "olla_offset_window_net",
    "salad_sinr_drift",
    "salad_sinr_window_net",
    "rue_waste_causal",
    "rue_waste_growth",
)

_V1_FEATURE_STREAMS: dict[str, tuple[str, ...]] = {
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

_V1_ORACLE_MEDIATED_STREAMS: tuple[str, ...] = ("channel_ref", "four_stage_spatial")


# ---------------------------------------------------------------------------
# Checker-script loader (test_generate_smoke_fch.py idiom)
# ---------------------------------------------------------------------------


def _import_checker_module() -> Any:
    script_path = _REPO_ROOT / "scripts" / "infra" / "check_verifier_surface_frozen.py"
    assert script_path.is_file(), f"checker script missing: {script_path}"
    mod_name = "_r04_verifier_surface_checker"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


# ---------------------------------------------------------------------------
# Spec-named pin tests
# ---------------------------------------------------------------------------


class TestVerifierSurfaceFrozen:
    def test_oracle_streams_unchanged(self) -> None:
        """ORACLE_MEDIATED_STREAMS is exactly the frozen v1 pair, in order.

        Foresight's cuSense swap removes the oracle from exactly these
        two streams; adding a third (e.g. an f_ch stream) or reordering
        would silently re-scope every ``oracle_mediated: true`` claim
        in the manuscript.
        """
        assert ORACLE_MEDIATED_STREAMS == _V1_ORACLE_MEDIATED_STREAMS

    def test_feature_streams_unchanged(self) -> None:
        """FEATURE_STREAMS is the exact frozen v1 partition.

        Exact equality on keys, membership, AND order -- the MoE
        experts and the ablation masks bind to stream tuples
        positionally.
        """
        live = {str(k): tuple(v) for k, v in FEATURE_STREAMS.items()}
        assert live == _V1_FEATURE_STREAMS

    def test_feature_names_unchanged(self) -> None:
        """FEATURE_NAMES is the exact frozen 17-feature column order."""
        assert FEATURE_NAMES == _V1_FEATURE_NAMES
        assert len(FEATURE_NAMES) == 17

    def test_no_fch_field_in_surface(self) -> None:
        """No Block 10 field name appears anywhere in the surface.

        Cross-checks against the LIVE schema tuple, so an f_ch field
        renamed in harness.schema is still caught if it leaks in under
        its new name.
        """
        surface: set[str] = set(FEATURE_NAMES)
        for names in FEATURE_STREAMS.values():
            surface.update(names)
        leaked = sorted(surface.intersection(FCH_FIELDS))
        assert leaked == [], f"f_ch field(s) leaked into the verifier surface: {leaked}"


# ---------------------------------------------------------------------------
# Checker-script behavior
# ---------------------------------------------------------------------------


class TestCheckerScript:
    def test_checker_passes_on_live_module(self) -> None:
        mod = _import_checker_module()
        violations = mod.check_verifier_surface()
        assert violations == [], f"live surface diverged: {violations}"

    def test_checker_main_exit_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        mod = _import_checker_module()
        assert mod.main([]) == 0
        out = capsys.readouterr().out
        assert "PASS" in out

    def test_checker_pins_match_live_schema_fch_fields(self) -> None:
        """The checker's duplicated FCH name tuple tracks harness.schema.

        The duplication is an intentional dependency inversion (the
        checker must not be blinded by a schema rename); this test is
        the fail-loud cross-check that pins the two copies together,
        mirroring the FCH_BLOCK_FIELDS/FCH_FIELDS pattern from R0.2.
        """
        mod = _import_checker_module()
        assert tuple(mod.FCH_FIELD_NAMES) == tuple(FCH_FIELDS)

    def test_checker_detects_renamed_feature(self) -> None:
        mod = _import_checker_module()
        tampered_names = ("renamed_feature", *_V1_FEATURE_NAMES[1:])
        stub = SimpleNamespace(
            FEATURE_NAMES=tampered_names,
            FEATURE_STREAMS=dict(_V1_FEATURE_STREAMS),
            ORACLE_MEDIATED_STREAMS=_V1_ORACLE_MEDIATED_STREAMS,
        )
        violations = mod.check_verifier_surface(stub)
        assert any("FEATURE_NAMES" in v for v in violations)

    def test_checker_detects_reordered_streams(self) -> None:
        """A reorder inside a stream tuple is a violation even with
        membership preserved (positional binding downstream)."""
        mod = _import_checker_module()
        tampered = dict(_V1_FEATURE_STREAMS)
        tampered["channel_ref"] = tuple(reversed(_V1_FEATURE_STREAMS["channel_ref"]))
        stub = SimpleNamespace(
            FEATURE_NAMES=_V1_FEATURE_NAMES,
            FEATURE_STREAMS=tampered,
            ORACLE_MEDIATED_STREAMS=_V1_ORACLE_MEDIATED_STREAMS,
        )
        violations = mod.check_verifier_surface(stub)
        assert any("FEATURE_STREAMS" in v for v in violations)

    def test_checker_detects_widened_oracle_streams(self) -> None:
        mod = _import_checker_module()
        stub = SimpleNamespace(
            FEATURE_NAMES=_V1_FEATURE_NAMES,
            FEATURE_STREAMS=dict(_V1_FEATURE_STREAMS),
            ORACLE_MEDIATED_STREAMS=(*_V1_ORACLE_MEDIATED_STREAMS, "fch_stream"),
        )
        violations = mod.check_verifier_surface(stub)
        assert any("ORACLE_MEDIATED_STREAMS" in v for v in violations)

    def test_checker_detects_fch_leak_by_name(self) -> None:
        """An f_ch field spliced into the surface is reported as the
        specific highest-severity 'no f_ch in the detector' violation,
        not only as a generic tuple mismatch."""
        mod = _import_checker_module()
        tampered = dict(_V1_FEATURE_STREAMS)
        tampered["channel_ref"] = (
            *_V1_FEATURE_STREAMS["channel_ref"],
            "sinr_selectivity_std_db",
        )
        stub = SimpleNamespace(
            FEATURE_NAMES=(*_V1_FEATURE_NAMES, "sinr_selectivity_std_db"),
            FEATURE_STREAMS=tampered,
            ORACLE_MEDIATED_STREAMS=_V1_ORACLE_MEDIATED_STREAMS,
        )
        violations = mod.check_verifier_surface(stub)
        assert any("f_ch" in v and "sinr_selectivity_std_db" in v for v in violations)

    def test_checker_detects_missing_attribute(self) -> None:
        mod = _import_checker_module()
        stub = SimpleNamespace(
            FEATURE_NAMES=_V1_FEATURE_NAMES,
            ORACLE_MEDIATED_STREAMS=_V1_ORACLE_MEDIATED_STREAMS,
        )
        violations = mod.check_verifier_surface(stub)
        assert any("FEATURE_STREAMS missing" in v for v in violations)
