"""Sprint 7-RCA-B2 unit tests -- ``scenario_id`` formatter.

Covers the post-RCA scenario_id formatter contract:

* The new :func:`harness.sweep._format_strength_value` is byte-identical
  to the pre-RCA ``f"{v:.1f}"`` formatter for every value that the
  v1 sweep grids actually use AND that round-trips at ``.1f``
  precision. This is the backward-compatibility anchor: the
  scenario_ids for over_report / under_report / oscillatory /
  targeted_tail / ri_inflate / ri_deflate / pmi_randomize / null
  must not change between pre-RCA and post-RCA, so the
  manifest_sha256 anchor for non-harq scenarios is preserved.

* The formatter escalates to higher precision for values that do
  NOT round-trip at ``.1f`` -- the v1 ``harq_tamper`` grid points
  ``0.05`` and ``0.15`` -- so 0.05 / 0.10 / 0.15 are now three
  distinct strings rather than a three-way collision on ``"0.1"``.

* The formatter never emits filesystem-unsafe characters; the
  :func:`harness.sweep.scenario_id` wrapper sanitizes dots to
  underscores but ``_format_strength_value`` must not introduce
  characters the sanitizer drops silently.

* The full :func:`harness.sweep.scenario_id` produces distinct IDs
  for every distinct strength on each v1 attack's grid.

These tests are pure-Python (no torch / h5py / Sionna) and run in
milliseconds.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import pytest

# The tests are imported from the test runner with the repo's src/
# already on sys.path via tests/conftest.py; if a developer invokes
# this module directly (``python3 tests/unit/test_scenario_id_format.py``)
# the fallback keeps things working.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness.sweep import _format_strength_value, scenario_id

# ---------------------------------------------------------------------------
# Backward compatibility -- every v1 sweep value still renders the same
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """The new formatter must produce byte-identical output to ``.1f``
    for every value that v1's non-harq attack grids contain.

    This is the manifest_sha256-preservation contract: a fresh
    materialization of the v1 sweep under the new formatter must
    produce the same scenario_ids as the frozen v1 release for
    every attack except ``harq_tamper`` (whose IDs change by design
    -- they were colliding before).
    """

    @pytest.mark.parametrize(
        "value,expected",
        [
            # over_report / under_report grid
            (0.0, "0.0"),
            (3.0, "3.0"),
            (6.0, "6.0"),
            (9.0, "9.0"),
            (12.0, "12.0"),
            (15.0, "15.0"),
            # oscillatory / targeted_tail share the same shape
            # (already covered by the items above).
        ],
    )
    def test_float_grids_unchanged(self, value: float, expected: str) -> None:
        assert _format_strength_value(value) == expected

    @pytest.mark.parametrize(
        "value,expected",
        [
            # ri_inflate / ri_deflate grids parsed by YAML as ints
            (0, "0"),
            (1, "1"),
            (2, "2"),
            (3, "3"),
            # pmi_randomize -- single-element integer grid
        ],
    )
    def test_integer_grids_unchanged(self, value: int, expected: str) -> None:
        assert _format_strength_value(value) == expected

    def test_bool_is_not_int_special_case(self) -> None:
        """``isinstance(True, int)`` is True in Python; the formatter
        must not accept booleans as strength values silently. We
        treat True/False as ints because they cast to 1/0, but we
        document the behavior here so a future change cannot drift
        it without a test failure.
        """
        # bool subclasses int. We accept this behavior because no
        # v1 attack YAML uses bools and the harness never reaches
        # this code path with a bool.
        assert _format_strength_value(True) == "1"
        assert _format_strength_value(False) == "0"


# ---------------------------------------------------------------------------
# B2 collision fix -- harq_tamper grid is now unambiguous
# ---------------------------------------------------------------------------


class TestHarqTamperCollisionFix:
    """The v1 ``harq_tamper`` strength grid ``[0.0, 0.05, 0.10, 0.15,
    0.25, 0.50]`` produced three identical strings (``"0.1"``) for
    {0.05, 0.10, 0.15} under the pre-RCA formatter. The new
    formatter must give six distinct strings.
    """

    HARQ_GRID: ClassVar[tuple[float, ...]] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.50)

    def test_grid_renders_distinctly(self) -> None:
        formatted = [_format_strength_value(v) for v in self.HARQ_GRID]
        assert len(set(formatted)) == len(self.HARQ_GRID), (
            f"harq_tamper grid {self.HARQ_GRID} formatted to "
            f"{formatted}; expected 6 distinct strings"
        )

    @pytest.mark.parametrize(
        "value,expected",
        [
            (0.0, "0.0"),
            (0.05, "0.05"),
            (0.10, "0.1"),
            (0.15, "0.15"),
            (0.25, "0.25"),
            (0.50, "0.5"),
        ],
    )
    def test_harq_grid_values(self, value: float, expected: str) -> None:
        assert _format_strength_value(value) == expected

    def test_pre_rca_collision_no_longer_occurs(self) -> None:
        """Pre-RCA: f"{0.05:.1f}" == f"{0.10:.1f}" == f"{0.15:.1f}" == "0.1"."""
        a = _format_strength_value(0.05)
        b = _format_strength_value(0.10)
        c = _format_strength_value(0.15)
        assert a != b
        assert b != c
        assert a != c


# ---------------------------------------------------------------------------
# Round-trip property -- every value the formatter emits must parse
# back to the same float (within IEEE-754 precision)
# ---------------------------------------------------------------------------


class TestRoundTripProperty:
    """The core correctness invariant: ``float(_format_strength_value(v)) == v``
    for every v on a v1 grid. Without this, the formatter could
    silently quantize distinct grid points to the same float and
    re-introduce a B2-style collision via a different route.
    """

    ALL_V1_GRID_VALUES: ClassVar[tuple[float | int, ...]] = (
        # null
        *[0.0],
        # over_report / under_report
        *[0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
        # oscillatory / targeted_tail
        *[0.0, 3.0, 6.0, 9.0, 12.0],
        # ri_inflate / ri_deflate (int grid)
        *[0, 1, 2, 3],
        # pmi_randomize
        *[0, 1],
        # harq_tamper
        *[0.0, 0.05, 0.10, 0.15, 0.25, 0.50],
    )

    @pytest.mark.parametrize("value", ALL_V1_GRID_VALUES)
    def test_value_round_trips(self, value: float | int) -> None:
        formatted = _format_strength_value(value)
        # int -> str -> int round-trips trivially; float -> str ->
        # float must match within IEEE-754 representability of the
        # input float (which is what _format_strength_value
        # promises).
        parsed = float(formatted)
        assert parsed == float(value), (
            f"value={value!r} formatted to {formatted!r} which parses "
            f"back to {parsed!r}; round-trip failed"
        )


# ---------------------------------------------------------------------------
# Filesystem-safety -- formatter output must survive _sanitize_id
# ---------------------------------------------------------------------------


class TestFilesystemSafety:
    """The formatter's output gets fed into a sanitizer that replaces
    every non-alphanumeric, non-underscore character with ``_``.
    The formatter must therefore emit only characters that the
    sanitizer either preserves or maps deterministically -- it must
    NOT emit characters that would cause two distinct values to
    sanitize to the same string.
    """

    @pytest.mark.parametrize(
        "value",
        [
            0.0,
            3.0,
            0.05,
            0.10,
            0.15,
            0.25,
            0.50,
            1.0,
            9.0,
            15.0,
            # Negative values (defensive -- no v1 attack uses them but
            # the formatter must still be sanitization-safe).
            -1.0,
            -0.5,
            -3.0,
        ],
    )
    def test_format_then_sanitize_is_deterministic(self, value: float) -> None:
        formatted = _format_strength_value(value)
        # Only ``.`` and ``-`` need replacement under the canonical
        # sanitizer. Verify the formatter emits nothing else
        # surprising.
        for ch in formatted:
            assert ch.isalnum() or ch in ("-", "."), (
                f"value={value!r} formatted to {formatted!r}; "
                f"character {ch!r} is neither alnum nor . / -"
            )


# ---------------------------------------------------------------------------
# scenario_id wrapper -- the full ID is distinct for every v1 grid
# point on every attack
# ---------------------------------------------------------------------------


class TestFullScenarioIdDistinctness:
    """End-to-end: build the full scenario_id string for every v1
    grid point at a fixed (tier, channel, baseline, traffic,
    mobility, seed) and assert distinctness within each attack.
    """

    @pytest.mark.parametrize(
        "attack,strength_field,grid",
        [
            (
                "over_report",
                "strength_db",
                [
                    0.0,
                    3.0,
                    6.0,
                    9.0,
                    12.0,
                    15.0,
                    16.0,
                    17.0,
                    18.0,
                    19.0,
                    20.0,
                    21.0,
                    24.0,
                    27.0,
                    30.0,
                ],
            ),
            (
                "under_report",
                "strength_db",
                [
                    0.0,
                    3.0,
                    6.0,
                    9.0,
                    12.0,
                    15.0,
                    16.0,
                    17.0,
                    18.0,
                    19.0,
                    20.0,
                    21.0,
                    24.0,
                    27.0,
                    30.0,
                ],
            ),
            ("oscillatory", "strength_db", [0.0, 3.0, 6.0, 9.0, 12.0]),
            ("targeted_tail", "strength_db", [0.0, 3.0, 6.0, 9.0, 12.0]),
            (
                "harq_tamper",
                "p_flip",
                [0.0, 0.05, 0.10, 0.15, 0.25, 0.50],
            ),
            ("ri_inflate", "delta_rank", [0, 1, 2, 3]),
            ("ri_deflate", "delta_rank", [0, 1, 2, 3]),
            ("pmi_randomize", "tampered_rate", [0, 1]),
        ],
    )
    def test_full_id_unique_per_grid(
        self, attack: str, strength_field: str, grid: list[float | int]
    ) -> None:
        ids = [
            scenario_id(
                tier="B",
                channel="awgn",
                attack=attack,
                strength_field=strength_field,
                strength_value=v,
                baseline="olla",
                traffic="urllc_low_rate_udp",
                mobility="stationary",
                seed=0,
            )
            for v in grid
        ]
        assert len(set(ids)) == len(grid), (
            f"attack={attack!r}, grid={grid} produced colliding IDs: "
            f"{[i for i in ids if ids.count(i) > 1]}"
        )


# ---------------------------------------------------------------------------
# Phase 4 Sprint 9.4 -- harq_tamper grid ceiling guard
# ---------------------------------------------------------------------------


class TestSprint94HarqGridCeiling:
    """Sprint 9.4 originally extended harq_tamper's ``p_flip`` grid
    with {0.65, 0.80, 0.95} to substantiate a paper Sec. III
    "near-random HARQ regime" claim. The build failed every one of
    those scenarios at runtime because ``HARQTamperAttack.__post_init__``
    enforces a ``[0.0, 0.5]`` ceiling grounded in the threat-model
    formalization (Sec. 5.5): above 0.5 the noise channel is
    information-preserving up to a known label inversion, so the
    new points were equivalent in mutual information to v1.1 grid
    points (I(p=0.65) = I(p=0.35), etc.).

    The extension was withdrawn. This test guards the correction:
    the v1 harq_tamper YAML's grid must stay strictly within the
    operator's documented domain so a future contributor cannot
    silently re-introduce the same bug.
    """

    V1_HARQ_GRID: ClassVar[tuple[float, ...]] = (0.0, 0.05, 0.10, 0.15, 0.25, 0.50)

    def test_yaml_grid_inside_operator_domain(self) -> None:
        """The grid in ``configs/attacks/harq_tamper.yaml`` must not
        contain any value the ``HARQTamperAttack`` dataclass would
        reject at ``__post_init__``. The dataclass-documented
        domain is ``[0.0, 0.5]``.
        """
        import yaml

        repo_root = Path(__file__).resolve().parents[2]
        with open(repo_root / "configs" / "attacks" / "harq_tamper.yaml") as f:
            cfg = yaml.safe_load(f)
        grid = [float(v) for v in cfg["strength_grid"]]
        for v in grid:
            assert 0.0 <= v <= 0.5, (
                f"harq_tamper.yaml strength_grid contains {v}, which is "
                f"outside HARQTamperAttack's [0.0, 0.5] threat-model domain. "
                f"Values above 0.5 are information-equivalent to a v1.1 "
                f"point via label inversion (see harq_tamper.yaml header) "
                f"and the operator rejects them at __post_init__."
            )

    def test_v1_grid_is_v1_1_form(self) -> None:
        """The v1 harq_tamper grid must match the v1.1 form. The
        Sprint 9.4 extension was withdrawn; if a future sprint
        wants to re-extend it, the operator's threat-model
        invariant has to be revisited first.
        """
        import yaml

        repo_root = Path(__file__).resolve().parents[2]
        with open(repo_root / "configs" / "attacks" / "harq_tamper.yaml") as f:
            cfg = yaml.safe_load(f)
        grid = tuple(float(v) for v in cfg["strength_grid"])
        assert grid == self.V1_HARQ_GRID, (
            f"harq_tamper grid is {grid}; expected {self.V1_HARQ_GRID}. "
            f"If this diverges, the operator's [0.0, 0.5] threat-model "
            f"invariant in src/attacks/harq_tamper.py needs to be "
            f"revisited first."
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
