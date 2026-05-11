"""Sprint 7-RCA-B1 unit tests -- strength-axis filter on impact selectors.

Covers the post-RCA contract on the four leaf-selector helpers in
:mod:`attacks.impact.replay`, :mod:`attacks.impact.rue_emitter`, and
:mod:`attacks.impact.three_way_separation`:

1. ``replay._select_scenarios(strength_value=...)`` filters by
   ``scenario_tuple.strength_value`` within ``strength_tol``.
2. ``rue_emitter._select_scenarios_for_cell(strength_value=...)`` does
   the same.
3. ``three_way_separation._select_scenarios_for_cell(strength_value=...)``
   does the same.
4. All three default to ``strength_value=None`` (no filter), preserving
   Phase-3 behavior for the smoke gates and any other consumer that
   does not yet pass the new parameter.
5. The float tolerance defends against YAML quantization (e.g. 0.1
   parsed as the nearest binary fraction).
6. The replay public ``iter_paired_legs`` auto-fills
   ``null_strength_value=0.0`` when ``strength_value`` is supplied,
   so callers don't have to know that the null leg's strength is
   always 0.

These tests build a synthetic in-memory manifest and never touch
disk. Each test runs in microseconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from attacks.impact import replay as replay_mod
from attacks.impact import rue_emitter as rue_mod
from attacks.impact import three_way_separation as tw_mod
from attacks.impact.replay import FrozenRelease

# ---------------------------------------------------------------------------
# Synthetic-release fixture
# ---------------------------------------------------------------------------


def _entry(
    *,
    tier: str = "B",
    channel: str = "awgn",
    attack: str,
    strength_value: float,
    baseline: str,
    seed: int,
    traffic: str = "urllc_low_rate_udp",
    mobility: str = "stationary",
    error: object = None,
) -> dict:
    """Build one synthetic manifest entry."""
    sid = f"{tier}-{channel}-{attack}-{strength_value}-{baseline}-" f"{traffic}-{mobility}-{seed}"
    return {
        "scenario_id": sid,
        "tier": tier,
        "shard_path": f"shards/{sid}.h5",
        "shard_sha256": "0" * 64,
        "scenario_tuple": {
            "channel": channel,
            "attack": attack,
            "strength_field": ("p_flip" if attack == "harq_tamper" else "strength_db"),
            "strength_value": float(strength_value),
            "baseline": baseline,
            "traffic": traffic,
            "mobility": mobility,
            "seed": int(seed),
            "num_ues": 1,
            "allocator": None,
        },
        "error": error,
    }


def _make_release(scenarios: list[dict]) -> FrozenRelease:
    """Build a minimal :class:`FrozenRelease` for selector unit tests."""
    return FrozenRelease(
        release_path=Path(""),
        manifest_path=Path(""),
        manifest_dir=Path(""),
        manifest_sha256="test",
        short_sha="test",
        sweep_name="test",
        schema_version="test",
        git_commit="test",
        n_scenarios=len(scenarios),
        frozen_at="test",
        manifest={"scenarios": scenarios},
        release_payload=None,
    )


@pytest.fixture
def multi_strength_release() -> FrozenRelease:
    """Synthetic release with two baselines, six strengths, five seeds."""
    OVER_REPORT_GRID = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]
    scenarios: list[dict] = []
    for bl in ("olla", "salad"):
        # null leg (single strength = 0.0)
        scenarios.extend(
            [
                _entry(
                    attack="null",
                    strength_value=0.0,
                    baseline=bl,
                    seed=seed,
                )
                for seed in range(5)
            ]
        )
        # over_report sweep
        scenarios.extend(
            [
                _entry(
                    attack="over_report",
                    strength_value=v,
                    baseline=bl,
                    seed=seed,
                )
                for v in OVER_REPORT_GRID
                for seed in range(5)
            ]
        )
    # Sort by scenario_id (matches what 01_generate_wheatley_csi.py does)
    scenarios.sort(key=lambda e: e["scenario_id"])
    return _make_release(scenarios)


# ---------------------------------------------------------------------------
# replay._select_scenarios
# ---------------------------------------------------------------------------


class TestReplaySelectScenarios:
    def test_default_no_strength_filter_returns_all(
        self, multi_strength_release: FrozenRelease
    ) -> None:
        rows = replay_mod._select_scenarios(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        # 6 strengths * 5 seeds = 30
        assert len(rows) == 30

    def test_strength_filter_zero(self, multi_strength_release: FrozenRelease) -> None:
        rows = replay_mod._select_scenarios(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_value=0.0,
        )
        assert len(rows) == 5
        assert all(r["scenario_tuple"]["strength_value"] == 0.0 for r in rows)

    def test_strength_filter_nonzero(self, multi_strength_release: FrozenRelease) -> None:
        rows = replay_mod._select_scenarios(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_value=9.0,
        )
        assert len(rows) == 5
        assert all(r["scenario_tuple"]["strength_value"] == 9.0 for r in rows)

    def test_strength_filter_misses_return_empty(
        self, multi_strength_release: FrozenRelease
    ) -> None:
        rows = replay_mod._select_scenarios(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_value=7.5,  # not on the grid
        )
        assert rows == []

    def test_strength_tolerance_absorbs_yaml_quantization(
        self, multi_strength_release: FrozenRelease
    ) -> None:
        """0.1 + 0.2 != 0.3 in IEEE-754; the filter's strength_tol
        must absorb that kind of float drift. Verify by passing a
        value that differs from the grid point by less than the
        default tolerance.
        """
        rows = replay_mod._select_scenarios(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            # 9.0 + machine epsilon -- still well within strength_tol=1e-9
            strength_value=9.0 + 1e-12,
        )
        assert len(rows) == 5

    def test_errored_scenarios_excluded(self) -> None:
        scenarios = [
            _entry(
                attack="over_report",
                strength_value=9.0,
                baseline="olla",
                seed=0,
                error="generation failed",
            ),
            _entry(attack="over_report", strength_value=9.0, baseline="olla", seed=1),
        ]
        release = _make_release(scenarios)
        rows = replay_mod._select_scenarios(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_value=9.0,
        )
        assert len(rows) == 1
        assert rows[0]["scenario_tuple"]["seed"] == 1


# ---------------------------------------------------------------------------
# rue_emitter._select_scenarios_for_cell
# ---------------------------------------------------------------------------


class TestRueEmitterSelector:
    def test_default_no_strength_filter(self, multi_strength_release: FrozenRelease) -> None:
        rows = rue_mod._select_scenarios_for_cell(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert len(rows) == 30

    def test_strength_filter_isolates_one_grid_point(
        self, multi_strength_release: FrozenRelease
    ) -> None:
        for v in (0.0, 3.0, 6.0, 9.0, 12.0, 15.0):
            rows = rue_mod._select_scenarios_for_cell(
                multi_strength_release,
                channel="awgn",
                attack="over_report",
                baseline="olla",
                strength_value=v,
            )
            assert len(rows) == 5
            assert all(
                r["scenario_tuple"]["strength_value"] == v for r in rows
            ), f"strength={v} returned mixed strengths"

    def test_tier_and_strength_filters_compose(self) -> None:
        scenarios = [
            _entry(tier="A", attack="over_report", strength_value=9.0, baseline="olla", seed=0),
            _entry(tier="B", attack="over_report", strength_value=9.0, baseline="olla", seed=0),
            _entry(tier="B", attack="over_report", strength_value=15.0, baseline="olla", seed=0),
        ]
        release = _make_release(scenarios)
        rows = rue_mod._select_scenarios_for_cell(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            tier="B",
            strength_value=9.0,
        )
        assert len(rows) == 1
        assert rows[0]["tier"] == "B"
        assert rows[0]["scenario_tuple"]["strength_value"] == 9.0


# ---------------------------------------------------------------------------
# three_way_separation._select_scenarios_for_cell
# ---------------------------------------------------------------------------


class TestThreeWaySelector:
    def test_strength_filter_isolates(self, multi_strength_release: FrozenRelease) -> None:
        rows = tw_mod._select_scenarios_for_cell(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_value=12.0,
        )
        assert len(rows) == 5
        assert all(r["scenario_tuple"]["strength_value"] == 12.0 for r in rows)

    def test_default_no_filter(self, multi_strength_release: FrozenRelease) -> None:
        rows = tw_mod._select_scenarios_for_cell(
            multi_strength_release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert len(rows) == 30


# ---------------------------------------------------------------------------
# replay.iter_paired_legs -- end-to-end with strength_value, no h5py.
#
# The public iterator resolves shard paths via ``release.resolve_shard_path``,
# checks ``path.is_file()``, and loads columns via ``_load_shard_columns(path)``
# (the loader takes a Path, not an entry -- distinct from the
# rue_emitter / three_way_separation helpers). To exercise the
# iterator without h5py, the fixture below builds a real on-disk
# manifest_dir with empty .h5 file stubs (just enough to satisfy
# ``is_file()``), and the tests monkeypatch ``_load_shard_columns``
# to parse the strength out of the file's basename.
# ---------------------------------------------------------------------------


@pytest.fixture
def multi_strength_release_on_disk(tmp_path: Path) -> FrozenRelease:
    """Same scenario set as ``multi_strength_release`` but with
    actual zero-byte ``.h5`` files at the resolved paths so the
    public iterator's ``is_file()`` check passes.
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    OVER_REPORT_GRID = [0.0, 3.0, 6.0, 9.0, 12.0, 15.0]
    scenarios: list[dict] = []

    def add(attack, strength_value, baseline, seed):
        entry = _entry(
            attack=attack,
            strength_value=strength_value,
            baseline=baseline,
            seed=seed,
        )
        # Override the synthetic shard_path with a real path under
        # the temp manifest_dir, and touch the file so is_file()
        # returns True.
        sid = entry["scenario_id"]
        shard_path = shard_dir / f"{sid}.h5"
        shard_path.touch()
        entry["shard_path"] = str(shard_path)
        scenarios.append(entry)

    for bl in ("olla", "salad"):
        for seed in range(5):
            add("null", 0.0, bl, seed)
        for v in OVER_REPORT_GRID:
            for seed in range(5):
                add("over_report", v, bl, seed)
    scenarios.sort(key=lambda e: e["scenario_id"])

    # Manifest_dir is the tmp_path; resolve_shard_path takes
    # the basename of the recorded shard_path and joins to
    # manifest_dir. Our shard_path is absolute and exists, so
    # resolve_shard_path returns it unchanged.
    return FrozenRelease(
        release_path=Path(""),
        manifest_path=tmp_path / "manifest.json",
        manifest_dir=tmp_path,
        manifest_sha256="test",
        short_sha="test",
        sweep_name="test",
        schema_version="test",
        git_commit="test",
        n_scenarios=len(scenarios),
        frozen_at="test",
        manifest={"scenarios": scenarios},
        release_payload=None,
    )


class TestIterPairedLegsStrengthFilter:
    """The public iterator's contract: when ``strength_value`` is
    passed, the attacked leg is filtered to that strength; the
    null leg auto-fills ``strength_value=0.0``.

    These tests monkeypatch ``replay_mod._load_shard_columns`` (the
    Path-based loader actually used by ``iter_paired_legs`` --
    distinct from the rue_emitter / three_way_separation
    entry-based loaders) to return a sentinel dict derived from
    the file basename, so the test runs without h5py while still
    exercising the iterator's pairing and strength-filter logic.
    """

    @staticmethod
    def _fake_loader_from_path(path):
        """Parse strength/attack out of the scenario_id-derived
        basename. The synthetic ``_entry()`` builds scenario_ids of
        the form ``B-awgn-<attack>-<strength_value>-<baseline>-
        <traffic>-<mobility>-<seed>``, so a stem-split recovers
        both.
        """
        stem = path.stem
        # Stem layout: B-awgn-<attack>-<strength_value>-<baseline>-...
        parts = stem.split("-")
        return {
            "__attack__": parts[2],
            "__strength__": float(parts[3]),
        }

    def test_auto_null_strength_fill_to_zero(
        self,
        multi_strength_release_on_disk: FrozenRelease,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            replay_mod,
            "_load_shard_columns",
            self._fake_loader_from_path,
        )

        pairs = list(
            replay_mod.iter_paired_legs(
                multi_strength_release_on_disk,
                channel="awgn",
                attack="over_report",
                baseline="olla",
                strength_value=9.0,
            )
        )

        # Five seeds, all paired.
        assert len(pairs) == 5
        for p in pairs:
            assert p.null_columns["__attack__"] == "null"
            assert p.null_columns["__strength__"] == 0.0
            assert p.attacked_columns["__attack__"] == "over_report"
            assert p.attacked_columns["__strength__"] == 9.0

    def test_explicit_null_strength_value_override(
        self,
        multi_strength_release_on_disk: FrozenRelease,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Callers can override the null leg's strength filter
        explicitly (rare, but the parameter exists for symmetry).
        """
        monkeypatch.setattr(
            replay_mod,
            "_load_shard_columns",
            self._fake_loader_from_path,
        )

        # Override to a non-zero value -- since no null entry has
        # strength=3.0 in our fixture, the iterator should yield 0 pairs.
        pairs = list(
            replay_mod.iter_paired_legs(
                multi_strength_release_on_disk,
                channel="awgn",
                attack="over_report",
                baseline="olla",
                strength_value=9.0,
                null_strength_value=3.0,
            )
        )
        assert pairs == []

    def test_no_strength_filter_preserves_phase3_behavior(
        self,
        multi_strength_release_on_disk: FrozenRelease,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When ``strength_value=None`` (the default), the iterator
        falls back to its pre-RCA behavior. The Phase-3 smoke gates
        depend on this default.
        """
        monkeypatch.setattr(
            replay_mod,
            "_load_shard_columns",
            self._fake_loader_from_path,
        )

        pairs = list(
            replay_mod.iter_paired_legs(
                multi_strength_release_on_disk,
                channel="awgn",
                attack="over_report",
                baseline="olla",
            )
        )
        # Five seeds. Each seed has 6 attacked entries (one per
        # strength); setdefault picks the first one in manifest order.
        assert len(pairs) == 5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
