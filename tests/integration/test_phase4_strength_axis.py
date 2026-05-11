"""Sprint 7-RCA-B1 integration test -- strength-axis fix end-to-end.

The unit tests in ``tests/unit/test_strength_axis_filter.py`` verify
that the leaf selectors filter by ``strength_value``. The unit
tests in ``tests/unit/test_scenario_id_format.py`` verify the
formatter no longer collides. This integration test verifies the
overall regression contract:

* Build a synthetic 2-strength v1-shaped release where strength=0
  shards encode RUE-waste = 0 (the no-op leg, mcs=27 / decoded=1)
  and strength=high shards encode RUE-waste > 0 (an honest
  attack signature, mcs=27 but decoded=0).

* Run :func:`compute_directional_contrast` at strength=0 vs.
  strength=high. The pre-RCA emitter collapsed both calls to the
  same lex-tail shard; the post-RCA emitter must return distinct
  ``dd_mean`` values.

* Same test on :func:`compute_per_attack_metrics` and on
  :func:`compute_three_way_contrast`. All three emitters share
  the same B1 bug class, so the regression must clear all three.

This test requires h5py and pulls in the same synthetic-shard /
manifest helpers used by ``test_check_dataset.py`` so the
fixture grammar stays consistent with the rest of the integration
suite.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

# Repo-relative imports.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")

# Pull synthetic-shard helpers from test_check_dataset for fixture
# consistency with the rest of the integration suite. Also pull the
# freeze-stamping helpers from test_attack_impact_replay so the
# synthetic manifest can be loaded by ``load_frozen_release`` (which
# refuses unstamped manifests).
#
# Both modules are loaded via importlib.util because
# tests/integration is not a package. We register them in
# sys.modules BEFORE exec_module so any ``@dataclass(frozen=True)``
# in the helper modules can resolve string annotations -- see
# cpython lib/dataclasses.py:712 for the failure mode this avoids.
_PHASE3_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
_phase3_spec = importlib.util.spec_from_file_location(
    "_phase3_test_check_dataset_for_strength_axis",
    _PHASE3_TEST_PATH,
)
assert _phase3_spec is not None and _phase3_spec.loader is not None
_phase3_test = importlib.util.module_from_spec(_phase3_spec)
sys.modules[_phase3_spec.name] = _phase3_test
_phase3_spec.loader.exec_module(_phase3_test)
_write_synth_shard = _phase3_test._write_synth_shard
_manifest_entry = _phase3_test._manifest_entry
_write_manifest = _phase3_test._write_manifest

_SPRINT1_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_sprint1_spec = importlib.util.spec_from_file_location(
    "_sprint1_test_attack_impact_replay_for_strength_axis",
    _SPRINT1_TEST_PATH,
)
assert _sprint1_spec is not None and _sprint1_spec.loader is not None
_sprint1_test = importlib.util.module_from_spec(_sprint1_spec)
sys.modules[_sprint1_spec.name] = _sprint1_test
_sprint1_spec.loader.exec_module(_sprint1_test)
_stamp_manifest_as_frozen = _sprint1_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _sprint1_test._write_synthetic_release_archive


from attacks.impact import load_frozen_release  # noqa: E402
from attacks.impact.per_attack_metrics import (  # noqa: E402
    compute_per_cell_metrics,
)
from attacks.impact.rue_emitter import (  # noqa: E402
    compute_directional_contrast,
)
from attacks.impact.three_way_separation import (  # noqa: E402
    compute_overlap_test,
)
from metrics import SchedulingWindow  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture: 2-strength synthetic release
# ---------------------------------------------------------------------------


@pytest.fixture
def two_strength_release(tmp_path: Path):
    """Build a synthetic v1-shaped release with two strength points.

    Shard semantics:
      * strength=0: every slot decoded successfully (rue_waste = 0).
      * strength=9: every slot fails (decoded=0, rue_waste large).

    The B1 bug collapses both legs to the same shard via
    setdefault; the fix must return distinct waste values for the
    two strengths.

    The fixture builds two baselines (olla, salad) and five seeds
    so the bootstrap CIs are well-defined.
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()

    sched = SchedulingWindow.boccuzzi_example()
    n_slots = 64

    scenarios: list[dict] = []

    def add_shard(*, channel, attack, baseline, strength_value, seed, decoded):
        sid = f"tier_B__{channel}__{attack}__strength_{strength_value}__" f"{baseline}__seed_{seed}"
        shard_path = shard_dir / f"{sid}.h5"
        # _write_synth_shard's default columns cover mcs / num_prb /
        # num_data_symbols / code_rate / is_dl_slot / decoded / ri_*.
        # The Phase-4 metrics this test exercises read additional
        # columns that _write_synth_shard does not provide by default:
        #
        #   metric                              -> needed column(s)
        #   rue_good / rue_sched (rue_waste)    -> urllc_packet_present,
        #                                          urllc_deadline_met
        #   empirical_bler (per_attack BLER)    -> num_allocated_re
        #   rank_oscillation_rate (per_attack)  -> rank
        #
        # The synthetic semantics we want:
        #   * no URLLC slots (urllc_packet_present=False everywhere) so
        #     the URLLC-deadline penalty in rue_good never activates and
        #     rue_waste reduces cleanly to "scheduled - decoded".
        #   * a fixed allocation per slot so empirical_bler weights every
        #     slot equally.
        #   * a fixed rank so rank_oscillation_rate is identically zero
        #     and never enters the metric comparison.
        n = n_slots
        extra = {
            "urllc_packet_present": np.zeros(n, dtype=np.uint8),
            "urllc_deadline_met": np.zeros(n, dtype=np.uint8),
            "num_allocated_re": np.full(n, 273 * 11 * 12, dtype=np.int64),
            "rank": np.full(n, 1, dtype=np.int64),
        }
        _write_synth_shard(
            shard_path,
            n_slots=n,
            mcs_value=27,
            decoded=decoded,
            extra_columns=extra,
        )
        scenarios.append(
            _manifest_entry(
                scenario_id=sid,
                shard_path=shard_path,
                tier="B",
                channel=channel,
                attack=attack,
                baseline=baseline,
                seed=seed,
                strength_value=float(strength_value),
                strength_field="strength_db",
                n_slots=n_slots,
            )
        )

    for baseline in ("olla", "salad", "salad_cqi"):
        # null leg: 5 seeds, single strength=0, decoded=True (rue_waste=0)
        for seed in range(5):
            add_shard(
                channel="awgn",
                attack="null",
                baseline=baseline,
                strength_value=0.0,
                seed=seed,
                decoded=True,
            )
        # over_report sweep: strength=0 -> decoded=True, strength=9 -> decoded=False
        for strength, decoded in [(0.0, True), (9.0, False)]:
            for seed in range(5):
                add_shard(
                    channel="awgn",
                    attack="over_report",
                    baseline=baseline,
                    strength_value=strength,
                    seed=seed,
                    decoded=decoded,
                )

    manifest_path = _write_manifest(
        tmp_path,
        sweep_name="strength_axis_synthetic",
        scenarios=scenarios,
    )

    # The synthetic manifest from _write_manifest is unstamped --
    # load_frozen_release refuses it without the freeze fields. Mirror
    # the test_attack_impact_replay.py pattern: stamp the manifest in
    # place and write the sibling release archive.
    pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
    _write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_stamp_sha,
        frozen_at=frozen_at,
        sweep_name="strength_axis_synthetic",
        n_scenarios=len(scenarios),
    )

    release = load_frozen_release(manifest_path)
    return release, sched


# ---------------------------------------------------------------------------
# Regression tests -- distinct strengths must produce distinct metrics
# ---------------------------------------------------------------------------


class TestDirectionalContrastB1Regression:
    """``compute_directional_contrast`` at strength=0 vs. strength=9
    must return distinct ``dd_mean`` values. Pre-RCA, both calls
    returned the same value because the leaf selector collapsed
    both strengths into the same lex-tail shard."""

    def test_strength_axis_distinguishes_directional_dd(self, two_strength_release) -> None:
        release, sched = two_strength_release

        dc_zero = compute_directional_contrast(
            release,
            channel="awgn",
            attack="over_report",
            olla_baseline="olla",
            salad_baseline="salad",
            sched=sched,
            tier="B",
            strength_value=0.0,
        )
        dc_high = compute_directional_contrast(
            release,
            channel="awgn",
            attack="over_report",
            olla_baseline="olla",
            salad_baseline="salad",
            sched=sched,
            tier="B",
            strength_value=9.0,
        )

        # Both cells should have 5 seeds populated.
        assert dc_zero.n_seeds == 5
        assert dc_high.n_seeds == 5

        # strength=0 leg: every shard has decoded=True and
        # urllc_packet_present=False everywhere, so rue_good ==
        # rue_sched and rue_waste = 0. Therefore delta_attack_olla
        # = 0 and the double-difference is 0.
        assert dc_zero.double_difference_mean == pytest.approx(0.0, abs=1e-9), (
            f"strength=0 should produce zero double-difference; "
            f"got {dc_zero.double_difference_mean}"
        )
        assert dc_zero.delta_attack_olla_mean == pytest.approx(0.0, abs=1e-9)

        # strength=9 leg: every attacked shard has decoded=False,
        # so rue_good = 0 and rue_waste = rue_sched > 0; therefore
        # delta_attack_olla > 0. (The double-difference here is
        # also ~0 because OLLA and SALAD are made to fail
        # identically in this contrived fixture; the load-bearing
        # regression check is on the per-arm delta, which would
        # have been silently collapsed to delta(strength=0) by the
        # pre-RCA selector bug.)
        assert dc_high.delta_attack_olla_mean > 0.0, (
            f"strength=9 should produce positive per-arm delta; "
            f"got {dc_high.delta_attack_olla_mean}"
        )
        assert dc_zero.delta_attack_olla_mean != dc_high.delta_attack_olla_mean, (
            f"strength axis collapsed: delta_attack_olla_mean is identical "
            f"between strength=0 ({dc_zero.delta_attack_olla_mean}) and "
            f"strength=9 ({dc_high.delta_attack_olla_mean})"
        )


class TestPerAttackMetricsB1Regression:
    """``compute_per_cell_metrics`` at strength=0 vs. strength=9 must
    return distinct ``bler_mean`` values."""

    def test_strength_axis_distinguishes_bler(self, two_strength_release) -> None:
        release, _sched = two_strength_release

        m_zero = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_field="strength_db",
            strength_value=0.0,
        )
        m_high = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_field="strength_db",
            strength_value=9.0,
        )

        # strength=0: every slot decoded successfully -> BLER = 0.
        # strength=9: every slot fails -> BLER = 1.
        assert m_zero.bler_mean == pytest.approx(0.0, abs=1e-9)
        assert m_high.bler_mean == pytest.approx(1.0, abs=1e-9)

        # The two cells must NOT be identical (the pre-RCA bug).
        assert m_zero.bler_mean != m_high.bler_mean


class TestOverlapTestB1Regression:
    """``compute_overlap_test`` at strength=0 vs. strength=9 must
    return distinct ``dd_v_mean`` values. The overlap test
    consumes ``_per_seed_rue_waste_with_columns`` -- a different
    leaf selector than ``compute_directional_contrast`` uses --
    so this test exercises a separate B1 fix site."""

    def test_strength_axis_distinguishes_overlap(self, two_strength_release) -> None:
        release, sched = two_strength_release

        ov_zero = compute_overlap_test(
            release,
            channel="awgn",
            attack="over_report",
            sched=sched,
            tier="B",
            strength_value=0.0,
        )
        ov_high = compute_overlap_test(
            release,
            channel="awgn",
            attack="over_report",
            sched=sched,
            tier="B",
            strength_value=9.0,
        )

        assert ov_zero.n_seeds == 5
        assert ov_high.n_seeds == 5

        # OverlapTestResult does not surface a scalar
        # ``delta_olla_mean`` field -- it exposes only the per-seed
        # list ``delta_olla_per_seed`` plus the dd statistics
        # (``olla_vs_vanilla_dd_mean``, etc.). In this fixture, OLLA
        # and SALAD fail identically at strength=9 so the dd means
        # cancel to zero at both strengths and don't distinguish; the
        # discriminator is the per-arm delta itself. We compute its
        # mean from the per-seed list.
        mean_zero = sum(ov_zero.delta_olla_per_seed) / max(len(ov_zero.delta_olla_per_seed), 1)
        mean_high = sum(ov_high.delta_olla_per_seed) / max(len(ov_high.delta_olla_per_seed), 1)

        # strength=0: every shard has decoded=True and urllc=False so
        # rue_waste = 0 -> delta_olla = 0 for every seed.
        assert mean_zero == pytest.approx(
            0.0, abs=1e-9
        ), f"strength=0 should produce zero delta_olla; got {mean_zero}"
        # strength=9: attacked shards have decoded=False so
        # rue_waste > 0 -> delta_olla > 0 for every seed.
        assert mean_high > 0.0, f"strength=9 should produce positive delta_olla; got {mean_high}"
        assert mean_zero != mean_high


# ---------------------------------------------------------------------------
# Cross-cutting: empty-cell behavior at a strength outside the grid
# ---------------------------------------------------------------------------


class TestStrengthOutsideGridReturnsEmpty:
    """Asking for a strength that doesn't exist in the manifest must
    return an empty / nan-filled cell -- NOT silently fall back to
    a different strength."""

    def test_per_attack_metrics_off_grid_strength(self, two_strength_release) -> None:
        release, _sched = two_strength_release
        # strength=7.5 is not on the synthetic grid; the cell must
        # report n_seeds=0.
        m = compute_per_cell_metrics(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            strength_field="strength_db",
            strength_value=7.5,
        )
        assert m.n_seeds == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
