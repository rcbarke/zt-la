"""Phase 4 Sprint 4 -- Three-way controller separation acceptance test.

Sprint-4 acceptance gate from ``DEVELOPMENT.md``::

    At least one (channel, attack) pair has a 95% CI lower bound on
    the OLLA-vs-vanilla-SALAD double-difference strictly greater than
    zero, and the corresponding OLLA-vs-SALAD-with-CQI lower bound is
    statistically distinguishable from the OLLA-vs-vanilla-SALAD
    lower bound by overlap test. This is the paper Sec. III "three-way
    separation" requirement made into a fail-fast acceptance gate.
    Implemented as
    tests/integration/test_three_way_separation.py
    ::test_olla_vs_salad_directional_signature_holds_on_v1
    (which also reproduces Phase 3 gate (b) byte-for-byte).

This file pairs five concerns into one suite so the headline node
exercises every machinery surface that Sprint 4 owns:

1. ``TestTransientWindowMetric`` -- structural tests for the SALAD-
   with-CQI 5-10 slot transient (windowed RUE-waste delta, paired-
   bootstrap on synthetic shards).
2. ``TestMCSDivergenceClaim`` -- structural tests for the vanilla-
   SALAD MCS-layer immunity claim (in-scope vs out-of-scope attacks,
   structurally-zero detection on identical paired-leg MCS columns).
3. ``TestOverlapTestStatistical`` -- structural tests for the
   distinguishability bootstrap between the two directional arms.
4. ``TestThreeWayContrastComposition`` -- end-to-end tests of
   :func:`compute_three_way_contrast` on the synthetic three-baseline
   fixture: shape, ordering of harm magnitudes, signs of CIs.
5. ``TestThreeWayEmitterStructural`` -- end-to-end tests for
   :func:`emit_three_way_separation_table` on the synthetic fixture
   (file shape, schema-version stamp, release-identity round-trip,
   index-digest agreement, tier-scope round-trip).
6. ``TestThreeWayMatchesGateBOnSyntheticTierB`` -- bit-equality
   contract between Sprint 4's emitter (with rng_seed_olla_vs_salad=1)
   and ``check_dataset.gate_b_directional_signatures`` on synthetic
   shards. Pins the byte-for-byte reproduction the Sprint 4 gate text
   requires on a portable fixture so the contract is verifiable on
   every CI host without LFS.
7. ``TestSprint4AcceptanceGate`` -- the headline acceptance test.
   Two arms:

   * The fixture arm builds a fully-frozen synthetic three-baseline
     release (OLLA every-3rd-slot fail, SALAD-CQI every-4th-slot
     fail, vanilla SALAD every-5th-slot fail) and asserts the
     three-way separation holds on the synthetic fixture. The harm
     ordering ``OLLA > SALAD-CQI > vanilla SALAD`` is structural,
     not numerical; it lets us verify the gate on a portable fixture
     without requiring LFS.
   * The real-data arm auto-skips when the v1 release archive is
     still an LFS pointer stub and otherwise asserts the Sprint 4
     gate on the frozen v1 release directly.

The synthetic-shard helpers (``_write_synth_shard``,
``_manifest_entry``, ``_write_manifest``) are imported from
``test_check_dataset`` to keep the synthetic-fixture grammar
identical across the test files; the freeze-stamping and release
archive helpers are imported from ``test_attack_impact_replay`` for
the same reason.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror the convention in test_rue_emitter.py) --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")

from attacks.impact import (  # noqa: E402
    DEFAULT_OVERLAP_RNG_SEED,
    DEFAULT_THREE_WAY_RNG_SEED,
    DEFAULT_TRANSIENT_WINDOW_END,
    DEFAULT_TRANSIENT_WINDOW_START,
    GATE_B_RNG_SEED_OLLA_VS_SALAD,
    GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD,
    MCS_LAYER_IMMUNITY_ATTACKS,
    compute_mcs_divergence_claim,
    compute_overlap_test,
    compute_three_way_contrast,
    compute_transient_window_metric,
    emit_three_way_separation_table,
    load_frozen_release,
)
from metrics import (  # noqa: E402
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
)

# Pull synthetic-shard helpers from test_check_dataset (Phase-3) and
# the freeze-stamping helpers from test_attack_impact_replay (Phase-4
# Sprint 1). Both modules are imported by file path because
# ``tests/integration`` is not a package (no ``__init__.py``).
_PHASE3_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
_phase3_spec = importlib.util.spec_from_file_location(
    "_phase3_test_check_dataset_for_three_way",
    _PHASE3_TEST_PATH,
)
assert _phase3_spec is not None and _phase3_spec.loader is not None
_phase3_test = importlib.util.module_from_spec(_phase3_spec)
_phase3_spec.loader.exec_module(_phase3_test)
_write_synth_shard = _phase3_test._write_synth_shard
_manifest_entry = _phase3_test._manifest_entry
_write_manifest = _phase3_test._write_manifest

_SPRINT1_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_sprint1_spec = importlib.util.spec_from_file_location(
    "_sprint1_test_attack_impact_replay_for_three_way",
    _SPRINT1_TEST_PATH,
)
assert _sprint1_spec is not None and _sprint1_spec.loader is not None
_sprint1_test = importlib.util.module_from_spec(_sprint1_spec)
_sprint1_spec.loader.exec_module(_sprint1_test)
_stamp_manifest_as_frozen = _sprint1_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _sprint1_test._write_synthetic_release_archive

# ---------------------------------------------------------------------------
# Frozen v1 release anchor.
#
# The current Phase-4 release archive's short SHA is read from the
# shared anchor file ``tests/integration/v1_release_anchor.json`` -- the
# single source of truth. A post-re-freeze SHA rotation is then a
# one-line edit to that JSON file rather than a hardcoded-string change
# replicated across every Phase-4 integration test.
# ---------------------------------------------------------------------------
_V1_RELEASE_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "dataset"
    / "wheatley_csi"
    / "manifests"
    / "v1"
    / "release"
)


def _current_v1_release_short_sha() -> str:
    """Return the current frozen v1 release short SHA.

    Sprint 11 cleanup removed the ``tests/integration/v1_release_anchor.json``
    indirection: the live ``dataset/wheatley_csi/manifests/v1/`` directory
    is the single source of truth, and any future re-freeze rotates the
    archive filename, which is what this helper now globs for.

    We require exactly one ``wheatley_csi_v1__<short>.json`` file in
    the release directory. Two archives would indicate orphan-archive
    drift and the test should fail loudly.
    """
    candidates = sorted(_V1_RELEASE_DIR.glob("wheatley_csi_v1__*.json"))
    if len(candidates) != 1:
        raise AssertionError(
            f"expected exactly 1 v1 release archive under {_V1_RELEASE_DIR}, "
            f"found {len(candidates)}: {[p.name for p in candidates]}"
        )
    name = candidates[0].stem
    # Filename grammar: ``wheatley_csi_v1__<short_sha>``
    return name.rsplit("__", 1)[-1]


# Path to the real frozen v1 release archive. When git-lfs has been
# pulled, this is a real JSON; otherwise it is a 3-line pointer stub.
_REAL_V1_RELEASE = (
    _REPO_ROOT
    / "dataset"
    / "wheatley_csi"
    / "manifests"
    / "v1"
    / "release"
    / f"wheatley_csi_v1__{_current_v1_release_short_sha()}.json"
)


# ---------------------------------------------------------------------------
# Helper: build a synthetic three-baseline fixture
# ---------------------------------------------------------------------------


def _real_v1_release_unavailable() -> bool:
    """Return ``True`` iff the real *frozen* v1 release is not on disk
    in a loadable state, so the opt-in full-data reproduction tests
    should self-skip rather than hard-fail.

    Skips on three benign, expected preconditions: a missing release
    archive; a release archive or sibling ``manifest.json`` that is
    still a git-lfs pointer stub; or a sibling ``manifest.json`` that
    is real JSON but **not frozen** -- the legitimate post-regen /
    pre-re-freeze window the Sprint 9.3+/9.5 ``--regen-list`` workflow
    leaves the manifest in until the closing re-freeze runs. A
    manifest that *is* frozen but fails a deeper integrity check is
    deliberately not covered here -- that is genuine corruption and
    must hard-fail.

    Mirrored from ``test_attack_impact_replay`` and ``test_rue_emitter``
    so this test file can be moved or run in isolation.
    """
    if not _REAL_V1_RELEASE.is_file():
        return True
    try:
        head = _REAL_V1_RELEASE.read_bytes()[:64]
    except OSError:
        return True
    if head.startswith(b"version https://git-lfs.github.com/spec/"):
        return True

    manifest_path = _REAL_V1_RELEASE.parent.parent / "manifest.json"
    if not manifest_path.is_file():
        return True
    try:
        with manifest_path.open("rb") as fh:
            manifest_head = fh.read(64)
    except OSError:
        return True
    if manifest_head.startswith(b"version https://git-lfs.github.com/spec/"):
        return True

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return True
    return manifest.get("frozen") is not True


def _decoded_pattern(*, n_slots: int, fail_every: int) -> np.ndarray:
    """Return a uint8 ``decoded`` column where every ``fail_every``-th
    slot fails to decode. ``fail_every == 0`` means every slot decodes
    (the null leg's pattern). Mirrors :func:`_build_synthetic_rue_release`'s
    helper.
    """
    d = np.ones(n_slots, dtype=np.uint8)
    if fail_every > 0:
        for t in range(n_slots):
            if t % fail_every == 0:
                d[t] = 0
    return d


def _build_three_way_synthetic_release(
    tmp_path: Path,
    *,
    sweep_name: str = "phase4_sprint4_three_way_synth",
    n_seeds: int = 5,
    channels: tuple[str, ...] = ("awgn",),
    attacks: tuple[str, ...] = ("over_report",),
) -> tuple[Path, Path]:
    """Build a fully-frozen synthetic v1 release that exercises the
    three-baseline emitter path.

    Returns ``(release_path, manifest_path)``.

    For each channel and each attack, the fixture writes six cells:

    * ``(channel, null,        olla)``       -- OLLA null reference
    * ``(channel, attack,      olla)``       -- OLLA attacked
    * ``(channel, null,        salad)``      -- vanilla SALAD null reference
    * ``(channel, attack,      salad)``      -- vanilla SALAD attacked
    * ``(channel, null,        salad_cqi)``  -- SALAD-with-CQI null reference
    * ``(channel, attack,      salad_cqi)``  -- SALAD-with-CQI attacked

    Every shard uses Boccuzzi's documented per-slot constants
    (28/40 DL slots, MCS 27, 11 data symbols, R_code=948/1024,
    full PRB allocation). The harm ordering is structural::

        OLLA      attacked: every 3rd slot fails (highest harm)
        SALAD-CQI attacked: every 4th slot fails
        vanilla   SALAD attacked: every 5th slot fails (lowest harm)

    This ordering produces:

    * OLLA-vs-vanilla-SALAD double-difference > 0 (the Sprint 4 gate's
      strict positivity requirement).
    * OLLA-vs-SALAD-with-CQI double-difference > 0 but smaller in
      magnitude than the OLLA-vs-vanilla-SALAD form (the Sprint 4
      gate's "statistically distinguishable" requirement).
    * Vanilla SALAD's MCS column is identical between null and
      attacked legs (the structurally-zero MCS-divergence claim);
      the attacked-leg ``mcs`` column is unchanged because the
      synthetic shards write the same MCS=27 everywhere.

    Parameters
    ----------
    tmp_path
        Pytest tmp_path root.
    sweep_name
        Manifest sweep name. Surfaced so the byte-equality test can
        write a sibling release archive with a non-clashing name.
    n_seeds
        Number of paired seeds per cell. Default 5 matches gate (a) /
        gate (b)'s Tier-B selection.
    channels
        Channels to emit. Default ``("awgn",)`` keeps the structural
        suite small; the byte-equality test passes a 3-channel tuple.
    attacks
        Attacks to emit. Default ``("over_report",)``; the structural
        suite passes a wider tuple where it needs to.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 40
    is_dl = np.zeros(n, dtype=np.uint8)
    is_dl[:28] = 1  # 28/40 TDD pattern.

    fail_every_by_baseline: dict[str, int] = {
        "olla": 3,
        "salad_cqi": 4,
        "salad": 5,
    }
    baselines = tuple(fail_every_by_baseline)

    scenarios: list[dict[str, Any]] = []
    for channel in channels:
        for baseline in baselines:
            cell_attacks: tuple[str, ...] = ("null", *attacks)
            for attack in cell_attacks:
                fail_every = 0 if attack == "null" else fail_every_by_baseline[baseline]
                for seed in range(n_seeds):
                    shard = out_dir / (
                        f"tierB__ch_{channel}__atk_{attack}__bl_{baseline}__seed_{seed}.h5"
                    )
                    _write_synth_shard(
                        shard,
                        n_slots=n,
                        mcs_value=27,
                        num_data_symbols=11,
                        extra_columns={
                            "is_dl_slot": is_dl,
                            "decoded": _decoded_pattern(n_slots=n, fail_every=fail_every),
                            "urllc_packet_present": np.zeros(n, dtype=np.uint8),
                            "urllc_deadline_met": np.zeros(n, dtype=np.uint8),
                        },
                    )
                    scenarios.append(
                        _manifest_entry(
                            scenario_id=(
                                f"tierB__ch_{channel}__atk_{attack}__bl_{baseline}__seed_{seed}"
                            ),
                            shard_path=shard,
                            tier="B",
                            channel=channel,
                            attack=attack,
                            baseline=baseline,
                            seed=seed,
                            strength_value=9.0 if attack != "null" else 0.0,
                        )
                    )

    manifest_path = _write_manifest(out_dir, sweep_name=sweep_name, scenarios=scenarios)
    pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
    release_path = _write_synthetic_release_archive(
        manifest_path=manifest_path,
        pre_stamp_sha=pre_stamp_sha,
        frozen_at=frozen_at,
        sweep_name=sweep_name,
        n_scenarios=len(scenarios),
    )
    return release_path, manifest_path


# ---------------------------------------------------------------------------
# Section 1: Transient window metric structural tests
# ---------------------------------------------------------------------------


class TestTransientWindowMetric:
    """Structural tests for :func:`compute_transient_window_metric`.

    The synthetic fixture's SALAD-with-CQI attacked leg fails every
    4th slot; null leg always decodes. Over the [0, 10) window, this
    yields 3 failed slots in the attacked leg and 0 in the null leg,
    so the windowed RUE-waste delta is strictly positive on every
    seed.
    """

    def test_transient_metric_has_well_defined_delta(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        metric = compute_transient_window_metric(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert metric.channel == "awgn"
        assert metric.attack == "over_report"
        assert metric.baseline == "salad_cqi"
        assert metric.window_start == DEFAULT_TRANSIENT_WINDOW_START
        assert metric.window_end == DEFAULT_TRANSIENT_WINDOW_END
        assert metric.n_seeds == 5
        assert metric.seeds == [0, 1, 2, 3, 4]
        assert len(metric.delta_per_seed) == 5

        # Every per-seed delta is strictly positive (attacked > null
        # waste over the transient window).
        for d in metric.delta_per_seed:
            assert d > 0.0
        assert metric.delta_mean > 0.0
        # 5 identical samples produce a degenerate (zero-width) CI.
        assert metric.delta_ci_lower == metric.delta_mean
        assert metric.delta_ci_upper == metric.delta_mean

        assert metric.bootstrap_rng_seed == DEFAULT_THREE_WAY_RNG_SEED
        assert metric.bootstrap_n_resamples == DEFAULT_BOOTSTRAP_N
        assert metric.bootstrap_ci_level == DEFAULT_CI_LEVEL

    def test_transient_metric_rejects_null_attack(self, tmp_path: Path) -> None:
        """``compute_transient_window_metric`` is undefined for the null
        leg and must raise rather than silently return a degenerate
        record.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        with pytest.raises(ValueError, match="non-null attack"):
            compute_transient_window_metric(
                release,
                channel="awgn",
                attack="null",
            )

    def test_transient_metric_rejects_inverted_window(self, tmp_path: Path) -> None:
        """``window_end <= window_start`` is undefined and must raise."""
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        with pytest.raises(ValueError, match="window_end"):
            compute_transient_window_metric(
                release,
                channel="awgn",
                attack="over_report",
                window_start=10,
                window_end=5,
            )

    def test_transient_metric_window_too_long_returns_empty(self, tmp_path: Path) -> None:
        """If the window extends past the shard's slot count, every
        seed contributes ``nan`` and is skipped, so ``n_seeds == 0``
        and the delta CI is nan.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        metric = compute_transient_window_metric(
            release,
            channel="awgn",
            attack="over_report",
            # The synthetic shards have 40 slots; ask for [0, 100).
            window_start=0,
            window_end=100,
        )
        assert metric.n_seeds == 0
        assert metric.seeds == []
        assert metric.delta_per_seed == []
        assert metric.delta_mean != metric.delta_mean  # nan

    def test_transient_metric_empty_cell_returns_n_seeds_zero(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        metric = compute_transient_window_metric(
            release,
            channel="tdl_c",  # Not in the synthetic fixture.
            attack="over_report",
        )
        assert metric.n_seeds == 0
        assert metric.delta_per_seed == []


# ---------------------------------------------------------------------------
# Section 2: MCS divergence claim structural tests
# ---------------------------------------------------------------------------


class TestMCSDivergenceClaim:
    """Structural tests for :func:`compute_mcs_divergence_claim`.

    The synthetic fixture writes the same MCS=27 on every slot of
    every shard, so the paired-leg ``mcs_attacked != mcs_null`` count
    is identically zero on every cell. This is exactly the
    structurally-zero condition the claim asserts.
    """

    def test_in_scope_csi_attack_reports_structurally_zero(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        claim = compute_mcs_divergence_claim(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert claim.channel == "awgn"
        assert claim.attack == "over_report"
        assert claim.baseline == "salad"
        assert claim.in_scope is True
        assert claim.n_seeds == 5
        assert claim.seeds == [0, 1, 2, 3, 4]
        assert claim.divergent_slot_count_total == 0
        assert claim.divergent_slot_count_per_seed == [0, 0, 0, 0, 0]
        assert claim.n_slots_total == 5 * 40
        assert claim.structurally_zero is True

    def test_in_scope_attack_membership_matches_paper_taxonomy(self) -> None:
        """The CSI-only family per ``docs/threat_model.md`` Sec. 5
        is exactly ``{over_report, under_report, oscillatory,
        targeted_tail}``. RI / PMI / HARQ-coupled operators are *not*
        in this set because they reach scheduler decisions through
        paths vanilla SALAD does not govern.
        """
        assert (
            frozenset({"over_report", "under_report", "oscillatory", "targeted_tail"})
            == MCS_LAYER_IMMUNITY_ATTACKS
        )
        # Spot-check a few out-of-scope attacks.
        for atk in ("ri_inflate", "ri_deflate", "pmi_randomize", "harq_tamper", "composite"):
            assert atk not in MCS_LAYER_IMMUNITY_ATTACKS

    def test_out_of_scope_attack_reports_in_scope_false(self, tmp_path: Path) -> None:
        """An out-of-scope attack (e.g. ``ri_inflate``) reports
        ``in_scope=False``. The synthetic fixture does not write
        ``ri_inflate`` shards, so the cell additionally has
        ``n_seeds == 0``, but the in_scope bit is what matters here.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        claim = compute_mcs_divergence_claim(
            release,
            channel="awgn",
            attack="ri_inflate",
        )
        assert claim.in_scope is False
        # Out-of-scope cells never report structurally_zero=True even
        # if the empirical count happens to be zero.
        assert claim.structurally_zero is False

    def test_divergent_mcs_disqualifies_structurally_zero(self, tmp_path: Path) -> None:
        """If we manually rewrite the attacked-leg ``mcs`` column to
        differ from the null leg on a single slot, the claim must
        report ``structurally_zero=False`` and a non-zero
        ``divergent_slot_count_total``.

        This is the negative test that ensures the claim's truth
        value depends on the actual paired-leg MCS columns rather
        than on the in_scope flag alone.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)

        # Pick one (awgn, over_report, salad, seed=0) shard and
        # mutate slot 5 to a different MCS so the paired-leg diff is 1.
        target = None
        for entry in release.manifest.get("scenarios", []):
            tup = entry.get("scenario_tuple", {})
            if (
                tup.get("channel") == "awgn"
                and tup.get("attack") == "over_report"
                and tup.get("baseline") == "salad"
                and tup.get("seed") == 0
            ):
                target = release.resolve_shard_path(entry)
                break
        assert target is not None, "synthetic fixture is missing the expected shard"

        with h5py.File(target, "r+") as f:
            mcs = np.array(f["mcs"][:])
            mcs[5] = mcs[5] + 1
            del f["mcs"]
            f.create_dataset("mcs", data=mcs)

        claim = compute_mcs_divergence_claim(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert claim.in_scope is True
        assert claim.divergent_slot_count_total == 1
        assert claim.structurally_zero is False


# ---------------------------------------------------------------------------
# Section 3: Overlap test structural tests
# ---------------------------------------------------------------------------


class TestOverlapTestStatistical:
    """Structural tests for :func:`compute_overlap_test`.

    On the synthetic fixture, vanilla SALAD's per-seed RUE-waste
    delta is smaller than SALAD-with-CQI's (because the 5-slot fail
    period yields fewer failed slots than the 4-slot period within
    a 40-slot shard). The overlap test's per-seed
    ``diff = delta_cqi - delta_vanilla_salad`` is therefore strictly
    positive on every seed, which means the bootstrap CI excludes
    zero and the gate's "distinguishable" verdict fires.
    """

    def test_overlap_test_distinguishes_two_arms(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        result = compute_overlap_test(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert result.channel == "awgn"
        assert result.attack == "over_report"
        assert result.n_seeds == 5
        assert result.seeds == [0, 1, 2, 3, 4]
        assert len(result.diff_per_seed) == 5

        # The synthetic harm ordering is OLLA > SALAD-CQI > vanilla SALAD,
        # so the per-seed double-differences are ordered:
        #   olla_vs_vanilla > olla_vs_cqi > 0.
        assert result.olla_vs_vanilla_dd_mean > result.olla_vs_salad_cqi_dd_mean > 0.0

        # The marginal CIs are degenerate (5 identical samples per seed
        # on the synthetic fixture), so the marginal non-overlap test
        # reduces to "olla_vs_vanilla_dd_mean > olla_vs_salad_cqi_dd_mean".
        # That is true on the fixture by construction.
        assert result.distinguishable is True
        # On the synthetic fixture the per-seed diff is also constant
        # and strictly positive, so the stricter paired-bootstrap test
        # also fires.
        assert result.distinguishable_paired_diff is True

        # The diff vector is per-seed (delta_cqi - delta_vanilla);
        # strictly positive on the fixture.
        for d in result.diff_per_seed:
            assert d > 0.0
        assert result.diff_ci_lower > 0.0

        # The marginal CIs of the two arms are reported as well.
        assert result.olla_vs_vanilla_dd_ci_lower == result.olla_vs_vanilla_dd_mean
        assert result.olla_vs_salad_cqi_dd_ci_lower == result.olla_vs_salad_cqi_dd_mean
        # And the non-overlap test fires because the two means differ.
        assert result.olla_vs_salad_cqi_dd_ci_upper < result.olla_vs_vanilla_dd_ci_lower

        assert result.bootstrap_rng_seed == DEFAULT_OVERLAP_RNG_SEED

    def test_overlap_test_rejects_null_attack(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        with pytest.raises(ValueError, match="non-null attack"):
            compute_overlap_test(
                release,
                channel="awgn",
                attack="null",
            )

    def test_overlap_test_empty_intersection_returns_n_seeds_zero(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        result = compute_overlap_test(
            release,
            channel="tdl_c",  # Not in the synthetic fixture.
            attack="over_report",
        )
        assert result.n_seeds == 0
        assert result.diff_per_seed == []
        assert result.distinguishable is False  # nan CI is not distinguishable.


# ---------------------------------------------------------------------------
# Section 4: Three-way contrast composition tests
# ---------------------------------------------------------------------------


class TestThreeWayContrastComposition:
    """End-to-end tests for :func:`compute_three_way_contrast` on the
    synthetic fixture.
    """

    def test_three_way_contrast_has_all_subrecords(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        c = compute_three_way_contrast(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert c.channel == "awgn"
        assert c.attack == "over_report"
        assert c.strength_value == 9.0

        # Both directional arms populated.
        assert c.olla_vs_vanilla_salad.n_seeds == 5
        assert c.olla_vs_salad_with_cqi.n_seeds == 5
        assert c.olla_vs_vanilla_salad.salad_baseline == "salad"
        assert c.olla_vs_salad_with_cqi.salad_baseline == "salad_cqi"

        # Overlap test populated.
        assert c.overlap.n_seeds == 5
        assert c.overlap.distinguishable is True

        # Transient metric populated.
        assert c.salad_cqi_transient.n_seeds == 5
        assert c.salad_cqi_transient.baseline == "salad_cqi"

        # MCS-divergence claim populated.
        assert c.vanilla_salad_mcs_immunity.in_scope is True
        assert c.vanilla_salad_mcs_immunity.structurally_zero is True

    def test_three_way_harm_ordering_matches_synthetic_fixture(self, tmp_path: Path) -> None:
        """The synthetic fixture sets ``OLLA harm > SALAD-CQI harm >
        vanilla SALAD harm`` by construction (every-3rd > every-4th >
        every-5th decode failure). The Sprint 4 acceptance gate
        requires both:

        * OLLA-vs-vanilla-SALAD double-difference CI lower > 0
        * Magnitude of OLLA-vs-SALAD-with-CQI double-difference is
          smaller than OLLA-vs-vanilla-SALAD (operationalizing
          paper Sec. III's "SALAD-CQI's gradient cancels constant
          bias" claim).
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        c = compute_three_way_contrast(
            release,
            channel="awgn",
            attack="over_report",
        )

        # Both lower bounds strictly positive.
        assert c.olla_vs_vanilla_salad.double_difference_ci_lower > 0.0
        assert c.olla_vs_salad_with_cqi.double_difference_ci_lower > 0.0

        # The OLLA-vs-vanilla-SALAD form has a larger lower bound (more
        # harm reduction by the SALAD comparison) than OLLA-vs-SALAD-CQI.
        assert (
            c.olla_vs_vanilla_salad.double_difference_ci_lower
            > c.olla_vs_salad_with_cqi.double_difference_ci_lower
        )
        # Same ordering at the mean.
        assert (
            c.olla_vs_vanilla_salad.double_difference_mean
            > c.olla_vs_salad_with_cqi.double_difference_mean
        )

    def test_three_way_contrast_per_arm_seed_overrides(self, tmp_path: Path) -> None:
        """Setting ``rng_seed_olla_vs_salad`` and
        ``rng_seed_olla_vs_salad_cqi`` overrides the per-arm bootstrap
        seed. The byte-equality test relies on this to reproduce gate
        (b)'s anchors (1 / 2).
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        c = compute_three_way_contrast(
            release,
            channel="awgn",
            attack="over_report",
            rng_seed_olla_vs_salad=GATE_B_RNG_SEED_OLLA_VS_SALAD,
            rng_seed_olla_vs_salad_cqi=GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD,
        )
        assert c.olla_vs_vanilla_salad.bootstrap_rng_seed == GATE_B_RNG_SEED_OLLA_VS_SALAD
        assert c.olla_vs_salad_with_cqi.bootstrap_rng_seed == GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD


# ---------------------------------------------------------------------------
# Section 5: Emitter structural tests
# ---------------------------------------------------------------------------


class TestThreeWayEmitterStructural:
    """End-to-end ``emit_three_way_separation_table`` invocation on the
    synthetic fixture. Asserts file shape and the index-digest
    agreement.
    """

    def test_emit_writes_table_and_index(self, tmp_path: Path) -> None:
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_three_way_separation_table(release, output_dir=out)
        assert "three_way_separation" in emitted
        # Sprint 11 cleanup: no index.json sidecar.
        assert "index" not in emitted
        table_path = emitted["three_way_separation"]
        assert table_path.is_file()
        # Path layout: <output_dir>/rq1/three_way_separation.json
        assert table_path.parent.name == "rq1"

    def test_table_carries_bootstrap_and_windows(self, tmp_path: Path) -> None:
        """Sprint 11 cleanup: three_way_separation.json no longer
        carries a ``release`` block. The bootstrap, scheduling-window,
        and transient-window blocks remain.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_three_way_separation_table(release, output_dir=out)
        payload = json.loads(emitted["three_way_separation"].read_text(encoding="utf-8"))

        assert payload["schema_version"] == "p4s4.v1"
        # Post-Sprint-11: no release block.
        assert "release" not in payload

        boot = payload["bootstrap"]
        assert boot["n_resamples"] == DEFAULT_BOOTSTRAP_N
        assert boot["ci_level"] == DEFAULT_CI_LEVEL
        assert boot["rng_seed_three_way"] == DEFAULT_THREE_WAY_RNG_SEED
        assert boot["rng_seed_overlap"] == DEFAULT_OVERLAP_RNG_SEED

        sw = payload["scheduling_window"]
        assert sw["tdd_dl_slots"] == 28
        assert sw["tdd_total_slots"] == 40
        assert sw["eta_BW"] == 0.982
        assert sw["eta_CP"] == 0.933
        assert sw["num_prb_max"] == 273
        assert sw["num_sym"] == 14

        tw = payload["transient_window"]
        assert tw["start"] == DEFAULT_TRANSIENT_WINDOW_START
        assert tw["end"] == DEFAULT_TRANSIENT_WINDOW_END

    def test_table_lists_one_contrast_per_supportable_cell(self, tmp_path: Path) -> None:
        """The synthetic fixture has 1 channel x 1 attack on three
        baselines, so the cube admits exactly one three-way contrast.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_three_way_separation_table(release, output_dir=out)
        payload = json.loads(emitted["three_way_separation"].read_text(encoding="utf-8"))

        contrasts = payload["contrasts"]
        assert len(contrasts) == 1
        contrast = contrasts[0]
        assert contrast["channel"] == "awgn"
        assert contrast["attack"] == "over_report"
        # Sub-records are populated.
        assert contrast["olla_vs_vanilla_salad"]["n_seeds"] == 5
        assert contrast["olla_vs_salad_with_cqi"]["n_seeds"] == 5
        assert contrast["overlap"]["n_seeds"] == 5
        assert contrast["overlap"]["distinguishable"] is True
        assert contrast["salad_cqi_transient"]["n_seeds"] == 5
        assert contrast["vanilla_salad_mcs_immunity"]["structurally_zero"] is True

    def test_index_digest_matches_emitted_table(self, tmp_path: Path) -> None:
        import hashlib

        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_three_way_separation_table(release, output_dir=out)
        table_path = emitted["three_way_separation"]
        index_path = emitted["index"]

        idx = json.loads(index_path.read_text(encoding="utf-8"))
        files = idx["files"]
        assert len(files) == 1
        recorded = files[0]
        assert recorded["filename"] == "three_way_separation.json"
        assert recorded["n_contrasts"] == 1

        digest = hashlib.sha256(table_path.read_bytes()).hexdigest()
        assert recorded["sha256"] == digest

    def test_tier_scope_round_trips_through_emitted_files(self, tmp_path: Path) -> None:
        """Both the table and the index must record the ``tier``
        parameter so a downstream consumer can verify the assertion
        contract. ``None`` round-trips as JSON null.
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)

        # Default (no tier scope) -> null in both files.
        emitted_default = emit_three_way_separation_table(release, output_dir=tmp_path / "default")
        table_default = json.loads(
            emitted_default["three_way_separation"].read_text(encoding="utf-8")
        )
        index_default = json.loads(emitted_default["index"].read_text(encoding="utf-8"))
        assert table_default["tier"] is None
        assert index_default["tier"] is None

        # Explicit Tier-B -> "B" in both files.
        emitted_b = emit_three_way_separation_table(
            release,
            output_dir=tmp_path / "tierB",
            tier="B",
        )
        table_b = json.loads(emitted_b["three_way_separation"].read_text(encoding="utf-8"))
        index_b = json.loads(emitted_b["index"].read_text(encoding="utf-8"))
        assert table_b["tier"] == "B"
        assert index_b["tier"] == "B"
        # The synthetic fixture is all Tier-B, so the contrast count
        # is the same as the tier-agnostic call.
        assert len(table_b["contrasts"]) == 1


# ---------------------------------------------------------------------------
# Section 6: Bit-equality with gate (b) on synthetic Tier-B
# ---------------------------------------------------------------------------


class TestThreeWayMatchesGateBOnSyntheticTierB:
    """Bit-equality contract between Sprint 4's emitter (with the
    gate (b) RNG seeds) and ``check_dataset.gate_b_directional_signatures``
    on the same synthetic Tier-B shards.

    The Sprint 4 acceptance gate text says "reproduces Phase 3 gate
    (b) byte-for-byte". The real-data arm of the headline test
    exercises this against the frozen v1 release archive but
    auto-skips when LFS is not pulled. This class pins the contract
    on a portable synthetic fixture so the equivalence is verifiable
    on every CI host without LFS.

    What "equivalence" means here is the strongest possible offline
    statement of "Sprint 4 reproduces gate (b) byte-for-byte":

    * Per-seed ``delta_olla`` and ``delta_salad`` lists are identical
      between gate_b's ``per_channel[ch]`` payload and Sprint 4's
      ``olla_vs_vanilla_salad`` arm.
    * The bootstrap CI mean / lower / upper agree byte-for-byte
      (gate (b) uses ``rng_seed=1, n_resamples=4096``; Sprint 4's
      byte-equality path passes those through via
      ``rng_seed_olla_vs_salad=1`` and ``n_resamples=4096``).

    A single channel suffices for the contract; AWGN is the
    structural anchor.
    """

    def test_olla_vs_vanilla_salad_arm_matches_gate_b_per_channel(self, tmp_path: Path) -> None:
        import check_dataset

        release_path, manifest_path = _build_three_way_synthetic_release(tmp_path)

        # Path 1: gate (b) directly against the on-disk manifest.
        manifest = check_dataset.load_manifest(manifest_path)
        gate = check_dataset.gate_b_directional_signatures(
            manifest, manifest_dir=manifest_path.parent
        )
        # The synthetic fixture has 5 seeds per cell and three
        # baselines (olla / salad / salad_cqi); gate (b) consumes all
        # three and must pass.
        assert not gate.skipped, "gate (b) self-skipped on the 5-seed fixture"
        assert gate.passed, f"gate (b) failed unexpectedly: {gate.message}"

        gate_per_channel = gate.details["per_channel"]
        assert "awgn" in gate_per_channel
        gate_awgn = gate_per_channel["awgn"]
        # Sanity: gate (b) executed the OLLA-vs-vanilla-SALAD double
        # difference and reports 5 seeds.
        assert gate_awgn["n_seeds"] == 5

        # Path 2: Sprint 4 emitter at gate-(b)-equivalent settings.
        release = load_frozen_release(release_path)
        emitted = emit_three_way_separation_table(
            release,
            output_dir=tmp_path / "results",
            channels=("awgn",),
            attacks=("over_report",),
            n_resamples=DEFAULT_BOOTSTRAP_N,  # = 4096; gate (b)'s anchor.
            ci_level=DEFAULT_CI_LEVEL,
            # Per-arm seeds pinned to gate (b)'s anchors.
            rng_seed_olla_vs_salad=GATE_B_RNG_SEED_OLLA_VS_SALAD,
            rng_seed_olla_vs_salad_cqi=GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD,
            tier="B",
        )
        payload = json.loads(emitted["three_way_separation"].read_text(encoding="utf-8"))

        contrasts = [c for c in payload["contrasts"] if c["channel"] == "awgn"]
        assert len(contrasts) == 1
        contrast = contrasts[0]
        olla_vs_vanilla = contrast["olla_vs_vanilla_salad"]

        # Bit-equality: per-seed delta vectors must agree value-for-value.
        assert olla_vs_vanilla["delta_attack_olla_per_seed"] == gate_awgn["delta_olla_per_seed"], (
            "per-seed OLLA delta lists differ between Sprint 4 "
            "olla_vs_vanilla_salad arm and gate (b) per_channel[awgn]"
        )
        assert (
            olla_vs_vanilla["delta_attack_salad_per_seed"] == gate_awgn["delta_salad_per_seed"]
        ), (
            "per-seed SALAD delta lists differ between Sprint 4 "
            "olla_vs_vanilla_salad arm and gate (b) per_channel[awgn]"
        )

        # Bit-equality on the bootstrap CI: mean / lower / upper.
        gate_olla_vs_salad = gate_awgn["olla_vs_salad"]
        assert olla_vs_vanilla["double_difference_mean"] == gate_olla_vs_salad["mean_diff"], (
            f"double-difference mean differs: gate_b="
            f"{gate_olla_vs_salad['mean_diff']}, sprint4="
            f"{olla_vs_vanilla['double_difference_mean']}"
        )
        assert olla_vs_vanilla["double_difference_ci_lower"] == gate_olla_vs_salad["ci_lower"]
        assert olla_vs_vanilla["double_difference_ci_upper"] == gate_olla_vs_salad["ci_upper"]


# ---------------------------------------------------------------------------
# Section 7: Sprint-4 acceptance gate -- headline node
# ---------------------------------------------------------------------------


class TestSprint4AcceptanceGate:
    """Sprint-4 acceptance gate.

    Headline node:
    :meth:`test_olla_vs_salad_directional_signature_holds_on_v1` --
    the real-data arm asserts the three-way separation gate on the
    frozen v1 release. Auto-skips when LFS is a pointer stub.

    Companion node:
    :meth:`test_synthetic_fixture_satisfies_three_way_separation_gate`
    -- the synthetic-fixture arm exercises the full call path on a
    portable synthetic release and asserts the gate's two clauses
    structurally on a fixture without requiring LFS.
    """

    def test_synthetic_fixture_satisfies_three_way_separation_gate(self, tmp_path: Path) -> None:
        """Synthetic-fixture arm.

        On the three-baseline synthetic release with harm ordering
        OLLA > SALAD-CQI > vanilla SALAD, the Sprint 4 gate's two
        clauses must hold:

        1. At least one (channel, attack) cell has
           ``olla_vs_vanilla_salad.double_difference_ci_lower > 0``.
        2. The same cell's
           ``olla_vs_salad_with_cqi.double_difference_ci_lower`` is
           statistically distinguishable from the
           ``olla_vs_vanilla_salad`` lower bound (overlap test
           ``distinguishable == True``).
        """
        release_path, _ = _build_three_way_synthetic_release(tmp_path)
        release = load_frozen_release(release_path)

        emitted = emit_three_way_separation_table(
            release,
            output_dir=tmp_path / "results",
            channels=("awgn",),
            attacks=("over_report",),
            tier="B",
        )
        payload = json.loads(emitted["three_way_separation"].read_text(encoding="utf-8"))

        contrasts = payload["contrasts"]
        assert len(contrasts) >= 1

        # Find at least one cell satisfying both clauses of the gate.
        passing_cells: list[dict[str, Any]] = []
        for contrast in contrasts:
            olla_vs_vanilla = contrast["olla_vs_vanilla_salad"]
            overlap = contrast["overlap"]
            clause_1 = float(olla_vs_vanilla["double_difference_ci_lower"]) > 0.0
            clause_2 = bool(overlap["distinguishable"])
            if clause_1 and clause_2:
                passing_cells.append(contrast)

        assert passing_cells, (
            "Sprint 4 gate failed on the synthetic fixture: no (channel, attack) "
            "cell satisfied both clauses (OLLA-vs-vanilla-SALAD lower > 0 AND "
            "overlap test distinguishable from OLLA-vs-SALAD-CQI lower). "
            f"Contrasts:\n{json.dumps(contrasts, indent=2, default=str)}"
        )

        # Spot-check the headline cell: vanilla SALAD's MCS-layer
        # immunity claim must hold structurally on every CSI-only
        # attack family in the cube.
        for contrast in contrasts:
            mcs_claim = contrast["vanilla_salad_mcs_immunity"]
            if mcs_claim["in_scope"]:
                assert mcs_claim["structurally_zero"] is True, (
                    f"vanilla SALAD MCS-layer immunity claim violated on "
                    f"({contrast['channel']}, {contrast['attack']}): "
                    f"divergent_slot_count_total="
                    f"{mcs_claim['divergent_slot_count_total']}"
                )

    def test_olla_vs_salad_directional_signature_holds_on_v1(self, tmp_path: Path) -> None:
        """Headline Sprint-4 acceptance gate on the real frozen v1 release.

        Two clauses (per ``DEVELOPMENT.md`` Phase 4 Sprint 4):

        1. At least one (channel, attack) cell has the
           OLLA-vs-vanilla-SALAD double-difference CI lower bound > 0
           at the 95% level.
        2. The corresponding OLLA-vs-SALAD-with-CQI lower bound is
           statistically distinguishable from the OLLA-vs-vanilla-SALAD
           lower bound by overlap test (the
           :class:`OverlapTestResult.distinguishable` boolean).

        Additionally, the gate text says "(which also reproduces
        Phase 3 gate (b) byte-for-byte)". This test asserts that
        contract too: the OLLA-vs-vanilla-SALAD arm at
        ``rng_seed_olla_vs_salad=1, n_resamples=4096, tier="B"``
        agrees byte-for-byte with ``check_dataset.gate_b_directional_signatures``'s
        per-channel payload.

        Auto-skips when the v1 release archive is still an LFS
        pointer stub (the default state on a fresh clone).
        """
        if _real_v1_release_unavailable():
            pytest.skip(
                "no loadable frozen v1 release on disk (LFS pointer stub, "
                "or manifest in the post-regen / pre-re-freeze state); "
                "run 'git lfs pull' and 'freeze_v1_release.py' to enable "
                "the Sprint-4 acceptance gate on the real frozen v1 release."
            )

        import check_dataset

        # Reproduce gate (b) on the real v1 release.
        manifest = check_dataset.load_manifest(_REAL_V1_RELEASE.parent.parent / "manifest.json")
        gate = check_dataset.gate_b_directional_signatures(
            manifest,
            manifest_dir=(_REAL_V1_RELEASE.parent.parent),
        )
        assert gate.passed, f"gate (b) did not pass on real v1: {gate.message}"
        gate_per_channel = gate.details["per_channel"]

        # Run the Sprint 4 emitter at gate-(b)-equivalent settings on
        # Tier-B so the byte-for-byte reproduction holds.
        release = load_frozen_release(_REAL_V1_RELEASE)
        emitted = emit_three_way_separation_table(
            release,
            output_dir=tmp_path / "results",
            n_resamples=DEFAULT_BOOTSTRAP_N,  # 4096 -- gate (b)'s anchor.
            ci_level=DEFAULT_CI_LEVEL,
            rng_seed_olla_vs_salad=GATE_B_RNG_SEED_OLLA_VS_SALAD,
            rng_seed_olla_vs_salad_cqi=GATE_B_RNG_SEED_SALAD_CQI_VS_SALAD,
            tier="B",
        )
        payload = json.loads(emitted["three_way_separation"].read_text(encoding="utf-8"))

        # The emitted table records the tier scope for the verification
        # contract.
        assert payload["tier"] == "B"

        # Clause 1: at least one cell has olla_vs_vanilla lower > 0
        # AND overlap test distinguishable.
        passing_cells: list[dict[str, Any]] = []
        per_cell_diagnostics: list[dict[str, Any]] = []
        for contrast in payload["contrasts"]:
            olla_vs_vanilla = contrast["olla_vs_vanilla_salad"]
            olla_vs_cqi = contrast["olla_vs_salad_with_cqi"]
            overlap = contrast["overlap"]
            lo_v = float(olla_vs_vanilla["double_difference_ci_lower"])
            lo_c = float(olla_vs_cqi["double_difference_ci_lower"])
            clause_1 = lo_v > 0.0
            distinguishable = bool(overlap["distinguishable"])
            distinguishable_paired = bool(overlap.get("distinguishable_paired_diff", False))
            if clause_1 and distinguishable:
                passing_cells.append(contrast)

            # Sprint 7 G2's alternative test ("50% smaller in magnitude"):
            # |olla_vs_cqi_lower| <= 0.5 * |olla_vs_vanilla_lower|. Reported
            # as a fallback diagnostic so the operator can see whether a
            # weaker form of the gate would have fired.
            magnitude_ratio = float("nan")
            sprint7_g2_50pct = False
            if clause_1 and lo_v != 0.0 and not math.isnan(lo_v) and not math.isnan(lo_c):
                magnitude_ratio = abs(lo_c) / abs(lo_v)
                sprint7_g2_50pct = magnitude_ratio <= 0.5

            per_cell_diagnostics.append(
                {
                    "channel": contrast["channel"],
                    "attack": contrast["attack"],
                    "n_seeds": contrast.get("olla_vs_vanilla_salad", {}).get("n_seeds", 0),
                    "olla_vs_vanilla_dd": [
                        float(olla_vs_vanilla["double_difference_ci_lower"]),
                        float(olla_vs_vanilla["double_difference_mean"]),
                        float(olla_vs_vanilla["double_difference_ci_upper"]),
                    ],
                    "olla_vs_cqi_dd": [
                        float(olla_vs_cqi["double_difference_ci_lower"]),
                        float(olla_vs_cqi["double_difference_mean"]),
                        float(olla_vs_cqi["double_difference_ci_upper"]),
                    ],
                    "overlap_dd_v_marginal": [
                        float(overlap.get("olla_vs_vanilla_dd_ci_lower", float("nan"))),
                        float(overlap.get("olla_vs_vanilla_dd_mean", float("nan"))),
                        float(overlap.get("olla_vs_vanilla_dd_ci_upper", float("nan"))),
                    ],
                    "overlap_dd_c_marginal": [
                        float(overlap.get("olla_vs_salad_cqi_dd_ci_lower", float("nan"))),
                        float(overlap.get("olla_vs_salad_cqi_dd_mean", float("nan"))),
                        float(overlap.get("olla_vs_salad_cqi_dd_ci_upper", float("nan"))),
                    ],
                    "clause_1_olla_vs_vanilla_lower_gt_zero": clause_1,
                    "clause_2_distinguishable_marginal_non_overlap": distinguishable,
                    "alt_distinguishable_paired_diff": distinguishable_paired,
                    "alt_sprint7_g2_50pct_magnitude_reduction": sprint7_g2_50pct,
                    "alt_magnitude_ratio_cqi_over_vanilla": magnitude_ratio,
                }
            )

        assert passing_cells, (
            "Sprint 4 gate failed on real v1: no (channel, attack) cell satisfied "
            "both clauses (OLLA-vs-vanilla-SALAD lower > 0 AND overlap test "
            "distinguishable by marginal CI non-overlap).\n\n"
            "Per-cell diagnostics (each cell reports both the spec-compliant "
            "marginal-non-overlap test, the stricter paired-bootstrap-on-diff "
            "test, and the Sprint 7 G2 50%-magnitude-reduction alternative for "
            "context):\n" + json.dumps(per_cell_diagnostics, indent=2)
        )

        # Byte-for-byte gate (b) reproduction on every channel
        # gate (b) reports on (typically AWGN, TDL-C, TDL-D).
        for ch_name, gate_ch in gate_per_channel.items():
            if gate_ch.get("skipped"):
                continue
            sprint4_cells = [
                c
                for c in payload["contrasts"]
                if c["channel"] == ch_name and c["attack"] == "over_report"
            ]
            if not sprint4_cells:
                continue  # The cube may not include this attack on this channel.
            sprint4_cell = sprint4_cells[0]
            olla_vs_vanilla = sprint4_cell["olla_vs_vanilla_salad"]
            assert (
                olla_vs_vanilla["delta_attack_olla_per_seed"] == gate_ch["delta_olla_per_seed"]
            ), f"per-seed OLLA delta lists differ on channel {ch_name}"
            assert (
                olla_vs_vanilla["delta_attack_salad_per_seed"] == gate_ch["delta_salad_per_seed"]
            ), f"per-seed SALAD delta lists differ on channel {ch_name}"
            gate_olla_vs_salad = gate_ch["olla_vs_salad"]
            assert (
                olla_vs_vanilla["double_difference_mean"] == gate_olla_vs_salad["mean_diff"]
            ), f"double-difference mean differs on channel {ch_name}"
            assert (
                olla_vs_vanilla["double_difference_ci_lower"] == gate_olla_vs_salad["ci_lower"]
            ), f"double-difference CI lower differs on channel {ch_name}"
            assert (
                olla_vs_vanilla["double_difference_ci_upper"] == gate_olla_vs_salad["ci_upper"]
            ), f"double-difference CI upper differs on channel {ch_name}"
