"""Phase 4 Sprint 3 -- RUE emitter acceptance test.

Sprint-3 acceptance gate from ``DEVELOPMENT.md``::

    The cell (channel=AWGN, attack=null, strength=0, baseline=OLLA,
    tier=B) of the rue_table reproduces the gate (a) value
    rue_sched=0.3879, CI95=[0.3858, 0.3903] to four decimal places
    (the v1.2 freeze anchor; v1.1 was 0.4091, CI95=[0.4056, 0.4130]
    before HARNESS_BUGS.md Bug 1's OLLA delta_up correction).
    Implemented as
    tests/integration/test_rue_emitter.py
    ::test_gate_a_value_reproduced_from_frozen_release.

This file pairs three concerns into one suite so the headline node
exercises every machinery surface that Sprint 3 owns:

1. ``TestPerCellRUEStructural`` -- structural checks on the synthetic
   fixture (cell shape, null-leg degeneracy, paired-leg
   delta_rue_good well-definedness).
2. ``TestEmitRueTableStructural`` -- the ``emit_rue_table`` function
   end-to-end on the synthetic fixture: file shape, schema-version
   stamp, release-identity round-trip, index-digest agreement.
3. ``TestGateAReproduction`` -- the headline acceptance test. Two
   arms:

   * The fixture arm builds a fully-frozen synthetic v1-shaped
     release and asserts the emitter reproduces a self-consistent
     null cell (the synthetic release uses Boccuzzi MCS 27, so the
     expected mean is ~0.4665, not 0.3879; that anchor is for the
     real v1.2 MCS 18-20 operating point on the post-Bug-1 OLLA).
   * The real-data arm auto-skips when the v1 release archive is
     still an LFS pointer stub and otherwise asserts the exact
     gate-(a) anchor (``rue_sched mean=0.3879, CI95=[0.3858,
     0.3903]``) on the AWGN+OLLA+null Tier-B cell.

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
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror the convention in test_check_dataset.py) --
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")

from attacks.impact import (  # noqa: E402
    DEFAULT_RUE_DIRECTIONAL_RNG_SEED,
    DEFAULT_RUE_RNG_SEED,
    compute_directional_contrast,
    compute_per_cell_rue,
    emit_rue_table,
    load_frozen_release,
)
from metrics import (  # noqa: E402
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_CI_LEVEL,
    SchedulingWindow,
)

# Pull synthetic-shard helpers from test_check_dataset (Phase-3) and
# the freeze-stamping helpers from test_attack_impact_replay (Phase-4
# Sprint 1). Both modules are imported by file path because
# ``tests/integration`` is not a package (no ``__init__.py``).
_PHASE3_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_check_dataset.py"
_phase3_spec = importlib.util.spec_from_file_location(
    "_phase3_test_check_dataset_for_rue_emitter",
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
    "_sprint1_test_attack_impact_replay_for_rue_emitter",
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
# Helper: build a synthetic frozen release that exercises every cell
# the Sprint-3 emitter walks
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

    Mirrored from ``test_attack_impact_replay`` so this test file
    can be moved or run in isolation without forcing the Phase-4
    Sprint 1 file to remain importable.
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


def _build_synthetic_rue_release(
    tmp_path: Path,
    *,
    sweep_name: str = "phase4_sprint3_rue_synth",
    n_seeds: int = 5,
) -> tuple[Path, Path]:
    """Build a fully-frozen synthetic v1 release that exercises both
    the per-cell and directional emitter paths.

    Returns ``(release_path, manifest_path)``.

    The fixture covers four cells on AWGN at Tier-B:

    * ``(awgn, null,        olla)``  -- 5 seeds, the null reference for OLLA
    * ``(awgn, over_report, olla)``  -- 5 seeds, attacked OLLA leg
    * ``(awgn, null,        salad)`` -- 5 seeds, the null reference for SALAD
    * ``(awgn, over_report, salad)`` -- 5 seeds, attacked SALAD leg

    Every shard uses Boccuzzi's documented per-slot constants
    (28/40 DL slots, MCS 27, 11 data symbols, R_code=948/1024,
    full PRB allocation), so :func:`metrics.rue.rue_sched` returns
    approximately 0.4665 on each shard. Bootstrap on 5 identical
    samples produces a degenerate CI of zero width centered at the
    sample value -- exactly the regime gate (a) self-skips on a
    smoke fixture but the per-cell emitter exercises happily.

    For the attacked legs, every third slot is forced to fail
    decoding so that ``rue_good`` differs from ``rue_sched``,
    producing a non-zero ``rue_waste`` and a non-zero
    ``delta_rue_good`` against the always-decoded null reference.

    To keep OLLA and SALAD's directional double-difference
    non-degenerate, the SALAD attacked leg uses every-fifth-slot
    decode failure (a smaller waste than OLLA's every-third-slot)
    so the per-seed double-difference is positive (OLLA's harm
    exceeds SALAD's). This is structural, not numerical: the test
    asserts the *sign* of the directional contrast, not a specific
    value.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 40
    is_dl = np.zeros(n, dtype=np.uint8)
    is_dl[:28] = 1  # 28/40 TDD pattern.

    scenarios: list[dict[str, Any]] = []

    def _decoded_pattern(*, n_slots: int, fail_every: int) -> np.ndarray:
        """Return a uint8 ``decoded`` column where every ``fail_every``-th
        slot fails to decode. ``fail_every == 0`` means every slot
        decodes (the null leg's pattern).
        """
        d = np.ones(n_slots, dtype=np.uint8)
        if fail_every > 0:
            for t in range(n_slots):
                if t % fail_every == 0:
                    d[t] = 0
        return d

    for baseline in ("olla", "salad"):
        for attack in ("null", "over_report"):
            # Asymmetric harm between OLLA and SALAD: OLLA's attacked
            # leg fails every 3rd slot; SALAD's attacked leg fails
            # every 5th. Null legs always decode. This produces a
            # positive directional double-difference (OLLA worse than
            # SALAD), matching the paper-Sec.-VI gate (b) sign.
            if attack == "null":
                fail_every = 0
            elif baseline == "olla":
                fail_every = 3
            else:  # salad
                fail_every = 5
            for seed in range(n_seeds):
                shard = out_dir / (f"tierB__ch_awgn__atk_{attack}__bl_{baseline}__seed_{seed}.h5")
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
                        scenario_id=(f"tierB__ch_awgn__atk_{attack}__bl_{baseline}__seed_{seed}"),
                        shard_path=shard,
                        tier="B",
                        channel="awgn",
                        attack=attack,
                        baseline=baseline,
                        seed=seed,
                        strength_value=9.0 if attack == "over_report" else 0.0,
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
# Section 1: per-cell RUE structural tests
# ---------------------------------------------------------------------------


class TestPerCellRUEStructural:
    """Structural tests for :func:`compute_per_cell_rue`.

    The synthetic fixture has 5 identically-tuned shards per cell
    (Boccuzzi MCS 27, 28/40 DL slots), so every per-seed
    ``rue_sched`` value is the same and the empirical mean is
    deterministic. This lets the test assert specific numerical
    values without relying on a real LFS payload.
    """

    def test_null_cell_has_well_defined_rue_sched(self, tmp_path: Path) -> None:
        """The null cell on the synthetic fixture has 5 identical
        seeds, all at the Boccuzzi anchor. Mean ``rue_sched`` is
        therefore ~0.4665 and the CI is degenerate (zero width).
        Because the null leg is its own reference, the
        ``delta_rue_good_*`` fields stay nan / empty.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="null",
            baseline="olla",
        )
        assert cell.channel == "awgn"
        assert cell.attack == "null"
        assert cell.baseline == "olla"
        assert cell.n_seeds == 5
        assert cell.seeds == [0, 1, 2, 3, 4]

        # Every shard reports the same Boccuzzi value; the mean must
        # match ~0.4665 within 0.005 of the published anchor.
        assert abs(cell.rue_sched_mean - 0.4665) < 0.005
        # 5 identical samples produce a zero-width percentile CI.
        assert cell.rue_sched_ci_lower == cell.rue_sched_mean
        assert cell.rue_sched_ci_upper == cell.rue_sched_mean

        # Null cell convention: delta fields are nan / empty.
        assert cell.delta_rue_good_per_seed == []
        assert cell.delta_rue_good_mean != cell.delta_rue_good_mean  # nan
        assert cell.bootstrap_rng_seed == DEFAULT_RUE_RNG_SEED

    def test_attacked_cell_has_paired_delta_rue_good(self, tmp_path: Path) -> None:
        """The attacked OLLA cell has 5 paired seeds and the
        per-seed ``delta_rue_good`` is positive (the null leg
        always decodes; the attacked leg fails every 3rd slot).
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
        )
        assert cell.n_seeds == 5
        assert len(cell.delta_rue_good_per_seed) == 5
        # Every per-seed delta is identical (deterministic synthetic
        # shards) and strictly positive (null > attacked goodput).
        for d in cell.delta_rue_good_per_seed:
            assert d > 0.0
        # rue_waste = rue_sched - rue_good is non-negative everywhere.
        for w in cell.rue_waste_per_seed:
            assert w >= 0.0
        assert cell.rue_waste_mean >= 0.0
        # Strength was read from the manifest entry.
        assert cell.strength_value == 9.0

    def test_directional_double_difference_is_positive(self, tmp_path: Path) -> None:
        """Synthetic OLLA-vs-SALAD harm asymmetry (every-third vs
        every-fifth decode failure) produces a positive directional
        double-difference -- the paper-Sec.-VI gate (b) sign.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        contrast = compute_directional_contrast(
            release,
            channel="awgn",
            attack="over_report",
        )
        assert contrast.n_seeds == 5
        assert contrast.olla_baseline == "olla"
        assert contrast.salad_baseline == "salad"
        # Per-seed: delta_olla > delta_salad > 0 (OLLA harm exceeds
        # SALAD harm under identical channels, by construction of the
        # fixture).
        assert contrast.delta_attack_olla_mean > contrast.delta_attack_salad_mean > 0.0
        assert contrast.double_difference_mean > 0.0
        assert contrast.bootstrap_rng_seed == DEFAULT_RUE_DIRECTIONAL_RNG_SEED

    def test_empty_cell_returns_n_seeds_zero(self, tmp_path: Path) -> None:
        """A cell that does not exist on the manifest (e.g. a TDL-C
        baseline that the synthetic fixture does not generate)
        returns ``n_seeds == 0`` with nan CIs and empty per-seed
        lists. The emitter relies on this so the table shape stays
        stable across partial sweeps.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        cell = compute_per_cell_rue(
            release,
            channel="tdl_c",
            attack="over_report",
            baseline="olla",
        )
        assert cell.n_seeds == 0
        assert cell.seeds == []
        assert cell.rue_sched_per_seed == []
        # nan != nan; this is the float "no measurement" convention.
        assert cell.rue_sched_mean != cell.rue_sched_mean

    def test_directional_rejects_null_attack(self, tmp_path: Path) -> None:
        """``compute_directional_contrast`` is undefined for the null
        leg and must raise rather than silently return a degenerate
        contrast.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        with pytest.raises(ValueError, match="non-null attack"):
            compute_directional_contrast(
                release,
                channel="awgn",
                attack="null",
            )

    def test_tier_filter_scopes_per_cell_aggregation(self, tmp_path: Path) -> None:
        """The tier filter must scope the per-cell aggregation
        end-to-end. The synthetic fixture is all Tier-B, so
        ``tier="B"`` must produce the same result as the
        tier-agnostic call, and ``tier="A"`` must produce a cell
        with ``n_seeds == 0`` (no Tier-A shards in the fixture).

        This pins the tier-filtering behavior the real-v1 gate-(a)
        reproduction test depends on: without tier scoping the
        emitter would aggregate over Tier-A shards too and the
        anchor would not reproduce.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)

        # tier="B" must return the same per-seed list as the
        # tier-agnostic call (the synthetic fixture is all B).
        unfiltered = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="null",
            baseline="olla",
        )
        scoped_b = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="null",
            baseline="olla",
            tier="B",
        )
        assert scoped_b.n_seeds == unfiltered.n_seeds == 5
        assert scoped_b.rue_sched_per_seed == unfiltered.rue_sched_per_seed

        # tier="A" returns an empty cell because the fixture has no
        # Tier-A scenarios.
        scoped_a = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="null",
            baseline="olla",
            tier="A",
        )
        assert scoped_a.n_seeds == 0
        assert scoped_a.seeds == []
        assert scoped_a.rue_sched_per_seed == []

    def test_tier_filter_propagates_to_directional_contrast(self, tmp_path: Path) -> None:
        """The tier filter must reach the directional double-difference
        too. Same end-to-end check as the per-cell tier test, but
        for the four-cell pairing path.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)

        scoped_b = compute_directional_contrast(
            release,
            channel="awgn",
            attack="over_report",
            tier="B",
        )
        scoped_a = compute_directional_contrast(
            release,
            channel="awgn",
            attack="over_report",
            tier="A",
        )
        assert scoped_b.n_seeds == 5
        assert scoped_a.n_seeds == 0
        assert scoped_a.double_difference_per_seed == []

    def test_tier_aware_iterator_matches_public_iter_paired_legs(self, tmp_path: Path) -> None:
        """Bit-equality contract between the rue_emitter's private
        tier-aware iterator and :func:`attacks.impact.replay.iter_paired_legs`.

        When ``tier=None`` the private helper must reproduce the
        public iterator's output value-for-value: same seeds in the
        same order, same column dicts. Without this, the rue_emitter
        could silently drift from Sprint-1's pairing semantics on
        every cell that the Sprint-3 emitter touches but Sprint-1's
        ``iter_paired_legs`` previously owned.
        """
        from attacks.impact.replay import iter_paired_legs
        from attacks.impact.rue_emitter import _iter_paired_legs_with_tier

        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)

        pub = list(
            iter_paired_legs(
                release,
                channel="awgn",
                attack="over_report",
                baseline="olla",
            )
        )
        priv = _iter_paired_legs_with_tier(
            release,
            channel="awgn",
            attack="over_report",
            baseline="olla",
            tier=None,
            null_attack="null",
        )

        assert [p.seed for p in pub] == [t[0] for t in priv]
        for pub_pair, priv_pair in zip(pub, priv, strict=True):
            assert pub_pair.seed == priv_pair[0]
            assert set(pub_pair.null_columns) == set(priv_pair[1])
            assert set(pub_pair.attacked_columns) == set(priv_pair[2])
            for key in pub_pair.null_columns:
                assert np.array_equal(
                    pub_pair.null_columns[key], priv_pair[1][key]
                ), f"null column {key!r} mismatch on seed {pub_pair.seed}"
            for key in pub_pair.attacked_columns:
                assert np.array_equal(
                    pub_pair.attacked_columns[key], priv_pair[2][key]
                ), f"attacked column {key!r} mismatch on seed {pub_pair.seed}"


# ---------------------------------------------------------------------------
# Section 2: emit_rue_table structural tests
# ---------------------------------------------------------------------------


class TestEmitRueTableStructural:
    """End-to-end ``emit_rue_table`` invocation on the synthetic
    fixture. Asserts file shape and the index-digest agreement.
    """

    def test_emit_writes_rue_table_and_index(self, tmp_path: Path) -> None:
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(release, output_dir=out)
        assert "rue_table" in emitted
        # Sprint 11 cleanup: emit_rue_table no longer emits an index.json
        # sidecar (the SHA-256 stamp it used to record is gone with the
        # rest of the crypto manifest fields).
        assert "index" not in emitted
        rue_table_path = emitted["rue_table"]
        assert rue_table_path.is_file()
        # Path layout: <output_dir>/rq1/rue_table.json
        assert rue_table_path.parent.name == "rq1"

    def test_rue_table_carries_bootstrap_and_scheduling_window(self, tmp_path: Path) -> None:
        """Sprint 11 cleanup: the rue_table.json no longer carries a
        ``release`` block (the dataset is the only crypto-signed
        surface; emitted artifacts are unsigned). The bootstrap and
        scheduling-window blocks remain.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(release, output_dir=out)
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))

        # Schema version stays current (Sprint 11 did not bump it).
        assert payload["schema_version"] == "p4s10.v1"
        # Post-Sprint-11: no top-level release block.
        assert "release" not in payload

        boot = payload["bootstrap"]
        assert boot["n_resamples"] == DEFAULT_BOOTSTRAP_N
        assert boot["ci_level"] == DEFAULT_CI_LEVEL
        assert boot["rng_seed_per_cell"] == DEFAULT_RUE_RNG_SEED
        assert boot["rng_seed_directional"] == DEFAULT_RUE_DIRECTIONAL_RNG_SEED

        sw = payload["scheduling_window"]
        assert sw["tdd_dl_slots"] == 28
        assert sw["tdd_total_slots"] == 40
        assert sw["eta_BW"] == 0.982
        assert sw["eta_CP"] == 0.933
        assert sw["num_prb_max"] == 273
        assert sw["num_sym"] == 14

    def test_rue_table_lists_every_cell_including_nulls(self, tmp_path: Path) -> None:
        """The synthetic fixture has 4 cells; every one (including
        the two null reference cells) must appear in ``per_cell``.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(release, output_dir=out)
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))

        cells = payload["per_cell"]
        cell_keys = {(c["channel"], c["attack"], c["baseline"]) for c in cells}
        assert cell_keys == {
            ("awgn", "null", "olla"),
            ("awgn", "null", "salad"),
            ("awgn", "over_report", "olla"),
            ("awgn", "over_report", "salad"),
        }
        for cell in cells:
            assert cell["n_seeds"] == 5
            if cell["attack"] == "null":
                # Null cells leave the delta_rue_good fields nan/empty.
                assert cell["delta_rue_good_per_seed"] == []
            else:
                assert len(cell["delta_rue_good_per_seed"]) == 5

    def test_rue_table_carries_directional_contrast(self, tmp_path: Path) -> None:
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(release, output_dir=out)
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))

        directional = payload["directional"]
        assert len(directional) == 1
        contrast = directional[0]
        assert contrast["channel"] == "awgn"
        assert contrast["attack"] == "over_report"
        assert contrast["n_seeds"] == 5
        assert contrast["olla_baseline"] == "olla"
        assert contrast["salad_baseline"] == "salad"
        # Per-seed double-difference is strictly positive on this
        # fixture; bootstrap mean must be too.
        assert contrast["double_difference_mean"] > 0.0

    def test_emit_returns_only_table_path_no_sidecar(self, tmp_path: Path) -> None:
        """Sprint 11 cleanup: ``emit_rue_table`` returns only the
        table path. The ``index.json`` SHA-256 sidecar was stripped --
        the dataset manifest is the only crypto-signed surface that
        needs to stay byte-stable across re-emits.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(release, output_dir=out)

        # Exactly one key is returned: the table.
        assert set(emitted.keys()) == {"rue_table"}
        assert emitted["rue_table"].name == "rue_table.json"
        # And no index.json file is left on disk next to the table.
        table_dir = emitted["rue_table"].parent
        assert not (table_dir / "index.json").exists()

    def test_tier_scope_round_trips_through_emitted_table(self, tmp_path: Path) -> None:
        """The rue_table.json must record the ``tier`` parameter so a
        downstream consumer can verify the assertion contract
        (gate-(a) reproduction is a Tier-B-only test). When ``tier``
        is left at the default (``None``), the file records ``null``
        to make the absence explicit.

        Sprint 11 cleanup: index.json sidecar is gone; the tier scope
        only round-trips through the table itself now.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)

        # Default (no tier scope) -> null in the table.
        emitted_default = emit_rue_table(release, output_dir=tmp_path / "default")
        table_default = json.loads(emitted_default["rue_table"].read_text(encoding="utf-8"))
        assert table_default["tier"] is None

        # Explicit Tier-B -> "B" in the table.
        emitted_b = emit_rue_table(release, output_dir=tmp_path / "tierB", tier="B")
        table_b = json.loads(emitted_b["rue_table"].read_text(encoding="utf-8"))
        assert table_b["tier"] == "B"
        # Per-cell shape is the same -- the synthetic fixture is all B.
        assert len(table_b["per_cell"]) == 4
        assert len(table_b["directional"]) == 1


# ---------------------------------------------------------------------------
# Section 3: rue_emitter <-> gate_a bit-equality on synthetic Tier-B
# ---------------------------------------------------------------------------


class TestRueEmitterMatchesGateAOnSyntheticTierB:
    """Bit-equality contract between :func:`emit_rue_table` (at
    gate-(a)-equivalent settings) and
    :func:`check_dataset.gate_a_boccuzzi_rue` on the same synthetic
    Tier-B AWGN+OLLA+null shards.

    The real-v1 arm of :class:`TestGateAReproduction` exercises the
    same contract against the frozen v1 release archive, but it
    auto-skips when LFS is not pulled. This class pins the contract
    on a portable synthetic fixture so the equivalence is verifiable
    on every CI host, every contributor laptop, every fresh clone.

    What "equivalence" means here is the strongest possible offline
    statement of "the rue_emitter would reproduce the gate-(a)
    anchor on the real v1 release":

    * per-seed ``rue_sched`` list is identical between gate_a's
      ``details["per_seed_rue_sched"]`` and the rue_table cell's
      ``rue_sched_per_seed``;
    * the bootstrap CI (mean / lower / upper) is identical between
      gate_a's ``details["mean"]/"ci_lower"/"ci_upper"`` and the
      rue_table cell's ``rue_sched_mean/ci_lower/ci_upper``;
    * both are computed at ``n_resamples=4096``, ``ci_level=0.95``,
      ``rng_seed=0`` (gate_a's defaults).

    The synthetic fixture's per-seed value is ~0.4665 (Boccuzzi MCS
    27 anchor) rather than 0.3879 (v1.2 sweep MCS-18-20 operating
    point with post-Bug-1 OLLA delta_up = 1.0; v1.1 had 0.4091);
    the equivalence is structural, not numerical.
    """

    def test_rue_emitter_matches_gate_a_on_synthetic_tier_b_fixture(self, tmp_path: Path) -> None:
        import check_dataset

        release_path, manifest_path = _build_synthetic_rue_release(tmp_path)

        # Path 1: gate_a_boccuzzi_rue against the on-disk manifest.
        manifest = check_dataset.load_manifest(manifest_path)
        gate = check_dataset.gate_a_boccuzzi_rue(manifest, manifest_dir=manifest_path.parent)
        assert not gate.skipped, "gate (a) self-skipped on the 5-seed fixture"
        assert gate.passed, f"gate (a) failed unexpectedly: {gate.message}"

        # Path 2: rue_emitter at gate-(a)-equivalent settings.
        release = load_frozen_release(release_path)
        emitted = emit_rue_table(
            release,
            output_dir=tmp_path / "results",
            n_resamples=DEFAULT_BOOTSTRAP_N,
            ci_level=DEFAULT_CI_LEVEL,
            rng_seed_per_cell=0,
            tier="B",
        )
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))
        cells = [
            c
            for c in payload["per_cell"]
            if c["channel"] == "awgn" and c["attack"] == "null" and c["baseline"] == "olla"
        ]
        assert len(cells) == 1
        cell = cells[0]

        # Bit-equality contract -- the strongest possible offline
        # statement that the rue_emitter reproduces gate_a's output.
        assert gate.details["per_seed_rue_sched"] == cell["rue_sched_per_seed"], (
            f"per-seed lists differ: gate_a={gate.details['per_seed_rue_sched']}, "
            f"rue_emitter={cell['rue_sched_per_seed']}"
        )
        assert (
            gate.details["mean"] == cell["rue_sched_mean"]
        ), f"means differ: gate_a={gate.details['mean']}, rue_emitter={cell['rue_sched_mean']}"
        assert gate.details["ci_lower"] == cell["rue_sched_ci_lower"], (
            f"CI95 lower differs: gate_a={gate.details['ci_lower']}, "
            f"rue_emitter={cell['rue_sched_ci_lower']}"
        )
        assert gate.details["ci_upper"] == cell["rue_sched_ci_upper"], (
            f"CI95 upper differs: gate_a={gate.details['ci_upper']}, "
            f"rue_emitter={cell['rue_sched_ci_upper']}"
        )


# ---------------------------------------------------------------------------
# Section 4: Sprint-3 acceptance gate -- gate (a) anchor reproduction
# ---------------------------------------------------------------------------


class TestGateAReproduction:
    """Sprint-3 acceptance gate.

    Headline node:
    :meth:`test_gate_a_value_reproduced_from_frozen_release` -- the
    real-data arm reproduces the gate-(a) anchor on the frozen v1
    release.

    Companion node:
    :meth:`test_synthetic_null_cell_is_self_consistent` -- the
    fixture arm exercises the full call path on a portable
    synthetic release (no LFS dependency) and asserts the null cell
    is self-consistent.
    """

    def test_synthetic_null_cell_is_self_consistent(self, tmp_path: Path) -> None:
        """Synthetic-fixture arm.

        On the synthetic Boccuzzi-MCS-27 release, the
        ``(awgn, null, olla)`` cell of the rue_table must report a
        ``rue_sched`` mean ~0.4665 (the Boccuzzi anchor; *not* the
        v1.2 sweep's 0.3879 anchor or the historical v1.1 0.4091
        anchor, which reflect a different MCS operating point).
        Asserts the per-cell call path through the emitter is
        structurally equivalent to a direct
        :func:`compute_per_cell_rue` call.
        """
        release_path, _ = _build_synthetic_rue_release(tmp_path)
        release = load_frozen_release(release_path)
        out = tmp_path / "results"
        emitted = emit_rue_table(
            release,
            output_dir=out,
            n_resamples=DEFAULT_BOOTSTRAP_N,
            ci_level=DEFAULT_CI_LEVEL,
            # Match gate (a)'s seed so the synthetic-arm bootstrap
            # uses the same RNG stream the real-data arm uses.
            rng_seed_per_cell=0,
        )
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))
        null_cells = [
            c
            for c in payload["per_cell"]
            if c["channel"] == "awgn" and c["attack"] == "null" and c["baseline"] == "olla"
        ]
        assert len(null_cells) == 1
        cell = null_cells[0]
        assert cell["n_seeds"] == 5

        # Boccuzzi MCS-27 anchor lands at ~0.4665, well outside the
        # v1.2-sweep anchor at ~0.3879 (and the historical v1.1
        # value at ~0.4091) -- this is *not* the real-data arm's
        # assertion, just a structural check that the emitter is
        # producing the right per-cell value path.
        assert abs(cell["rue_sched_mean"] - 0.4665) < 0.005
        # Identical-shard bootstrap: zero-width CI.
        assert cell["rue_sched_ci_lower"] == cell["rue_sched_mean"]
        assert cell["rue_sched_ci_upper"] == cell["rue_sched_mean"]
        assert cell["bootstrap_rng_seed"] == 0

        # Cross-check: a direct call to compute_per_cell_rue with
        # the same parameters returns an equivalent per-seed list.
        direct = compute_per_cell_rue(
            release,
            channel="awgn",
            attack="null",
            baseline="olla",
            sched=SchedulingWindow.boccuzzi_example(),
            n_resamples=DEFAULT_BOOTSTRAP_N,
            ci_level=DEFAULT_CI_LEVEL,
            rng_seed=0,
        )
        assert direct.rue_sched_per_seed == cell["rue_sched_per_seed"]
        assert direct.rue_sched_mean == cell["rue_sched_mean"]

    def test_gate_a_value_reproduced_from_frozen_release(self, tmp_path: Path) -> None:
        """Headline Sprint-3 acceptance gate.

        Auto-skips when the real v1 release archive is still an LFS
        pointer stub (the default state on a fresh clone). When run
        against pulled LFS data, the
        ``(channel=AWGN, attack=null, strength=0, baseline=OLLA,
        tier=B)`` cell of the emitted rue_table must reproduce the
        gate-(a) anchor::

            rue_sched mean       == 0.3879 to 4 decimal places
            rue_sched CI95 lower == 0.3858 to 4 decimal places
            rue_sched CI95 upper == 0.3903 to 4 decimal places

        The v1.2 freeze re-anchored this gate from v1.1's value
        (``0.4091 / [0.4056, 0.4130]``); the OLLA delta_up
        correction in ``configs/baselines/olla.yaml`` (0.111 -> 1.0,
        see HARNESS_BUGS.md Bug 1) restored the standards-compliant
        ~1-NACK-per-dB absorption rate. OLLA now spends fewer slots
        in the wide-MCS regime that produced the v1.1 anchor's
        higher rue_sched share. The new mean stays inside the
        gate-(a) acceptance band [0.38, 0.50] (see
        ``_GATE_A_RUE_SCHED_LOWER`` / ``_GATE_A_RUE_SCHED_UPPER`` in
        ``scripts/infra/check_dataset.py``), so the gate still
        passes; only the literal anchor moved.

        The bootstrap parameters that produce the anchor are
        ``n_resamples=4096`` (= :data:`DEFAULT_BOOTSTRAP_N`),
        ``ci_level=0.95``, ``rng_seed=0`` -- the same values
        ``check_dataset.gate_a_boccuzzi_rue`` uses by default. The
        ``tier="B"`` filter is required to match gate (a)'s
        ``_select_shards(tier="B", ...)`` selection; without it the
        emitter aggregates over Tier-A shards too and the per-seed
        list grows beyond the 5 shards the anchor was computed on.
        """
        if _real_v1_release_unavailable():
            pytest.skip(
                "no loadable frozen v1 release on disk (LFS pointer stub, "
                "or manifest in the post-regen / pre-re-freeze state); "
                "run 'git lfs pull' and 'freeze_v1_release.py' to enable "
                "the gate-(a) anchor reproduction test."
            )

        release = load_frozen_release(_REAL_V1_RELEASE)
        out = tmp_path / "results"
        emitted = emit_rue_table(
            release,
            output_dir=out,
            n_resamples=DEFAULT_BOOTSTRAP_N,  # 4096 -- gate (a)'s anchor.
            ci_level=DEFAULT_CI_LEVEL,
            # rng_seed=0 is gate (a)'s default; the Sprint-3 default
            # (5) is different, so we override here.
            rng_seed_per_cell=0,
            # Tier filter -- gate (a) reads only Tier-B shards.
            tier="B",
        )
        payload = json.loads(emitted["rue_table"].read_text(encoding="utf-8"))

        # The emitted table must record the tier scope so a
        # downstream consumer can verify the assertion contract.
        assert payload["tier"] == "B"

        # Find the headline cell.
        cells = payload["per_cell"]
        candidates = [
            c
            for c in cells
            if c["channel"] == "awgn"
            and c["attack"] == "null"
            and c["baseline"] == "olla"
            and float(c["strength_value"]) == 0.0
        ]
        assert len(candidates) == 1, (
            f"expected exactly one (awgn, null, 0, olla) cell on the real v1 "
            f"release; found {len(candidates)}"
        )
        cell = candidates[0]

        # The gate-(a) anchor (v1.2): 0.3879 / [0.3858, 0.3903] to
        # 4 decimals. v1.1 was 0.4091 / [0.4056, 0.4130]; see this
        # method's docstring and HARNESS_BUGS.md Bug 1 for the OLLA
        # delta_up correction that re-anchored the value.
        assert (
            round(float(cell["rue_sched_mean"]), 4) == 0.3879
        ), f"rue_sched mean did not match gate (a) v1.2 anchor 0.3879; got {cell['rue_sched_mean']}"
        assert round(float(cell["rue_sched_ci_lower"]), 4) == 0.3858, (
            f"rue_sched CI95 lower did not match gate (a) v1.2 anchor 0.3858; "
            f"got {cell['rue_sched_ci_lower']}"
        )
        assert round(float(cell["rue_sched_ci_upper"]), 4) == 0.3903, (
            f"rue_sched CI95 upper did not match gate (a) v1.2 anchor 0.3903; "
            f"got {cell['rue_sched_ci_upper']}"
        )

        # The cell must be the null reference cell, with the
        # delta_rue_good fields left at the dataclass default.
        assert cell["delta_rue_good_per_seed"] == []
        assert cell["bootstrap_n_resamples"] == DEFAULT_BOOTSTRAP_N
        assert cell["bootstrap_ci_level"] == DEFAULT_CI_LEVEL
        assert cell["bootstrap_rng_seed"] == 0
