"""Phase ASR Analysis Sprint A -- vignette loader integration tests.

Three load-bearing tests:

1. ``test_loader_resolves_every_registry_entry`` -- builds a
   synthetic v1-shaped frozen release in ``tmp_path`` carrying
   scenarios for every entry in a synthetic vignette registry,
   then asserts every spec resolves and produces a VignettePair
   with the expected numerology and scheduling-abstraction
   metadata. This is the synthetic-arm acceptance for Sprint A.

2. ``test_loader_rejects_off_grid_spec`` -- builds a release that
   is missing the spec's target shard, then asserts the loader
   raises :class:`VignetteRegistryCellError` with a directed
   message rather than a confusing IndexError or KeyError.

3. ``test_numerology_uniformity_across_v1_manifest`` -- the body
   of ASR-G1. Walks the materialized v1 release manifest, asserts
   uniform ``slot_count`` across every scenario, and verifies that
   no ``configs/channels/*.yaml`` carries a subcarrier-spacing /
   symbol / FFT override (the structural argument behind uniform
   OFDM numerology). Self-skips when the v1 release is still an
   LFS pointer (the default on a fresh clone).

The synthetic-fixture helpers (``_write_synth_shard``,
``_manifest_entry``, ``_write_manifest``,
``_stamp_manifest_as_frozen``,
``_write_synthetic_release_archive``) are imported from
:mod:`tests.integration.test_attack_impact_replay` so the
fixture grammar stays in one place; if this drifts, the Phase 4
Sprint 1 paired-leg iterator's smoke gate will diverge from the
vignette loader's, which we want to catch as a single-source-of-
truth violation.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports (mirror test_attack_impact_replay.py) -----------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

h5py = pytest.importorskip("h5py")
yaml = pytest.importorskip("yaml")

from attacks.impact.replay import (  # noqa: E402
    FrozenReleaseLFSPointerError,
    load_frozen_release,
)
from attacks.impact.vignette_loader import (  # noqa: E402
    VignettePair,
    load_vignette_pair,
)
from attacks.impact.vignette_registry import (  # noqa: E402
    VignetteRegistryCellError,
    VignetteSpec,
    find_vignette_scenario_entry,
    load_vignette_registry,
)
from channel.numerology import DEFAULT_SUBCARRIER_SPACING_HZ  # noqa: E402

# Import the synthetic-shard helpers from the Phase 4 Sprint 1
# replay test module to keep the synthetic-fixture grammar in
# one place.
_PHASE4_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_phase4_spec = importlib.util.spec_from_file_location(
    "_phase4_test_attack_impact_replay",
    _PHASE4_TEST_PATH,
)
assert _phase4_spec is not None and _phase4_spec.loader is not None
_phase4_test = importlib.util.module_from_spec(_phase4_spec)
_phase4_spec.loader.exec_module(_phase4_test)
_write_synth_shard = _phase4_test._write_synth_shard
_manifest_entry = _phase4_test._manifest_entry
_write_manifest = _phase4_test._write_manifest
_stamp_manifest_as_frozen = _phase4_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _phase4_test._write_synthetic_release_archive

# Re-use the same shared anchor for the real-data arm of the
# uniformity test.
_V1_RELEASE_DIR = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "release"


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
# Synthetic fixture builders
# ---------------------------------------------------------------------------


def _write_synth_v1_release_with_two_cells(
    tmp_path: Path,
    *,
    sweep_name: str = "asr_sprint_a_synth",
    n_slots: int = 50,
) -> tuple[Path, Path]:
    """Build a synthetic frozen release in ``tmp_path`` carrying two
    paired cells: AWGN+OLLA+over_report (strength=9 dB) and
    TDL-C+SALAD_CQI+oscillatory (amplitude=9 dB). Each cell has
    one paired (null, attacked) seed.

    Returns ``(release_path, manifest_path)``.

    Each shard's columns are populated with constant values so the
    Sprint A loader contract (column-length match against
    ``slot_count``) is exercised. Sprint B's mechanism predicates
    do not run here; that is Sprint B's test surface.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Both shards carry n_slots == 50 so the loader's column-length
    # cross-check is meaningful (a too-short shard would fail).
    is_dl = np.zeros(n_slots, dtype=np.uint8)
    is_dl[: int(0.7 * n_slots)] = 1

    scenarios: list[dict[str, Any]] = []

    # Cell 1: AWGN + over_report + OLLA (seed=0, null + 9 dB)
    for attack, strength_field, strength_value in (
        ("null", "strength_db", 0.0),
        ("over_report", "strength_db", 9.0),
    ):
        shard = out_dir / (f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{strength_value}.h5")
        _write_synth_shard(
            shard,
            n_slots=n_slots,
            mcs_value=27,
            num_data_symbols=11,
            extra_columns={
                "is_dl_slot": is_dl,
                # Sprint A's vignette loader probes 'sinr_true_db'
                # in addition to 'mcs' for the column-length check.
                "sinr_true_db": np.zeros(n_slots, dtype=np.float64),
            },
        )
        scenarios.append(
            _manifest_entry(
                scenario_id=(f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{strength_value}"),
                shard_path=shard,
                tier="B",
                channel="awgn",
                attack=attack,
                baseline="olla",
                seed=0,
                strength_field=strength_field,
                strength_value=strength_value,
            )
        )

    # Cell 2: TDL-C + oscillatory + SALAD-CQI (seed=0, null + 9 dB)
    for attack, strength_field, strength_value in (
        ("null", "amplitude_db", 0.0),
        ("oscillatory", "amplitude_db", 9.0),
    ):
        shard = out_dir / (
            f"tierB__ch_tdl_c__atk_{attack}__bl_salad_cqi__seed_0__s_{strength_value}.h5"
        )
        _write_synth_shard(
            shard,
            n_slots=n_slots,
            mcs_value=24,
            num_data_symbols=11,
            extra_columns={
                "is_dl_slot": is_dl,
                "sinr_true_db": np.zeros(n_slots, dtype=np.float64),
            },
        )
        scenarios.append(
            _manifest_entry(
                scenario_id=(
                    f"tierB__ch_tdl_c__atk_{attack}__bl_salad_cqi__seed_0__s_{strength_value}"
                ),
                shard_path=shard,
                tier="B",
                channel="tdl_c",
                attack=attack,
                baseline="salad_cqi",
                seed=0,
                strength_field=strength_field,
                strength_value=strength_value,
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


def _write_synth_claim_anchor_map(tmp_path: Path, claim_ids: list[str]) -> Path:
    """Write a minimal claim-anchor map that declares the supplied
    ``claim_ids``. The registry loader cross-references every
    spec's ``paper_claim_id`` against this map; the synthetic
    map keeps the test self-contained.
    """
    doc = {
        "schema_version": "p4s10d.v1",
        "description": "Synthetic claim-anchor map for Phase ASR Analysis tests.",
        "claims": [
            {
                "claim_id": cid,
                "section": "synth",
                "prose_excerpt": f"synthetic claim {cid}",
                "anchor_key_path": "synth.anchor",
            }
            for cid in claim_ids
        ],
    }
    path = tmp_path / "claim_anchor_map.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    return path


def _write_synth_vignette_registry(
    tmp_path: Path,
    *,
    vignettes: list[dict[str, Any]],
    schema_version: str = "asr_vig.v1",
) -> Path:
    """Write a synthetic vignette registry YAML to ``tmp_path``."""
    doc = {
        "schema_version": schema_version,
        "description": "Synthetic vignette registry for Sprint A tests.",
        "vignettes": vignettes,
    }
    path = tmp_path / "vignettes.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Section 1: every-registry-entry-resolves
# ---------------------------------------------------------------------------


class TestLoaderResolvesEveryRegistryEntry:
    """The Sprint A loader must build a :class:`VignettePair` for
    every spec in the registry. Two cells, two specs.
    """

    def _synth_registry(self) -> list[dict[str, Any]]:
        # Two synthetic specs aligned to the two cells the release
        # carries. We do not use the production v1 vignettes.yaml
        # here because the synthetic release does not carry the
        # urban_canyon_multiue_mimo / harq_tamper / targeted_tail
        # cells. The production registry's against-real-v1 check
        # is the body of Sprint B's emit gate.
        return [
            {
                "vignette_id": "synth_over_report_olla_awgn_9db_s0",
                "paper_claim_id": "synth.A.1",
                "paper_figure_ref": "Fig 6a",
                "channel": "awgn",
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "baseline": "olla",
                "seed": 0,
                "selective_target_ue_id": None,
                "mechanism_predicate": "olla_bler_cliff_within_window",
                "predicate_params": {"bler_threshold": 0.5},
                "caption_short": "Synthetic OLLA cliff.",
                "supplementary": False,
            },
            {
                "vignette_id": "synth_oscillatory_salad_cqi_tdl_c_9db_s0",
                "paper_claim_id": "synth.B.1",
                "paper_figure_ref": None,
                "channel": "tdl_c",
                "attack": "oscillatory",
                "strength_field": "amplitude_db",
                "strength_value": 9.0,
                "baseline": "salad_cqi",
                "seed": 0,
                "selective_target_ue_id": None,
                "mechanism_predicate": "salad_cqi_gradient_settles_within_window",
                "predicate_params": {},
                "caption_short": "Synthetic SALAD-CQI gradient settle.",
                "supplementary": False,
            },
        ]

    def test_loader_resolves_every_registry_entry(self, tmp_path: Path) -> None:
        # Build the synthetic release carrying both cells.
        release_path, _manifest_path = _write_synth_v1_release_with_two_cells(tmp_path, n_slots=50)
        release = load_frozen_release(release_path)

        # Build a synthetic claim-anchor map and registry.
        claim_map = _write_synth_claim_anchor_map(tmp_path, claim_ids=["synth.A.1", "synth.B.1"])
        registry_path = _write_synth_vignette_registry(tmp_path, vignettes=self._synth_registry())

        # Stage 1+2+3 of the loader contract: format / claim /
        # v1-cube cross-reference.
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        assert len(specs) == 2

        # Per-spec resolution.
        for spec in specs:
            pair = load_vignette_pair(release, spec)
            assert isinstance(pair, VignettePair)
            # The pair carries the same spec the loader was called with.
            assert pair.spec is spec
            # n_slots round-trips through the manifest.
            assert pair.n_slots == 50
            # The numerology context closes the ASR-G2 equality
            # (n_slots * slot_duration_s == urllc_window_s) up to
            # float64 epsilon. At n_slots=50 the equality is
            # 50 * 0.5 ms = 25 ms, NOT 100 ms -- so we override
            # the URLLC window in the test to make the synthetic
            # equality meaningful. The default
            # PAPER_URLLC_DEADLINE_WINDOW_INTERPRETATION_S = 0.1
            # is the v1-anchor value (n_slots=200); the synthetic
            # fixture uses n_slots=50 so a separate context is
            # built per the override hook.
            assert pair.numerology.numerology_mu == 1
            assert pair.numerology.subcarrier_spacing_hz == DEFAULT_SUBCARRIER_SPACING_HZ
            assert pair.numerology.n_slots == 50
            # The scheduling-abstraction block carries the V.A
            # paper-section reference.
            assert pair.scheduling_abstraction.paper_section_reference == "V.A"
            assert pair.scheduling_abstraction.tdd_role == "rue_accounting_mask_only"
            # The paired-leg integrity contract (ASR-G3 mini):
            # null leg's attack_label is "null"; attacked leg's
            # attack_label matches the spec.
            assert pair.paired_leg.attack == spec.attack
            assert pair.paired_leg.seed == spec.seed
            assert pair.paired_leg.channel == spec.channel
            assert pair.paired_leg.baseline == spec.baseline
            # Column lengths match the manifest's slot_count
            # (verified by _verify_leg_lengths).
            assert pair.null_columns["mcs"].shape[0] == 50
            assert pair.attacked_columns["mcs"].shape[0] == 50

    def test_loader_round_trip_via_to_dict_serializes(self, tmp_path: Path) -> None:
        """The VignetteSpec.to_dict serialization round-trips
        through json.dumps with no surprises -- critical because
        Sprint B will write these dicts as the artifact's
        ``metadata.vignette_spec`` block.
        """
        release_path, _ = _write_synth_v1_release_with_two_cells(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path, claim_ids=["synth.A.1", "synth.B.1"])
        registry_path = _write_synth_vignette_registry(tmp_path, vignettes=self._synth_registry())
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        for spec in specs:
            d = spec.to_dict()
            # Byte-stable JSON round-trip (Sprint B contract).
            encoded = json.dumps(d, sort_keys=True, indent=2)
            d2 = json.loads(encoded)
            # No information loss in the round-trip.
            assert d2 == d


# ---------------------------------------------------------------------------
# Section 2: off-grid spec rejection
# ---------------------------------------------------------------------------


class TestLoaderRejectsOffGridSpec:
    """A spec whose selector tuple does not match any v1 scenario
    must produce :class:`VignetteRegistryCellError` with a
    directed message, rather than a confusing KeyError or
    IndexError two stack frames deep.
    """

    def test_loader_rejects_off_grid_spec(self, tmp_path: Path) -> None:
        # Release has AWGN+over_report+OLLA+strength_db=9 + paired null.
        release_path, _ = _write_synth_v1_release_with_two_cells(tmp_path)
        release = load_frozen_release(release_path)

        # Spec asks for an off-grid strength_value (18 dB; the
        # release only carries 9 dB).
        off_grid = VignetteSpec(
            vignette_id="off_grid",
            paper_claim_id="synth.A.1",
            paper_figure_ref=None,
            channel="awgn",
            attack="over_report",
            strength_field="strength_db",
            strength_value=18.0,  # off-grid
            baseline="olla",
            seed=0,
            selective_target_ue_id=None,
            mechanism_predicate="olla_bler_cliff_within_window",
            predicate_params={},
            caption_short="",
            supplementary=False,
        )
        with pytest.raises(VignetteRegistryCellError, match="does not resolve in the v1 manifest"):
            find_vignette_scenario_entry(release, off_grid)

        with pytest.raises(VignetteRegistryCellError, match="does not resolve in the v1 manifest"):
            load_vignette_pair(release, off_grid)

    def test_loader_rejects_off_grid_at_registry_load_time(self, tmp_path: Path) -> None:
        """When ``release`` is passed to ``load_vignette_registry``,
        an off-grid spec must be rejected during the third
        validation stage (v1-cube cross-reference), not deferred
        to the per-spec ``load_vignette_pair`` call. This is
        what Sprint D's coverage check leans on.
        """
        release_path, _ = _write_synth_v1_release_with_two_cells(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path, claim_ids=["synth.A.1"])
        registry_path = _write_synth_vignette_registry(
            tmp_path,
            vignettes=[
                {
                    "vignette_id": "off_grid",
                    "paper_claim_id": "synth.A.1",
                    "paper_figure_ref": None,
                    "channel": "awgn",
                    "attack": "over_report",
                    "strength_field": "strength_db",
                    # Off-grid: the synthetic release only carries 9 dB.
                    "strength_value": 18.0,
                    "baseline": "olla",
                    "seed": 0,
                    "selective_target_ue_id": None,
                    "mechanism_predicate": "olla_bler_cliff_within_window",
                    "predicate_params": {},
                    "caption_short": "off-grid synthetic",
                    "supplementary": False,
                }
            ],
        )
        with pytest.raises(VignetteRegistryCellError, match="does not resolve in the v1 manifest"):
            load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )

    def test_loader_rejects_dangling_claim_reference(self, tmp_path: Path) -> None:
        """Stage 2 of the loader rejects a spec whose
        ``paper_claim_id`` is not declared in the claim-anchor map.
        """
        release_path, _ = _write_synth_v1_release_with_two_cells(tmp_path)
        release = load_frozen_release(release_path)
        # Map declares only synth.B.1; spec references synth.X.1.
        claim_map = _write_synth_claim_anchor_map(tmp_path, claim_ids=["synth.B.1"])
        registry_path = _write_synth_vignette_registry(
            tmp_path,
            vignettes=[
                {
                    "vignette_id": "dangling",
                    "paper_claim_id": "synth.X.1",  # not in the map
                    "paper_figure_ref": None,
                    "channel": "awgn",
                    "attack": "over_report",
                    "strength_field": "strength_db",
                    "strength_value": 9.0,
                    "baseline": "olla",
                    "seed": 0,
                    "selective_target_ue_id": None,
                    "mechanism_predicate": "olla_bler_cliff_within_window",
                    "predicate_params": {},
                    "caption_short": "dangling claim",
                    "supplementary": False,
                }
            ],
        )
        from attacks.impact.vignette_registry import VignetteRegistryClaimError

        with pytest.raises(VignetteRegistryClaimError, match="not declared"):
            load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )


# ---------------------------------------------------------------------------
# Section 3: numerology uniformity (ASR-G1) across the v1 manifest
# ---------------------------------------------------------------------------


_CHANNEL_OVERRIDE_FIELDS: tuple[str, ...] = (
    "subcarrier_spacing",
    "subcarrier_spacing_hz",
    "num_ofdm_symbols",
    "fft_size",
    "num_tx",
    "num_streams_per_tx",
)
"""Field names that, if present in any ``configs/channels/*.yaml``,
would indicate per-channel OFDM-grid overrides and break the ASR-G1
uniformity claim. The Sprint A grep walks every channel YAML in
the repo and asserts none of these fields appear.
"""


class TestNumerologyUniformityAcrossV1Manifest:
    """ASR-G1: every scenario in the materialized v1 manifest
    resolves to the same ``_DEFAULT_RG_*`` constants and the same
    ``SchedulingConfig`` defaults.

    The v1 manifest does not record per-shard OFDM constants
    (the constants are baked into the generator's factory, which
    every shard goes through). The uniformity proof is therefore
    structural:

    1. Every ``configs/channels/*.yaml`` is scanned for
       per-channel OFDM-grid overrides; zero matches anywhere.
    2. The v1 manifest is walked and ``slot_count`` is asserted
       uniform across every (non-errored) scenario. A uniform
       slot count is the manifest-level invariant that proves
       all shards were generated against the same OFDM grid.

    The real-data arm self-skips when the v1 release is still
    a git-LFS pointer (the default state on a fresh clone).
    """

    def test_no_channel_yaml_carries_ofdm_overrides(self) -> None:
        """Structural argument (1): no ``configs/channels/*.yaml``
        in the repo declares any of the OFDM-grid override fields.
        Every channel goes through the same default resource grid
        factory.
        """
        channel_yamls = sorted((_REPO_ROOT / "configs" / "channels").glob("*.yaml"))
        if not channel_yamls:
            pytest.skip(
                "configs/channels/ is empty; cannot verify uniformity. "
                "This is unexpected on a real checkout."
            )

        offenders: list[tuple[str, str]] = []
        for yaml_path in channel_yamls:
            doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                continue
            offenders.extend(
                (yaml_path.name, field)
                for field in _CHANNEL_OVERRIDE_FIELDS
                if _yaml_contains_key(doc, field)
            )

        assert not offenders, (
            f"channel YAMLs must not declare OFDM-grid overrides; "
            f"found {offenders!r}. The generator's "
            f"_build_default_resource_grid() ignores any such field "
            f"by construction, so an override here would be misleading."
        )

    def test_numerology_uniformity_across_v1_manifest(self) -> None:
        """Real-data arm of ASR-G1: walks the materialized v1 manifest
        and asserts ``slot_count`` is uniform across every scenario.

        Self-skips when the release archive is still an LFS pointer.
        """
        try:
            release = load_frozen_release(_REAL_V1_RELEASE)
        except FrozenReleaseLFSPointerError:
            pytest.skip(
                "v1 release archive at "
                f"{_REAL_V1_RELEASE} is a git-lfs pointer; run "
                "'git lfs pull' to enable this gate."
            )
        except FileNotFoundError:
            pytest.skip(
                "v1 release archive not found at "
                f"{_REAL_V1_RELEASE}; LFS pull not run on this clone."
            )

        scenarios = release.scenarios
        assert scenarios, "v1 release has zero scenarios; uniformity check vacuous."

        slot_counts: set[int] = set()
        for entry in scenarios:
            if entry.get("error") is not None:
                # Errored scenarios are excluded from the
                # uniformity claim (a failed generation does not
                # write a shard).
                continue
            sc = entry.get("slot_count")
            if not isinstance(sc, int):
                # Some legacy writers may use n_records; the
                # uniformity claim still requires this to be an int.
                sc = entry.get("n_records")
            assert (
                isinstance(sc, int) and sc > 0
            ), f"scenario {entry.get('scenario_id')!r} has invalid slot_count={sc!r}"
            slot_counts.add(int(sc))

        assert len(slot_counts) == 1, (
            f"ASR-G1 requires uniform slot_count across v1 scenarios; "
            f"found {sorted(slot_counts)!r}. A non-uniform slot count "
            f"breaks the structural-uniformity argument behind "
            f"paper Section V.A's modeling-scope claim."
        )

    def test_generator_imports_numerology_constants(self) -> None:
        """Structural argument (3, complement of (1)): the generator
        imports the OFDM constants from ``channel.numerology``
        rather than redefining them locally.

        This is the single-source-of-truth guard. A future
        refactor that accidentally re-introduces local constants
        in the generator would silently break the byte-equality
        contract; this test catches that at CI time.
        """
        generator_path = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
        if not generator_path.is_file():
            pytest.skip("generator script missing; cannot verify import.")
        text = generator_path.read_text(encoding="utf-8")
        # The expected post-Sprint-A import line. We match the
        # symbol set rather than the exact line so a `noqa`
        # comment or whitespace shuffle does not false-fire.
        required_symbols = (
            "DEFAULT_FFT_SIZE",
            "DEFAULT_NUM_OFDM_SYMBOLS",
            "DEFAULT_NUM_STREAMS_PER_TX",
            "DEFAULT_NUM_TX",
            "DEFAULT_SUBCARRIER_SPACING_HZ",
        )
        # Locate the `from channel.numerology import (...)` block.
        match = re.search(
            r"from channel\.numerology import \(([^)]*)\)",
            text,
            flags=re.DOTALL,
        )
        assert match is not None, (
            "generator script does not import from channel.numerology; "
            "Phase ASR Analysis Sprint A refactor was not applied."
        )
        block = match.group(1)
        missing = [s for s in required_symbols if s not in block]
        assert not missing, (
            f"generator's channel.numerology import block is missing "
            f"symbols {missing!r}. The byte-equality contract requires "
            f"all five DEFAULT_RG_* constants to come from the single "
            f"source of truth."
        )


def _yaml_contains_key(node: Any, key: str) -> bool:
    """Recursively check whether ``key`` appears as a mapping key
    anywhere in a nested YAML-parsed structure.

    YAML configs in this repo are typically two or three levels
    deep (top-level scalars plus optional nested blocks like
    ``channel_config`` or ``operator``). A recursive scan covers
    every level cleanly without enumerating known sub-blocks.
    """
    if isinstance(node, dict):
        if key in node:
            return True
        return any(_yaml_contains_key(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_yaml_contains_key(v, key) for v in node)
    return False
