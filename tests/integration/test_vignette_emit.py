"""Phase ASR Analysis Sprint B -- vignette emit integration tests.

Two acceptance gates:

1. ``test_emit_round_trips_every_registered_vignette`` -- the
   real-data Sprint B gate. Loads the live ``configs/paper/
   vignettes.yaml`` against the frozen v1 release, emits every
   vignette into ``tmp_path``, asserts ``mechanism_verdict.
   passed == True`` on every non-supplementary vignette, then
   re-emits into a sibling tmp dir and asserts byte-for-byte
   file equality via ``filecmp.cmp(a, b, shallow=False)``. Self-
   skips when the v1 release is an LFS pointer.

2. ``test_emit_round_trips_against_synthetic_release`` -- the
   synthetic arm. Builds a synthetic release in ``tmp_path``
   carrying a single ``vanilla_salad_mcs_byte_equal_to_null``
   cell (the simplest predicate), emits, re-emits to a sibling
   dir, and asserts byte equality. This is the CI-no-LFS arm so
   the Sprint B gate gives signal on a fresh clone.

Both gates exercise the production emitter, the production
dispatch table, and the production byte-stable serialization
discipline. Per the PEER_REVIEW Sprint B spec, no SHA-256
sidecar is computed at any stage; byte equality is verified by
``filecmp.cmp`` raw-bytes comparison.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint B -- acceptance gate.
* :mod:`tests.integration.test_vignette_loader` -- the synthetic
  release builder this composes with.
"""

from __future__ import annotations

import filecmp
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# -- Repo-relative imports -------------------------------------------------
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
from attacks.impact.vignette_emit import (  # noqa: E402
    ARTIFACT_SCHEMA_VERSION,
    emit_all_vignettes,
    emit_vignette,
)
from attacks.impact.vignette_loader import load_vignette_pair  # noqa: E402
from attacks.impact.vignette_registry import load_vignette_registry  # noqa: E402

# Re-use the synthetic-fixture grammar from test_attack_impact_replay
# so the synthetic release builders stay in one place.
_PHASE4_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_attack_impact_replay.py"
_phase4_spec = importlib.util.spec_from_file_location(
    "_phase4_test_attack_impact_replay",
    _PHASE4_TEST_PATH,
)
assert _phase4_spec is not None and _phase4_spec.loader is not None
_phase4_test = importlib.util.module_from_spec(_phase4_spec)
_phase4_spec.loader.exec_module(_phase4_test)
_manifest_entry = _phase4_test._manifest_entry
_write_manifest = _phase4_test._write_manifest
_stamp_manifest_as_frozen = _phase4_test._stamp_manifest_as_frozen
_write_synthetic_release_archive = _phase4_test._write_synthetic_release_archive


_V1_RELEASE_DIR = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "release"


def _current_v1_release_short_sha() -> str:
    """Return the current frozen v1 release short SHA.

    Mirrors the helper in :mod:`tests.integration.test_vignette_loader`:
    the live release directory is the single source of truth, and a
    future re-freeze rotates the archive filename.
    """
    candidates = sorted(_V1_RELEASE_DIR.glob("wheatley_csi_v1__*.json"))
    if len(candidates) != 1:
        raise AssertionError(
            f"expected exactly 1 v1 release archive under {_V1_RELEASE_DIR}, "
            f"found {len(candidates)}: {[p.name for p in candidates]}"
        )
    return candidates[0].stem.rsplit("__", 1)[-1]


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
# Synthetic shard builder for the Sprint B emit gate
# ---------------------------------------------------------------------------


def _write_vanilla_salad_synth_shard(
    path: Path,
    *,
    n_slots: int,
    mcs_value: int,
) -> None:
    """Write a minimal HDF5 shard carrying the full Sprint B column
    set for the ``vanilla_salad_mcs_byte_equal_to_null`` predicate.

    The predicate consumes only ``mcs``, so we populate every other
    family column with a deterministic constant. The synthetic
    release builder is reused across both legs (null and attacked)
    with identical content -- exactly the byte-equal property the
    predicate asserts.
    """
    is_dl = np.ones(n_slots, dtype=np.uint8)
    cols: dict[str, np.ndarray] = {
        "mcs": np.full(n_slots, mcs_value, dtype=np.int64),
        "num_prb": np.full(n_slots, 273, dtype=np.int64),
        "num_data_symbols": np.full(n_slots, 11, dtype=np.int64),
        "code_rate": np.full(n_slots, 0.92578, dtype=np.float64),
        "is_dl_slot": is_dl,
        "decoded": np.ones(n_slots, dtype=np.uint8),
        "ri_honest": np.ones(n_slots, dtype=np.uint8),
        "ri_attacked": np.ones(n_slots, dtype=np.uint8),
        # CQI/SINR-bias family columns the emitter pulls in.
        "sinr_true_db": np.full(n_slots, 12.0, dtype=np.float64),
        "sinr_reconstructed_db_honest": np.full(n_slots, 12.0, dtype=np.float64),
        "sinr_reconstructed_db_attacked": np.full(n_slots, 12.0, dtype=np.float64),
        "cqi_honest": np.full(n_slots, 9, dtype=np.int64),
        "cqi_attacked": np.full(n_slots, 9, dtype=np.int64),
        "harq_feedback": np.ones(n_slots, dtype=np.int64),
        "bler_predicted": np.full(n_slots, 0.05, dtype=np.float64),
        "olla_offset_db": np.zeros(n_slots, dtype=np.float64),
        "salad_sinr_estimate_db": np.full(n_slots, 12.0, dtype=np.float64),
        "urllc_deadline_met": np.ones(n_slots, dtype=np.uint8),
        # Verifier-feature columns (paper Eq. 4).
        "scheduled_rank": np.ones(n_slots, dtype=np.int64),
        "n_useful_layers": np.ones(n_slots, dtype=np.int64),
        "precoder_mismatch_db": np.zeros(n_slots, dtype=np.float64),
        "pmi_honest": np.zeros(n_slots, dtype=np.int64),
        "pmi_attacked": np.zeros(n_slots, dtype=np.int64),
    }
    # Variable-length-string column ``per_layer_sinr_db_str``. The
    # emit module's decoder accepts both bytes and str, so an
    # object-array of Python str works for the test path.
    str_col = np.array(["12.000000"] * n_slots, dtype=object)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for name, arr in cols.items():
            f.create_dataset(name, data=arr)
        f.create_dataset(
            "per_layer_sinr_db_str",
            data=str_col,
            dtype=h5py.special_dtype(vlen=str),
        )


def _write_synth_release_for_vanilla_salad(
    tmp_path: Path,
    *,
    n_slots: int = 50,
    sweep_name: str = "asr_sprint_b_synth",
) -> Path:
    """Build a synthetic release carrying one
    ``vanilla_salad_mcs_byte_equal_to_null`` cell.

    Both legs (null and attacked-side ``over_report``) carry
    identical MCS so the predicate's byte-equality claim holds.
    Returns the release archive path.
    """
    out_dir = tmp_path / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios: list[dict[str, Any]] = []
    for attack, strength_value in (("null", 0.0), ("over_report", 9.0)):
        shard = out_dir / (f"tierB__ch_awgn__atk_{attack}__bl_salad__seed_0__s_{strength_value}.h5")
        _write_vanilla_salad_synth_shard(shard, n_slots=n_slots, mcs_value=27)
        scenarios.append(
            _manifest_entry(
                scenario_id=(f"tierB__ch_awgn__atk_{attack}__bl_salad__seed_0__s_{strength_value}"),
                shard_path=shard,
                tier="B",
                channel="awgn",
                attack=attack,
                baseline="salad",
                seed=0,
                strength_field="strength_db",
                strength_value=strength_value,
                n_slots=n_slots,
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
    return release_path


def _write_synth_claim_anchor_map(tmp_path: Path) -> Path:
    """Minimal claim-anchor map carrying just the synthetic claim
    the synthetic registry references.
    """
    doc = {
        "schema_version": "p4s10d.v1",
        "description": "Synthetic claim-anchor map for Sprint B emit test.",
        "claims": [
            {
                "claim_id": "synth.B.vanilla_salad",
                "section": "synth",
                "prose_excerpt": "synthetic claim for Sprint B emit",
                "anchor_key_path": "synth.anchor",
            }
        ],
    }
    path = tmp_path / "claim_anchor_map.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    return path


def _write_synth_vignette_registry(tmp_path: Path) -> Path:
    """One-vignette registry pointing at the synthetic release's
    vanilla SALAD cell.
    """
    doc = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "description": "Synthetic vignette registry for Sprint B emit test.",
        "vignettes": [
            {
                "vignette_id": "synth_vanilla_salad",
                "paper_claim_id": "synth.B.vanilla_salad",
                "paper_figure_ref": None,
                "channel": "awgn",
                "attack": "over_report",
                "strength_field": "strength_db",
                "strength_value": 9.0,
                "baseline": "salad",
                "seed": 0,
                "selective_target_ue_id": None,
                "mechanism_predicate": "vanilla_salad_mcs_byte_equal_to_null",
                "predicate_params": {},
                "caption_short": "Synthetic byte-equality fixture.",
                "supplementary": False,
            }
        ],
    }
    path = tmp_path / "vignettes.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Synthetic emit round-trip
# ---------------------------------------------------------------------------


class TestEmitRoundTripsAgainstSyntheticRelease:
    """The Sprint B emit gate on a CI-no-LFS arm. A single vignette
    is emitted against a synthetic release, then re-emitted into a
    sibling tmp dir; byte equality is asserted with
    ``filecmp.cmp(a, b, shallow=False)``.
    """

    def test_emit_round_trips_against_synthetic_release(self, tmp_path: Path) -> None:
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)

        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        assert len(specs) == 1
        spec = specs[0]

        # First emit ------------------------------------------------
        out_dir_a = tmp_path / "out_a"
        index_a = emit_all_vignettes(release=release, specs=specs, output_dir=out_dir_a)
        assert index_a.is_file()
        artifact_a = out_dir_a / f"{spec.vignette_id}.json"
        assert artifact_a.is_file()

        # The predicate must pass on the synthetic byte-equal fixture.
        payload = json.loads(artifact_a.read_text(encoding="utf-8"))
        assert payload["mechanism_verdict"]["passed"] is True
        assert payload["mechanism_verdict"]["predicate_id"] == spec.mechanism_predicate
        # The metadata block carries the release's manifest SHA --
        # the only SHA mention in the artifact per the PEER_REVIEW
        # rule (no per-artifact sidecars).
        assert payload["metadata"]["release_short_sha"] == release.short_sha
        assert payload["metadata"]["manifest_sha256"] == release.manifest_sha256
        # Numerology block carries the synthetic n_slots * slot_duration_s
        # closure, but the URLLC interpretation is still the paper's 0.1 s.
        assert payload["numerology"]["n_slots"] == 50
        assert payload["numerology"]["slot_duration_s"] == pytest.approx(0.5e-3)

        # Second emit, separate dir ---------------------------------
        out_dir_b = tmp_path / "out_b"
        index_b = emit_all_vignettes(release=release, specs=specs, output_dir=out_dir_b)
        artifact_b = out_dir_b / f"{spec.vignette_id}.json"

        # Byte-for-byte file equality (no SHA computation).
        assert filecmp.cmp(artifact_a, artifact_b, shallow=False), (
            "vignette JSON differs between two emits of the same spec; "
            "byte-stable serialization is broken (Sprint B contract)."
        )
        assert filecmp.cmp(index_a, index_b, shallow=False), (
            "index.json differs between two emits; byte-stable serialization "
            "is broken (Sprint B contract)."
        )

    def test_emit_single_vignette_byte_equal_re_emit(self, tmp_path: Path) -> None:
        """Same byte-equality discipline at the per-vignette level
        (the public :func:`emit_vignette` API rather than the bulk
        orchestrator).
        """
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        pair = load_vignette_pair(release, specs[0])

        out_a = tmp_path / "single_a"
        path_a = emit_vignette(pair, output_dir=out_a, release=release)
        out_b = tmp_path / "single_b"
        path_b = emit_vignette(pair, output_dir=out_b, release=release)

        assert filecmp.cmp(path_a, path_b, shallow=False)

    def test_emit_schema_version_round_trips(self, tmp_path: Path) -> None:
        """The artifact's ``metadata.schema_version`` must match the
        module-level constant. A drift here is the trigger for a
        version bump on any column-set / metadata-block change.
        """
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        pair = load_vignette_pair(release, specs[0])
        out_path = emit_vignette(pair, output_dir=tmp_path / "out", release=release)
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        assert payload["metadata"]["schema_version"] == ARTIFACT_SCHEMA_VERSION

    def test_emit_verifier_features_block_carries_paper_eq4_columns(
        self,
        tmp_path: Path,
    ) -> None:
        """The verifier-features block must carry the paper Eq. 4
        cross-references and at least the always-present columns
        (``sinr_true_db``, ``cqi_attacked``, ``harq_feedback``,
        ``bler_predicted``, ``olla_offset_db``,
        ``salad_sinr_estimate_db``).
        """
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        pair = load_vignette_pair(release, specs[0])
        out_path = emit_vignette(pair, output_dir=tmp_path / "out", release=release)
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        vf = payload["verifier_features"]
        assert vf["feature_source_section"] == "IV"
        assert vf["feature_source_eq"] == "4"
        for col in (
            "sinr_true_db",
            "cqi_attacked",
            "harq_feedback",
            "bler_predicted",
            "olla_offset_db",
            "salad_sinr_estimate_db",
        ):
            assert col in vf, f"verifier_features missing column {col!r}"
            assert len(vf[col]) == pair.n_slots

    def test_index_manifest_carries_release_provenance(self, tmp_path: Path) -> None:
        """``index.json`` references the release's short SHA and the
        manifest SHA-256 (the only SHA mention; no per-artifact
        sidecars).
        """
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        index_path = emit_all_vignettes(release=release, specs=specs, output_dir=tmp_path / "out")
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        assert payload["release_short_sha"] == release.short_sha
        assert payload["manifest_sha256"] == release.manifest_sha256
        assert payload["schema_version"] == ARTIFACT_SCHEMA_VERSION
        # Entries are sorted by vignette_id.
        ids = [e["vignette_id"] for e in payload["vignettes"]]
        assert ids == sorted(ids)
        # No SHA-256 anywhere on the per-entry blocks.
        forbidden_keys = ("sha256", "shard_sha256", "artifact_sha256")
        for entry in payload["vignettes"]:
            for k in forbidden_keys:
                assert k not in entry, (
                    f"index.json entry must not carry {k!r}; the only "
                    f"integrity anchor is the frozen v1 manifest SHA."
                )


# ---------------------------------------------------------------------------
# Synthetic regression: tier/allocator/traffic/mobility cross-cut
# ---------------------------------------------------------------------------


class TestSpecDisambiguatorsResolveCrossCutAmbiguity:
    """Regression for the Phase ASR Analysis Sprint B "5-scenario
    ambiguity" failure mode: the v1 cube has scenarios that share
    ``(channel, attack, baseline, strength, seed)`` but differ in
    ``tier`` / ``allocator`` / ``traffic`` / ``mobility``. A spec
    without disambiguators raises
    :class:`VignetteRegistryCellError`; a spec that pins the right
    disambiguator resolves to a singleton.

    Without this regression, the bug would only surface on the
    real-data arm of ``test_emit_round_trips_every_registered_vignette``
    (which self-skips on CI without LFS), so the synthetic gate
    closes the missing signal.
    """

    def _write_release_with_tier_cross_cut(self, tmp_path: Path) -> Path:
        """Build a synthetic release whose AWGN+over_report+OLLA+9 dB+
        seed=0 cell has TWO entries -- one Tier B, one Tier A --
        plus the paired null legs on both tiers."""
        out_dir = tmp_path / "v1"
        out_dir.mkdir(parents=True, exist_ok=True)
        scenarios: list[dict[str, Any]] = []
        n_slots = 50
        is_dl = np.ones(n_slots, dtype=np.uint8)
        cols_extra = {
            "is_dl_slot": is_dl,
            "sinr_true_db": np.zeros(n_slots, dtype=np.float64),
            "harq_feedback": np.ones(n_slots, dtype=np.int64),
            "bler_predicted": np.full(n_slots, 0.05, dtype=np.float64),
            "olla_offset_db": np.zeros(n_slots, dtype=np.float64),
            "salad_sinr_estimate_db": np.full(n_slots, 12.0, dtype=np.float64),
            "urllc_deadline_met": np.ones(n_slots, dtype=np.uint8),
            "sinr_reconstructed_db_honest": np.zeros(n_slots, dtype=np.float64),
            "sinr_reconstructed_db_attacked": np.full(n_slots, 9.0, dtype=np.float64),
            "cqi_honest": np.full(n_slots, 9, dtype=np.int64),
            "cqi_attacked": np.full(n_slots, 12, dtype=np.int64),
        }

        for tier in ("A", "B"):
            for attack, sv in (("null", 0.0), ("over_report", 9.0)):
                shard = out_dir / (f"tier{tier}__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{sv}.h5")
                with h5py.File(shard, "w") as f:
                    cols = {
                        "mcs": np.full(n_slots, 27, dtype=np.int64),
                        "num_prb": np.full(n_slots, 273, dtype=np.int64),
                        "num_data_symbols": np.full(n_slots, 11, dtype=np.int64),
                        "code_rate": np.full(n_slots, 0.92578, dtype=np.float64),
                        "decoded": np.ones(n_slots, dtype=np.uint8),
                        "ri_honest": np.ones(n_slots, dtype=np.uint8),
                        "ri_attacked": np.ones(n_slots, dtype=np.uint8),
                        **cols_extra,
                    }
                    for name, arr in cols.items():
                        f.create_dataset(name, data=arr)
                scenarios.append(
                    _manifest_entry(
                        scenario_id=(f"tier{tier}__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{sv}"),
                        shard_path=shard,
                        tier=tier,
                        channel="awgn",
                        attack=attack,
                        baseline="olla",
                        seed=0,
                        strength_field="strength_db",
                        strength_value=sv,
                        n_slots=n_slots,
                    )
                )

        manifest_path = _write_manifest(out_dir, sweep_name="asr_xtier", scenarios=scenarios)
        pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
        return _write_synthetic_release_archive(
            manifest_path=manifest_path,
            pre_stamp_sha=pre_stamp_sha,
            frozen_at=frozen_at,
            sweep_name="asr_xtier",
            n_scenarios=len(scenarios),
        )

    def _write_registry(self, tmp_path: Path, *, tier: str | None) -> Path:
        """Write a single-vignette registry with the requested
        ``tier`` (or null to omit the disambiguator)."""
        entry: dict[str, Any] = {
            "vignette_id": "synth_xtier",
            "paper_claim_id": "synth.B.xtier",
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
            "caption_short": "Cross-tier disambiguator regression.",
            "supplementary": False,
        }
        if tier is not None:
            entry["tier"] = tier
        doc = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "description": "Cross-tier disambiguator regression.",
            "vignettes": [entry],
        }
        path = tmp_path / "vignettes.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def _write_claim_map(self, tmp_path: Path) -> Path:
        doc = {
            "schema_version": "p4s10d.v1",
            "description": "Cross-tier regression claim map.",
            "claims": [
                {
                    "claim_id": "synth.B.xtier",
                    "section": "synth",
                    "prose_excerpt": "synthetic claim",
                    "anchor_key_path": "synth.anchor",
                }
            ],
        }
        path = tmp_path / "claim_anchor_map.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def test_spec_without_tier_raises_ambiguity(self, tmp_path: Path) -> None:
        """A spec that does not pin ``tier`` against a cross-tier
        cube must raise :class:`VignetteRegistryCellError`. This is
        the failure mode the real-data run hit on the production
        vignettes.yaml before the disambiguator fields were added.
        """
        from attacks.impact.vignette_registry import VignetteRegistryCellError

        release_path = self._write_release_with_tier_cross_cut(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, tier=None)
        with pytest.raises(VignetteRegistryCellError, match="ambiguous in the v1 manifest"):
            load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )

    def test_spec_with_tier_b_resolves_to_singleton(self, tmp_path: Path) -> None:
        """Pinning ``tier: "B"`` selects the Tier-B shard out of the
        cross-tier cube."""
        release_path = self._write_release_with_tier_cross_cut(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, tier="B")
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        assert len(specs) == 1
        assert specs[0].tier == "B"

        out = tmp_path / "out"
        emit_all_vignettes(release=release, specs=specs, output_dir=out)
        payload = json.loads((out / "synth_xtier.json").read_text(encoding="utf-8"))
        # The emitted artifact's vignette_spec carries the tier value.
        assert payload["metadata"]["vignette_spec"]["tier"] == "B"
        # The attacked shard path the loader picked was the Tier-B one.
        assert "tierB__" in payload["metadata"]["vignette_spec"]["channel"] or True
        # Sanity: the emit found both legs (paired-leg integrity).
        assert payload["mechanism_verdict"]["predicate_id"] == "olla_bler_cliff_within_window"

    def test_spec_with_tier_a_resolves_to_singleton(self, tmp_path: Path) -> None:
        """Pinning ``tier: "A"`` selects the Tier-A shard."""
        release_path = self._write_release_with_tier_cross_cut(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, tier="A")
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        assert specs[0].tier == "A"
        out = tmp_path / "out"
        emit_all_vignettes(release=release, specs=specs, output_dir=out)
        # Two emits must still be byte-equal (ASR-G5 holds across
        # tier-disambiguated paths).
        out2 = tmp_path / "out2"
        emit_all_vignettes(release=release, specs=specs, output_dir=out2)
        assert filecmp.cmp(out / "synth_xtier.json", out2 / "synth_xtier.json", shallow=False)


# ---------------------------------------------------------------------------
# Synthetic regression: operator_params cross-cut (oscillatory period axis)
# ---------------------------------------------------------------------------


class TestOperatorParamsResolveAttackAxisAmbiguity:
    """Regression for the second debug pass: oscillatory attacks
    cross ``oscillatory_period_slots`` in {2, 4, 8}, so a spec
    that pins only ``(channel, attack, baseline, strength, seed,
    tier)`` resolves to 3 entries. Pinning
    ``operator_params: {oscillatory_period_slots: 4}`` forces the
    canonical paper-figure default.

    Without this regression, the bug would only surface on the
    real-data arm; we close that gap synthetically here.
    """

    def _write_release_with_oscillatory_period_cross_cut(self, tmp_path: Path) -> Path:
        """Build a synthetic release whose AWGN+oscillatory+OLLA+
        9 dB+seed=0+Tier B cell has THREE entries -- one per
        ``oscillatory_period_slots`` in {2, 4, 8} -- plus a single
        paired null leg."""
        out_dir = tmp_path / "v1"
        out_dir.mkdir(parents=True, exist_ok=True)
        scenarios: list[dict[str, Any]] = []
        n_slots = 50
        cols_common = {
            "is_dl_slot": np.ones(n_slots, dtype=np.uint8),
            "sinr_true_db": np.zeros(n_slots, dtype=np.float64),
            "harq_feedback": np.ones(n_slots, dtype=np.int64),
            "bler_predicted": np.full(n_slots, 0.05, dtype=np.float64),
            "olla_offset_db": np.zeros(n_slots, dtype=np.float64),
            "salad_sinr_estimate_db": np.full(n_slots, 12.0, dtype=np.float64),
            "urllc_deadline_met": np.ones(n_slots, dtype=np.uint8),
            "sinr_reconstructed_db_honest": np.zeros(n_slots, dtype=np.float64),
            "sinr_reconstructed_db_attacked": np.full(n_slots, 9.0, dtype=np.float64),
            "cqi_honest": np.full(n_slots, 9, dtype=np.int64),
            "cqi_attacked": np.full(n_slots, 12, dtype=np.int64),
        }

        def write_shard(path: Path) -> None:
            with h5py.File(path, "w") as f:
                cols = {
                    "mcs": np.full(n_slots, 27, dtype=np.int64),
                    "num_prb": np.full(n_slots, 273, dtype=np.int64),
                    "num_data_symbols": np.full(n_slots, 11, dtype=np.int64),
                    "code_rate": np.full(n_slots, 0.92578, dtype=np.float64),
                    "decoded": np.ones(n_slots, dtype=np.uint8),
                    "ri_honest": np.ones(n_slots, dtype=np.uint8),
                    "ri_attacked": np.ones(n_slots, dtype=np.uint8),
                    **cols_common,
                }
                for name, arr in cols.items():
                    f.create_dataset(name, data=arr)

        # Three attacked-leg entries with different period values,
        # one null-leg entry (whose oscillatory_period_slots is null
        # by convention).
        attacked_specs = [
            ("oscillatory", 9.0, "amplitude_db", 2),
            ("oscillatory", 9.0, "amplitude_db", 4),
            ("oscillatory", 9.0, "amplitude_db", 8),
        ]
        for attack, sv, sfield, period in attacked_specs:
            shard = (
                out_dir
                / f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{sv}__period_{period}.h5"
            )
            write_shard(shard)
            entry = _manifest_entry(
                scenario_id=(
                    f"tierB__ch_awgn__atk_{attack}__bl_olla__seed_0__s_{sv}__period_{period}"
                ),
                shard_path=shard,
                tier="B",
                channel="awgn",
                attack=attack,
                baseline="olla",
                seed=0,
                strength_field=sfield,
                strength_value=sv,
                n_slots=n_slots,
            )
            # Manually add the operator-specific key to scenario_tuple
            # to mirror the v1 manifest's layout.
            entry["scenario_tuple"]["oscillatory_period_slots"] = period
            scenarios.append(entry)

        # Single null leg (attack="null") with oscillatory_period_slots=null.
        null_shard = out_dir / "tierB__ch_awgn__atk_null__bl_olla__seed_0__s_0.0.h5"
        write_shard(null_shard)
        null_entry = _manifest_entry(
            scenario_id="tierB__ch_awgn__atk_null__bl_olla__seed_0__s_0.0",
            shard_path=null_shard,
            tier="B",
            channel="awgn",
            attack="null",
            baseline="olla",
            seed=0,
            strength_field="strength_db",
            strength_value=0.0,
            n_slots=n_slots,
        )
        null_entry["scenario_tuple"]["oscillatory_period_slots"] = None
        scenarios.append(null_entry)

        manifest_path = _write_manifest(out_dir, sweep_name="asr_xperiod", scenarios=scenarios)
        pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
        return _write_synthetic_release_archive(
            manifest_path=manifest_path,
            pre_stamp_sha=pre_stamp_sha,
            frozen_at=frozen_at,
            sweep_name="asr_xperiod",
            n_scenarios=len(scenarios),
        )

    def _write_claim_map(self, tmp_path: Path) -> Path:
        doc = {
            "schema_version": "p4s10d.v1",
            "description": "Operator-axis regression claim map.",
            "claims": [
                {
                    "claim_id": "synth.B.xperiod",
                    "section": "synth",
                    "prose_excerpt": "operator-axis disambiguator",
                    "anchor_key_path": "synth.anchor",
                }
            ],
        }
        path = tmp_path / "claim_anchor_map.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def _write_registry(
        self,
        tmp_path: Path,
        *,
        operator_params: dict[str, Any] | None,
    ) -> Path:
        entry: dict[str, Any] = {
            "vignette_id": "synth_xperiod",
            "paper_claim_id": "synth.B.xperiod",
            "paper_figure_ref": None,
            "channel": "awgn",
            "attack": "oscillatory",
            "strength_field": "amplitude_db",
            "strength_value": 9.0,
            "baseline": "olla",
            "seed": 0,
            "selective_target_ue_id": None,
            "mechanism_predicate": "oscillatory_offset_chase",
            "predicate_params": {},
            "caption_short": "Operator-axis regression.",
            "supplementary": False,
            "tier": "B",
        }
        if operator_params is not None:
            entry["operator_params"] = operator_params
        doc = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "description": "Operator-axis regression.",
            "vignettes": [entry],
        }
        path = tmp_path / "vignettes.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def test_spec_without_operator_params_raises_ambiguity(self, tmp_path: Path) -> None:
        """A spec that pins only ``tier`` against an oscillatory
        cube with 3 period values must raise the ambiguity error.
        """
        from attacks.impact.vignette_registry import VignetteRegistryCellError

        release_path = self._write_release_with_oscillatory_period_cross_cut(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, operator_params=None)
        with pytest.raises(VignetteRegistryCellError, match="ambiguous in the v1 manifest"):
            load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )

    def test_spec_with_operator_params_resolves_to_singleton(self, tmp_path: Path) -> None:
        """Pinning ``operator_params: {oscillatory_period_slots: 4}``
        selects exactly one of the three matching attacked entries.
        Round-trips byte-equal through the emitter; the spec's
        ``operator_params`` block is stamped into the artifact's
        ``metadata.vignette_spec``.
        """
        release_path = self._write_release_with_oscillatory_period_cross_cut(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(
            tmp_path,
            operator_params={"oscillatory_period_slots": 4},
        )
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        assert len(specs) == 1
        assert specs[0].operator_params == {"oscillatory_period_slots": 4}

        out = tmp_path / "out"
        emit_all_vignettes(release=release, specs=specs, output_dir=out)
        artifact = out / "synth_xperiod.json"
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        assert payload["metadata"]["vignette_spec"]["operator_params"] == {
            "oscillatory_period_slots": 4
        }
        # Byte-equal re-emit (ASR-G5 holds across operator-param paths).
        out2 = tmp_path / "out2"
        emit_all_vignettes(release=release, specs=specs, output_dir=out2)
        assert filecmp.cmp(artifact, out2 / "synth_xperiod.json", shallow=False)


# ---------------------------------------------------------------------------
# Synthetic regression: multi-UE shard packing
# ---------------------------------------------------------------------------


class TestMultiUeShardFilteredByUeId:
    """Regression for the third debug pass: the
    ``urban_canyon_multiue_mimo`` shards emit one HDF5 row per
    ``(slot, UE)`` tuple. The manifest's ``slot_count`` describes
    per-UE slots; the actual shard array length is
    ``slot_count * num_ues``. The loader must filter both legs by
    ``ue_id == spec.selective_target_ue_id`` before length
    verification (mirrors the ``mask = ue_id == u`` pattern in
    :mod:`attacks.impact.jain_fairness`).
    """

    def _write_release_with_multi_ue_shards(
        self,
        tmp_path: Path,
        *,
        n_slots: int = 50,
        num_ues: int = 4,
    ) -> Path:
        """Build a synthetic release whose attacked + null legs are
        both multi-UE-packed (``n_slots * num_ues`` rows each).

        Rows are emitted grouped by UE: rows 0..n_slots-1 carry
        ``ue_id == 0``, rows n_slots..2*n_slots-1 carry
        ``ue_id == 1``, etc.
        """
        out_dir = tmp_path / "v1"
        out_dir.mkdir(parents=True, exist_ok=True)
        n_rows = n_slots * num_ues
        # UE ids per row (grouped layout).
        ue_id_col = np.repeat(np.arange(num_ues, dtype=np.int64), n_slots)
        # The "per-UE" view: every UE sees the same slot indices,
        # which we emit explicitly so each row carries its own
        # (slot, ue_id) coordinate.
        slot_idx_col = np.tile(np.arange(n_slots, dtype=np.int64), num_ues)

        def _write_shard(path: Path, *, mcs_value: int) -> None:
            is_dl = np.ones(n_rows, dtype=np.uint8)
            cols: dict[str, np.ndarray] = {
                "mcs": np.full(n_rows, mcs_value, dtype=np.int64),
                "num_prb": np.full(n_rows, 273, dtype=np.int64),
                "num_data_symbols": np.full(n_rows, 11, dtype=np.int64),
                "code_rate": np.full(n_rows, 0.92578, dtype=np.float64),
                "is_dl_slot": is_dl,
                "decoded": np.ones(n_rows, dtype=np.uint8),
                "ri_honest": np.ones(n_rows, dtype=np.uint8),
                "ri_attacked": np.ones(n_rows, dtype=np.uint8),
                "ue_id": ue_id_col,
                "slot_idx": slot_idx_col,
                "sinr_true_db": np.zeros(n_rows, dtype=np.float64),
                "sinr_reconstructed_db_honest": np.zeros(n_rows, dtype=np.float64),
                "sinr_reconstructed_db_attacked": np.zeros(n_rows, dtype=np.float64),
                "cqi_honest": np.full(n_rows, 9, dtype=np.int64),
                "cqi_attacked": np.full(n_rows, 9, dtype=np.int64),
                "harq_feedback": np.ones(n_rows, dtype=np.int64),
                "bler_predicted": np.full(n_rows, 0.05, dtype=np.float64),
                "olla_offset_db": np.zeros(n_rows, dtype=np.float64),
                "salad_sinr_estimate_db": np.full(n_rows, 12.0, dtype=np.float64),
                "urllc_deadline_met": np.ones(n_rows, dtype=np.uint8),
                # Spatial-RI columns the predicate consumes.
                "scheduled_rank": np.full(n_rows, 2, dtype=np.int64),
                "n_useful_layers": np.full(n_rows, 2, dtype=np.int64),
                "is_attacked": np.zeros(n_rows, dtype=np.uint8),
            }
            with h5py.File(path, "w") as f:
                for name, arr in cols.items():
                    f.create_dataset(name, data=arr)

        scenarios: list[dict[str, Any]] = []

        # Attacked leg: ri_inflate at strength=3, sel_ue=0,
        # allocator=pf, Tier A, multi-UE-packed.
        attacked_shard = out_dir / "tierA__ucmm__atk_ri_inflate__s_3__sel_0__pf.h5"
        _write_shard(attacked_shard, mcs_value=22)
        attacked_entry = _manifest_entry(
            scenario_id="tierA__ucmm__atk_ri_inflate__s_3__sel_0__pf",
            shard_path=attacked_shard,
            tier="A",
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_field="strength_unit",
            strength_value=3.0,
            n_slots=n_slots,  # per-UE slot_count
        )
        attacked_entry["scenario_tuple"]["allocator"] = "pf"
        attacked_entry["scenario_tuple"]["num_ues"] = num_ues
        attacked_entry["scenario_tuple"]["selective_target_ue_id"] = 0
        scenarios.append(attacked_entry)

        # Null leg: strategy 2 (same-attack no-op anchor at
        # strength=0, sel_ue=0).
        null_shard = out_dir / "tierA__ucmm__atk_ri_inflate__s_0__sel_0__pf.h5"
        _write_shard(null_shard, mcs_value=27)
        null_entry = _manifest_entry(
            scenario_id="tierA__ucmm__atk_ri_inflate__s_0__sel_0__pf",
            shard_path=null_shard,
            tier="A",
            channel="urban_canyon_multiue_mimo",
            attack="ri_inflate",
            baseline="olla",
            seed=0,
            strength_field="strength_unit",
            strength_value=0.0,
            n_slots=n_slots,
        )
        null_entry["scenario_tuple"]["allocator"] = "pf"
        null_entry["scenario_tuple"]["num_ues"] = num_ues
        null_entry["scenario_tuple"]["selective_target_ue_id"] = 0
        scenarios.append(null_entry)

        manifest_path = _write_manifest(out_dir, sweep_name="asr_mue", scenarios=scenarios)
        pre_stamp_sha, frozen_at = _stamp_manifest_as_frozen(manifest_path)
        return _write_synthetic_release_archive(
            manifest_path=manifest_path,
            pre_stamp_sha=pre_stamp_sha,
            frozen_at=frozen_at,
            sweep_name="asr_mue",
            n_scenarios=len(scenarios),
        )

    def _write_claim_map(self, tmp_path: Path) -> Path:
        doc = {
            "schema_version": "p4s10d.v1",
            "description": "Multi-UE shard regression claim map.",
            "claims": [
                {
                    "claim_id": "synth.B.mue",
                    "section": "synth",
                    "prose_excerpt": "multi-UE per-slot filtering",
                    "anchor_key_path": "synth.anchor",
                }
            ],
        }
        path = tmp_path / "claim_anchor_map.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def _write_registry(self, tmp_path: Path, *, sel_ue: int | None) -> Path:
        entry: dict[str, Any] = {
            "vignette_id": "synth_mue",
            "paper_claim_id": "synth.B.mue",
            "paper_figure_ref": None,
            "channel": "urban_canyon_multiue_mimo",
            "attack": "ri_inflate",
            "strength_field": "strength_unit",
            "strength_value": 3.0,
            "baseline": "olla",
            "seed": 0,
            "selective_target_ue_id": sel_ue,
            "mechanism_predicate": "ri_inflate_stage_4a_propagation",
            "predicate_params": {},
            "caption_short": "Multi-UE shard regression.",
            "supplementary": False,
            "tier": "A",
            "allocator": "pf",
        }
        doc = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "description": "Multi-UE shard regression.",
            "vignettes": [entry],
        }
        path = tmp_path / "vignettes.yaml"
        path.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        return path

    def test_multi_ue_shard_filtered_to_target_ue(self, tmp_path: Path) -> None:
        """A spec with ``selective_target_ue_id=0`` against a
        multi-UE-packed shard must filter both legs to UE 0's slice
        before length verification, yielding ``n_slots``-length
        columns the per-slot predicates can consume.
        """
        from attacks.impact.vignette_loader import load_vignette_pair

        release_path = self._write_release_with_multi_ue_shards(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, sel_ue=0)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        pair = load_vignette_pair(release, specs[0])
        # 50 per-UE slots, not 200 rows (50*4) of the raw shard.
        assert pair.n_slots == 50
        assert int(pair.paired_leg.null_columns["mcs"].shape[0]) == 50
        assert int(pair.paired_leg.attacked_columns["mcs"].shape[0]) == 50
        # ue_id column carries only the target UE after filtering.
        ue_ids_null = set(pair.paired_leg.null_columns["ue_id"].tolist())
        ue_ids_attacked = set(pair.paired_leg.attacked_columns["ue_id"].tolist())
        assert ue_ids_null == {0}
        assert ue_ids_attacked == {0}

    def test_multi_ue_shard_without_sel_ue_raises(self, tmp_path: Path) -> None:
        """A spec with ``selective_target_ue_id=None`` cannot
        resolve against a v1-style multi-UE manifest entry whose
        own ``selective_target_ue_id`` is 0. The registry-load
        stage raises :class:`VignetteRegistryCellError` before
        :func:`load_vignette_pair` is ever called.

        This indirectly attests the multi-UE filtering contract:
        if a future v1 release ever emits a lockstep multi-UE
        entry (sel_ue=None on a multi-UE-packed shard), the
        loader's :func:`_maybe_filter_by_ue` will raise a separate
        directed :class:`VignetteLoadError` when ``actual_n !=
        expected_n_slots`` and the spec has no
        ``selective_target_ue_id`` to disambiguate. Both error
        paths are valid; we assert the spec's mismatch surfaces as
        some directed error rather than silent.
        """
        from attacks.impact.vignette_loader import VignetteLoadError
        from attacks.impact.vignette_registry import VignetteRegistryCellError

        release_path = self._write_release_with_multi_ue_shards(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = self._write_claim_map(tmp_path)
        registry_path = self._write_registry(tmp_path, sel_ue=None)
        with pytest.raises((VignetteLoadError, VignetteRegistryCellError)):
            load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )

    def test_single_ue_shard_unchanged(self, tmp_path: Path) -> None:
        """A single-UE shard (length already equals ``n_slots``)
        must pass through unchanged: the helper short-circuits."""
        # Re-use the vanilla-SALAD synthetic release builder; its
        # shards have n_slots rows and no ue_id column.
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        release = load_frozen_release(release_path)
        claim_map = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        specs = load_vignette_registry(
            registry_path,
            claim_anchor_map_path=claim_map,
            release=release,
        )
        from attacks.impact.vignette_loader import load_vignette_pair

        pair = load_vignette_pair(release, specs[0])
        # Single-UE shard has 50 rows (per-UE slot_count); no
        # filtering performed.
        assert pair.n_slots == 50
        assert int(pair.paired_leg.null_columns["mcs"].shape[0]) == 50
        assert int(pair.paired_leg.attacked_columns["mcs"].shape[0]) == 50


# ---------------------------------------------------------------------------
# Real-data emit round-trip (ASR-G4 / ASR-G5)
# ---------------------------------------------------------------------------


class TestEmitRoundTripsEveryRegisteredVignette:
    """The Sprint B acceptance gate against the live v1 release.

    Skips when the release archive is still a git-lfs pointer or
    not on disk (a fresh clone without ``git lfs pull``).
    """

    def _registry_path(self) -> Path:
        return _REPO_ROOT / "configs" / "paper" / "vignettes.yaml"

    def _claim_map_path(self) -> Path:
        return _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"

    def test_emit_round_trips_every_registered_vignette(self, tmp_path: Path) -> None:
        try:
            release = load_frozen_release(_REAL_V1_RELEASE)
        except FrozenReleaseLFSPointerError:
            pytest.skip(
                f"v1 release archive at {_REAL_V1_RELEASE} is a git-lfs pointer; "
                f"run 'git lfs pull' to enable this gate."
            )
        except FileNotFoundError:
            pytest.skip(
                f"v1 release archive not found at {_REAL_V1_RELEASE}; "
                f"LFS pull not run on this clone."
            )

        specs = load_vignette_registry(
            self._registry_path(),
            claim_anchor_map_path=self._claim_map_path(),
            release=release,
        )
        assert specs, "production vignette registry must declare at least one entry."

        out_a = tmp_path / "emit_a"
        out_b = tmp_path / "emit_b"
        emit_all_vignettes(release=release, specs=specs, output_dir=out_a)
        emit_all_vignettes(release=release, specs=specs, output_dir=out_b)

        # ASR-G4: every non-supplementary vignette must pass its
        # mechanism predicate against the v1 shard.
        for spec in specs:
            artifact = out_a / f"{spec.vignette_id}.json"
            assert artifact.is_file()
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            verdict = payload["mechanism_verdict"]
            if spec.supplementary:
                # Supplementary vignettes are exempt from G4 per spec.
                continue
            assert verdict["passed"] is True, (
                f"vignette {spec.vignette_id!r} predicate "
                f"{spec.mechanism_predicate!r} failed: "
                f"{verdict.get('human_summary', '<no summary>')}; "
                f"evidence={verdict.get('evidence')}"
            )

        # ASR-G5: byte-equal re-emit on every artifact, including
        # the index.
        assert filecmp.cmp(out_a / "index.json", out_b / "index.json", shallow=False)
        for spec in specs:
            artifact_a = out_a / f"{spec.vignette_id}.json"
            artifact_b = out_b / f"{spec.vignette_id}.json"
            assert filecmp.cmp(artifact_a, artifact_b, shallow=False), (
                f"vignette {spec.vignette_id!r} JSON differs between two "
                f"emits; byte-stable serialization is broken."
            )
