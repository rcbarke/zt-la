"""Unit tests for the Sprint 5.2 feature-ablation registry.

Covers :mod:`verifier.ablations` -- the torch-free grid the manuscript
Sec. VI promises: canonical names + alias resolution, the disjoint/covering
stream partition invariant, per-expert and per-feature masks, the
"non-selected inputs zeroed" operation, and the oracle-provenance flag that
Phase 6 (RQ2-G4) stamps onto each cell.

Why no torch requirement
------------------------
The ablation grid is pure numpy over the feature contract, so these tests
run on a CPU-only host without the heavy torch/Sionna stack and without the
LFS archive (mirroring ``test_verifier_features.py``).
"""

from __future__ import annotations

import numpy as np
import pytest

from verifier import (
    ABLATION_NAMES,
    FEATURE_ABLATIONS,
    FEATURE_NAMES,
    FEATURE_STREAMS,
    ORACLE_MEDIATED_STREAMS,
    STREAM_ORDER,
    ablation_provenance,
    active_streams,
    apply_feature_mask,
    feature_mask,
    is_oracle_mediated,
    resolve_ablation,
    stream_active_mask,
)

# The five single-stream ablations, each pinned to the stream it activates.
_SINGLE_STREAM = {
    "reported_only": "reported",
    "harq_only": "harq_bler",
    "srs_dmrs_only": "channel_ref",
    "four_stage_spatial_only": "four_stage_spatial",
    "olla_salad_state_only": "controller_state",
}


# ---------------------------------------------------------------------------
# Registry structure
# ---------------------------------------------------------------------------


def test_stream_order_matches_feature_streams() -> None:
    assert tuple(FEATURE_STREAMS.keys()) == STREAM_ORDER
    assert len(STREAM_ORDER) == 5


def test_registry_has_six_canonical_cells() -> None:
    # Five single-stream + full_fusion (manuscript Sec. VI six-cell grid).
    assert set(FEATURE_ABLATIONS) == set(_SINGLE_STREAM) | {"full_fusion"}
    assert set(ABLATION_NAMES) == set(FEATURE_ABLATIONS)
    assert len(ABLATION_NAMES) == 6


def test_streams_partition_feature_names() -> None:
    covered = [f for s in STREAM_ORDER for f in FEATURE_STREAMS[s]]
    assert sorted(covered) == sorted(FEATURE_NAMES)  # covering
    assert len(covered) == len(set(covered))  # disjoint


def test_full_fusion_activates_every_stream() -> None:
    assert set(active_streams("full_fusion")) == set(STREAM_ORDER)
    assert active_streams("full_fusion") == STREAM_ORDER  # ordered


@pytest.mark.parametrize(("ablation", "stream"), sorted(_SINGLE_STREAM.items()))
def test_single_stream_ablations(ablation: str, stream: str) -> None:
    assert active_streams(ablation) == (stream,)


# ---------------------------------------------------------------------------
# Alias resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("fused", "full_fusion"),
        ("all", "full_fusion"),
        ("channel_ref_only", "srs_dmrs_only"),
        ("channel_reference_only", "srs_dmrs_only"),
        ("controller_state_only", "olla_salad_state_only"),
        ("reported_feedback_only", "reported_only"),
        ("harq_bler_only", "harq_only"),
    ],
)
def test_alias_resolution(alias: str, canonical: str) -> None:
    assert resolve_ablation(alias) == canonical
    # An alias resolves to the same active streams as its canonical name.
    assert active_streams(alias) == active_streams(canonical)


def test_canonical_names_resolve_to_themselves() -> None:
    for name in FEATURE_ABLATIONS:
        assert resolve_ablation(name) == name


def test_unknown_ablation_raises() -> None:
    with pytest.raises(KeyError, match="unknown ablation"):
        resolve_ablation("does_not_exist")


# ---------------------------------------------------------------------------
# Per-expert (stream) mask
# ---------------------------------------------------------------------------


def test_stream_active_mask_shape_and_dtype() -> None:
    mask = stream_active_mask("full_fusion")
    assert mask.shape == (len(STREAM_ORDER),)
    assert mask.dtype == bool
    assert mask.all()


@pytest.mark.parametrize(("ablation", "stream"), sorted(_SINGLE_STREAM.items()))
def test_stream_active_mask_selects_one_expert(ablation: str, stream: str) -> None:
    mask = stream_active_mask(ablation)
    assert mask.sum() == 1
    assert mask[STREAM_ORDER.index(stream)]


# ---------------------------------------------------------------------------
# Per-feature mask + zeroing
# ---------------------------------------------------------------------------


def test_feature_mask_full_fusion_keeps_all() -> None:
    mask = feature_mask("full_fusion")
    assert mask.shape == (len(FEATURE_NAMES),)
    assert mask.all()


@pytest.mark.parametrize(("ablation", "stream"), sorted(_SINGLE_STREAM.items()))
def test_feature_mask_keeps_exactly_its_stream(ablation: str, stream: str) -> None:
    mask = feature_mask(ablation)
    kept = {FEATURE_NAMES[j] for j in range(len(FEATURE_NAMES)) if mask[j]}
    assert kept == set(FEATURE_STREAMS[stream])
    assert int(mask.sum()) == len(FEATURE_STREAMS[stream])


def test_apply_feature_mask_zeros_non_selected_columns() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((7, len(FEATURE_NAMES))) + 1.0  # nonzero everywhere
    masked = apply_feature_mask(matrix, "harq_only")
    keep = feature_mask("harq_only")
    # Selected columns preserved bit-for-bit; the rest zeroed.
    np.testing.assert_array_equal(masked[:, keep], matrix[:, keep])
    assert np.all(masked[:, ~keep] == 0.0)


def test_apply_feature_mask_does_not_mutate_input() -> None:
    matrix = np.ones((3, len(FEATURE_NAMES)))
    original = matrix.copy()
    _ = apply_feature_mask(matrix, "reported_only", copy=True)
    np.testing.assert_array_equal(matrix, original)


def test_apply_feature_mask_wrong_width_raises() -> None:
    bad = np.ones((4, len(FEATURE_NAMES) + 1))
    with pytest.raises(ValueError, match="expected"):
        apply_feature_mask(bad, "full_fusion")


def test_apply_feature_mask_full_fusion_is_identity() -> None:
    rng = np.random.default_rng(1)
    matrix = rng.standard_normal((5, len(FEATURE_NAMES)))
    np.testing.assert_array_equal(apply_feature_mask(matrix, "full_fusion"), matrix)


# ---------------------------------------------------------------------------
# Oracle provenance (RQ2-G4)
# ---------------------------------------------------------------------------


def test_oracle_mediated_flag() -> None:
    # Oracle-mediated iff an active stream is in ORACLE_MEDIATED_STREAMS.
    assert is_oracle_mediated("srs_dmrs_only") is True  # channel_ref
    assert is_oracle_mediated("four_stage_spatial_only") is True
    assert is_oracle_mediated("full_fusion") is True
    # Non-oracle detection baselines (Foresight's cuSense diff targets).
    assert is_oracle_mediated("reported_only") is False
    assert is_oracle_mediated("harq_only") is False
    assert is_oracle_mediated("olla_salad_state_only") is False


def test_oracle_streams_are_the_expected_two() -> None:
    assert set(ORACLE_MEDIATED_STREAMS) == {"channel_ref", "four_stage_spatial"}


# ---------------------------------------------------------------------------
# Provenance block
# ---------------------------------------------------------------------------


def test_ablation_provenance_is_json_friendly_and_consistent() -> None:
    prov = ablation_provenance("fused")  # alias in -> canonical out
    assert prov["ablation"] == "full_fusion"
    assert prov["requested_name"] == "fused"
    assert prov["oracle_mediated"] is True
    assert prov["n_active_streams"] == 5
    assert prov["n_active_features"] == len(FEATURE_NAMES)
    # Active features are exactly the union of active streams' features.
    expected = [f for s in active_streams("full_fusion") for f in FEATURE_STREAMS[s]]
    assert prov["active_features"] == expected
    # Plain JSON types only (sort_keys-dumpable).
    for value in prov.values():
        assert isinstance(value, (str | bool | int | list))


@pytest.mark.parametrize("ablation", sorted(FEATURE_ABLATIONS))
def test_provenance_feature_count_matches_mask(ablation: str) -> None:
    prov = ablation_provenance(ablation)
    assert prov["n_active_features"] == int(feature_mask(ablation).sum())
