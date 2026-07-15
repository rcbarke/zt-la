"""Unit tests for the Sprint 5.3 Wheatley-CSI feature loaders.

Covers :mod:`dataset.wheatley_csi.loaders`:

* the vignette-preview path (``load_columns_from_vignette`` /
  ``load_sample_from_vignette``): reads the schema-1.4 ``verifier_features``
  block, injects the scalar ``is_attacked`` / ``attack_label_id`` the
  preview lacks, and produces a torch-free :class:`ScenarioSample`;
* :func:`build_bundle`: stacking, label plumbing, per-scenario index
  bookkeeping (group-aware bootstrap), positive-rate/class-balance,
  window/feature-width agreement guards, and oracle-mediation propagation;
* LFS-pointer and error surfaces.

Why no torch / LFS archive
--------------------------
Bundle assembly is numpy-only (``torch`` is imported lazily inside
:meth:`FeatureBundle.torch_dataset`), and the vignette path needs no
h5py, so these tests build in-memory preview mappings and run on a plain
host. The one torch-touching test (:func:`torch_dataset`) is skipped when
torch is absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dataset.wheatley_csi.loaders import (
    FeatureBundle,
    LoaderError,
    build_bundle,
    features_for_columns,
    load_columns_from_vignette,
    load_sample_from_vignette,
)

from verifier.features import FEATURE_NAMES, RUE_FEATURE_NAMES

# ---------------------------------------------------------------------------
# Synthetic verifier_features preview block
# ---------------------------------------------------------------------------


def _preview_block(*, attacked: bool, n: int = 40, seed: int = 0) -> dict[str, Any]:
    """A schema-1.4 ``verifier_features`` preview block (paper Eq. 4).

    Mirrors ``attacks.impact.vignette_emit._VERIFIER_FEATURE_COLUMNS``: the
    attacked-leg columns, no label column, per-layer SINR as a
    comma-separated string.
    """
    rng = np.random.default_rng(seed)
    bias = 6.0 if attacked else 0.0
    return {
        "feature_source_section": "IV",
        "feature_source_eq": "4",
        "sinr_true_db": rng.normal(10, 2, n).tolist(),
        "sinr_reconstructed_db_attacked": (rng.normal(10, 2, n) + bias).tolist(),
        "cqi_attacked": rng.integers(3, 13, n).tolist(),
        "ri_attacked": rng.integers(1, 3, n).tolist(),
        "pmi_attacked": rng.integers(0, 4, n).tolist(),
        "scheduled_rank": rng.integers(1, 3, n).tolist(),
        "n_useful_layers": rng.integers(1, 3, n).tolist(),
        "precoder_mismatch_db": rng.uniform(0, 3, n).tolist(),
        "per_layer_sinr_db_str": ["10.0,9.0"] * n,
        "harq_feedback": rng.integers(0, 2, n).tolist(),
        "bler_predicted": rng.uniform(0, 0.2, n).tolist(),
        "olla_offset_db": np.cumsum(rng.normal(0, 0.3, n)).tolist(),
        "salad_sinr_estimate_db": rng.normal(10, 1, n).tolist(),
    }


def _preview_record(*, attacked: bool, n: int = 40, seed: int = 0) -> dict[str, Any]:
    """A full vignette record wrapping the preview block."""
    return {
        "vignette_id": f"vig_s{seed}",
        "verifier_features": _preview_block(attacked=attacked, n=n, seed=seed),
    }


# ---------------------------------------------------------------------------
# Column readers
# ---------------------------------------------------------------------------


def test_load_columns_from_vignette_prefers_verifier_features_block() -> None:
    rec = _preview_record(attacked=True, n=20, seed=0)
    cols = load_columns_from_vignette(rec)
    assert "cqi_attacked" in cols
    assert cols["cqi_attacked"].shape == (20,)
    # The scalar cross-reference strings are not list columns; dropped.
    assert "feature_source_eq" not in cols


def test_load_columns_from_vignette_reads_from_disk(tmp_path: Path) -> None:
    rec = _preview_record(attacked=False, n=15, seed=1)
    path = tmp_path / "null_vig.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    cols = load_columns_from_vignette(path)
    assert cols["sinr_true_db"].shape == (15,)


def test_load_columns_from_vignette_rejects_lfs_pointer(tmp_path: Path) -> None:
    path = tmp_path / "pointer.json"
    path.write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 123\n",
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="LFS pointer"):
        load_columns_from_vignette(path)


def test_load_columns_from_vignette_empty_block_raises() -> None:
    with pytest.raises(LoaderError, match="no per-slot columns"):
        load_columns_from_vignette({"verifier_features": {"feature_source_eq": "4"}})


# ---------------------------------------------------------------------------
# features_for_columns / label injection
# ---------------------------------------------------------------------------


def test_features_for_columns_injects_scalar_labels() -> None:
    cols = load_columns_from_vignette(_preview_record(attacked=True, n=30, seed=0))
    fv = features_for_columns(cols, is_attacked=1, attack_label_id=1)
    assert fv.labels.shape == (30,)
    assert int(fv.labels.sum()) == 30  # all-attacked leg
    assert tuple(fv.names) == FEATURE_NAMES
    # The preview carries no RUE-input columns, so the two RUE features
    # degrade to 0.0 and are recorded.
    assert set(RUE_FEATURE_NAMES) <= set(fv.degraded_features)


def test_features_for_columns_rejects_length_mismatched_label() -> None:
    cols = load_columns_from_vignette(_preview_record(attacked=False, n=10, seed=0))
    with pytest.raises(LoaderError, match="is_attacked has length"):
        features_for_columns(cols, is_attacked=np.zeros(9, dtype=np.int64))


# ---------------------------------------------------------------------------
# ScenarioSample
# ---------------------------------------------------------------------------


def test_load_sample_from_vignette_sets_provenance() -> None:
    s = load_sample_from_vignette(
        _preview_record(attacked=True, n=25, seed=0),
        scenario_id="over_report_olla_awgn_9db_s0",
        attack="over_report",
        is_attacked=1,
        attack_label_id=1,
    )
    assert s.source == "vignette"
    assert s.attack == "over_report"
    assert s.n_slots == 25
    assert s.oracle_mediated is True  # channel_ref stream always present


# ---------------------------------------------------------------------------
# build_bundle
# ---------------------------------------------------------------------------


def _mixed_samples(n_null: int = 3, n_att: int = 3, n: int = 30):
    null_samples = [
        load_sample_from_vignette(
            _preview_record(attacked=False, n=n, seed=k),
            scenario_id=f"null_s{k}",
            attack="null",
            is_attacked=0,
            attack_label_id=0,
        )
        for k in range(n_null)
    ]
    att_samples = [
        load_sample_from_vignette(
            _preview_record(attacked=True, n=n, seed=100 + k),
            scenario_id=f"over_s{k}",
            attack="over_report",
            is_attacked=1,
            attack_label_id=1,
        )
        for k in range(n_att)
    ]
    return [*null_samples, *att_samples]


def test_build_bundle_stacks_and_labels() -> None:
    samples = _mixed_samples(n_null=3, n_att=3, n=30)
    b = build_bundle(samples)
    assert isinstance(b, FeatureBundle)
    assert b.x.shape == (6 * 30, len(FEATURE_NAMES))
    assert b.y.shape == (6 * 30,)
    assert int(b.y.sum()) == 3 * 30  # 3 attacked scenarios, all-attacked legs
    assert b.n_scenarios == 6
    assert b.feature_names == FEATURE_NAMES


def test_build_bundle_scenario_index_bookkeeping() -> None:
    samples = _mixed_samples(n_null=2, n_att=2, n=20)
    b = build_bundle(samples)
    # Each scenario owns a contiguous block of rows indexed by its position.
    assert b.scenario_index.min() == 0
    assert b.scenario_index.max() == 3
    for i in range(4):
        assert int((b.scenario_index == i).sum()) == 20


def test_build_bundle_positive_rate() -> None:
    b = build_bundle(_mixed_samples(n_null=3, n_att=1, n=10))
    # 1 attacked of 4 scenarios, all-attacked legs -> 10/40 slots positive.
    assert b.positive_rate == pytest.approx(0.25)


def test_build_bundle_any_oracle_mediated() -> None:
    b = build_bundle(_mixed_samples())
    assert b.any_oracle_mediated is True


def test_build_bundle_provenance_is_json_friendly() -> None:
    b = build_bundle(_mixed_samples())
    prov = b.provenance()
    # Must round-trip through sort_keys=True JSON (byte-stable provenance).
    json.dumps(prov, sort_keys=True)
    assert prov["n_scenarios"] == 6
    assert prov["n_features"] == len(FEATURE_NAMES)


def test_build_bundle_empty_raises() -> None:
    with pytest.raises(LoaderError, match="no samples"):
        build_bundle([])


def test_build_bundle_window_disagreement_raises() -> None:
    s10 = load_sample_from_vignette(
        _preview_record(attacked=True, n=20, seed=0),
        scenario_id="a",
        attack="over_report",
        is_attacked=1,
        window=10,
    )
    s5 = load_sample_from_vignette(
        _preview_record(attacked=False, n=20, seed=1),
        scenario_id="b",
        attack="null",
        is_attacked=0,
        window=5,
    )
    with pytest.raises(LoaderError, match="causal window"):
        build_bundle([s10, s5])


def test_build_bundle_explicit_window_guard() -> None:
    samples = _mixed_samples(n_null=1, n_att=1, n=10)  # window 10 by default
    with pytest.raises(LoaderError, match="expected window 7"):
        build_bundle(samples, window=7)


def test_torch_dataset_materializes_when_torch_present() -> None:
    torch = pytest.importorskip("torch")
    b = build_bundle(_mixed_samples(n_null=1, n_att=1, n=8))
    ds = b.torch_dataset()
    x0, y0 = ds[0]
    assert x0.shape[0] == len(FEATURE_NAMES)
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.float32


# ---------------------------------------------------------------------------
# Sprint R1.4 -- HARQ/BLER history-window threading (item 5b)
# ---------------------------------------------------------------------------

from verifier.features import (  # noqa: E402  (sprint-scoped import block)
    HARQ_HISTORY_WINDOWS,
    feature_names_for,
)


def _history_samples(history: int, *, n: int = 20) -> list[Any]:
    return [
        load_sample_from_vignette(
            _preview_record(attacked=bool(k % 2), n=n, seed=k),
            scenario_id=f"hist_s{k}",
            attack="over_report" if k % 2 else "null",
            is_attacked=k % 2,
            attack_label_id=k % 2,
            harq_history=history,
        )
        for k in range(4)
    ]


@pytest.mark.parametrize("history", HARQ_HISTORY_WINDOWS)
def test_bundle_carries_history_contract(history: int) -> None:
    """Threading gate: loaders build and stack the variant contract."""
    samples = _history_samples(history)
    b = build_bundle(samples, harq_history=history)
    expected = feature_names_for(history)
    assert b.feature_names == expected
    assert b.x.shape == (4 * 20, len(expected))
    assert b.harq_history == history
    prov = b.provenance()
    json.dumps(prov, sort_keys=True)
    assert prov["harq_history"] == history
    assert prov["n_features"] == len(expected)


def test_bundle_contract_mismatch_fails_loud() -> None:
    """A frozen-set bundle rejects history samples, and vice versa."""
    frozen = _mixed_samples(n_null=1, n_att=1, n=10)
    history = _history_samples(10, n=10)
    with pytest.raises(LoaderError, match="harq_history"):
        build_bundle(history)  # default expects the frozen contract
    with pytest.raises(LoaderError, match="harq_history"):
        build_bundle(frozen, harq_history=10)
    with pytest.raises(LoaderError, match="harq_history"):
        build_bundle([*frozen, *history], harq_history=10)


def test_features_for_columns_threads_history() -> None:
    cols = load_columns_from_vignette(_preview_record(attacked=False, n=15, seed=2))
    fv = features_for_columns(cols, harq_history=5, is_attacked=0, attack_label_id=0)
    assert fv.harq_history == 5
    assert fv.names == feature_names_for(5)


def test_default_bundle_provenance_history_none() -> None:
    b = build_bundle(_mixed_samples(n_null=1, n_att=1, n=10))
    assert b.harq_history is None
    assert b.provenance()["harq_history"] is None
    assert b.feature_names == FEATURE_NAMES
