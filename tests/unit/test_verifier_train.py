"""Unit tests for the Sprint 5.3 verifier training driver.

Covers :mod:`verifier.train`:

* the YAML-tunable config surface -- ``extends:`` chain resolution, deep
  merge precedence, unknown-section rejection, and the shipped
  ``configs/verifier/*.yaml`` ablation cells (the "hyperparameter tuning is
  YAML, not code" contract);
* ``compute_pos_weight`` class balancing;
* ``train_verifier`` end-to-end on a synthetic vignette-preview bundle:
  deterministic (byte-identical provenance at fixed seed), per-ablation
  oracle-mediation flag, early stopping, and the checkpoint/provenance
  writes.

Why a synthetic bundle
----------------------
The trainer takes its train/val bundles by dependency injection, so these
tests build a tiny in-memory :class:`FeatureBundle` from synthetic
vignette-preview records -- no LFS archive, no HDF5. torch is required
(the trainer needs it) and the whole module is skipped without it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dataset.wheatley_csi.loaders import (
    build_bundle,
    load_sample_from_vignette,
)

from verifier.train import (
    TrainConfigError,
    compute_pos_weight,
    load_experiment_config,
    merge_configs,
    train_verifier,
)

# verifier.train imports verifier.models (torch-backed) at module load, so
# the skip guard must run BEFORE that import or a torch-free host errors at
# collection instead of skipping cleanly.
pytest.importorskip("torch")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "configs" / "verifier"


# ---------------------------------------------------------------------------
# Synthetic bundle
# ---------------------------------------------------------------------------


def _preview_block(*, attacked: bool, n: int = 40, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bias = 6.0 if attacked else 0.0
    return {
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


def _bundle(n_null: int = 4, n_att: int = 4, n: int = 40):
    null_samples = [
        load_sample_from_vignette(
            {"verifier_features": _preview_block(attacked=False, n=n, seed=k)},
            scenario_id=f"null_s{k}",
            attack="null",
            is_attacked=0,
            attack_label_id=0,
        )
        for k in range(n_null)
    ]
    att_samples = [
        load_sample_from_vignette(
            {"verifier_features": _preview_block(attacked=True, n=n, seed=100 + k)},
            scenario_id=f"over_s{k}",
            attack="over_report",
            is_attacked=1,
            attack_label_id=1,
        )
        for k in range(n_att)
    ]
    return build_bundle([*null_samples, *att_samples])


def _fast_cfg(name: str):
    """Load a shipped ablation config, shrunk to a fast smoke run."""
    from dataclasses import replace

    cfg = load_experiment_config(_CONFIG_DIR / f"{name}.yaml")
    fast_train = replace(cfg.train, epochs=12, batch_size=64, early_stopping_patience=None)
    raw = dict(cfg.raw)
    raw["train"] = {**raw.get("train", {}), "epochs": 12, "batch_size": 64}
    return replace(cfg, train=fast_train, raw=raw)


# ---------------------------------------------------------------------------
# Config surface
# ---------------------------------------------------------------------------


def test_merge_configs_deep_merges_and_override_wins() -> None:
    base = {"model": {"expert_hidden": 16, "seed": 0}, "train": {"lr": 1e-3}}
    over = {"model": {"expert_hidden": 32}, "name": "x"}
    merged = merge_configs(base, over)
    assert merged["model"]["expert_hidden"] == 32  # override wins
    assert merged["model"]["seed"] == 0  # base preserved
    assert merged["train"]["lr"] == 1e-3
    assert merged["name"] == "x"


@pytest.mark.parametrize(
    "name",
    [
        "reported_only",
        "harq_only",
        "srs_dmrs_only",
        "four_stage_spatial_only",
        "olla_salad_state_only",
        "full_fusion",
    ],
)
def test_shipped_ablation_configs_load(name: str) -> None:
    cfg = load_experiment_config(_CONFIG_DIR / f"{name}.yaml")
    assert cfg.resolved_ablation() == name
    # extends: _base.yaml supplies the shared hyperparameters.
    assert cfg.train.epochs >= 1
    assert cfg.split.window >= 1
    assert cfg.model.expert_hidden >= 1


def test_ablation_configs_have_distinct_hashes() -> None:
    names = [
        "reported_only",
        "harq_only",
        "srs_dmrs_only",
        "four_stage_spatial_only",
        "olla_salad_state_only",
        "full_fusion",
    ]
    hashes = {load_experiment_config(_CONFIG_DIR / f"{n}.yaml").config_hash() for n in names}
    assert len(hashes) == len(names)


def test_load_experiment_config_rejects_unknown_section(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text(
        "ablation: full_fusion\nnonsense_section: {a: 1}\n", encoding="utf-8"
    )
    with pytest.raises(TrainConfigError, match="unknown config section"):
        load_experiment_config(tmp_path / "bad.yaml")


def test_load_experiment_config_requires_ablation(tmp_path: Path) -> None:
    (tmp_path / "noabl.yaml").write_text("name: x\n", encoding="utf-8")
    with pytest.raises(TrainConfigError, match="ablation"):
        load_experiment_config(tmp_path / "noabl.yaml")


def test_load_experiment_config_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "ablation: full_fusion\nmodel: {expert_hidden: 8}\ntrain: {epochs: 3}\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nname: child\ntrain: {epochs: 9}\n", encoding="utf-8"
    )
    cfg = load_experiment_config(tmp_path / "child.yaml")
    assert cfg.model.expert_hidden == 8  # inherited
    assert cfg.train.epochs == 9  # overridden


# ---------------------------------------------------------------------------
# Class balance
# ---------------------------------------------------------------------------


def test_compute_pos_weight() -> None:
    y = np.array([0, 0, 0, 1])  # 3 neg, 1 pos
    assert compute_pos_weight(y) == pytest.approx(3.0)


def test_compute_pos_weight_degenerate_returns_one() -> None:
    assert compute_pos_weight(np.zeros(10, dtype=np.int64)) == 1.0
    assert compute_pos_weight(np.ones(10, dtype=np.int64)) == 1.0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def test_train_verifier_runs_and_learns() -> None:
    b = _bundle()
    cfg = _fast_cfg("full_fusion")
    res = train_verifier(cfg, train_bundle=b, val_bundle=b, save=False)
    assert res.ablation == "full_fusion"
    assert res.oracle_mediated is True
    assert len(res.history) == 12
    # The bias-separable synthetic task should be learnable: the
    # early-stopping-selected best val PR-AUC clears a clear-signal bar
    # well above the 0.5 positive-rate chance line.
    assert res.best_metric > 0.8


def test_train_verifier_provenance_is_byte_stable() -> None:
    b = _bundle()
    cfg = _fast_cfg("full_fusion")
    r1 = train_verifier(cfg, train_bundle=b, val_bundle=b, save=False)
    r2 = train_verifier(cfg, train_bundle=b, val_bundle=b, save=False)
    s1 = json.dumps(r1.provenance, sort_keys=True, indent=2)
    s2 = json.dumps(r2.provenance, sort_keys=True, indent=2)
    assert s1 == s2, "provenance not byte-stable across identical runs"


def test_train_verifier_writes_checkpoint_and_provenance(tmp_path: Path) -> None:
    b = _bundle()
    cfg = _fast_cfg("full_fusion")
    res = train_verifier(
        cfg,
        train_bundle=b,
        val_bundle=b,
        output_dir=tmp_path,
        dataset_short_sha="57942482e4f4",
        save=True,
    )
    assert res.checkpoint_path is not None and res.checkpoint_path.is_file()
    assert res.provenance_path is not None and res.provenance_path.is_file()
    prov = json.loads(res.provenance_path.read_text(encoding="utf-8"))
    assert prov["dataset_short_sha"] == "57942482e4f4"
    assert prov["ablation"] == "full_fusion"
    assert prov["oracle_mediated"] is True


@pytest.mark.parametrize(
    ("name", "oracle"),
    [
        ("reported_only", False),
        ("harq_only", False),
        ("olla_salad_state_only", False),
        ("srs_dmrs_only", True),
        ("four_stage_spatial_only", True),
        ("full_fusion", True),
    ],
)
def test_train_verifier_oracle_flag_per_ablation(name: str, oracle: bool) -> None:
    b = _bundle()
    res = train_verifier(_fast_cfg(name), train_bundle=b, val_bundle=b, save=False)
    assert res.oracle_mediated is oracle


# ---------------------------------------------------------------------------
# Sprint R1.4 -- HARQ/BLER history-window sibling trains (item 5b)
# ---------------------------------------------------------------------------

from verifier.features import HARQ_HISTORY_WINDOWS, feature_names_for  # noqa: E402


def _history_bundle(history: int, *, n_null: int = 4, n_att: int = 4, n: int = 40):
    """Synthetic bias-separable bundle built under the history contract."""
    null_samples = [
        load_sample_from_vignette(
            {"verifier_features": _preview_block(attacked=False, n=n, seed=k)},
            scenario_id=f"null_s{k}",
            attack="null",
            is_attacked=0,
            attack_label_id=0,
            harq_history=history,
        )
        for k in range(n_null)
    ]
    att_samples = [
        load_sample_from_vignette(
            {"verifier_features": _preview_block(attacked=True, n=n, seed=100 + k)},
            scenario_id=f"over_s{k}",
            attack="over_report",
            is_attacked=1,
            attack_label_id=1,
            harq_history=history,
        )
        for k in range(n_att)
    ]
    return build_bundle([*null_samples, *att_samples], harq_history=history)


def _fast_history_cfg(history: int):
    """Load the shipped R1.4 sibling config, shrunk to a fast smoke run."""
    from dataclasses import replace

    cfg = load_experiment_config(_CONFIG_DIR / f"full_fusion_harq_hist{history}.yaml")
    fast_train = replace(cfg.train, epochs=12, batch_size=64, early_stopping_patience=None)
    raw = dict(cfg.raw)
    raw["train"] = {**raw.get("train", {}), "epochs": 12, "batch_size": 64}
    return replace(cfg, train=fast_train, raw=raw)


@pytest.mark.parametrize("history", HARQ_HISTORY_WINDOWS)
def test_history_sibling_config_loads(history: int) -> None:
    cfg = load_experiment_config(_CONFIG_DIR / f"full_fusion_harq_hist{history}.yaml")
    assert cfg.model.harq_history == history
    assert cfg.resolved_ablation() == "full_fusion"
    assert cfg.name == f"full_fusion_harq_hist{history}"
    # The frozen full_fusion config still resolves with the default contract.
    frozen = load_experiment_config(_CONFIG_DIR / "full_fusion.yaml")
    assert frozen.model.harq_history is None


def test_model_config_rejects_bad_history() -> None:
    from verifier.train import ModelConfig

    with pytest.raises(TrainConfigError, match="harq_history"):
        ModelConfig(harq_history=7)


def test_history_sibling_detector_trains() -> None:
    """R1.4 acceptance: the sibling detector trains end-to-end.

    Same trainer, same Lagrangian-free BCE objective, same ablation
    machinery -- only the HarqBlerExpert input widens. The bias-separable
    synthetic task must be learnable through the variant contract.
    """
    history = 10
    b = _history_bundle(history)
    assert b.x.shape[1] == len(feature_names_for(history))
    cfg = _fast_history_cfg(history)
    res = train_verifier(cfg, train_bundle=b, val_bundle=b, save=False)
    assert res.oracle_mediated is True  # full fusion keeps the oracle streams
    # Same clear-signal bar as the frozen full_fusion smoke test: the
    # bias-separable task must be learnable through the variant contract.
    assert res.best_metric > 0.8
    prov = res.provenance
    assert prov["config"]["model"]["harq_history"] == history
    json.dumps(prov, sort_keys=True)


def test_history_contract_mismatch_fails_loud_in_trainer() -> None:
    """Frozen bundle + sibling model config is a config error, not a
    mid-training shape crash."""
    b = _bundle()  # frozen v1 contract
    cfg = _fast_history_cfg(5)
    with pytest.raises(TrainConfigError, match="harq_history"):
        train_verifier(cfg, train_bundle=b, val_bundle=b, save=False)
