"""Sprint 8.2 -- driver-level pool resolution for Run 4.

Exercises ``scripts/05_train_ppo_zt_la.py`` internals the unit tests
cannot see: ``_resolve_pools`` wiring of ``train_pool.stratify_channels``
through :func:`ppo_zt_la.train.subsample_scenarios`, the
``(channel|attack)`` pool-composition report, and the Bug-4 eval
coverage guard (``_eval_coverage_error``).

The frozen release and split plan are stubbed (no LFS archive, no
torch): ``make_splits`` is monkeypatched on the loaded driver module so
the partition contents are fully synthetic and deterministic. The
driver module is loaded via importlib with ``sys.modules`` registration
(same pattern as ``test_resilient_la_replay.py``).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DRIVER = _REPO_ROOT / "scripts" / "05_train_ppo_zt_la.py"
_SRC = _REPO_ROOT / "src"


def _load_driver():
    spec = importlib.util.spec_from_file_location("train_ppo_driver_it", _DRIVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def driver():
    return _load_driver()


# ---------------------------------------------------------------------------
# Synthetic release + split plan
# ---------------------------------------------------------------------------

_CHANNELS = ["awgn", "cdl_a", "tdl_c", "tdl_d"]
_ATTACKS = ["null", "over_report", "oscillatory", "targeted_tail", "ri_inflate"]


def _make_release(n_per_cell: int = 6):
    scenarios = []
    idx = 0
    for channel in _CHANNELS:
        for attack in _ATTACKS:
            for _ in range(n_per_cell):
                scenarios.append(
                    {
                        "scenario_id": f"scn_{idx:05d}",
                        "scenario_tuple": {"attack": attack, "channel": channel, "seed": idx % 5},
                    }
                )
                idx += 1
    return SimpleNamespace(scenarios=scenarios)


def _stub_make_splits(release):
    ids = sorted(e["scenario_id"] for e in release.scenarios)
    n = len(ids)
    train_ids = ids[: int(n * 0.6)]
    val_ids = ids[int(n * 0.6) : int(n * 0.8)]
    test_ids = ids[int(n * 0.8) :]

    class _Plan:
        def train_val_test(self, test_fold, *, val_fold):
            return list(train_ids), list(val_ids), list(test_ids)

        def provenance(self):
            return {"kind": "blocked_kfold_stub", "folds": 5, "seed": 0}

    def make_splits(_release, *, folds, seed, block_policy):
        return _Plan()

    return make_splits


def _cfg(driver, tmp_path, *, extra_train_pool: str = "", n_eval_episodes: int | None = None):
    body = "name: pool_it\n"
    if n_eval_episodes is not None:
        body += f"early_stop:\n  n_eval_episodes: {n_eval_episodes}\n"
    body += "train_pool:\n  max_train_scenarios: 40\n  max_eval_scenarios: 20\n  sample_seed: 0\n"
    body += extra_train_pool
    path = tmp_path / "cfg.yaml"
    path.write_text(body, encoding="utf-8")
    from ppo_zt_la.train import load_ppo_config

    return load_ppo_config(path)


class TestResolvePools:
    def test_operator_only_matches_unit_subsample(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path)
        pools = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)

        from ppo_zt_la.train import subsample_scenarios

        by_id = {e["scenario_id"]: e for e in release.scenarios}
        train_ids, _, _ = _stub_make_splits(release)(
            release, folds=5, seed=0, block_policy="x"
        ).train_val_test(0, val_fold=1)
        attacks = [by_id[sid]["scenario_tuple"]["attack"] for sid in train_ids]
        want = subsample_scenarios(train_ids, attacks, max_scenarios=40, seed=0)
        assert pools["train_ids"] == want
        assert pools["split"]["stratify_channels"] is False
        assert pools["split"]["n_train_pool"] == 40
        assert pools["split"]["n_eval_pool"] == 20

    def test_channel_stratified_floors_every_cell(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path, extra_train_pool="  stratify_channels: true\n")
        pools = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        assert pools["split"]["stratify_channels"] is True

        by_id = {e["scenario_id"]: e for e in release.scenarios}
        for label in ("train", "eval"):
            ids = pools[f"{label}_ids"]
            cells = Counter(
                (
                    by_id[sid]["scenario_tuple"]["attack"],
                    by_id[sid]["scenario_tuple"]["channel"],
                )
                for sid in ids
            )
            partition = _stub_make_splits(release)(
                release, folds=5, seed=0, block_policy="x"
            ).train_val_test(0, val_fold=1)[0 if label == "train" else 1]
            present = {
                (
                    by_id[sid]["scenario_tuple"]["attack"],
                    by_id[sid]["scenario_tuple"]["channel"],
                )
                for sid in partition
            }
            assert set(cells) == present
            assert min(cells.values()) >= 1

    def test_composition_report_keys_and_totals(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path, extra_train_pool="  stratify_channels: true\n")
        pools = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        comp = pools["train_pool_composition"]
        assert sum(comp.values()) == len(pools["train_ids"])
        assert list(comp) == sorted(comp)
        assert all("|" in key for key in comp)
        channel, attack = next(iter(comp)).split("|", 1)
        assert channel in _CHANNELS
        assert attack in _ATTACKS

    def test_pools_deterministic_across_calls(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path, extra_train_pool="  stratify_channels: true\n")
        a = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        b = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        assert a["train_ids"] == b["train_ids"]
        assert a["eval_ids"] == b["eval_ids"]
        assert a["train_pool_composition"] == b["train_pool_composition"]


class TestEvalCoverageGuard:
    def test_mismatch_reports_bug4(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path, n_eval_episodes=16)
        pools = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        err = driver._eval_coverage_error(pools, cfg)
        assert err is not None
        assert "Bug 4" in err
        assert "16" in err and "20" in err

    def test_match_passes(self, driver, tmp_path, monkeypatch):
        release = _make_release()
        monkeypatch.setattr(driver, "make_splits", _stub_make_splits(release))
        cfg = _cfg(driver, tmp_path, n_eval_episodes=20)
        pools = driver._resolve_pools(release=release, vignette_dir=None, cfg=cfg)
        assert driver._eval_coverage_error(pools, cfg) is None

    def test_vignette_pools_exempt(self, driver, tmp_path):
        cfg = _cfg(driver, tmp_path, n_eval_episodes=16)
        pools = {"kind": "vignette_preview_smoke", "eval_ids": ["a", "b"]}
        assert driver._eval_coverage_error(pools, cfg) is None


class TestRun4ConfigLeaf:
    def test_run4_leaf_resolves_and_is_coherent(self):
        from ppo_zt_la.train import load_ppo_config

        cfg = load_ppo_config(_REPO_ROOT / "configs" / "ppo" / "ppo_zt_la_run4.yaml")
        assert cfg.name == "ppo_zt_la_run4"
        assert cfg.train_pool.stratify_channels is True
        assert cfg.train_pool.max_train_scenarios == 2048
        assert cfg.train_pool.max_eval_scenarios == 256
        assert cfg.early_stop.n_eval_episodes == 256
        base = load_ppo_config(_REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml")
        assert cfg.config_hash() != base.config_hash()
        # everything not named in the leaf is inherited untouched
        assert cfg.ppo == base.ppo
        assert cfg.split == base.split
        assert [r.name for r in cfg.ladder] == [r.name for r in base.ladder]


class TestImportDiscipline:
    def test_ppo_zt_la_import_stays_torch_free(self):
        code = (
            "import sys; import ppo_zt_la; import ppo_zt_la.train; "
            "heavy = [m for m in ('torch', 'gymnasium', 'sionna') if m in sys.modules]; "
            "print(','.join(heavy) or 'CLEAN')"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONPATH": str(_SRC), "PATH": "/usr/bin:/bin"},
        )
        assert out.stdout.strip() == "CLEAN"
