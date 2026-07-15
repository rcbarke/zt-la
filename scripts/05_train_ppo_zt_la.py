"""Phase 7 Sprint 7.4 -- PPO-ZT-LA training driver.

Trains the trainable rungs of the Phase-8 baseline ladder
(``configs/ppo/ppo_zt_la.yaml`` ``ladder:``) with
``ppo_zt_la.train.train_ppo_zt_la``. The dispatch surface mirrors
``scripts/03_train_verifier.py``: ``--manifest <release>``,
``--config <yaml>``, ``--variant <name|all>``, ``--seeds <N>``. It writes
one best checkpoint + byte-stable training-provenance JSON + byte-stable
``<stem>.training_diagnostics.json`` (Sprint R2.2 K5/K6:
``policy_action_entropy``, ``convergence_iteration``,
``auc_learning_curve``; the same learner-agnostic schema
``scripts/05b_train_dqn.py`` emits) per ``(variant, seed)`` under
``results/checkpoints/ppo_zt_la/<variant>/``
(plus a periodic ``.last.pt`` resume snapshot) and an
``emit_summary.json`` recording the dispatch parameters.

Two data paths, one replay contract
------------------------------------
* **Frozen-release replay (default).** ``--manifest`` points at the
  frozen Wheatley-CSI v1 release. The driver builds the SAME blocked
  K-fold plan as the Phase 5/6 verifier (identical ``split:`` knobs),
  takes the train partition as the PPO replay pool and the val partition
  as the deterministic-eval pool, deterministically subsamples both
  stratified by attack operator (``train_pool:``), and loads each
  scenario's schema-1.4 columns into a Sprint 7.2 ``ScenarioReplay``.
  The verifier's held-out test fold is never replayed here.
* **Vignette-preview smoke (``--vignette-dir``).** When the LFS archive
  is absent, point at ``data_samples/`` and the driver replays the
  mechanism vignettes (LFS-pointer stubs fail loudly with the standard
  remediation message).

The frozen Phase-5 verifier supplies ``z_t``: ``--verifier-root`` /
``--verifier-ablation`` / ``--verifier-seed`` resolve the checkpoint and
its Sprint-5.4 ``.calibration.json`` sibling (``theta_trust``), the same
load contract as ``scripts/04_eval_detection.py``. The detector is
frozen; it is never co-trained (OFFLINE_DEFENSE.md Sec. 11).

Determinism
-----------
Weight init, exploration noise, minibatch shuffle, pool subsampling, and
the env's per-episode decode RNG are all seeded; two uninterrupted runs
at a fixed seed produce byte-identical ``*.provenance.json``. ``--resume``
restores a ``.last.pt`` snapshot (crash recovery for the long single
training run); a resumed run is deterministic but excluded from the
byte-equality gate (its provenance records ``resumed_from_iteration``).

This is a hardcoded one-shot driver in the ``02_*``/``03_*`` mould, not a
general-purpose library.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# -- repo root + src/ on path (mirrors scripts/03_train_verifier.py) --------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.loaders import (
    LoaderError,
    load_columns_from_hdf5,
    load_columns_from_vignette,
)
from dataset.wheatley_csi.splits import make_splits

from attacks.impact.replay import FrozenReleaseError, load_frozen_release
from harness.schema import ATTACK_LABEL_REGISTRY
from metrics.rue import RUEParams
from ppo_zt_la.reward import RewardConfigError, load_reward_weights
from ppo_zt_la.train import (
    PPOConfigError,
    PPOTrainError,
    load_ppo_config,
    subsample_scenarios,
    train_ppo_zt_la,
)

_VARIANT_ALL_TOKEN = "all"
_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"

#: Attack operator -> integer label id (vignette-stem inference parity with
#: scripts/03_train_verifier.py).
_ATTACK_TO_LABEL_ID: dict[str, int] = {name: idx for idx, name in ATTACK_LABEL_REGISTRY.items()}


class DriverError(RuntimeError):
    """The PPO training driver could not resolve its inputs."""


# ---------------------------------------------------------------------------
# Git provenance
# ---------------------------------------------------------------------------


def _git_commit_hash() -> str:
    """Best-effort ``git rev-parse HEAD``; ``"unknown"`` if unavailable."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


# ---------------------------------------------------------------------------
# Scenario metadata helpers (frozen-release path)
# ---------------------------------------------------------------------------


def _scenario_attack(entry: Mapping[str, Any]) -> str:
    tup = entry.get("scenario_tuple", {})
    attack = tup.get("attack") if isinstance(tup, Mapping) else None
    return str(attack) if attack is not None else "null"


def _scenario_channel(entry: Mapping[str, Any]) -> str:
    tup = entry.get("scenario_tuple", {})
    channel = tup.get("channel") if isinstance(tup, Mapping) else None
    return str(channel) if channel is not None else "unknown"


def _entries_by_id(release: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in release.scenarios:
        sid = entry.get("scenario_id")
        if isinstance(sid, str) and sid:
            out[sid] = entry
    return out


def _infer_attack_from_stem(stem: str) -> str:
    """Vignette filename stem -> attack operator (parity with script 03)."""
    candidates = sorted(
        (name for name in _ATTACK_TO_LABEL_ID if name != "null" and stem.startswith(name)),
        key=len,
        reverse=True,
    )
    return candidates[0] if candidates else "null"


# ---------------------------------------------------------------------------
# Replay-pool construction
# ---------------------------------------------------------------------------


def _resolve_pools(
    *,
    release: Any,
    vignette_dir: Path | None,
    cfg: Any,
) -> dict[str, Any]:
    """Resolve (but do not load) the train / eval scenario id pools.

    Frozen-release path: the verifier-identical blocked K-fold plan,
    train partition -> PPO pool, val partition -> deterministic-eval
    pool, both stratified-subsampled per ``train_pool:``. Vignette path:
    every preview goes in both pools (smoke only).
    """
    if release is None:
        assert vignette_dir is not None
        files = sorted(p.stem for p in vignette_dir.glob("*.json") if p.is_file())
        files = [s for s in files if s != "index"]
        if not files:
            raise DriverError(f"no vignette JSON files under {vignette_dir}")
        return {
            "kind": "vignette_preview_smoke",
            "train_ids": files,
            "eval_ids": files,
            "split": {"kind": "vignette_preview_smoke", "n_vignettes": len(files)},
        }

    scfg = cfg.split
    plan = make_splits(release, folds=scfg.folds, seed=scfg.seed, block_policy=scfg.block_policy)
    val_fold = scfg.val_fold if scfg.val_fold is not None else (scfg.test_fold + 1) % scfg.folds
    train_ids, val_ids, _test_ids = plan.train_val_test(scfg.test_fold, val_fold=val_fold)
    if not train_ids:
        raise DriverError("split produced an empty training partition")
    if not val_ids:
        raise DriverError("split produced an empty val (eval) partition")

    by_id = _entries_by_id(release)

    def _entry(sid: str) -> Mapping[str, Any]:
        entry = by_id.get(sid)
        if entry is None:
            raise DriverError(f"split references unknown scenario_id {sid!r}")
        return entry

    def _attacks(ids: list[str]) -> list[str]:
        return [_scenario_attack(_entry(sid)) for sid in ids]

    def _channels(ids: list[str]) -> list[str] | None:
        if not cfg.train_pool.stratify_channels:
            return None
        return [_scenario_channel(_entry(sid)) for sid in ids]

    def _composition(ids: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sid in ids:
            entry = _entry(sid)
            key = f"{_scenario_channel(entry)}|{_scenario_attack(entry)}"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    pool_cfg = cfg.train_pool
    train_pool = subsample_scenarios(
        train_ids,
        _attacks(list(train_ids)),
        max_scenarios=pool_cfg.max_train_scenarios,
        seed=pool_cfg.sample_seed,
        channels=_channels(list(train_ids)),
    )
    eval_pool = subsample_scenarios(
        val_ids,
        _attacks(list(val_ids)),
        max_scenarios=pool_cfg.max_eval_scenarios,
        seed=pool_cfg.sample_seed,
        channels=_channels(list(val_ids)),
    )
    split_prov = plan.provenance()
    split_prov["val_fold"] = int(val_fold)
    split_prov["n_train_partition"] = len(train_ids)
    split_prov["n_val_partition"] = len(val_ids)
    split_prov["n_train_pool"] = len(train_pool)
    split_prov["n_eval_pool"] = len(eval_pool)
    split_prov["stratify_channels"] = bool(pool_cfg.stratify_channels)
    train_comp = _composition(train_pool)
    eval_comp = _composition(eval_pool)
    return {
        "kind": "blocked_kfold",
        "train_ids": train_pool,
        "eval_ids": eval_pool,
        "split": split_prov,
        "train_pool_composition": train_comp,
        "eval_pool_composition": eval_comp,
    }


def _load_replays(
    *,
    release: Any,
    vignette_dir: Path | None,
    scenario_ids: list[str],
    window: int,
    progress_label: str,
    progress_every: int = 100,
) -> list[Any]:
    """Load one Sprint 7.2 ``ScenarioReplay`` per scenario id."""
    from ppo_zt_la.env import EnvConfigError, ScenarioReplay

    replays: list[Any] = []
    t0 = time.perf_counter()
    total = len(scenario_ids)

    if release is None:
        assert vignette_dir is not None
        for sid in scenario_ids:
            path = vignette_dir / f"{sid}.json"
            try:
                columns = load_columns_from_vignette(path)
            except LoaderError as exc:
                raise DriverError(f"vignette {path.name}: {exc}") from exc
            try:
                replays.append(ScenarioReplay.from_columns(columns, scenario_id=sid, window=window))
            except EnvConfigError as exc:
                raise DriverError(f"vignette {path.name}: {exc}") from exc
        return replays

    by_id = _entries_by_id(release)
    for i, sid in enumerate(scenario_ids):
        entry = by_id.get(sid)
        if entry is None:
            raise DriverError(f"pool references unknown scenario_id {sid!r}")
        shard_path = release.resolve_shard_path(entry)
        try:
            columns = load_columns_from_hdf5(shard_path)
        except LoaderError as exc:
            raise DriverError(f"shard {shard_path}: {exc}") from exc
        try:
            replays.append(ScenarioReplay.from_columns(columns, scenario_id=sid, window=window))
        except EnvConfigError as exc:
            raise DriverError(f"scenario {sid!r}: {exc}") from exc
        if progress_every and (i + 1) % progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            eta = (total - (i + 1)) / rate if rate > 0 else float("nan")
            print(
                f"  [{progress_label}] {i + 1}/{total} shards ({rate:.0f}/s, ETA {eta:.0f}s)",
                flush=True,
            )
    return replays


# ---------------------------------------------------------------------------
# Frozen-verifier resolution (checkpoint + Sprint-5.4 calibration)
# ---------------------------------------------------------------------------


def _verifier_paths(root: Path, name: str, ablation: str, seed: int) -> dict[str, Path]:
    stem = f"{name}__{ablation}__seed{seed}"
    ablation_dir = root / ablation
    return {
        "checkpoint": ablation_dir / f"{stem}.pt",
        "calibration": ablation_dir / f"{stem}.calibration.json",
    }


def _load_theta_trust(calibration_path: Path) -> float:
    """Read the frozen Sprint-5.4 operating point. Fail-loud on absence."""
    if not calibration_path.is_file():
        raise DriverError(
            f"frozen calibration not found: {calibration_path}\n"
            "  Freeze it first (scripts/03_train_verifier.py --calibrate-only)."
        )
    try:
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DriverError(f"malformed calibration JSON {calibration_path}: {exc}") from exc
    if "theta_trust" not in payload:
        raise DriverError(f"calibration JSON {calibration_path} has no 'theta_trust'")
    return float(payload["theta_trust"])


# ---------------------------------------------------------------------------
# Variant resolution + env assembly
# ---------------------------------------------------------------------------


def _resolve_variants(cfg: Any, token: str) -> list[Any]:
    if token == _VARIANT_ALL_TOKEN:
        rungs = list(cfg.trainable_rungs())
        if not rungs:
            raise DriverError("ladder registers no trainable rungs")
        return rungs
    rung = cfg.rung(token)
    if not rung.trainable:
        raise DriverError(
            f"ladder rung {token!r} is registered but not trainable (kind={rung.kind!r}); "
            f"trainable: {[r.name for r in cfg.trainable_rungs()]!r}"
        )
    return [rung]


def _build_envs(
    *,
    rung: Any,
    config_dir: Path,
    train_replays: list[Any],
    eval_replays: list[Any],
    scorer: Any,
    theta_trust: float,
    seed: int,
) -> tuple[Any, Any, Any]:
    """Build (train_env, eval_env, reward) for one ladder rung."""
    from ppo_zt_la.env import ZTLAEnv, load_env_config
    from ppo_zt_la.reward import ZTReward

    env_cfg = load_env_config(config_dir / str(rung.env_config))
    weights = load_reward_weights(config_dir / str(rung.reward_config))
    rue_params = RUEParams.boccuzzi_example()
    reward = ZTReward(weights, rue_params)
    train_env = ZTLAEnv(
        train_replays,
        reward=reward,
        trust_scorer=scorer,
        theta_trust=theta_trust,
        rue_params=rue_params,
        cfg=env_cfg,
        seed=seed,
    )
    eval_env = ZTLAEnv(
        eval_replays,
        reward=reward,
        trust_scorer=scorer,
        theta_trust=theta_trust,
        rue_params=rue_params,
        cfg=env_cfg,
        seed=seed + 10_000,
    )
    return train_env, eval_env, reward


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 7 Sprint 7.4 PPO-ZT-LA training driver. Trains the "
            "trainable baseline-ladder rungs (residual_lut_fixed, "
            "full_ppo_zt_la) on the frozen Wheatley-CSI v1 release with a "
            "frozen Phase-5 verifier supplying z_t."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Path to the frozen release archive or manifest.json. Required "
            "unless --vignette-dir is given."
        ),
    )
    parser.add_argument(
        "--vignette-dir",
        type=Path,
        default=None,
        help=(
            "Replay data_samples/*.json vignette previews instead of HDF5 "
            "shards (LFS-free smoke path). Mutually exclusive with --manifest."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml",
        help="PPO experiment config YAML (ladder registry + all knobs).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=_VARIANT_ALL_TOKEN,
        help=(
            "Trainable ladder rung to train, or 'all' for every trainable "
            "rung (residual_lut_fixed, full_ppo_zt_la)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of seeds to train per variant (seeds 0..N-1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output root for checkpoints + emit_summary.json. Defaults to "
            "results/checkpoints/ppo_zt_la/ in the repo root."
        ),
    )
    parser.add_argument(
        "--verifier-root",
        type=Path,
        default=_REPO_ROOT / "results" / "checkpoints" / "verifier",
        help="Phase-5 verifier checkpoint root (frozen detector).",
    )
    parser.add_argument(
        "--verifier-name",
        type=str,
        default="full_fusion",
        help="Verifier experiment name component of the checkpoint stem.",
    )
    parser.add_argument(
        "--verifier-ablation",
        type=str,
        default="full_fusion",
        help="Frozen verifier ablation supplying z_t (default full_fusion).",
    )
    parser.add_argument(
        "--verifier-seed",
        type=int,
        default=0,
        help="Frozen verifier training seed component of the checkpoint stem.",
    )
    parser.add_argument(
        "--dataset-short-sha",
        type=str,
        default=_DEFAULT_DATASET_SHORT_SHA,
        help="Dataset short-SHA provenance stamp (default the frozen v1 SHA).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume each (variant, seed) from its .last.pt snapshot if "
            "present (crash recovery; excluded from the byte-equality gate)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Resolve the split, pools, variant grid, and verifier paths and "
            "write the emit summary without loading shards or training."
        ),
    )
    return parser.parse_args(argv)


def _eval_coverage_error(pools: Mapping[str, Any], cfg: Any) -> str | None:
    """Bug-4 recurrence guard (``docs/dev/HARNESS_BUGS.md``).

    On the frozen-release path, every eval must cover the full eval
    pool: a mismatched ``early_stop.n_eval_episodes`` rotates disjoint
    pool subsets through the persistent cycling eval env, biasing
    best-checkpoint selection toward the easiest subset and counting
    cross-subset variance against patience. Returns an error string on
    mismatch, ``None`` when the contract holds (vignette smoke pools
    are exempt).
    """
    if pools.get("kind") != "blocked_kfold":
        return None
    n_eval_pool = len(pools["eval_ids"])
    n_eval_episodes = int(cfg.early_stop.n_eval_episodes)
    if n_eval_episodes == n_eval_pool:
        return None
    return (
        f"early_stop.n_eval_episodes ({n_eval_episodes}) != eval pool size "
        f"({n_eval_pool}); each eval must cover the full pool (Bug 4). Set "
        f"early_stop.n_eval_episodes to match train_pool.max_eval_scenarios."
    )


def _write_emit_summary(
    output_root: Path, summary: dict[str, Any], *, filename: str = "emit_summary.json"
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / filename
    path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    t_start = time.perf_counter()

    if (args.manifest is None) == (args.vignette_dir is None):
        print("ERROR: exactly one of --manifest / --vignette-dir is required", file=sys.stderr)
        return 2

    try:
        cfg = load_ppo_config(args.config)
    except (PPOConfigError, OSError) as exc:
        print(f"ERROR: bad config {args.config}: {exc}", file=sys.stderr)
        return 2

    release = None
    if args.manifest is not None:
        try:
            release = load_frozen_release(args.manifest)
        except FrozenReleaseError as exc:
            print(f"ERROR: failed to load frozen release {args.manifest}: {exc}", file=sys.stderr)
            return 2

    output_root = (
        args.output
        if args.output is not None
        else _REPO_ROOT / "results" / "checkpoints" / "ppo_zt_la"
    )
    config_dir = args.config.resolve().parent
    git_commit = _git_commit_hash()

    try:
        variants = _resolve_variants(cfg, args.variant)
        pools = _resolve_pools(release=release, vignette_dir=args.vignette_dir, cfg=cfg)
        vpaths = _verifier_paths(
            args.verifier_root, args.verifier_name, args.verifier_ablation, args.verifier_seed
        )
    except (DriverError, PPOConfigError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    coverage_error = _eval_coverage_error(pools, cfg)
    if coverage_error is not None:
        print(f"ERROR: {coverage_error}", file=sys.stderr)
        return 2

    grid = [
        {
            "variant": rung.name,
            "env_config": str(rung.env_config),
            "reward_config": str(rung.reward_config),
            "seeds": list(range(args.seeds)),
        }
        for rung in variants
    ]
    summary: dict[str, Any] = {
        "task": "ppo_zt_la_train",
        "phase": 7,
        "sprint": "7.4",
        "config": str(args.config),
        "experiment_hash": cfg.config_hash(),
        "variant_arg": args.variant,
        "grid": grid,
        "ladder_registered": [
            {"name": r.name, "kind": r.kind, "trainable": r.trainable} for r in cfg.ladder
        ],
        "data_path": "hdf5" if release is not None else "vignette",
        "split": pools["split"],
        "n_train_pool": len(pools["train_ids"]),
        "n_eval_pool": len(pools["eval_ids"]),
        "verifier": {
            "checkpoint": str(vpaths["checkpoint"]),
            "calibration": str(vpaths["calibration"]),
            "checkpoint_present": vpaths["checkpoint"].is_file(),
            "calibration_present": vpaths["calibration"].is_file(),
            "ablation": args.verifier_ablation,
            "seed": args.verifier_seed,
        },
        "dataset_short_sha": args.dataset_short_sha,
        "git_commit": git_commit,
        "dry_run": bool(args.dry_run),
        "resume": bool(args.resume),
    }
    if "train_pool_composition" in pools:
        summary["train_pool_composition"] = pools["train_pool_composition"]
        summary["eval_pool_composition"] = pools["eval_pool_composition"]
        for label in ("train", "eval"):
            comp = pools[f"{label}_pool_composition"]
            counts = sorted(comp.values())
            print(
                f"{label} pool: {sum(counts)} scenarios across {len(comp)} "
                f"(channel x operator) cells; per-cell min={counts[0]} max={counts[-1]}"
            )

    if args.dry_run:
        summary["wall_clock_s"] = round(time.perf_counter() - t_start, 3)
        path = _write_emit_summary(output_root, summary)
        print(f"dry run: wrote {path}")
        return 0

    # -- frozen verifier ----------------------------------------------------
    try:
        theta_trust = _load_theta_trust(vpaths["calibration"])
        from ppo_zt_la.train import FrozenVerifierScorer

        scorer = FrozenVerifierScorer(vpaths["checkpoint"])
    except (DriverError, PPOTrainError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    summary["verifier"]["theta_trust"] = theta_trust
    summary["verifier"]["oracle_mediated"] = scorer.oracle_mediated

    # -- replay pools (loaded once, shared across variants/seeds) -----------
    try:
        train_replays = _load_replays(
            release=release,
            vignette_dir=args.vignette_dir,
            scenario_ids=pools["train_ids"],
            window=cfg.split.window,
            progress_label="train pool",
        )
        eval_replays = _load_replays(
            release=release,
            vignette_dir=args.vignette_dir,
            scenario_ids=pools["eval_ids"],
            window=cfg.split.window,
            progress_label="eval pool",
        )
    except DriverError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # -- train the grid -------------------------------------------------------
    runs: list[dict[str, Any]] = []
    exit_code = 0
    for rung in variants:
        for seed in range(args.seeds):
            print(f"== training {rung.name} seed {seed} ==", flush=True)
            try:
                train_env, eval_env, reward = _build_envs(
                    rung=rung,
                    config_dir=config_dir,
                    train_replays=train_replays,
                    eval_replays=eval_replays,
                    scorer=scorer,
                    theta_trust=theta_trust,
                    seed=seed,
                )
                result = train_ppo_zt_la(
                    cfg,
                    env=train_env,
                    eval_env=eval_env,
                    reward=reward,
                    variant=rung.name,
                    seed=seed,
                    output_dir=output_root,
                    dataset_short_sha=args.dataset_short_sha,
                    git_commit=git_commit,
                    save=True,
                    resume=args.resume,
                    verbose=True,
                )
            except (PPOTrainError, PPOConfigError, RewardConfigError) as exc:
                print(f"ERROR: {rung.name} seed {seed}: {exc}", file=sys.stderr)
                runs.append({"variant": rung.name, "seed": seed, "status": "error"})
                exit_code = 1
                continue
            runs.append(
                {
                    "variant": result.variant,
                    "seed": result.seed,
                    "status": "ok",
                    "checkpoint": str(result.checkpoint_path),
                    "provenance": str(result.provenance_path),
                    "training_diagnostics": str(result.diagnostics_path),
                    "best_iteration": result.best_iteration,
                    "best_objective": result.best_objective,
                    "best_feasible": result.best_feasible,
                    "stopped_early": result.stopped_early,
                    "iterations_run": result.iterations_run,
                    "oracle_mediated": result.oracle_mediated,
                }
            )

    summary["runs"] = runs
    summary["wall_clock_s"] = round(time.perf_counter() - t_start, 3)
    path = _write_emit_summary(output_root, summary)
    print(f"wrote {path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
