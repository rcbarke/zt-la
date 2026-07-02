"""Phase 5 Sprint 5.3 -- Zero-Trust CSI Verifier training driver.

Trains the Mixture-of-Experts anomaly detector (``verifier.models.ZTCSIVerifier``)
for the manuscript Sec. VI feature-ablation grid. The dispatch surface
mirrors ``scripts/02_run_attack_impact.py``: ``--manifest <release>``,
``--config <yaml>``, ``--ablation <name|all>``, ``--seeds <N>``. It writes
one checkpoint + byte-stable training-provenance JSON per (ablation, seed)
under ``results/checkpoints/verifier/<ablation>/`` and an ``emit_summary.json``
recording the dispatch parameters (``OFFLINE_DEFENSE.md`` Sprint 5.3).

Two data paths, one bundle contract
------------------------------------
* **Frozen-release replay (default).** ``--manifest`` points at the frozen
  Wheatley-CSI v1.2 release archive. The driver builds a blocked K-fold (or
  OOD-by-attack-family) split via ``dataset.wheatley_csi.splits``, resolves
  each split scenario to its HDF5 shard, and stacks per-scenario
  ``ScenarioSample`` features into train/val ``FeatureBundle`` matrices. This
  is the path that trains the detectors the paper reports.
* **Vignette-preview smoke (``--vignette-dir``).** When the LFS archive is
  absent (CI / a fresh checkout), point ``--vignette-dir`` at
  ``data_samples/`` and the driver builds bundles from the schema-1.4
  ``verifier_features`` preview blocks the nine mechanism vignettes carry
  (paper Eq. 4). No h5py, no LFS pull. This is the Phase 5 DoD smoke path
  ("unit tests pass on vignette-preview features without the LFS archive").

Determinism
-----------
The split, the per-ablation weight init, and the training-provenance JSON
are all seeded and byte-stable, so two runs at a fixed ``--seeds`` set
produce byte-identical ``*.provenance.json`` (the hook the Sprint 5.3
re-run gate binds to; the torch checkpoint pickle is not claimed
byte-identical). ``--dry-run`` resolves the split + config and writes the
emit summary without training, for a fast plumbing check.

This is a hardcoded one-shot driver in the ``02_*`` mould, not a
general-purpose library: it wires the frozen release, the split, the
loaders, and ``verifier.train.train_verifier`` together and nothing else.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# -- repo root + src/ on path so we can import both the src packages -------
# -- (verifier.*) and the repo-root dataset package (dataset.wheatley_csi) --
# -- without relying on an editable install. Mirrors the convention in -----
# -- scripts/02_run_attack_impact.py. --------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.loaders import (
    LoaderError,
    ScenarioSample,
    build_bundle,
    load_sample_from_hdf5,
    load_sample_from_vignette,
)
from dataset.wheatley_csi.splits import (
    OODAttackSplit,
    SplitError,
    SplitPlan,
    make_ood_attack_split,
    make_splits,
)

from attacks.impact.replay import (
    FrozenReleaseError,
    load_frozen_release,
)
from harness.schema import ATTACK_LABEL_REGISTRY
from verifier.train import (
    TrainConfigError,
    VerifierExperimentConfig,
    load_experiment_config,
    train_verifier,
)

_ABLATION_ALL_TOKEN = "all"
_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"

#: Attack operator -> integer label id (reverse of ATTACK_LABEL_REGISTRY).
#: Injected per slot on the vignette-preview path (the preview carries no
#: attack_label_id column); the HDF5 path reads it from the shard.
_ATTACK_TO_LABEL_ID: dict[str, int] = {name: idx for idx, name in ATTACK_LABEL_REGISTRY.items()}


class DriverError(RuntimeError):
    """The training driver could not resolve its inputs."""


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
# Scenario -> attack operator
# ---------------------------------------------------------------------------


def _scenario_attack(entry: Mapping[str, Any]) -> str:
    tup = entry.get("scenario_tuple", {})
    attack = tup.get("attack") if isinstance(tup, Mapping) else None
    return str(attack) if attack is not None else "null"


def _seed_of(entry: Mapping[str, Any]) -> int:
    tup = entry.get("scenario_tuple", {})
    seed = tup.get("seed") if isinstance(tup, Mapping) else None
    try:
        return int(seed)
    except (TypeError, ValueError):
        return -1


# ---------------------------------------------------------------------------
# Bundle assembly (HDF5 replay path)
# ---------------------------------------------------------------------------


def _entries_by_id(release: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in release.scenarios:
        sid = entry.get("scenario_id")
        if isinstance(sid, str) and sid:
            out[sid] = entry
    return out


def _samples_from_hdf5(
    release: Any,
    scenario_ids: Sequence[str],
    *,
    window: int,
) -> list[ScenarioSample]:
    """Load one :class:`ScenarioSample` per scenario id from its HDF5 shard."""
    by_id = _entries_by_id(release)
    samples: list[ScenarioSample] = []
    for sid in scenario_ids:
        entry = by_id.get(sid)
        if entry is None:
            raise DriverError(f"split references unknown scenario_id {sid!r}")
        shard_path = release.resolve_shard_path(entry)
        attack = _scenario_attack(entry)
        samples.append(
            load_sample_from_hdf5(
                shard_path,
                scenario_id=sid,
                attack=attack,
                seed=_seed_of(entry),
                window=window,
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Bundle assembly (vignette-preview smoke path)
# ---------------------------------------------------------------------------


def _samples_from_vignettes(vignette_dir: Path, *, window: int) -> list[ScenarioSample]:
    """Load a :class:`ScenarioSample` per ``data_samples/*.json`` preview.

    ``is_attacked`` is inferred from the vignette stem (a ``null``/honest
    vignette has no attack operator token). ``attack_label_id`` is looked up
    from the operator. Both are injected per slot because the preview block
    carries no label column.
    """
    files = sorted(p for p in vignette_dir.glob("*.json") if p.is_file())
    if not files:
        raise DriverError(f"no vignette JSON files under {vignette_dir}")
    samples: list[ScenarioSample] = []
    for path in files:
        stem = path.stem
        attack = _infer_attack_from_stem(stem)
        is_attacked = 0 if attack == "null" else 1
        label_id = _ATTACK_TO_LABEL_ID.get(attack, 0)
        try:
            samples.append(
                load_sample_from_vignette(
                    path,
                    scenario_id=stem,
                    attack=attack,
                    is_attacked=is_attacked,
                    attack_label_id=label_id,
                    window=window,
                )
            )
        except LoaderError as exc:
            raise DriverError(f"vignette {path.name}: {exc}") from exc
    return samples


def _infer_attack_from_stem(stem: str) -> str:
    """Map a vignette filename stem to its attack operator.

    The nine mechanism vignettes are named ``<operator>_<controller>_...``;
    the operator is the longest registry name that prefixes the stem. A
    stem with no known operator prefix (e.g. a hypothetical ``null_*``) maps
    to ``"null"``.
    """
    candidates = sorted(
        (name for name in _ATTACK_TO_LABEL_ID if name != "null" and stem.startswith(name)),
        key=len,
        reverse=True,
    )
    return candidates[0] if candidates else "null"


# ---------------------------------------------------------------------------
# Split construction
# ---------------------------------------------------------------------------


def _build_split(release: Any, cfg: VerifierExperimentConfig) -> SplitPlan | OODAttackSplit:
    scfg = cfg.split
    if scfg.mode == "ood":
        return make_ood_attack_split(
            release,
            list(scfg.held_out_families),
            seed=scfg.seed,
            val_fraction=scfg.val_fraction,
            benign_test_fraction=scfg.benign_test_fraction,
            block_policy=scfg.block_policy,
        )
    return make_splits(
        release,
        folds=scfg.folds,
        seed=scfg.seed,
        block_policy=scfg.block_policy,
    )


def _train_val_ids(
    split: SplitPlan | OODAttackSplit, cfg: VerifierExperimentConfig
) -> tuple[list[str], list[str]]:
    if isinstance(split, OODAttackSplit):
        return list(split.train_ids), list(split.val_ids)
    train_ids, val_ids, _test_ids = split.train_val_test(
        cfg.split.test_fold, val_fold=cfg.split.val_fold
    )
    return train_ids, val_ids


# ---------------------------------------------------------------------------
# Ablation resolution
# ---------------------------------------------------------------------------


def _resolve_ablation_configs(
    base_cfg: VerifierExperimentConfig,
    ablation_arg: str,
    config_dir: Path,
) -> list[VerifierExperimentConfig]:
    """Return the list of experiment configs to train.

    ``--ablation <name>`` trains just that cell using ``base_cfg``'s
    hyperparameters but the named ablation. ``--ablation all`` loads every
    sibling ``configs/verifier/<ablation>.yaml`` so each cell keeps its own
    (possibly tuned) config, falling back to the base config's ablation when
    a sibling file is absent.
    """
    from verifier.ablations import ABLATION_NAMES

    if ablation_arg != _ABLATION_ALL_TOKEN:
        # Single ablation: reuse the loaded config, override the ablation.
        return [_with_ablation(base_cfg, ablation_arg)]

    configs: list[VerifierExperimentConfig] = []
    for name in ABLATION_NAMES:
        sibling = config_dir / f"{name}.yaml"
        if sibling.is_file():
            configs.append(load_experiment_config(sibling))
        else:
            configs.append(_with_ablation(base_cfg, name))
    return configs


def _with_ablation(cfg: VerifierExperimentConfig, ablation: str) -> VerifierExperimentConfig:
    """Clone ``cfg`` with a different ablation (and a matching raw block)."""
    from dataclasses import replace

    raw = dict(cfg.raw)
    raw["ablation"] = ablation
    raw["name"] = ablation
    return replace(cfg, name=ablation, ablation=ablation, raw=raw)


def _with_seed(cfg: VerifierExperimentConfig, seed: int) -> VerifierExperimentConfig:
    """Clone ``cfg`` with the train + model seed set to ``seed``."""
    from dataclasses import replace

    raw = dict(cfg.raw)
    raw_train = dict(raw.get("train", {}))
    raw_train["seed"] = seed
    raw_model = dict(raw.get("model", {}))
    raw_model["seed"] = seed
    raw["train"] = raw_train
    raw["model"] = raw_model
    new_train = replace(cfg.train, seed=seed)
    new_model = replace(cfg.model, seed=seed)
    return replace(cfg, train=new_train, model=new_model, raw=raw)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 5 Sprint 5.3 Zero-Trust CSI Verifier training driver. "
            "Trains the Mixture-of-Experts anomaly detector for the "
            "manuscript Sec. VI feature-ablation grid on the frozen "
            "Wheatley-CSI v1.2 release (or on the LFS-free vignette-preview "
            "smoke path)."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Path to the frozen release archive "
            "(wheatley_csi_v1__<short-sha>.json) or the manifest.json. "
            "Required unless --vignette-dir is given."
        ),
    )
    parser.add_argument(
        "--vignette-dir",
        type=Path,
        default=None,
        help=(
            "Build train/val bundles from data_samples/*.json vignette "
            "previews instead of HDF5 shards (LFS-free smoke path). "
            "Mutually exclusive with --manifest."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "verifier" / "full_fusion.yaml",
        help=(
            "Verifier experiment config YAML. Its hyperparameters are used "
            "for a single --ablation; with --ablation all, each sibling "
            "configs/verifier/<ablation>.yaml is loaded instead."
        ),
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full_fusion",
        help=(
            "Ablation cell to train, or 'all' for the full Sec. VI grid "
            "(srs_dmrs_only, four_stage_spatial_only, reported_only, "
            "harq_only, olla_salad_state_only, full_fusion)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of seeds to train per ablation (seeds 0..N-1).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output root for checkpoints + emit_summary.json. Defaults to "
            "results/checkpoints/verifier/ in the repo root."
        ),
    )
    parser.add_argument(
        "--dataset-short-sha",
        type=str,
        default=_DEFAULT_DATASET_SHORT_SHA,
        help="Dataset short-SHA provenance stamp (default the frozen v1.2 SHA).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Resolve the split + configs and write the emit summary without "
            "training (fast plumbing check)."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _load_release_or_none(manifest: Path | None) -> Any:
    if manifest is None:
        return None
    try:
        return load_frozen_release(manifest)
    except FrozenReleaseError as exc:
        raise DriverError(f"failed to load frozen release {manifest}: {exc}") from exc


def _resolve_output_root(output: Path | None) -> Path:
    if output is not None:
        return output
    return _REPO_ROOT / "results" / "checkpoints" / "verifier"


def _write_emit_summary(output_root: Path, summary: dict[str, Any]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "emit_summary.json"
    path.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _build_bundles(
    *,
    release: Any,
    vignette_dir: Path | None,
    cfg: VerifierExperimentConfig,
) -> tuple[Any, Any | None, dict[str, Any]]:
    """Build (train_bundle, val_bundle, split_provenance)."""
    window = cfg.split.window
    if release is not None:
        split = _build_split(release, cfg)
        train_ids, val_ids = _train_val_ids(split, cfg)
        if not train_ids:
            raise DriverError("split produced an empty training set")
        train_samples = _samples_from_hdf5(release, train_ids, window=window)
        val_samples = _samples_from_hdf5(release, val_ids, window=window) if val_ids else []
        train_bundle = build_bundle(train_samples, window=window)
        val_bundle = build_bundle(val_samples, window=window) if val_samples else None
        split_prov = split.provenance()
        split_prov["n_train_scenarios"] = len(train_ids)
        split_prov["n_val_scenarios"] = len(val_ids)
        return train_bundle, val_bundle, split_prov

    # Vignette-preview smoke path: no split (too few samples for CV); the
    # same small bundle is used for train + val so the plumbing exercises
    # the full path without the LFS archive.
    samples = _samples_from_vignettes(vignette_dir, window=window)
    bundle = build_bundle(samples, window=window)
    split_prov = {
        "kind": "vignette_preview_smoke",
        "n_vignettes": len(samples),
        "window": window,
    }
    return bundle, bundle, split_prov


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if (args.manifest is None) == (args.vignette_dir is None):
        print(
            "error: provide exactly one of --manifest (HDF5 replay) or "
            "--vignette-dir (LFS-free smoke path)",
            file=sys.stderr,
        )
        return 2

    try:
        base_cfg = load_experiment_config(args.config)
    except (TrainConfigError, OSError) as exc:
        print(f"error: bad config {args.config}: {exc}", file=sys.stderr)
        return 2

    config_dir = Path(args.config).resolve().parent
    try:
        configs = _resolve_ablation_configs(base_cfg, args.ablation, config_dir)
    except (KeyError, TrainConfigError) as exc:
        print(f"error: bad --ablation {args.ablation!r}: {exc}", file=sys.stderr)
        return 2

    if args.seeds < 1:
        print(f"error: --seeds must be >= 1, got {args.seeds}", file=sys.stderr)
        return 2

    output_root = _resolve_output_root(args.output)
    git_commit = _git_commit_hash()
    t_start = time.perf_counter()

    # Build the shared train/val bundles once (they do not depend on the
    # ablation; the ablation only masks experts at forward time).
    try:
        release = _load_release_or_none(args.manifest)
        train_bundle, val_bundle, split_prov = _build_bundles(
            release=release,
            vignette_dir=args.vignette_dir,
            cfg=base_cfg,
        )
    except (DriverError, SplitError, LoaderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    trained: list[dict[str, Any]] = []
    for cfg in configs:
        for seed in range(args.seeds):
            seeded = _with_seed(cfg, seed)
            record: dict[str, Any] = {
                "ablation": seeded.resolved_ablation(),
                "name": seeded.name,
                "seed": seed,
                "config_hash": seeded.config_hash(),
            }
            if args.dry_run:
                record["dry_run"] = True
                trained.append(record)
                continue
            result = train_verifier(
                seeded,
                train_bundle=train_bundle,
                val_bundle=val_bundle,
                output_dir=(output_root / seeded.resolved_ablation()),
                dataset_short_sha=args.dataset_short_sha,
                git_commit=git_commit,
                save=True,
            )
            record.update(
                {
                    "best_epoch": result.best_epoch,
                    "best_metric": result.best_metric,
                    "oracle_mediated": result.oracle_mediated,
                    "n_epochs_run": len(result.history),
                    "checkpoint_path": str(result.checkpoint_path)
                    if result.checkpoint_path
                    else None,
                    "provenance_path": str(result.provenance_path)
                    if result.provenance_path
                    else None,
                }
            )
            trained.append(record)

    summary: dict[str, Any] = {
        "phase": 5,
        "sprint": "5.3",
        "task": "verifier_training",
        "git_commit": git_commit,
        "dataset_short_sha": args.dataset_short_sha,
        "data_path": "hdf5" if release is not None else "vignette_preview",
        "config": str(Path(args.config).resolve()),
        "ablation_arg": args.ablation,
        "seeds": args.seeds,
        "dry_run": bool(args.dry_run),
        "split": split_prov,
        "trained": trained,
        "wall_clock_s": round(time.perf_counter() - t_start, 3),
    }
    summary_path = _write_emit_summary(output_root, summary)
    print(
        f"trained {len(trained)} detector(s); emit summary -> {summary_path}"
        + ("  [DRY RUN]" if args.dry_run else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
