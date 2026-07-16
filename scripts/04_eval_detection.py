"""Phase 6 Sprint 6.2 -- Zero-Trust CSI Verifier stratified detection eval driver.

Freezes each ablation's Sprint-5.4 ``theta_trust`` and replays the *held-out
test partition* of the same blocked / OOD split the detector was trained under
(``OFFLINE_DEFENSE.md`` Sprint 6.2). For every ``(ablation, seed)`` checkpoint
it loads the frozen threshold, scores the held-out slots, and computes the
Sprint-6.1 detection KPIs (:func:`metrics.detection.evaluate_detection`) in
*stratified* cells -- ``channel x attack_family x strength x
baseline_controller x traffic_profile`` -- never pooled into a single accuracy
number (the manuscript Sec. VI commitment; the repo's own PORTAL/Cave-Johnson
rule). Emits ``results/rq2/detection_metrics.json`` with the ablation grid as
the outer axis, plus an ``emit_summary.json`` dispatch-provenance sidecar.

Dispatch surface (mirrors ``scripts/03_train_verifier.py``)
----------------------------------------------------------
``--manifest <release>`` | ``--vignette-dir <dir>`` | ``--config <yaml>`` |
``--ablation <name|all>`` | ``--seeds <N>`` | ``--checkpoint-root <dir>`` |
``--output <dir>`` | ``--output-name <file>`` | ``--dry-run``.

* **Frozen-release replay (default).** ``--manifest`` points at the frozen
  Wheatley-CSI v1.2 archive; the held-out test partition is read off HDF5.
* **Vignette-preview smoke (``--vignette-dir``).** When the LFS archive is
  absent (CI / a fresh checkout), the nine mechanism vignettes are scored as
  the "test" set so the full stratify -> evaluate -> emit pipe runs without the
  archive. Strata other than ``attack_family`` collapse to a ``vignette``
  sentinel (the previews carry no manifest ``scenario_tuple``).

Split faithfulness (no leakage)
-------------------------------
The eval split is the one the loaded config declares (``kfold`` -> the
``test_fold`` partition; ``ood`` -> the held-out-family partition), so a
checkpoint is always scored on the exact held-out set it was *not* trained on.
The driver warns loudly if the config's split mode disagrees with the split the
checkpoint recorded in its training provenance (a kfold checkpoint scored on an
ood split, or vice versa, would be a train/test mismatch).

Import discipline (Sec. 0.5 + Sprint-6.1 testability)
-----------------------------------------------------
Only torch-free modules are imported at load time (``metrics.detection``,
``dataset.wheatley_csi.*``, ``attacks.impact.replay``, ``harness.schema``).
The verifier config loader, the MoE model, and the scorer all pull torch and
are imported lazily inside the functions that need them, so the pure
stratify/aggregate core (:func:`stratified_detection_cells`) imports and unit-
tests without torch or the LFS archive.

Determinism (RQ2 byte-equality gate, Sprint 6.3)
------------------------------------------------
Every KPI uses a fixed per-metric bootstrap seed (in ``metrics.detection``),
cell keys are emitted sorted, and the JSON is byte-stable
(``sort_keys=True, indent=2``, trailing newline, fixed float precision), so two
runs of this driver at a fixed configuration produce byte-identical
``detection_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# -- repo root + src/ on path so we can import both the src packages -------
# -- (verifier.*, metrics.*) and the repo-root dataset package -------------
# -- (dataset.wheatley_csi) without an editable install. Mirrors the -------
# -- convention in scripts/02_run_attack_impact.py / 03_train_verifier.py. --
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
    attack_family,
    make_ood_attack_split,
    make_splits,
)

from attacks.impact.replay import FrozenReleaseError, load_frozen_release
from harness.schema import ATTACK_LABEL_REGISTRY
from metrics.detection import DetectionError, evaluate_detection

_ABLATION_ALL_TOKEN = "all"
_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"
_DEFAULT_OUTPUT_NAME = "detection_metrics.json"
_METRIC_PRECISION = 8

#: Operator name -> integer label id (reverse of ATTACK_LABEL_REGISTRY). Used
#: to resolve the targeted-tail id the Sprint-6.1 event-window miss metric
#: needs (the manuscript's predicate-gated rare-event surface).
_LABEL_ID_OF: dict[str, int] = {name: idx for idx, name in ATTACK_LABEL_REGISTRY.items()}
_TARGETED_TAIL_ID: int = _LABEL_ID_OF["targeted_tail"]

#: Diagnostic-pooled cell provenance. The pooled view exists ONLY so the
#: Sprint-6.3 RQ2-G2 directional ablation contrast has a single-number handle;
#: it is never a reported headline (the stratified cells are).
_POOLED_NOTE = (
    "Pooled across all strata for the RQ2-G2 directional ablation contrast "
    "only. Never a reported headline number; the stratified cells are the "
    "result (manuscript Sec. VI: never pool into a single accuracy number)."
)


class DriverError(RuntimeError):
    """The detection-eval driver could not resolve its inputs."""


# ---------------------------------------------------------------------------
# Git provenance (identical contract to 03_train_verifier._git_commit_hash)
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
# Scenario_tuple accessors + stratum resolvers (pure; torch-free)
# ---------------------------------------------------------------------------


def _scenario_tuple(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    tup = entry.get("scenario_tuple", {})
    return tup if isinstance(tup, Mapping) else {}


def _scenario_attack(entry: Mapping[str, Any]) -> str:
    attack = _scenario_tuple(entry).get("attack")
    return str(attack) if attack is not None else "null"


def _seed_of(entry: Mapping[str, Any]) -> int:
    seed = _scenario_tuple(entry).get("seed")
    try:
        return int(seed)
    except (TypeError, ValueError):
        return -1


def _scalar_str(value: Any) -> str:
    """Stable string form of a scalar scenario_tuple field (``na`` for None)."""
    return "na" if value is None else str(value)


def _channel_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("channel"))


def _attack_family_stratum(tup: Mapping[str, Any]) -> str:
    return attack_family(str(tup.get("attack") or "null"))


def _strength_stratum(tup: Mapping[str, Any]) -> str:
    """``<strength_field>=<strength_value>`` (or ``na``), stable across re-runs.

    ``strength_field`` names the swept axis (``over_db`` / ``p_flip`` /
    ``ri_delta`` / ...) and ``strength_value`` the magnitude. Floats are rounded
    to the same 9-place precision the split block key uses, so a ``yaml``
    binary-fraction quantization cannot spuriously fork one strength into two.
    """
    value = tup.get("strength_value")
    if value is None:
        return "na"
    if isinstance(value, float):
        value = round(value, 9)
    vstr = f"{value:g}" if isinstance(value, (int | float)) else str(value)
    field = tup.get("strength_field")
    return f"{field}={vstr}" if field else vstr


def _baseline_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("baseline"))


def _traffic_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("traffic"))


#: Config stratify-axis name -> resolver over a scenario_tuple. Adding a new
#: stratification axis is a resolver entry here + a ``detection.stratify_by``
#: YAML edit -- no driver-body change (the "tuning is YAML" mandate).
_STRATUM_RESOLVERS: dict[str, Any] = {
    "channel": _channel_stratum,
    "attack_family": _attack_family_stratum,
    "strength": _strength_stratum,
    "baseline_controller": _baseline_stratum,
    "traffic_profile": _traffic_stratum,
}


def _validate_stratify_by(stratify_by: Sequence[str]) -> None:
    unknown = [ax for ax in stratify_by if ax not in _STRATUM_RESOLVERS]
    if unknown:
        raise DriverError(
            f"unknown stratify axes {unknown!r}; known: {sorted(_STRATUM_RESOLVERS)!r}. "
            "Add a resolver in scripts/04_eval_detection.py to introduce a new axis."
        )


def _stratum_of_tuple(tup: Mapping[str, Any], stratify_by: Sequence[str]) -> dict[str, str]:
    """Resolve one scenario_tuple to its ``axis -> value`` stratum dict."""
    return {ax: _STRATUM_RESOLVERS[ax](tup) for ax in stratify_by}


def _stratum_of_vignette(attack: str, stratify_by: Sequence[str]) -> dict[str, str]:
    """Stratum for a vignette preview: family is known, other axes sentinel.

    The previews carry no manifest ``scenario_tuple``, so only
    ``attack_family`` is grounded; every other axis is a ``vignette`` sentinel.
    This keeps the LFS-free smoke path honest (it never fabricates a channel /
    strength label it does not have) while still exercising real multi-family
    cell formation.
    """
    fam = attack_family(attack)
    return {ax: (fam if ax == "attack_family" else "vignette") for ax in stratify_by}


def _stratum_key_str(stratum: Mapping[str, str], stratify_by: Sequence[str]) -> str:
    """Stable, sortable JSON map key: ``axis=value|axis=value|...``."""
    return "|".join(f"{ax}={stratum[ax]}" for ax in stratify_by)


# ---------------------------------------------------------------------------
# Pure stratified aggregation core (torch-free; unit-testable without the
# LFS archive -- Sprint-6.1 DoD).
# ---------------------------------------------------------------------------


def stratified_detection_cells(
    *,
    scores: np.ndarray,
    labels: np.ndarray,
    attack_label_id: np.ndarray,
    scenario_index: np.ndarray,
    strata_by_position: Sequence[Mapping[str, str]],
    stratify_by: Sequence[str],
    theta: float,
    ece_bins: int,
    min_verdicts_floor: int,
    bootstrap_resamples: int,
    ci_level: float,
    oracle_mediated: bool,
    precision: int = _METRIC_PRECISION,
) -> dict[str, Any]:
    """Group slots into stratum cells and evaluate every Sprint-6.1 KPI per cell.

    ``strata_by_position[k]`` is the stratum dict of the ``k``-th scenario in
    the bundle's assembly order; ``scenario_index[i]`` maps slot ``i`` to that
    position. All slots of one scenario share a stratum, so a scenario never
    straddles two cells and ``scenario_index`` is a valid episode grouping
    inside every cell. Returns ``{"cells": {...}, "diagnostic_pooled": {...}}``;
    the pooled cell is flagged diagnostic-only (RQ2-G2 handle, never a headline).
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    attack_label_id = np.asarray(attack_label_id).reshape(-1)
    scenario_index = np.asarray(scenario_index).reshape(-1)

    # Per-scenario key computed once, then broadcast to slots (PERF: O(scenarios)
    # dict->str work rather than O(slots)).
    position_keys = [_stratum_key_str(s, stratify_by) for s in strata_by_position]
    key_of_position = np.asarray(position_keys, dtype=object)
    slot_keys = key_of_position[scenario_index]

    cells: dict[str, Any] = {}
    for key in sorted(set(position_keys)):
        sel = np.nonzero(slot_keys == key)[0]
        if sel.size == 0:
            continue
        report = evaluate_detection(
            scores[sel],
            labels[sel],
            theta,
            episode_ids=scenario_index[sel],
            attack_label_id=attack_label_id[sel],
            targeted_tail_id=_TARGETED_TAIL_ID,
            n_bins=ece_bins,
            min_verdicts_floor=min_verdicts_floor,
            bootstrap_resamples=bootstrap_resamples,
            ci_level=ci_level,
            oracle_mediated=oracle_mediated,
        )
        stratum = strata_by_position[int(scenario_index[sel[0]])]
        n_scen = int(np.unique(scenario_index[sel]).size)
        cell: dict[str, Any] = {
            "stratum": {ax: stratum[ax] for ax in stratify_by},
            "n_scenarios": n_scen,
        }
        cell.update(report.as_dict(precision))
        cells[key] = cell

    # The pooled cell is a diagnostic-only handle (RQ2-G2 directional contrast),
    # and a percentile/case bootstrap over the full ~1M-slot test set is both the
    # eval's dominant cost and statistically pointless (a CI over a million slots
    # is ~zero width). Report its point estimates with bootstrap suppressed; the
    # exact Wilson proportion CIs still come through for free.
    pooled_report = evaluate_detection(
        scores,
        labels,
        theta,
        episode_ids=scenario_index,
        attack_label_id=attack_label_id,
        targeted_tail_id=_TARGETED_TAIL_ID,
        n_bins=ece_bins,
        min_verdicts_floor=min_verdicts_floor,
        bootstrap_resamples=bootstrap_resamples,
        ci_level=ci_level,
        oracle_mediated=oracle_mediated,
        bootstrap=False,
    )
    pooled: dict[str, Any] = {"diagnostic_only": True, "note": _POOLED_NOTE}
    pooled.update(pooled_report.as_dict(precision))
    return {"cells": cells, "diagnostic_pooled": pooled}


# ---------------------------------------------------------------------------
# Release / split plumbing (reuses the torch-free dataset library)
# ---------------------------------------------------------------------------


def _load_release_or_none(manifest: Path | None) -> Any:
    if manifest is None:
        return None
    try:
        return load_frozen_release(manifest)
    except FrozenReleaseError as exc:
        raise DriverError(f"failed to load frozen release {manifest}: {exc}") from exc


def _entries_by_id(release: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in release.scenarios:
        sid = entry.get("scenario_id")
        if isinstance(sid, str) and sid:
            out[sid] = entry
    return out


def _build_split(release: Any, split_cfg: Any) -> SplitPlan | OODAttackSplit:
    """Build the same split the detector was trained under (from ``split`` cfg)."""
    if split_cfg.mode == "ood":
        return make_ood_attack_split(
            release,
            list(split_cfg.held_out_families),
            seed=split_cfg.seed,
            val_fraction=split_cfg.val_fraction,
            benign_test_fraction=split_cfg.benign_test_fraction,
            block_policy=split_cfg.block_policy,
        )
    return make_splits(
        release,
        folds=split_cfg.folds,
        seed=split_cfg.seed,
        block_policy=split_cfg.block_policy,
    )


def _test_ids(split: SplitPlan | OODAttackSplit, split_cfg: Any) -> list[str]:
    """Return the held-out TEST partition (the leg the detector never saw)."""
    if isinstance(split, OODAttackSplit):
        return list(split.test_ids)
    _train, _val, test_ids = split.train_val_test(split_cfg.test_fold, val_fold=split_cfg.val_fold)
    return test_ids


def _split_kind(split: SplitPlan | OODAttackSplit) -> str:
    return "ood_by_attack_family" if isinstance(split, OODAttackSplit) else "blocked_kfold"


def _samples_from_hdf5(
    release: Any,
    scenario_ids: Sequence[str],
    *,
    window: int,
    harq_history: int | None = None,
    progress_every: int = 500,
) -> list[ScenarioSample]:
    """Load one :class:`ScenarioSample` per held-out test scenario from HDF5."""
    by_id = _entries_by_id(release)
    total = len(scenario_ids)
    samples: list[ScenarioSample] = []
    t0 = time.perf_counter()
    for i, sid in enumerate(scenario_ids):
        entry = by_id.get(sid)
        if entry is None:
            raise DriverError(f"split references unknown scenario_id {sid!r}")
        shard_path = release.resolve_shard_path(entry)
        samples.append(
            load_sample_from_hdf5(
                shard_path,
                scenario_id=sid,
                attack=_scenario_attack(entry),
                seed=_seed_of(entry),
                window=window,
                harq_history=harq_history,
            )
        )
        if progress_every and (i + 1) % progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            eta = (total - (i + 1)) / rate if rate > 0 else float("nan")
            print(f"  [test] {i + 1}/{total} shards ({rate:.0f}/s, ETA {eta:.0f}s)", flush=True)
    return samples


def _infer_attack_from_stem(stem: str) -> str:
    """Map a vignette filename stem to its attack operator (longest-prefix)."""
    candidates = sorted(
        (name for name in _LABEL_ID_OF if name != "null" and stem.startswith(name)),
        key=len,
        reverse=True,
    )
    return candidates[0] if candidates else "null"


def _samples_from_vignettes(
    vignette_dir: Path, *, window: int, harq_history: int | None = None
) -> list[ScenarioSample]:
    """Load a :class:`ScenarioSample` per ``data_samples/*.json`` preview."""
    files = sorted(p for p in vignette_dir.glob("*.json") if p.is_file())
    if not files:
        raise DriverError(f"no vignette JSON files under {vignette_dir}")
    samples: list[ScenarioSample] = []
    for path in files:
        stem = path.stem
        attack = _infer_attack_from_stem(stem)
        is_attacked = 0 if attack == "null" else 1
        try:
            samples.append(
                load_sample_from_vignette(
                    path,
                    scenario_id=stem,
                    attack=attack,
                    is_attacked=is_attacked,
                    attack_label_id=_LABEL_ID_OF.get(attack, 0),
                    window=window,
                    harq_history=harq_history,
                )
            )
        except LoaderError as exc:
            raise DriverError(f"vignette {path.name}: {exc}") from exc
    return samples


def _strata_by_position(
    bundle: Any,
    *,
    release: Any,
    stratify_by: Sequence[str],
) -> list[dict[str, str]]:
    """Stratum dict per scenario in ``bundle`` assembly order.

    HDF5 path: resolved from the manifest ``scenario_tuple``. Vignette path
    (``release is None``): only ``attack_family`` is grounded (the previews
    carry no tuple); the other axes take a ``vignette`` sentinel.
    """
    if release is None:
        return [_stratum_of_vignette(attack, stratify_by) for attack in bundle.scenario_attacks]
    by_id = _entries_by_id(release)
    strata: list[dict[str, str]] = []
    for sid in bundle.scenario_ids:
        entry = by_id.get(sid)
        if entry is None:
            raise DriverError(f"bundle references unknown scenario_id {sid!r}")
        strata.append(_stratum_of_tuple(_scenario_tuple(entry), stratify_by))
    return strata


# ---------------------------------------------------------------------------
# Frozen-threshold + checkpoint loading
# ---------------------------------------------------------------------------


def _checkpoint_stem(name: str, ablation: str, seed: int) -> str:
    return f"{name}__{ablation}__seed{seed}"


def _checkpoint_paths(
    checkpoint_root: Path, name: str, ablation: str, seed: int
) -> dict[str, Path]:
    stem = _checkpoint_stem(name, ablation, seed)
    ablation_dir = checkpoint_root / ablation
    return {
        "checkpoint": ablation_dir / f"{stem}.pt",
        "calibration": ablation_dir / f"{stem}.calibration.json",
    }


def _load_frozen_threshold(calibration_path: Path) -> dict[str, Any]:
    """Read the Sprint-5.4 frozen operating point (``theta_trust`` et al.).

    Returns the ``theta_trust``, the targeted-tail ``predicate_k`` (RQ2-G3), and
    the ``oracle_mediated`` flag (RQ2-G4) recorded when the threshold was frozen.
    Fail-loud: a missing / malformed calibration JSON means the checkpoint is not
    Phase-6-usable, not something to skip silently.
    """
    if not calibration_path.is_file():
        raise DriverError(
            f"frozen calibration not found: {calibration_path}\n"
            "  Freeze it first (scripts/03_train_verifier.py runs Sprint 5.4 "
            "calibration after training, or use --calibrate-only)."
        )
    try:
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DriverError(f"malformed calibration JSON {calibration_path}: {exc}") from exc
    if "theta_trust" not in payload:
        raise DriverError(f"calibration JSON {calibration_path} has no 'theta_trust'")
    tail = payload.get("targeted_tail", {})
    return {
        "theta_trust": float(payload["theta_trust"]),
        "targeted_tail_predicate_k": (
            tail.get("predicate_k") if isinstance(tail, Mapping) else None
        ),
        "oracle_mediated": payload.get("oracle_mediated"),
        "calibration_ablation": payload.get("ablation"),
    }


def _score_checkpoint(checkpoint_path: Path, bundle: Any) -> dict[str, Any]:
    """Load a trained MoE checkpoint and score ``bundle`` (lazy torch).

    Rebuilds the model from the checkpoint's recorded config and applies the
    ablation's stream mask -- the same load contract as
    :func:`verifier.calibrate.calibrate_checkpoint`, so the forward pass is
    single-sourced. Returns the per-slot fused trust ``z_t`` plus the resolved
    ablation, the training-split mode (for the leakage warning), and the model's
    own oracle-mediation flag.
    """
    import torch

    from verifier.models import VerifierConfig, ZTCSIVerifier
    from verifier.train import score_bundle

    if not checkpoint_path.is_file():
        raise DriverError(
            f"checkpoint not found: {checkpoint_path}\n"
            "  Train it first (scripts/03_train_verifier.py) or check that "
            "--checkpoint-root / --config / --ablation / --seeds match the "
            "training run that produced it."
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or "state_dict" not in payload:
        raise DriverError(
            f"{checkpoint_path}: expected a dict with a 'state_dict' key (train_verifier output)"
        )
    provenance = payload.get("provenance", {}) or {}
    model_cfg = provenance.get("config", {}).get("model", {})
    train_split_mode = provenance.get("config", {}).get("split", {}).get("mode")
    ablation = provenance.get("ablation") or "unknown"

    model = ZTCSIVerifier(VerifierConfig(**model_cfg) if model_cfg else VerifierConfig())
    model.load_state_dict(payload["state_dict"])
    model.eval()
    if int(bundle.x.shape[1]) != int(model.n_features):
        raise DriverError(
            f"{checkpoint_path}: checkpoint expects {int(model.n_features)} features "
            f"(model.harq_history={model.config.harq_history!r}) but the test bundle "
            f"carries {int(bundle.x.shape[1])}. Pass a --config whose model.harq_history "
            "matches the training run that produced this checkpoint."
        )
    stream_mask = model.stream_mask_for(ablation)
    scores = score_bundle(model, bundle, stream_mask=stream_mask)
    return {
        "scores": np.asarray(scores, dtype=np.float64).reshape(-1),
        "ablation": ablation,
        "train_split_mode": train_split_mode,
        "oracle_mediated": bool(model.oracle_mediated(stream_mask)),
    }


# ---------------------------------------------------------------------------
# Config resolution (lazy torch: verifier.train pulls verifier.models)
# ---------------------------------------------------------------------------


def _load_base_config(config_path: Path) -> Any:
    from verifier.train import TrainConfigError, load_experiment_config

    try:
        return load_experiment_config(config_path)
    except (TrainConfigError, OSError) as exc:
        raise DriverError(f"bad config {config_path}: {exc}") from exc


def _resolve_ablation_configs(base_cfg: Any, ablation_arg: str, config_dir: Path) -> list[Any]:
    """Resolve the ablation grid the same way 03_train_verifier does.

    When the requested ablation matches the loaded config's own ablation,
    the config is used VERBATIM -- preserving its ``name:`` so sibling
    configs (e.g. full_fusion_harq_hist{5,10,20}) resolve their own
    checkpoint stems instead of the frozen full_fusion detector's. Only a
    genuinely different requested ablation rewrites name/ablation. ``all``
    loads each sibling ``configs/verifier/<ablation>.yaml`` so every cell
    keeps its own (possibly tuned) detection / calibration knobs.
    """
    from verifier.ablations import ABLATION_NAMES
    from verifier.train import load_experiment_config

    if ablation_arg != _ABLATION_ALL_TOKEN:
        if ablation_arg == base_cfg.resolved_ablation():
            return [base_cfg]
        return [_with_ablation(base_cfg, ablation_arg)]
    configs: list[Any] = []
    for name in ABLATION_NAMES:
        sibling = config_dir / f"{name}.yaml"
        configs.append(
            load_experiment_config(sibling) if sibling.is_file() else _with_ablation(base_cfg, name)
        )
    return configs


def _with_ablation(cfg: Any, ablation: str) -> Any:
    from dataclasses import replace

    raw = dict(cfg.raw)
    raw["ablation"] = ablation
    raw["name"] = ablation
    return replace(cfg, name=ablation, ablation=ablation, raw=raw)


# ---------------------------------------------------------------------------
# Per-(ablation, seed) evaluation
# ---------------------------------------------------------------------------


def _evaluate_ablation_seed(
    *,
    cfg: Any,
    seed: int,
    checkpoint_root: Path,
    test_bundle: Any,
    strata_by_position: Sequence[Mapping[str, str]],
    split_kind: str,
) -> dict[str, Any]:
    """Score one ``(ablation, seed)`` checkpoint at its frozen theta and stratify."""
    ablation = cfg.resolved_ablation()
    paths = _checkpoint_paths(checkpoint_root, cfg.name, ablation, seed)
    frozen = _load_frozen_threshold(paths["calibration"])
    theta = frozen["theta_trust"]

    scored = _score_checkpoint(paths["checkpoint"], test_bundle)

    if scored["train_split_mode"] is not None and scored["train_split_mode"] != cfg.split.mode:
        print(
            f"  WARNING [{ablation} seed{seed}]: checkpoint was trained under "
            f"split.mode={scored['train_split_mode']!r} but this eval uses "
            f"split.mode={cfg.split.mode!r}. Scoring a checkpoint on a split it "
            "was not trained under risks train/test leakage. Check --config.",
            flush=True,
        )

    oracle_mediated = bool(scored["oracle_mediated"])
    det = cfg.detection
    result = stratified_detection_cells(
        scores=scored["scores"],
        labels=test_bundle.y,
        attack_label_id=test_bundle.attack_label_id,
        scenario_index=test_bundle.scenario_index,
        strata_by_position=strata_by_position,
        stratify_by=det.stratify_by,
        theta=theta,
        ece_bins=cfg.calibration.ece_bins,
        min_verdicts_floor=det.min_verdicts_floor,
        bootstrap_resamples=det.bootstrap_resamples,
        ci_level=det.ci_level,
        oracle_mediated=oracle_mediated,
    )

    return {
        "frozen_theta_trust": round(float(theta), _METRIC_PRECISION),
        "targeted_tail_predicate_k": frozen["targeted_tail_predicate_k"],
        "oracle_mediated": oracle_mediated,
        "calibration_oracle_mediated": frozen["oracle_mediated"],
        "checkpoint": str(paths["checkpoint"]),
        "calibration": str(paths["calibration"]),
        "split_kind": split_kind,
        "n_test_scenarios": int(test_bundle.n_scenarios),
        "n_test_slots": int(test_bundle.n_slots),
        "min_verdicts_floor": int(det.min_verdicts_floor),
        "bootstrap_resamples": int(det.bootstrap_resamples),
        "ci_level": round(float(det.ci_level), _METRIC_PRECISION),
        "ece_bins": int(cfg.calibration.ece_bins),
        "cells": result["cells"],
        "diagnostic_pooled": result["diagnostic_pooled"],
    }


# ---------------------------------------------------------------------------
# Test-bundle assembly
# ---------------------------------------------------------------------------


def _build_test_bundle(
    *,
    release: Any,
    vignette_dir: Path | None,
    base_cfg: Any,
) -> tuple[Any, list[dict[str, str]], str, dict[str, Any]]:
    """Build (test_bundle, strata_by_position, split_kind, split_provenance)."""
    window = base_cfg.split.window
    # Sprint R1.4: the test bundle must carry the same feature contract as
    # the checkpoints under eval; the sibling history-window runs pass a
    # config whose model.harq_history matches their training run.
    harq_history = base_cfg.model.harq_history
    stratify_by = base_cfg.detection.stratify_by
    _validate_stratify_by(stratify_by)

    if release is not None:
        split = _build_split(release, base_cfg.split)
        test_ids = _test_ids(split, base_cfg.split)
        if not test_ids:
            raise DriverError("split produced an empty held-out test set")
        print(
            f"loading {len(test_ids)} held-out test shards "
            "(this reads HDF5 off disk; progress every 500)...",
            flush=True,
        )
        samples = _samples_from_hdf5(release, test_ids, window=window, harq_history=harq_history)
        bundle = build_bundle(samples, window=window, harq_history=harq_history)
        strata = _strata_by_position(bundle, release=release, stratify_by=stratify_by)
        split_prov = split.provenance()
        split_prov["partition"] = "test"
        split_prov["n_test_scenarios"] = len(test_ids)
        split_prov["n_test_slots"] = int(bundle.n_slots)
        split_prov["test_positive_rate"] = round(float(bundle.positive_rate), 6)
        return bundle, strata, _split_kind(split), split_prov

    if vignette_dir is None:
        raise DriverError("no manifest and no vignette-dir; nothing to evaluate")
    samples = _samples_from_vignettes(vignette_dir, window=window, harq_history=harq_history)
    bundle = build_bundle(samples, window=window, harq_history=harq_history)
    strata = _strata_by_position(bundle, release=None, stratify_by=stratify_by)
    split_prov = {
        "kind": "vignette_preview_smoke",
        "partition": "all_vignettes",
        "n_test_scenarios": int(bundle.n_scenarios),
        "n_test_slots": int(bundle.n_slots),
        "test_positive_rate": round(float(bundle.positive_rate), 6),
        "window": window,
        "harq_history": harq_history,
    }
    return bundle, strata, "vignette_preview_smoke", split_prov


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6 Sprint 6.2 Zero-Trust CSI Verifier stratified detection "
            "eval driver. Freezes each ablation's theta_trust and replays the "
            "held-out test partition through the frozen Wheatley-CSI v1.2 "
            "release (or the LFS-free vignette-preview smoke path), emitting "
            "results/rq2/detection_metrics.json stratified by channel x "
            "attack_family x strength x baseline_controller x traffic_profile."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Path to the frozen release archive (wheatley_csi_v1__<short-sha>.json) "
            "or manifest.json. Required unless --vignette-dir is given."
        ),
    )
    parser.add_argument(
        "--vignette-dir",
        type=Path,
        default=None,
        help=(
            "Score data_samples/*.json vignette previews as the test set "
            "(LFS-free smoke path). Mutually exclusive with --manifest."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "verifier" / "full_fusion.yaml",
        help=(
            "Verifier experiment config YAML (its split / detection / calibration "
            "knobs). With --ablation all, each sibling configs/verifier/"
            "<ablation>.yaml is loaded instead."
        ),
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full_fusion",
        help=(
            "Ablation cell to evaluate, or 'all' for the full Sec. VI grid "
            "(srs_dmrs_only, four_stage_spatial_only, reported_only, harq_only, "
            "olla_salad_state_only, full_fusion)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of seeds to evaluate per ablation (seeds 0..N-1).",
    )
    parser.add_argument(
        "--seed-list",
        type=str,
        default=None,
        help=(
            "Comma-separated explicit seed indices to evaluate (e.g. '0,3'), "
            "overriding --seeds. Enables dispatching (ablation, seed) pairs as "
            "parallel processes that share one --pairs-dir; a final --ablation "
            "all run then assembles the fragments without recomputing."
        ),
    )
    parser.add_argument(
        "--pairs-dir",
        type=Path,
        default=None,
        help=(
            "Directory for per-(ablation, seed) fragment checkpoints (default "
            "<output>/_pairs/). Each completed pair is written here atomically "
            "the moment it finishes, so a crash loses at most the in-flight "
            "pair; reruns resume by loading matching fragments."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Ignore existing pair fragments and recompute every (ablation, "
            "seed) pair. REQUIRED for the RQ2 byte-equality replay gate: a "
            "resumed run reuses fragments, so it is not an independent "
            "recompute and cannot certify determinism."
        ),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help=(
            "Root holding <ablation>/<name>__<ablation>__seed<k>.pt checkpoints "
            "and their .calibration.json siblings. Defaults to "
            "results/checkpoints/verifier/."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output dir for the metrics JSON + emit_summary.json. Defaults to results/rq2/.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=_DEFAULT_OUTPUT_NAME,
        help=(
            "Metrics JSON filename (default detection_metrics.json). Use a "
            "distinct name (e.g. detection_metrics_ood.json) for an OOD-split run "
            "so it does not clobber the blocked-kfold headline."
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
            "Resolve the split + expected checkpoint/calibration paths and write "
            "the emit summary WITHOUT reading shards, loading torch, or scoring "
            "(fast plumbing check)."
        ),
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help=(
            "Assemble the metrics JSON purely from complete pair fragments: "
            "no HDF5 shard reads, no bundle build, no torch scoring. Every "
            "(ablation, seed) pair MUST have a provenance-matched fragment in "
            "--pairs-dir or the run fails loud listing the missing pairs "
            "(never silently recomputes). The two bundle-derived split fields "
            "(n_test_slots from the fragments, test_positive_rate from "
            "--split-prov-from) are cross-checked so the output is "
            "byte-identical to a full run. Peak memory is a few hundred MB "
            "of JSON instead of the full test bundle (Sprint R3.3 assembly "
            "crash-surface reduction)."
        ),
    )
    parser.add_argument(
        "--split-prov-from",
        type=Path,
        default=None,
        help=(
            "--assemble-only source for the bundle-derived split field "
            "test_positive_rate: a previously emitted detection metrics JSON "
            "whose 'split' block is cross-validated field-by-field against "
            "the manifest-recomputed provenance before the single "
            "non-recomputable float is reused. Defaults to the existing "
            "<output>/<output-name> if present."
        ),
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Emit-summary + main
# ---------------------------------------------------------------------------


def _resolve_output_dir(output: Path | None) -> Path:
    return output if output is not None else _REPO_ROOT / "results" / "rq2"


def _resolve_checkpoint_root(checkpoint_root: Path | None) -> Path:
    if checkpoint_root is not None:
        return checkpoint_root
    return _REPO_ROOT / "results" / "checkpoints" / "verifier"


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Per-(ablation, seed) fragment checkpointing (crash-resume; Sprint R3.3)
# ---------------------------------------------------------------------------
#
# The stratified bootstrap makes each (ablation, seed) pair hours of CPU work,
# and detection_metrics.json is only written after the full grid completes, so
# a crash at pair k previously lost pairs 0..k-1. Each completed pair is now
# written to <pairs_dir>/pair__<ablation>__<split_kind>__seed<k>.json the
# moment _evaluate_ablation_seed returns (atomic tmp + os.replace, so a crash
# mid-write never leaves a truncated fragment). On startup, fragments whose
# provenance matches (dataset short-SHA, split kind, checkpoint path, frozen
# theta source) are loaded and their pairs skipped. The assembled
# detection_metrics.json is byte-identical to a fresh full run because
# fragments carry the exact per-pair report dicts. Statistics are untouched.

_PAIR_FRAGMENT_SCHEMA = "r3_3.pair_fragment.v1"


def _resolve_pairs_dir(pairs_dir: Path | None, output_dir: Path) -> Path:
    return pairs_dir if pairs_dir is not None else output_dir / "_pairs"


def _pair_fragment_path(pairs_dir: Path, ablation: str, split_kind: str, seed: int) -> Path:
    return pairs_dir / f"pair__{ablation}__{split_kind}__seed{seed}.json"


def _write_pair_fragment(
    pairs_dir: Path,
    *,
    ablation: str,
    split_kind: str,
    seed: int,
    dataset_short_sha: str,
    report: Mapping[str, Any],
) -> Path:
    path = _pair_fragment_path(pairs_dir, ablation, split_kind, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": _PAIR_FRAGMENT_SCHEMA,
        "ablation": ablation,
        "split_kind": split_kind,
        "seed": int(seed),
        "dataset_short_sha": dataset_short_sha,
        "report": dict(report),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load_pair_fragment(
    pairs_dir: Path,
    *,
    ablation: str,
    split_kind: str,
    seed: int,
    dataset_short_sha: str,
    expected_checkpoint: Path,
) -> dict[str, Any] | None:
    """Return the fragment's report if present AND provenance-matched, else None.

    A fragment is reused only when its schema tag, dataset short-SHA, and the
    checkpoint path recorded inside the report all match this dispatch, so a
    fragment produced against a different release or a retrained detector is
    never silently merged (fail toward recompute, with a loud stale warning).
    """
    path = _pair_fragment_path(pairs_dir, ablation, split_kind, seed)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  WARNING: unreadable pair fragment {path} ({exc}); recomputing.", flush=True)
        return None
    report = payload.get("report")
    stale: list[str] = []
    if payload.get("schema") != _PAIR_FRAGMENT_SCHEMA:
        stale.append(f"schema={payload.get('schema')!r}")
    if payload.get("dataset_short_sha") != dataset_short_sha:
        stale.append(f"dataset_short_sha={payload.get('dataset_short_sha')!r}")
    if not isinstance(report, dict):
        stale.append("report_missing")
    elif report.get("checkpoint") != str(expected_checkpoint):
        stale.append(f"checkpoint={report.get('checkpoint')!r}")
    if stale:
        print(
            f"  WARNING: stale pair fragment {path.name} ({', '.join(stale)}); recomputing.",
            flush=True,
        )
        return None
    return report


def _dry_run_grid(
    *,
    configs: Sequence[Any],
    seeds: int,
    checkpoint_root: Path,
) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    for cfg in configs:
        ablation = cfg.resolved_ablation()
        for seed in range(seeds):
            paths = _checkpoint_paths(checkpoint_root, cfg.name, ablation, seed)
            grid.append(
                {
                    "ablation": ablation,
                    "name": cfg.name,
                    "seed": seed,
                    "config_hash": cfg.config_hash(),
                    "checkpoint": str(paths["checkpoint"]),
                    "calibration": str(paths["calibration"]),
                    "checkpoint_present": paths["checkpoint"].is_file(),
                    "calibration_present": paths["calibration"].is_file(),
                    "dry_run": True,
                }
            )
    return grid


def _make_summary(
    *,
    git_commit: str,
    dataset_short_sha: str,
    release: Any,
    config_path: Path,
    ablation_arg: str,
    seeds: int,
    dry_run: bool,
    split_prov: dict[str, Any],
    stratify_by: Sequence[str],
    metrics_name: str,
    n_cells_evaluated: int,
    t_start: float,
) -> dict[str, Any]:
    return {
        "phase": 6,
        "sprint": "6.2",
        "task": "verifier_detection_eval",
        "git_commit": git_commit,
        "dataset_short_sha": dataset_short_sha,
        "data_path": "hdf5" if release is not None else "vignette_preview",
        "config": str(Path(config_path).resolve()),
        "ablation_arg": ablation_arg,
        "seeds": seeds,
        "dry_run": bool(dry_run),
        "metrics_json": metrics_name,
        "split": split_prov,
        "stratify_by": list(stratify_by),
        "n_ablation_seed_cells": n_cells_evaluated,
        "wall_clock_s": round(time.perf_counter() - t_start, 3),
    }


# ---------------------------------------------------------------------------
# Fragment-only assembly (--assemble-only; Sprint R3.3 crash-surface fix)
# ---------------------------------------------------------------------------
#
# The R3.3 assembly incidents all struck during or after the 5,568-shard HDF5
# load that the normal path performs even when EVERY pair resumes from a
# fragment and zero scoring happens. This path removes that load entirely:
# the split is rebuilt from the manifest alone (ids + provenance, no shard
# reads), the per-pair reports come verbatim from the fragments, and the two
# split fields only a built bundle can produce are recovered fail-loud:
#
#   * n_test_slots        -- stamped into every fragment report; all reports
#                            in the grid must agree or assembly aborts.
#   * test_positive_rate  -- read from --split-prov-from (a previously
#                            emitted metrics JSON), accepted ONLY after every
#                            other field of that file's 'split' block matches
#                            the manifest-recomputed provenance exactly.
#
# The emitted payload is byte-identical to a full run over the same
# fragments (the fragments carry the exact report dicts; sort_keys
# normalizes ordering), so the RQ2 byte-equality gate is preserved.


def _assemble_split_prov_reference(
    ref_path: Path,
    *,
    recomputed: Mapping[str, Any],
) -> float:
    """Return ``test_positive_rate`` from ``ref_path`` after cross-validation.

    Every key present in ``recomputed`` must exist in the reference file's
    ``split`` block with an equal value; any disagreement aborts (a corrupted
    or wrong-release reference must never contribute even one float).
    """
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DriverError(f"--split-prov-from {ref_path}: unreadable ({exc})") from exc
    split_block = ref.get("split")
    if not isinstance(split_block, Mapping):
        raise DriverError(f"--split-prov-from {ref_path}: no 'split' object")
    mismatches = [
        f"{key}: reference={split_block.get(key)!r} != recomputed={value!r}"
        for key, value in recomputed.items()
        if split_block.get(key) != value
    ]
    if mismatches:
        raise DriverError(
            f"--split-prov-from {ref_path}: 'split' block disagrees with the "
            "manifest-recomputed provenance; refusing to reuse it:\n  " + "\n  ".join(mismatches)
        )
    rate = split_block.get("test_positive_rate")
    if not isinstance(rate, float):
        raise DriverError(
            f"--split-prov-from {ref_path}: 'split.test_positive_rate' missing "
            f"or non-float ({rate!r})"
        )
    return rate


def _assemble_only(
    *,
    args: argparse.Namespace,
    base_cfg: Any,
    configs: Sequence[Any],
    release: Any,
    seed_indices: Sequence[int],
    git_commit: str,
    output_dir: Path,
    checkpoint_root: Path,
    t_start: float,
) -> int:
    """Emit the metrics JSON from complete fragments; never load shards."""
    if release is None:
        raise DriverError("--assemble-only requires --manifest (no vignette path)")
    _validate_stratify_by(base_cfg.detection.stratify_by)

    split = _build_split(release, base_cfg.split)
    test_ids = _test_ids(split, base_cfg.split)
    if not test_ids:
        raise DriverError("split produced an empty held-out test set")
    split_kind = _split_kind(split)
    pairs_dir = _resolve_pairs_dir(args.pairs_dir, output_dir)

    detection_grid: dict[str, Any] = {}
    missing: list[str] = []
    n_slots_seen: set[int] = set()
    n_cells = 0
    for cfg in configs:
        ablation = cfg.resolved_ablation()
        detection_grid.setdefault(ablation, {}).setdefault(split_kind, {})
        for seed in seed_indices:
            expected_ckpt = _checkpoint_paths(checkpoint_root, cfg.name, ablation, seed)[
                "checkpoint"
            ]
            report = _load_pair_fragment(
                pairs_dir,
                ablation=ablation,
                split_kind=split_kind,
                seed=seed,
                dataset_short_sha=args.dataset_short_sha,
                expected_checkpoint=expected_ckpt,
            )
            if report is None:
                missing.append(_pair_fragment_path(pairs_dir, ablation, split_kind, seed).name)
                continue
            if int(report.get("n_test_scenarios", -1)) != len(test_ids):
                raise DriverError(
                    f"fragment {ablation} seed{seed}: n_test_scenarios="
                    f"{report.get('n_test_scenarios')!r} != manifest split "
                    f"({len(test_ids)}); fragment is from a different split"
                )
            n_slots_seen.add(int(report["n_test_slots"]))
            print(f"assembling {ablation} (seed {seed}) from pair fragment.", flush=True)
            detection_grid[ablation][split_kind][f"seed_{seed}"] = report
            n_cells += 1

    if missing:
        raise DriverError(
            f"--assemble-only: {len(missing)} pair fragment(s) missing or "
            "provenance-stale under "
            f"{pairs_dir} (this mode NEVER recomputes):\n  " + "\n  ".join(sorted(missing))
        )
    if len(n_slots_seen) != 1:
        raise DriverError(
            f"fragments disagree on n_test_slots ({sorted(n_slots_seen)}); "
            "mixed-provenance fragments cannot be assembled"
        )

    split_prov = split.provenance()
    split_prov["partition"] = "test"
    split_prov["n_test_scenarios"] = len(test_ids)
    split_prov["n_test_slots"] = n_slots_seen.pop()
    ref_path = args.split_prov_from
    if ref_path is None:
        candidate = output_dir / args.output_name
        if candidate.is_file():
            ref_path = candidate
    if ref_path is None:
        raise DriverError(
            "--assemble-only: no --split-prov-from given and no existing "
            f"{output_dir / args.output_name} to reuse. Point --split-prov-from "
            "at any previously emitted detection metrics JSON for this release "
            "(the 'split' block is cross-validated before its "
            "test_positive_rate is reused), or run once without "
            "--assemble-only to build the bundle."
        )
    split_prov["test_positive_rate"] = _assemble_split_prov_reference(
        ref_path, recomputed=split_prov
    )

    payload = {
        "phase": 6,
        "sprint": "6.2",
        "task": "verifier_detection_eval",
        "git_commit": git_commit,
        "dataset_short_sha": args.dataset_short_sha,
        "data_path": "hdf5",
        "config": str(Path(args.config).resolve()),
        "ablation_arg": args.ablation,
        "seeds": args.seeds,
        "split": split_prov,
        "stratify_by": list(base_cfg.detection.stratify_by),
        "detection_grid": detection_grid,
    }
    metrics_path = _write_json(output_dir / args.output_name, payload)

    summary = _make_summary(
        git_commit=git_commit,
        dataset_short_sha=args.dataset_short_sha,
        release=release,
        config_path=args.config,
        ablation_arg=args.ablation,
        seeds=args.seeds,
        dry_run=False,
        split_prov=split_prov,
        stratify_by=base_cfg.detection.stratify_by,
        metrics_name=args.output_name,
        n_cells_evaluated=n_cells,
        t_start=t_start,
    )
    summary["seed_indices"] = list(seed_indices)
    summary["pairs_dir"] = str(pairs_dir)
    summary["pairs_resumed"] = int(n_cells)
    summary["pairs_computed"] = 0
    summary["resume_enabled"] = True
    summary["assemble_only"] = True
    summary["split_prov_from"] = str(ref_path)
    _write_json(output_dir / "emit_summary.json", summary)
    print(
        f"assembled {n_cells} (ablation, seed) cell(s) from fragments over "
        f"{len(test_ids)} held-out test scenarios (0 shard reads); "
        f"metrics -> {metrics_path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if (args.manifest is None) == (args.vignette_dir is None):
        print(
            "error: provide exactly one of --manifest (HDF5 replay) or "
            "--vignette-dir (LFS-free smoke path)",
            file=sys.stderr,
        )
        return 2
    if args.seed_list is not None:
        try:
            seed_indices = sorted({int(tok) for tok in args.seed_list.split(",") if tok.strip()})
        except ValueError:
            print(
                f"error: --seed-list must be comma-separated ints, got {args.seed_list!r}",
                file=sys.stderr,
            )
            return 2
        if not seed_indices or any(s < 0 for s in seed_indices):
            print(
                f"error: --seed-list must be non-negative ints, got {args.seed_list!r}",
                file=sys.stderr,
            )
            return 2
    else:
        if args.seeds < 1:
            print(f"error: --seeds must be >= 1, got {args.seeds}", file=sys.stderr)
            return 2
        seed_indices = list(range(args.seeds))

    t_start = time.perf_counter()
    git_commit = _git_commit_hash()
    output_dir = _resolve_output_dir(args.output)
    checkpoint_root = _resolve_checkpoint_root(args.checkpoint_root)
    config_dir = Path(args.config).resolve().parent

    try:
        base_cfg = _load_base_config(args.config)
        configs = _resolve_ablation_configs(base_cfg, args.ablation, config_dir)
    except DriverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        release = _load_release_or_none(args.manifest)
    except DriverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # --- Fragment-only assembly: no shard reads, no scoring, fail-loud. -------
    if args.assemble_only:
        if args.dry_run or args.no_resume or args.vignette_dir is not None:
            print(
                "error: --assemble-only is incompatible with --dry-run, "
                "--no-resume, and --vignette-dir",
                file=sys.stderr,
            )
            return 2
        try:
            return _assemble_only(
                args=args,
                base_cfg=base_cfg,
                configs=configs,
                release=release,
                seed_indices=seed_indices,
                git_commit=git_commit,
                output_dir=output_dir,
                checkpoint_root=checkpoint_root,
                t_start=t_start,
            )
        except (DriverError, SplitError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    # --- Dry run: resolve split + checkpoint paths WITHOUT torch or shards. ----
    if args.dry_run:
        try:
            _validate_stratify_by(base_cfg.detection.stratify_by)
            if release is not None:
                split = _build_split(release, base_cfg.split)
                test_ids = _test_ids(split, base_cfg.split)
                split_prov = split.provenance()
                split_prov["partition"] = "test"
                split_prov["n_test_scenarios"] = len(test_ids)
            else:
                files = sorted(p for p in args.vignette_dir.glob("*.json") if p.is_file())
                split_prov = {
                    "kind": "vignette_preview_smoke",
                    "partition": "all_vignettes",
                    "n_test_scenarios": len(files),
                    "window": base_cfg.split.window,
                }
        except (DriverError, SplitError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        grid = _dry_run_grid(configs=configs, seeds=args.seeds, checkpoint_root=checkpoint_root)
        summary = _make_summary(
            git_commit=git_commit,
            dataset_short_sha=args.dataset_short_sha,
            release=release,
            config_path=args.config,
            ablation_arg=args.ablation,
            seeds=args.seeds,
            dry_run=True,
            split_prov=split_prov,
            stratify_by=base_cfg.detection.stratify_by,
            metrics_name=args.output_name,
            n_cells_evaluated=len(grid),
            t_start=t_start,
        )
        summary["dry_run_grid"] = grid
        summary_path = _write_json(output_dir / "emit_summary.json", summary)
        _print_dry_run_report(split_prov, grid, summary_path)
        return 0

    # --- Real run: build the held-out test bundle once (shared across the ------
    # --- ablation grid; the split is identical for every ablation cell). ------
    try:
        test_bundle, strata, split_kind, split_prov = _build_test_bundle(
            release=release, vignette_dir=args.vignette_dir, base_cfg=base_cfg
        )
    except (DriverError, SplitError, LoaderError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    pairs_dir = _resolve_pairs_dir(args.pairs_dir, output_dir)
    detection_grid: dict[str, Any] = {}
    n_cells = 0
    n_resumed = 0
    for cfg in configs:
        ablation = cfg.resolved_ablation()
        detection_grid.setdefault(ablation, {}).setdefault(split_kind, {})
        for seed in seed_indices:
            expected_ckpt = _checkpoint_paths(checkpoint_root, cfg.name, ablation, seed)[
                "checkpoint"
            ]
            report: dict[str, Any] | None = None
            if not args.no_resume:
                report = _load_pair_fragment(
                    pairs_dir,
                    ablation=ablation,
                    split_kind=split_kind,
                    seed=seed,
                    dataset_short_sha=args.dataset_short_sha,
                    expected_checkpoint=expected_ckpt,
                )
            if report is not None:
                print(f"resuming {ablation} (seed {seed}) from pair fragment.", flush=True)
                n_resumed += 1
            else:
                print(f"evaluating {ablation} (seed {seed}) at frozen theta...", flush=True)
                try:
                    report = _evaluate_ablation_seed(
                        cfg=cfg,
                        seed=seed,
                        checkpoint_root=checkpoint_root,
                        test_bundle=test_bundle,
                        strata_by_position=strata,
                        split_kind=split_kind,
                    )
                except (DriverError, DetectionError) as exc:
                    print(f"error: {ablation} (seed {seed}): {exc}", file=sys.stderr)
                    return 1
                _write_pair_fragment(
                    pairs_dir,
                    ablation=ablation,
                    split_kind=split_kind,
                    seed=seed,
                    dataset_short_sha=args.dataset_short_sha,
                    report=report,
                )
            detection_grid[ablation][split_kind][f"seed_{seed}"] = report
            n_cells += 1

    payload = {
        "phase": 6,
        "sprint": "6.2",
        "task": "verifier_detection_eval",
        "git_commit": git_commit,
        "dataset_short_sha": args.dataset_short_sha,
        "data_path": "hdf5" if release is not None else "vignette_preview",
        "config": str(Path(args.config).resolve()),
        "ablation_arg": args.ablation,
        "seeds": args.seeds,
        "split": split_prov,
        "stratify_by": list(base_cfg.detection.stratify_by),
        "detection_grid": detection_grid,
    }
    # NOTE: no wall_clock here. detection_metrics.json is the reproducibility-
    # gated artifact (Sprint 6.3 RQ2 byte-equality); timing lives only in the
    # emit_summary sidecar so two eval runs produce byte-identical metrics.
    metrics_path = _write_json(output_dir / args.output_name, payload)

    summary = _make_summary(
        git_commit=git_commit,
        dataset_short_sha=args.dataset_short_sha,
        release=release,
        config_path=args.config,
        ablation_arg=args.ablation,
        seeds=args.seeds,
        dry_run=False,
        split_prov=split_prov,
        stratify_by=base_cfg.detection.stratify_by,
        metrics_name=args.output_name,
        n_cells_evaluated=n_cells,
        t_start=t_start,
    )
    summary["seed_indices"] = list(seed_indices)
    summary["pairs_dir"] = str(pairs_dir)
    summary["pairs_resumed"] = int(n_resumed)
    summary["pairs_computed"] = int(n_cells - n_resumed)
    summary["resume_enabled"] = not args.no_resume
    _write_json(output_dir / "emit_summary.json", summary)
    print(
        f"evaluated {n_cells} (ablation, seed) cell(s) over {test_bundle.n_scenarios} "
        f"held-out test scenarios ({n_resumed} resumed from fragments); "
        f"metrics -> {metrics_path}"
    )
    return 0


def _print_dry_run_report(
    split_prov: dict[str, Any], grid: Sequence[dict[str, Any]], summary_path: Path
) -> None:
    print("[DRY RUN] split + checkpoint paths resolved without torch or shard reads.\n")
    print(f"  split kind        : {split_prov.get('kind', '?')}")
    print(f"  partition         : {split_prov.get('partition')}")
    print(f"  test scenarios    : {split_prov.get('n_test_scenarios')}")
    missing = [g for g in grid if not (g["checkpoint_present"] and g["calibration_present"])]
    print(f"\n  would evaluate    : {len(grid)} (ablation, seed) cell(s)")
    if missing:
        print(f"  MISSING artifacts : {len(missing)} cell(s) lack a checkpoint or calibration:")
        for g in missing[:10]:
            flags = []
            if not g["checkpoint_present"]:
                flags.append("no .pt")
            if not g["calibration_present"]:
                flags.append("no .calibration.json")
            print(f"    - {g['ablation']} seed{g['seed']}: {', '.join(flags)}")
        if len(missing) > 10:
            print(f"    ... and {len(missing) - 10} more")
    else:
        print("  all checkpoints + calibrations present.")
    print(f"\nemit summary -> {summary_path}  [DRY RUN]")


if __name__ == "__main__":
    raise SystemExit(main())
