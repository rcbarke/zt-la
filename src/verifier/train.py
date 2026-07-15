"""Zero-Trust CSI Verifier -- supervised training driver (Phase 5 Sprint 5.3).

Implements ``train_verifier(cfg) -> TrainResult`` plus the YAML-backed
experiment-config surface that makes the MoE tunable **by config edit
alone** (``OFFLINE_DEFENSE.md`` Sprint 5.3 / 5.4 / 6.1: "architect so
hyperparameter tuning is YAML changes, not code rewrites"). Every model,
optimization, split, calibration, and detection knob is a field in one of
the nested frozen configs below; the trainer reads them and never hard-codes
a hyperparameter.

Config layering
---------------
:func:`load_experiment_config` reads a ``configs/verifier/*.yaml`` file with
a single ``extends:`` chain (deep-merged base <- override), so the six
ablation configs share one ``_base.yaml`` and only override ``ablation:``.
No Hydra dependency -- plain ``yaml.safe_load`` plus a deterministic deep
merge, matching the repo's existing ``yaml.safe_load`` convention.

Determinism (byte-equality gate)
--------------------------------
Weight init (``VerifierConfig.seed``), the training-batch shuffle, and the
recorded per-epoch history are all seeded, and the training-provenance JSON
is written byte-stable (``sort_keys=True, indent=2``, trailing newline,
metrics rounded to a fixed precision) so two runs at a fixed seed produce
byte-identical provenance -- the hook the Sprint 5.3 re-run gate binds to.
The torch ``state_dict`` checkpoint is not claimed byte-identical (pickle
storage layout); the gate binds to the JSON.

Import discipline
-----------------
Torch is imported **lazily inside** :func:`train_verifier` / :func:`score_bundle`
so ``import verifier.train`` (and the config surface :mod:`verifier.calibrate`
reuses) stays torch-free on a CPU-only host, consistent with
``verifier/__init__.py`` not importing torch (``OFFLINE_DEFENSE.md`` Sec. 0.5).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from verifier.ablations import resolve_ablation
from verifier.models import VerifierConfig

__all__ = [
    "CalibrationConfig",
    "DetectionConfig",
    "ModelConfig",
    "SplitConfig",
    "TrainResult",
    "TrainingConfig",
    "VerifierExperimentConfig",
    "compute_pos_weight",
    "load_experiment_config",
    "merge_configs",
    "score_bundle",
    "train_verifier",
]


class TrainConfigError(ValueError):
    """A verifier experiment config was malformed or contradictory."""


# ---------------------------------------------------------------------------
# Nested config dataclasses (the full YAML-tunable surface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    """MoE architecture knobs (maps 1:1 to :class:`verifier.models.VerifierConfig`).

    ``harq_history`` is the Sprint R1.4 item-5b flag: ``None`` (default)
    trains the frozen v1 17-feature detector; 5/10/20 trains the sibling
    whose HARQ/BLER expert consumes the explicit causal history vector.
    The driver must build the feature bundles with the same setting.
    """

    expert_hidden: int = 16
    gate_hidden: int = 16
    activation: str = "relu"
    dropout: float = 0.0
    seed: int | None = 0
    harq_history: int | None = None

    def __post_init__(self) -> None:
        from verifier.features import HARQ_HISTORY_WINDOWS

        if self.harq_history is not None and self.harq_history not in HARQ_HISTORY_WINDOWS:
            raise TrainConfigError(
                f"model.harq_history must be null or one of {list(HARQ_HISTORY_WINDOWS)!r}, "
                f"got {self.harq_history!r}"
            )

    def to_verifier_config(self) -> VerifierConfig:
        return VerifierConfig(
            expert_hidden=self.expert_hidden,
            gate_hidden=self.gate_hidden,
            activation=self.activation,
            dropout=self.dropout,
            seed=self.seed,
            harq_history=self.harq_history,
        )


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization knobs."""

    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"
    momentum: float = 0.9
    grad_clip_norm: float | None = 5.0
    pos_weight: float | str | None = "auto"
    early_stopping_metric: str = "val_pr_auc"
    early_stopping_patience: int | None = 8
    shuffle: bool = True
    seed: int = 0
    device: str = "cpu"
    metric_precision: int = 8

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise TrainConfigError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise TrainConfigError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise TrainConfigError(f"unknown optimizer {self.optimizer!r}")
        if self.early_stopping_metric not in ("val_loss", "val_pr_auc", "val_roc_auc"):
            raise TrainConfigError(f"unknown early_stopping_metric {self.early_stopping_metric!r}")
        if isinstance(self.pos_weight, str) and self.pos_weight != "auto":
            raise TrainConfigError(f"pos_weight str must be 'auto', got {self.pos_weight!r}")
        if self.device not in ("cpu", "cuda", "auto"):
            raise TrainConfigError(f"device must be cpu/cuda/auto, got {self.device!r}")


@dataclass(frozen=True)
class SplitConfig:
    """Split knobs consumed by :mod:`dataset.wheatley_csi.splits` in the driver."""

    mode: str = "kfold"
    folds: int = 5
    seed: int = 0
    block_policy: str = "pair_group"
    window: int = 10
    test_fold: int = 0
    val_fold: int | None = None
    held_out_families: tuple[str, ...] = ()
    val_fraction: float = 0.2
    benign_test_fraction: float = 0.2

    def __post_init__(self) -> None:
        if self.mode not in ("kfold", "ood"):
            raise TrainConfigError(f"split.mode must be kfold/ood, got {self.mode!r}")
        if self.mode == "ood" and not self.held_out_families:
            raise TrainConfigError("split.mode 'ood' requires held_out_families")
        if self.window < 1:
            raise TrainConfigError(f"split.window must be >= 1, got {self.window}")


@dataclass(frozen=True)
class CalibrationConfig:
    """Threshold-sweep knobs (consumed by Sprint 5.4 :mod:`verifier.calibrate`).

    Carried in the same experiment config so 5.4 is a YAML edit, not a
    config-schema rewrite. Every field is a hyperparameter the Phase-6
    tuning pass may sweep from YAML alone; the calibrator reads them and
    never hard-codes an operating point.

    Attributes
    ----------
    theta_min, theta_max, theta_steps
        Inclusive ``theta_trust`` grid: ``linspace(theta_min, theta_max,
        theta_steps)``. ``theta`` is compared against the fused trust
        ``z_t`` (higher ``z_t`` == lower trust), so the sweep is over the
        authority-gating decision boundary.
    ece_bins
        Equal-width reliability bins over ``[0, 1]`` for the expected
        calibration error.
    objective
        Threshold-selection rule, one of :attr:`_OBJECTIVES`: ``youden_j``
        | ``f1`` | ``balanced_accuracy`` | ``min_fr_at_target_fa``. The
        last is the security operating point -- minimize false-reject
        (self-inflicted DoS) subject to a false-accept ceiling -- and
        requires :attr:`target_false_accept_rate`.
    target_false_accept_rate
        False-accept (missed-tamper) ceiling for the ``min_fr_at_target_fa``
        objective. ``None`` for the unconstrained objectives.
    targeted_tail_predicate_k
        Per-scenario ``predicate.k`` scoping targeted-tail misses to
        event-window slots only (``None`` -> read from the manifest at
        eval time). Recorded in the calibration provenance so the Phase-6
        RQ2-G3 gate can assert event-window slot density.
    metric_precision
        Rounding for the byte-stable calibration JSON (mirrors
        :attr:`TrainingConfig.metric_precision` so the re-run gate binds
        to byte-identical output).
    """

    theta_min: float = 0.0
    theta_max: float = 1.0
    theta_steps: int = 101
    ece_bins: int = 15
    objective: str = "youden_j"
    target_false_accept_rate: float | None = None
    targeted_tail_predicate_k: int | None = None
    metric_precision: int = 8

    #: Threshold-selection objectives the Sprint 5.4 calibrator implements.
    #: Kept here (not only in :mod:`verifier.calibrate`) so config
    #: validation fails fast on a typo without importing the calibrator.
    #: A ``ClassVar`` so it is not a constructor field.
    _OBJECTIVES: ClassVar[tuple[str, ...]] = (
        "youden_j",
        "f1",
        "balanced_accuracy",
        "min_fr_at_target_fa",
    )

    def __post_init__(self) -> None:
        if self.theta_steps < 2:
            raise TrainConfigError(f"calibration.theta_steps must be >= 2, got {self.theta_steps}")
        if not (self.theta_min < self.theta_max):
            raise TrainConfigError(
                f"calibration.theta_min ({self.theta_min}) must be < theta_max ({self.theta_max})"
            )
        if self.ece_bins < 1:
            raise TrainConfigError(f"calibration.ece_bins must be >= 1, got {self.ece_bins}")
        if self.objective not in self._OBJECTIVES:
            raise TrainConfigError(
                f"calibration.objective must be one of {list(self._OBJECTIVES)!r}, "
                f"got {self.objective!r}"
            )
        if self.objective == "min_fr_at_target_fa" and self.target_false_accept_rate is None:
            raise TrainConfigError(
                "calibration.objective 'min_fr_at_target_fa' requires "
                "calibration.target_false_accept_rate"
            )
        if self.target_false_accept_rate is not None and not (
            0.0 <= self.target_false_accept_rate <= 1.0
        ):
            raise TrainConfigError(
                "calibration.target_false_accept_rate must be in [0, 1], "
                f"got {self.target_false_accept_rate}"
            )
        if self.metric_precision < 0:
            raise TrainConfigError(
                f"calibration.metric_precision must be >= 0, got {self.metric_precision}"
            )


@dataclass(frozen=True)
class DetectionConfig:
    """Stratified detection-eval knobs (consumed by Sprint 6.1 metrics/eval).

    Carried here so Phase 6 tuning is also YAML-only.
    """

    bootstrap_resamples: int = 5000
    ci_level: float = 0.95
    min_verdicts_floor: int = 20
    stratify_by: tuple[str, ...] = (
        "channel",
        "attack_family",
        "strength",
        "baseline_controller",
        "traffic_profile",
    )


@dataclass(frozen=True)
class VerifierExperimentConfig:
    """Top-level verifier experiment config (one YAML file resolves to this)."""

    name: str
    ablation: str
    model: ModelConfig
    train: TrainingConfig
    split: SplitConfig
    calibration: CalibrationConfig
    detection: DetectionConfig
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable merged config (provenance anchor)."""
        payload = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def resolved_ablation(self) -> str:
        return resolve_ablation(self.ablation)


# ---------------------------------------------------------------------------
# YAML loading + deep merge
# ---------------------------------------------------------------------------

_KNOWN_SECTIONS: frozenset[str] = frozenset(
    {"name", "ablation", "extends", "model", "train", "split", "calibration", "detection"}
)


def merge_configs(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge ``override`` onto ``base`` (override wins; dicts recurse).

    Lists and scalars are replaced wholesale; only mappings recurse. Pure
    and deterministic so the merged dict hashes stably.
    """
    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(val, Mapping):
            out[key] = merge_configs(out[key], val)
        else:
            out[key] = val
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if doc is None:
        return {}
    if not isinstance(doc, Mapping):
        raise TrainConfigError(
            f"{path}: top-level YAML must be a mapping, got {type(doc).__name__}"
        )
    return dict(doc)


def _resolve_extends(path: Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load ``path`` and deep-merge its ``extends:`` chain (base first)."""
    seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in seen:
        raise TrainConfigError(f"circular extends chain at {path}")
    seen.add(path)

    doc = _load_yaml(path)
    extends = doc.pop("extends", None)
    if extends is None:
        return doc
    bases = [extends] if isinstance(extends, str) else list(extends)
    merged: dict[str, Any] = {}
    for base_ref in bases:
        base_path = (path.parent / str(base_ref)).resolve()
        if not base_path.is_file():
            raise TrainConfigError(f"{path}: extends target not found: {base_path}")
        merged = merge_configs(merged, _resolve_extends(base_path, _seen=set(seen)))
    return merge_configs(merged, doc)


def _section(merged: Mapping[str, Any], key: str) -> dict[str, Any]:
    val = merged.get(key, {})
    if not isinstance(val, Mapping):
        raise TrainConfigError(
            f"config section {key!r} must be a mapping, got {type(val).__name__}"
        )
    return dict(val)


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def load_experiment_config(path: Path | str) -> VerifierExperimentConfig:
    """Load and validate a verifier experiment config from YAML.

    Resolves an ``extends:`` chain (deep merge, base first), rejects unknown
    top-level sections (typo guard), and constructs the nested frozen
    configs. The merged dict is retained on
    :attr:`VerifierExperimentConfig.raw` so :meth:`config_hash` binds
    provenance to the exact resolved config.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise TrainConfigError(f"config not found: {cfg_path}")
    merged = _resolve_extends(cfg_path)

    unknown = sorted(set(merged) - _KNOWN_SECTIONS)
    if unknown:
        raise TrainConfigError(
            f"{cfg_path}: unknown config section(s) {unknown!r}; "
            f"known sections: {sorted(_KNOWN_SECTIONS)!r}"
        )

    if "ablation" not in merged:
        raise TrainConfigError(f"{cfg_path}: required key 'ablation' is missing")

    model = ModelConfig(**_section(merged, "model"))
    train = TrainingConfig(**_section(merged, "train"))

    split_raw = _section(merged, "split")
    split_raw["held_out_families"] = _as_tuple(split_raw.get("held_out_families"))
    split = SplitConfig(**split_raw)

    calibration = CalibrationConfig(**_section(merged, "calibration"))

    detection_raw = _section(merged, "detection")
    if "stratify_by" in detection_raw:
        detection_raw["stratify_by"] = _as_tuple(detection_raw["stratify_by"])
    detection = DetectionConfig(**detection_raw)

    # Validate the ablation resolves now (fail fast on a typo).
    resolve_ablation(str(merged["ablation"]))

    return VerifierExperimentConfig(
        name=str(merged.get("name", cfg_path.stem)),
        ablation=str(merged["ablation"]),
        model=model,
        train=train,
        split=split,
        calibration=calibration,
        detection=detection,
        raw=merged,
    )


# ---------------------------------------------------------------------------
# Class balance (torch-free)
# ---------------------------------------------------------------------------


def compute_pos_weight(labels: np.ndarray) -> float:
    """Return ``n_neg / n_pos`` for BCE class balancing (1.0 if degenerate)."""
    y = np.asarray(labels)
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos <= 0.0 or n_neg <= 0.0:
        return 1.0
    return n_neg / n_pos


# ---------------------------------------------------------------------------
# TrainResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainResult:
    """Outcome of :func:`train_verifier`.

    Attributes
    ----------
    ablation
        Canonical ablation name the detector was trained for.
    checkpoint_path
        Path to the saved torch ``state_dict`` (or ``None`` if not saved).
    provenance_path
        Path to the byte-stable training-provenance JSON (or ``None``).
    history
        Per-epoch metrics (train_loss, and val_* when a val bundle is given).
    best_epoch, best_metric
        Early-stopping selection.
    oracle_mediated
        Whether the active experts consumed oracle-mediated evidence
        (propagated into downstream metric JSON, RQ2-G4).
    provenance
        The full training-provenance dict (also written to disk).
    """

    ablation: str
    checkpoint_path: Path | None
    provenance_path: Path | None
    history: list[dict[str, float]]
    best_epoch: int
    best_metric: float
    oracle_mediated: bool
    provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _round_metrics(d: Mapping[str, float], precision: int) -> dict[str, float]:
    return {k: round(float(v), precision) for k, v in sorted(d.items())}


def _pr_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under PR curve) via the step definition.

    Torch-free; used for the val early-stopping metric and reported in the
    history. Returns ``nan`` on a single-class val set.
    """
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(scores).astype(np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or n_pos == y.shape[0]:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the rank (Mann-Whitney U) statistic. ``nan`` if single-class."""
    y = np.asarray(labels).astype(np.int64)
    s = np.asarray(scores).astype(np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = s.argsort(kind="stable").argsort(kind="stable").astype(np.float64) + 1.0
    rank_sum_pos = float(ranks[y == 1].sum())
    n_pos = float(pos.size)
    n_neg = float(neg.size)
    return (rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def score_bundle(
    model: Any, bundle: Any, *, stream_mask: Any = None, device: Any = None
) -> np.ndarray:
    """Return the per-slot fused trust ``z_t`` for a bundle as a numpy array.

    Inference helper reused by :mod:`verifier.calibrate` (Sprint 5.4) and
    the Phase-6 detection eval. Lazy torch import.
    """
    import torch

    model_device = device if device is not None else next(model.parameters()).device
    x = torch.as_tensor(bundle.x, dtype=torch.float32, device=model_device)
    model.eval()
    with torch.no_grad():
        out = model(x, stream_mask=stream_mask)
    return out.trust.detach().cpu().numpy().astype(np.float64)


def _resolve_device(name: str) -> Any:
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _build_optimizer(model: Any, cfg: TrainingConfig) -> Any:
    import torch

    params = model.parameters()
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)


def train_verifier(
    cfg: VerifierExperimentConfig,
    *,
    train_bundle: Any,
    val_bundle: Any | None = None,
    output_dir: Path | str | None = None,
    dataset_short_sha: str = "",
    git_commit: str = "unknown",
    save: bool = True,
    verbose: bool = False,
) -> TrainResult:
    """Train one MoE detector for ``cfg.ablation`` on ``train_bundle``.

    Deterministic (seeded), lazy-torch. Writes a byte-stable
    training-provenance JSON and (optionally) a ``state_dict`` checkpoint to
    ``output_dir`` (default ``results/checkpoints/verifier/<ablation>/``).

    Parameters
    ----------
    cfg
        Loaded experiment config (see :func:`load_experiment_config`).
    train_bundle, val_bundle
        :class:`dataset.wheatley_csi.loaders.FeatureBundle`. The trainer is
        decoupled from data loading (dependency injection) so unit tests can
        train on synthetic / vignette-preview bundles without the LFS
        archive.
    output_dir
        Where to write the checkpoint + provenance JSON.
    dataset_short_sha, git_commit
        Provenance stamps (dataset short-SHA ``57942482e4f4`` and the git
        commit), recorded verbatim.
    save
        When ``False``, train in memory and skip disk writes (unit tests).
    verbose
        When ``True``, print a per-epoch heartbeat (epoch, train loss, and
        val metrics) to stdout. Off by default so the unit tests and the
        byte-stable provenance path stay quiet; the CLI driver turns it on.

    Returns
    -------
    TrainResult
    """
    import torch
    from torch.nn import functional as F

    ablation = cfg.resolved_ablation()
    tcfg = cfg.train
    device = _resolve_device(tcfg.device)

    torch.manual_seed(tcfg.seed)

    model = _build_verifier(cfg).to(device)
    if int(train_bundle.x.shape[1]) != int(model.n_features):
        raise TrainConfigError(
            f"train bundle width {int(train_bundle.x.shape[1])} != model n_features "
            f"{int(model.n_features)} (model.harq_history={cfg.model.harq_history!r}); "
            "build the bundles with the same harq_history setting as the model config"
        )
    stream_mask = model.stream_mask_for(ablation, device=device)
    oracle_mediated = bool(model.oracle_mediated(stream_mask))

    x = torch.as_tensor(train_bundle.x, dtype=torch.float32, device=device)
    y = torch.as_tensor(train_bundle.y, dtype=torch.float32, device=device)

    if tcfg.pos_weight == "auto":
        pos_weight = compute_pos_weight(train_bundle.y)
    elif tcfg.pos_weight is None:
        pos_weight = 1.0
    else:
        pos_weight = float(tcfg.pos_weight)

    optimizer = _build_optimizer(model, tcfg)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(tcfg.seed)

    n = x.shape[0]
    history: list[dict[str, float]] = []
    best_metric = float("-inf")
    best_metric_is_loss = tcfg.early_stopping_metric == "val_loss"
    if best_metric_is_loss:
        best_metric = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    epochs_without_improve = 0

    if verbose:
        print(
            f"  [{ablation}] device={device} n_train={n} "
            f"batch_size={tcfg.batch_size} epochs={tcfg.epochs} "
            f"pos_weight={pos_weight:.3f}",
            flush=True,
        )

    import time as _time

    for epoch in range(tcfg.epochs):
        _t_epoch = _time.perf_counter()
        model.train()
        if tcfg.shuffle:
            perm = torch.randperm(n, generator=generator).to(device)
        else:
            perm = torch.arange(n, device=device)

        epoch_loss = 0.0
        for start in range(0, n, tcfg.batch_size):
            idx = perm[start : start + tcfg.batch_size]
            xb = x[idx]
            yb = y[idx]
            out = model(xb, stream_mask=stream_mask)
            trust = out.trust.clamp(1e-6, 1.0 - 1e-6)
            weight = torch.where(yb > 0.5, torch.as_tensor(pos_weight, device=device), 1.0)
            loss = F.binary_cross_entropy(trust, yb, weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip_norm)
            optimizer.step()
            epoch_loss += float(loss.detach()) * int(xb.shape[0])

        epoch_metrics: dict[str, float] = {"train_loss": epoch_loss / max(n, 1)}
        selection_metric, improved = _evaluate_epoch(
            model=model,
            val_bundle=val_bundle,
            stream_mask=stream_mask,
            device=device,
            pos_weight=pos_weight,
            metrics=epoch_metrics,
            tcfg=tcfg,
            best_metric=best_metric,
            best_metric_is_loss=best_metric_is_loss,
        )
        history.append(_round_metrics(epoch_metrics, tcfg.metric_precision))

        if improved:
            best_metric = selection_metric
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if verbose:
            dt = _time.perf_counter() - _t_epoch
            val_bits = ""
            if "val_pr_auc" in epoch_metrics:
                val_bits = (
                    f" val_loss={epoch_metrics.get('val_loss', float('nan')):.4f}"
                    f" val_pr_auc={epoch_metrics.get('val_pr_auc', float('nan')):.4f}"
                    f" val_roc_auc={epoch_metrics.get('val_roc_auc', float('nan')):.4f}"
                )
            star = " *" if improved else ""
            print(
                f"  [{ablation}] epoch {epoch + 1:>3}/{tcfg.epochs} "
                f"train_loss={epoch_metrics['train_loss']:.4f}{val_bits} "
                f"({dt:.1f}s){star}",
                flush=True,
            )

        if (
            not improved
            and tcfg.early_stopping_patience is not None
            and val_bundle is not None
            and epochs_without_improve >= tcfg.early_stopping_patience
        ):
            if verbose:
                print(
                    f"  [{ablation}] early stop at epoch {epoch + 1} "
                    f"(no val improvement for {tcfg.early_stopping_patience})",
                    flush=True,
                )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history) - 1
        best_metric = history[-1].get("train_loss", float("nan")) if history else float("nan")

    provenance = _build_provenance(
        cfg=cfg,
        ablation=ablation,
        train_bundle=train_bundle,
        val_bundle=val_bundle,
        history=history,
        best_epoch=best_epoch,
        best_metric=best_metric,
        pos_weight=pos_weight,
        oracle_mediated=oracle_mediated,
        n_parameters=int(model.num_parameters()),
        dataset_short_sha=dataset_short_sha,
        git_commit=git_commit,
        device=str(device),
    )

    checkpoint_path: Path | None = None
    provenance_path: Path | None = None
    if save:
        out_dir = _resolve_output_dir(output_dir, ablation)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{cfg.name}__{ablation}__seed{tcfg.seed}"
        checkpoint_path = out_dir / f"{stem}.pt"
        provenance_path = out_dir / f"{stem}.provenance.json"
        torch.save({"state_dict": model.state_dict(), "provenance": provenance}, checkpoint_path)
        provenance_path.write_text(
            json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

    return TrainResult(
        ablation=ablation,
        checkpoint_path=checkpoint_path,
        provenance_path=provenance_path,
        history=history,
        best_epoch=best_epoch,
        best_metric=float(best_metric),
        oracle_mediated=oracle_mediated,
        provenance=provenance,
    )


def _build_verifier(cfg: VerifierExperimentConfig) -> Any:
    from verifier.models import ZTCSIVerifier

    return ZTCSIVerifier(cfg.model.to_verifier_config())


def _evaluate_epoch(
    *,
    model: Any,
    val_bundle: Any | None,
    stream_mask: Any,
    device: Any,
    pos_weight: float,
    metrics: dict[str, float],
    tcfg: TrainingConfig,
    best_metric: float,
    best_metric_is_loss: bool,
) -> tuple[float, bool]:
    """Populate ``metrics`` with val stats; return (selection_metric, improved).

    When no val bundle is present, selection tracks the (lower-is-better)
    train loss so ``best_state`` still captures the final epoch; early
    stopping is disabled (it requires a val bundle).
    """
    import torch
    from torch.nn import functional as F

    if val_bundle is None:
        selection = metrics["train_loss"]
        improved = selection <= best_metric if best_metric_is_loss else True
        # Without a val set every epoch "improves" so best_state == last epoch.
        return selection, True if not best_metric_is_loss else improved

    model.eval()
    xv = torch.as_tensor(val_bundle.x, dtype=torch.float32, device=device)
    yv = torch.as_tensor(val_bundle.y, dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(xv, stream_mask=stream_mask)
        trust = out.trust.clamp(1e-6, 1.0 - 1e-6)
        weight = torch.where(yv > 0.5, torch.as_tensor(pos_weight, device=device), 1.0)
        val_loss = float(F.binary_cross_entropy(trust, yv, weight=weight))
    scores = trust.detach().cpu().numpy().astype(np.float64)
    labels = val_bundle.y
    val_pr = _pr_auc(scores, labels)
    val_roc = _roc_auc(scores, labels)
    metrics["val_loss"] = val_loss
    metrics["val_pr_auc"] = val_pr
    metrics["val_roc_auc"] = val_roc

    if best_metric_is_loss:
        selection = val_loss
        improved = val_loss < best_metric
    else:
        selection = metrics[tcfg.early_stopping_metric]
        # nan (single-class val) never improves.
        improved = bool(selection > best_metric) if selection == selection else False
    return selection, improved


def _build_provenance(
    *,
    cfg: VerifierExperimentConfig,
    ablation: str,
    train_bundle: Any,
    val_bundle: Any | None,
    history: list[dict[str, float]],
    best_epoch: int,
    best_metric: float,
    pos_weight: float,
    oracle_mediated: bool,
    n_parameters: int,
    dataset_short_sha: str,
    git_commit: str,
    device: str,
) -> dict[str, Any]:
    precision = cfg.train.metric_precision
    return {
        "phase": 5,
        "sprint": "5.3",
        "task": "verifier_training",
        "name": cfg.name,
        "ablation": ablation,
        "config_hash": cfg.config_hash(),
        "dataset_short_sha": dataset_short_sha,
        "git_commit": git_commit,
        "device": device,
        "oracle_mediated": bool(oracle_mediated),
        "n_parameters": int(n_parameters),
        "pos_weight": round(float(pos_weight), precision),
        "best_epoch": int(best_epoch),
        "best_metric": round(float(best_metric), precision),
        "n_epochs_run": len(history),
        "history": history,
        "config": {
            "model": {
                "expert_hidden": cfg.model.expert_hidden,
                "gate_hidden": cfg.model.gate_hidden,
                "activation": cfg.model.activation,
                "dropout": cfg.model.dropout,
                "seed": cfg.model.seed,
                "harq_history": cfg.model.harq_history,
            },
            "train": {
                "epochs": cfg.train.epochs,
                "batch_size": cfg.train.batch_size,
                "lr": cfg.train.lr,
                "weight_decay": cfg.train.weight_decay,
                "optimizer": cfg.train.optimizer,
                "grad_clip_norm": cfg.train.grad_clip_norm,
                "pos_weight_setting": cfg.train.pos_weight,
                "early_stopping_metric": cfg.train.early_stopping_metric,
                "early_stopping_patience": cfg.train.early_stopping_patience,
                "seed": cfg.train.seed,
            },
            "split": {
                "mode": cfg.split.mode,
                "folds": cfg.split.folds,
                "seed": cfg.split.seed,
                "block_policy": cfg.split.block_policy,
                "window": cfg.split.window,
                "test_fold": cfg.split.test_fold,
                "held_out_families": list(cfg.split.held_out_families),
            },
        },
        "train_bundle": train_bundle.provenance(),
        "val_bundle": val_bundle.provenance() if val_bundle is not None else None,
    }


def _resolve_output_dir(output_dir: Path | str | None, ablation: str) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "results" / "checkpoints" / "verifier" / ablation
