"""PPO-ZT-LA training driver core (Phase 7 Sprint 7.4).

Implements ``train_ppo_zt_la(cfg, ...) -> PPOTrainResult``: PPO with
PPO-Lagrangian dual ascent on the manuscript Sec. III constraint
violations, over the Sprint 7.2 :class:`ppo_zt_la.env.ZTLAEnv` and the
Sprint 7.3 :class:`ppo_zt_la.actor_critic.ZTActorCritic`. Deterministic,
seeded, checkpoints to ``results/checkpoints/ppo_zt_la/`` with a
byte-stable training-provenance JSON (the same contract as
``verifier.train.train_verifier``) and, since Sprint R2.2, a byte-stable
``<stem>.training_diagnostics.json`` carrying the K5/K6 KPIs
(``policy_action_entropy`` from the clamped ``ln sigma`` head at the
selected checkpoint; ``convergence_iteration`` / ``auc_learning_curve``
from the eval history) in the learner-agnostic schema of
:mod:`ppo_zt_la.diagnostics` -- the identical key set the R1.3 DQN
trainer emits.

LOLLA-informed mechanics (OFFLINE_DEFENSE.md "LOLLA Analysis", adopted)
-----------------------------------------------------------------------
* **Dual cadence.** The Lagrange multipliers move once per PPO
  iteration, from rollout-batch constraint observations (LOLLA Alg. 1
  lines 21-23; ``eps_bar_k = N_NACK / B``) -- never per slot. The batch
  ``J`` estimates are assembled by
  :func:`constraint_observation_from_infos` from the env's per-slot
  ``reward_breakdown`` info dicts.
* **Learning-rate floor.** The policy LR anneals linearly from ``lr``
  but never below ``lr_floor_frac * lr`` (LOLLA Alg. 1 line 11): without
  the floor, the duals may still be converging while a fully annealed LR
  has frozen the policy, so the constraints are never satisfied.
* **Entropy bonus.** Explicit ``entropy_coef`` on the closed-form
  diagonal-Gaussian entropy (LOLLA Eq. 15) -- the premature-sigma-collapse
  guard for the low-dimensional continuous action.
* **Done-masked GAE + per-minibatch advantage normalization + clipped
  value loss** (LOLLA Alg. 1 lines 10 / 16 / Sec. III-C), implemented in
  :func:`compute_gae` and the update loop below.
* **Welford obs-normalization parity.** Raw rollout observations are
  folded into the Sprint 7.3 :class:`RunningObsNormalizer` once per
  iteration (after the PPO epochs, so the within-iteration ratio
  ``pi_theta / pi_theta_old`` is computed under a single fixed
  normalization -- a deliberate, documented one-iteration lag relative to
  LOLLA's per-step update; the Welford result is identical, only the
  fold point differs). The stats live in the checkpoint ``state_dict``,
  so reload reproduces training-time normalization exactly, and the
  normalizer is frozen at export (train/deploy parity; the Foresight
  online seam reuses the same constants).

Determinism (byte-equality re-run gate)
---------------------------------------
Weight init (``model.init_seed = seed``), exploration noise and the
minibatch shuffle (one seeded ``torch.Generator``), the env's decode RNG
(seeded per episode by the Sprint 7.2 contract), and the recorded
history are all seeded, and the training-provenance JSON is written
byte-stable (``sort_keys=True, indent=2``, trailing newline, metrics
rounded), so two *uninterrupted* runs at a fixed seed on a fixed device
produce byte-identical provenance. The torch ``.pt`` checkpoint is not
claimed byte-identical (pickle storage layout), and a *resumed* run is
not claimed byte-identical to an uninterrupted one (the env's episode
counters are not serialized; the resume provenance records
``resumed_from_iteration`` so the gate can exclude it).

Rollouts are collected from a single env, sequentially. This forfeits
wall-clock parallelism but keeps the transition stream a pure function
of ``(seed, scenario pool order)`` -- the byte-equality property the
repo's reproducibility contract prizes over speed for the offline MVP.

Baseline ladder (OFFLINE_DEFENSE.md Sprint 7.4)
-----------------------------------------------
The Phase-8 ablation ladder is *registered* in the ``ladder:`` section
of ``configs/ppo/ppo_zt_la.yaml`` and validated here
(:class:`LadderRung`). Non-``ppo`` rungs (nominal replay, hard guard,
DQN seed baseline) train nothing; ``ppo`` rungs marked ``trainable``
are trained by this module, each with its own env / reward-weights YAML
(``full_ppo_zt_la`` vs ``residual_lut_fixed``). The ``direct_mcs_ppo``
rung is registered but not trainable in v1: the Sprint 7.2 action
surface is deliberately LUT-preserving-only (governing constraint 0.1),
and the LUT-bypass-unsafety evidence is cited from LOLLA Table III per
the OFFLINE_DEFENSE.md "paper ammunition" note.

Import discipline
-----------------
``import ppo_zt_la.train`` stays torch-free / gymnasium-free at module
load (the config surface below is pure numpy + yaml). Torch is imported
lazily inside :func:`train_ppo_zt_la` / :class:`FrozenVerifierScorer`,
matching ``verifier.train``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml

from ppo_zt_la.diagnostics import (
    build_training_diagnostics,
    policy_action_entropy_from_log_std,
    write_training_diagnostics,
)

__all__ = [
    "EarlyStopConfig",
    "FrozenVerifierScorer",
    "LadderRung",
    "PPOConfig",
    "PPOConfigError",
    "PPOExperimentConfig",
    "PPOSplitConfig",
    "PPOTrainError",
    "PPOTrainResult",
    "TrainPoolConfig",
    "annealed_lr",
    "compute_gae",
    "constraint_observation_from_infos",
    "load_ppo_config",
    "subsample_scenarios",
    "train_ppo_zt_la",
]

_CHECKPOINT_FORMAT_VERSION = 1
_RESUME_FORMAT_VERSION = 1


class PPOConfigError(ValueError):
    """A PPO experiment config was malformed or contradictory."""


class PPOTrainError(RuntimeError):
    """The PPO trainer could not run or resume."""


# ---------------------------------------------------------------------------
# Nested config dataclasses (the full YAML-tunable surface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PPOConfig:
    """PPO optimization knobs (maps 1:1 to the ``ppo:`` YAML section).

    Attributes
    ----------
    total_iterations
        Maximum PPO iterations ``K_total``. Each iteration collects
        ``rollout_slots`` transitions and performs ``epochs`` sweep
        epochs over ``minibatches`` minibatches. Early stopping
        (:class:`EarlyStopConfig`) usually terminates before this cap;
        the cap is the "20k-epoch overkill" ceiling, made cheap.
    rollout_slots
        Transitions ``B`` collected per iteration (the dual-update batch
        LOLLA calls ``B = T N``; here ``N = 1`` env).
    minibatches / epochs
        PPO minibatch count ``M`` and sweep epochs ``K_epoch``.
    gamma / gae_lambda
        Discount and GAE(lambda) (LOLLA Table II: 0.99 / 0.95).
    clip_eps / value_clip_eps
        PPO ratio clip and the clipped-value-loss clip.
    value_coef / entropy_coef
        Loss coefficients ``c_v`` / ``c_e`` (LOLLA Eq. 15).
    lr / lr_floor_frac
        Initial Adam LR ``alpha_0`` and the floor fraction ``f_min``
        (LOLLA Alg. 1 line 11): ``lr_k = max(f_min, 1 - k/K_total) *
        alpha_0``.
    grad_clip_norm
        Global gradient-norm clip ``g_max`` (``null`` disables).
    device
        ``cpu`` / ``cuda`` / ``auto``. The trainer requires the resolved
        device to be CPU (see :func:`train_ppo_zt_la`); ``auto`` on a
        GPU host resolves to ``cuda`` and fails loudly rather than
        silently changing the byte-equality stream.
    log_every
        Record a history entry every N iterations (1 = every iteration;
        keeps the provenance JSON bounded on long runs).
    checkpoint_every
        Write the ``.last.pt`` resume snapshot every N iterations
        (0 disables periodic snapshots; the best/final write is
        unconditional).
    metric_precision
        Rounding for the byte-stable provenance JSON.
    """

    total_iterations: int = 2500
    rollout_slots: int = 4096
    minibatches: int = 4
    epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    lr: float = 2.5e-4
    lr_floor_frac: float = 0.2
    grad_clip_norm: float | None = 0.5
    device: str = "cpu"
    log_every: int = 10
    checkpoint_every: int = 50
    metric_precision: int = 8

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "total_iterations",
            "rollout_slots",
            "minibatches",
            "epochs",
            "gamma",
            "gae_lambda",
            "clip_eps",
            "value_clip_eps",
            "value_coef",
            "entropy_coef",
            "lr",
            "lr_floor_frac",
            "grad_clip_norm",
            "device",
            "log_every",
            "checkpoint_every",
            "metric_precision",
        }
    )

    def __post_init__(self) -> None:
        for name in ("total_iterations", "rollout_slots", "minibatches", "epochs", "log_every"):
            if int(getattr(self, name)) < 1:
                raise PPOConfigError(f"ppo.{name} must be >= 1; got {getattr(self, name)}")
        if int(self.checkpoint_every) < 0:
            raise PPOConfigError(f"ppo.checkpoint_every must be >= 0; got {self.checkpoint_every}")
        if int(self.rollout_slots) < int(self.minibatches):
            raise PPOConfigError(
                f"ppo.rollout_slots ({self.rollout_slots}) must be >= "
                f"ppo.minibatches ({self.minibatches})"
            )
        for name in ("gamma", "gae_lambda"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or not (0.0 < val <= 1.0):
                raise PPOConfigError(f"ppo.{name} must be in (0, 1]; got {val}")
        for name in ("clip_eps", "value_clip_eps", "lr"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0.0:
                raise PPOConfigError(f"ppo.{name} must be finite and > 0; got {val}")
        for name in ("value_coef", "entropy_coef"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise PPOConfigError(f"ppo.{name} must be finite and >= 0; got {val}")
        floor = float(self.lr_floor_frac)
        if not np.isfinite(floor) or not (0.0 <= floor <= 1.0):
            raise PPOConfigError(f"ppo.lr_floor_frac must be in [0, 1]; got {floor}")
        if self.grad_clip_norm is not None:
            gcn = float(self.grad_clip_norm)
            if not np.isfinite(gcn) or gcn <= 0.0:
                raise PPOConfigError(f"ppo.grad_clip_norm must be finite and > 0; got {gcn}")
        if self.device not in ("cpu", "cuda", "auto"):
            raise PPOConfigError(f"ppo.device must be cpu/cuda/auto; got {self.device!r}")
        if int(self.metric_precision) < 1:
            raise PPOConfigError(f"ppo.metric_precision must be >= 1; got {self.metric_precision}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> PPOConfig:
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise PPOConfigError(
                f"unknown ppo config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        return cls(**dict(mapping))


@dataclass(frozen=True)
class EarlyStopConfig:
    """Deterministic-eval selection + early-stop knobs (``early_stop:``).

    Every ``eval_every`` iterations, the current policy is rolled out
    deterministically (LOLLA evaluation protocol: Gaussian mean) over
    ``n_eval_episodes`` episodes of the held-out eval env. Selection is
    feasibility-first: an eval point is *feasible* when the sum of its
    constraint violations (``J - target``, clipped at 0, over the four
    Sec. III constraints) is <= ``feasibility_tol``. A feasible point
    with the highest RUE objective ``mean(RUEgood - alpha_w RUEwaste)``
    wins; if no point is feasible yet, the smallest total violation
    wins. Training stops after ``patience_evals`` evals without
    improvement, but never before ``min_iterations`` (the duals need
    room to move -- the same failure mode the LR floor guards).
    """

    eval_every: int = 20
    n_eval_episodes: int = 16
    min_iterations: int = 200
    patience_evals: int | None = 10
    feasibility_tol: float = 0.01

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "eval_every",
            "n_eval_episodes",
            "min_iterations",
            "patience_evals",
            "feasibility_tol",
        }
    )

    def __post_init__(self) -> None:
        for name in ("eval_every", "n_eval_episodes"):
            if int(getattr(self, name)) < 1:
                raise PPOConfigError(f"early_stop.{name} must be >= 1; got {getattr(self, name)}")
        if int(self.min_iterations) < 0:
            raise PPOConfigError(
                f"early_stop.min_iterations must be >= 0; got {self.min_iterations}"
            )
        if self.patience_evals is not None and int(self.patience_evals) < 1:
            raise PPOConfigError(
                f"early_stop.patience_evals must be >= 1 or null; got {self.patience_evals}"
            )
        tol = float(self.feasibility_tol)
        if not np.isfinite(tol) or tol < 0.0:
            raise PPOConfigError(f"early_stop.feasibility_tol must be >= 0; got {tol}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> EarlyStopConfig:
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise PPOConfigError(
                f"unknown early_stop config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        return cls(**dict(mapping))


@dataclass(frozen=True)
class PPOSplitConfig:
    """Blocked K-fold knobs (``split:``), mirroring the verifier split.

    Defaults are identical to ``configs/verifier/_base.yaml`` so
    ``dataset.wheatley_csi.splits.make_splits`` produces the *same*
    fold assignment as the Phase 5/6 verifier runs: the PPO trains on
    the train partition of the same plan and never touches the
    verifier's held-out test fold (leakage discipline; Phase 8 evaluates
    on that fold).
    """

    folds: int = 5
    seed: int = 0
    block_policy: str = "pair_group"
    window: int = 10
    test_fold: int = 0
    val_fold: int | None = None

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"folds", "seed", "block_policy", "window", "test_fold", "val_fold"}
    )

    def __post_init__(self) -> None:
        if int(self.folds) < 2:
            raise PPOConfigError(f"split.folds must be >= 2; got {self.folds}")
        if int(self.window) < 1:
            raise PPOConfigError(f"split.window must be >= 1; got {self.window}")
        if not (0 <= int(self.test_fold) < int(self.folds)):
            raise PPOConfigError(f"split.test_fold must be in [0, folds); got {self.test_fold}")
        if self.val_fold is not None and not (0 <= int(self.val_fold) < int(self.folds)):
            raise PPOConfigError(f"split.val_fold must be in [0, folds); got {self.val_fold}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> PPOSplitConfig:
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise PPOConfigError(
                f"unknown split config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        return cls(**dict(mapping))


@dataclass(frozen=True)
class TrainPoolConfig:
    """Replay-pool sizing knobs (``train_pool:``).

    The full 28,695-scenario release is far more replay than PPO needs
    per iteration; the driver deterministically subsamples the train /
    val partitions (stratified by attack operator so every family plus
    the honest ``null`` leg stays represented -- the false-reject
    penalty needs honest slots) via :func:`subsample_scenarios`.
    ``max_train_scenarios: null`` uses the whole partition.

    ``stratify_channels: true`` (Run 4) widens the stratum key to
    ``(attack, channel)`` so every channel x operator cell keeps a
    floor of one scenario in both pools; see
    ``docs/dev/RL_OPTIMIZATION.md`` for the Phase-8 evidence behind
    the default-off flag. The flag participates in
    :meth:`PPOExperimentConfig.config_hash` only when true, so legacy
    configs re-hash identically under this code.
    """

    max_train_scenarios: int | None = 512
    max_eval_scenarios: int | None = 64
    sample_seed: int = 0
    stratify_channels: bool = False

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"max_train_scenarios", "max_eval_scenarios", "sample_seed", "stratify_channels"}
    )

    def __post_init__(self) -> None:
        for name in ("max_train_scenarios", "max_eval_scenarios"):
            val = getattr(self, name)
            if val is not None and int(val) < 1:
                raise PPOConfigError(f"train_pool.{name} must be >= 1 or null; got {val}")
        if not isinstance(self.stratify_channels, bool):
            raise PPOConfigError(
                f"train_pool.stratify_channels must be a bool; got {self.stratify_channels!r}"
            )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> TrainPoolConfig:
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise PPOConfigError(
                f"unknown train_pool config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        return cls(**dict(mapping))


_LADDER_KINDS = ("replay", "guard", "dqn_seed", "ppo")


@dataclass(frozen=True)
class LadderRung:
    """One Phase-8 ablation-ladder rung (``ladder:`` registry entry).

    ``trainable`` rungs must be ``kind: ppo`` and pin their own env /
    reward-weights YAMLs (each variant is a pure config selection, never
    a code change). Non-trainable rungs are registered for the Phase-8
    eval dispatch: ``replay`` (nominal no-defense), ``guard`` (Sprint
    7.5 ``HardGuardLinkAdapter``), ``dqn_seed`` (the SINR-AE/DQN
    CQI-only seed baseline), and non-trainable ``ppo`` placeholders
    (``direct_mcs_ppo``, whose LUT-bypass evidence is cited from LOLLA
    Table III rather than reproduced in the LUT-preserving v1 env).
    """

    name: str
    kind: str
    trainable: bool = False
    env_config: str | None = None
    reward_config: str | None = None
    note: str = ""

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"name", "kind", "trainable", "env_config", "reward_config", "note"}
    )

    def __post_init__(self) -> None:
        if not self.name:
            raise PPOConfigError("ladder rung requires a non-empty name")
        if self.kind not in _LADDER_KINDS:
            raise PPOConfigError(
                f"ladder rung {self.name!r}: kind must be one of {_LADDER_KINDS}; got {self.kind!r}"
            )
        if self.trainable:
            if self.kind != "ppo":
                raise PPOConfigError(
                    f"ladder rung {self.name!r}: trainable rungs must be kind 'ppo'; "
                    f"got {self.kind!r}"
                )
            if not self.env_config or not self.reward_config:
                raise PPOConfigError(
                    f"ladder rung {self.name!r}: trainable rungs must pin both "
                    "env_config and reward_config YAMLs"
                )

    @classmethod
    def from_mapping(cls, name: str, mapping: Mapping[str, Any]) -> LadderRung:
        unknown = sorted(set(mapping) - (cls._FIELDS - {"name"}))
        if unknown:
            raise PPOConfigError(
                f"ladder rung {name!r}: unknown keys {unknown!r}; "
                f"known: {sorted(cls._FIELDS - {'name'})!r}"
            )
        return cls(name=name, **dict(mapping))


@dataclass(frozen=True)
class PPOExperimentConfig:
    """The resolved ``configs/ppo/ppo_zt_la.yaml`` surface.

    ``model`` is kept as the raw YAML mapping: ``obs_dim`` (env-derived)
    and ``init_seed`` (the per-run seed) are injected by the trainer at
    build time, and are rejected here so a YAML edit cannot silently pin
    them across a multi-seed dispatch.
    """

    name: str
    model: dict[str, Any] = field(default_factory=dict)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    split: PPOSplitConfig = field(default_factory=PPOSplitConfig)
    train_pool: TrainPoolConfig = field(default_factory=TrainPoolConfig)
    ladder: tuple[LadderRung, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise PPOConfigError("ppo experiment config requires a non-empty name")
        for reserved in ("obs_dim", "init_seed"):
            if reserved in self.model:
                raise PPOConfigError(
                    f"model.{reserved} is injected by the trainer (env width / per-run "
                    "seed) and must not appear in the YAML"
                )
        names = [r.name for r in self.ladder]
        if len(names) != len(set(names)):
            raise PPOConfigError(f"ladder rung names must be unique; got {names!r}")

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of this config.

        ``train_pool.stratify_channels`` enters the payload only when
        true: the flag postdates the Run-3 canonical hashes, and a
        default-off knob must not retroactively change the hash of
        configs whose behavior it does not change.
        """
        train_pool = asdict(self.train_pool)
        if not train_pool.get("stratify_channels", False):
            train_pool.pop("stratify_channels", None)
        payload = {
            "name": self.name,
            "model": dict(self.model),
            "ppo": asdict(self.ppo),
            "early_stop": asdict(self.early_stop),
            "split": asdict(self.split),
            "train_pool": train_pool,
            "ladder": [asdict(r) for r in self.ladder],
        }
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def trainable_rungs(self) -> tuple[LadderRung, ...]:
        return tuple(r for r in self.ladder if r.trainable)

    def rung(self, name: str) -> LadderRung:
        for r in self.ladder:
            if r.name == name:
                return r
        raise PPOConfigError(
            f"unknown ladder rung {name!r}; registered: {[r.name for r in self.ladder]!r}"
        )


# ---------------------------------------------------------------------------
# YAML loading (extends deep-merge; same contract as the env/reward configs)
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PPOConfigError(f"ppo config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise PPOConfigError(f"ppo config {path} must be a mapping; got {type(loaded).__name__}")
    return loaded


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def _resolve_extends(path: Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    seen = _seen if _seen is not None else set()
    resolved = path.resolve()
    if resolved in seen:
        raise PPOConfigError(f"circular extends chain at {resolved}")
    seen.add(resolved)
    data = _load_yaml(resolved)
    parent_ref = data.pop("extends", None)
    if parent_ref is None:
        return data
    parent_path = (resolved.parent / str(parent_ref)).resolve()
    parent = _resolve_extends(parent_path, _seen=seen)
    return _merge(parent, data)


_KNOWN_SECTIONS = frozenset({"name", "model", "ppo", "early_stop", "split", "train_pool", "ladder"})


def load_ppo_config(path: Path | str) -> PPOExperimentConfig:
    """Load ``configs/ppo/ppo_zt_la.yaml`` (deep-merged ``extends:`` chain).

    Unknown top-level sections are rejected (fail-fast typo guard, same
    contract as :func:`ppo_zt_la.env.load_env_config` and
    :func:`ppo_zt_la.reward.load_reward_weights`).
    """
    merged = _resolve_extends(Path(path))
    unknown = sorted(set(merged) - _KNOWN_SECTIONS)
    if unknown:
        raise PPOConfigError(
            f"unknown top-level sections {unknown!r} in {path}; known: {sorted(_KNOWN_SECTIONS)!r}"
        )
    name = merged.get("name")
    if not isinstance(name, str) or not name:
        raise PPOConfigError(f"ppo config {path} requires a non-empty 'name'")

    def _section(key: str) -> dict[str, Any]:
        raw = merged.get(key, {})
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise PPOConfigError(f"section {key!r} must be a mapping; got {type(raw).__name__}")
        return dict(raw)

    ladder_raw = merged.get("ladder", {})
    if ladder_raw is None:
        ladder_raw = {}
    if not isinstance(ladder_raw, Mapping):
        raise PPOConfigError(
            f"section 'ladder' must be a mapping of rung name -> rung config; "
            f"got {type(ladder_raw).__name__}"
        )
    rungs = tuple(
        LadderRung.from_mapping(str(rname), rval if isinstance(rval, Mapping) else {})
        for rname, rval in ladder_raw.items()
    )

    return PPOExperimentConfig(
        name=name,
        model=_section("model"),
        ppo=PPOConfig.from_mapping(_section("ppo")),
        early_stop=EarlyStopConfig.from_mapping(_section("early_stop")),
        split=PPOSplitConfig.from_mapping(_section("split")),
        train_pool=TrainPoolConfig.from_mapping(_section("train_pool")),
        ladder=rungs,
    )


# ---------------------------------------------------------------------------
# Pure training math (numpy; unit-testable without torch)
# ---------------------------------------------------------------------------


def annealed_lr(base_lr: float, iteration: int, total_iterations: int, floor_frac: float) -> float:
    """LOLLA Alg. 1 line 11: ``max(f_min, 1 - k/K_total) * alpha_0``."""
    frac = 1.0 - float(iteration) / float(max(int(total_iterations), 1))
    return float(base_lr) * max(float(floor_frac), frac)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Done-masked GAE(lambda) over a flat sequential rollout.

    ``dones[t]`` marks the end of an episode at step ``t`` (terminated
    OR truncated); the advantage recursion and the value bootstrap are
    both masked across the boundary. ``last_value`` bootstraps the final
    step only when the rollout ends mid-episode. With the Sprint 7.2
    fixed 200-slot shards this treats horizon truncation as termination
    (the ``gamma**200`` tail is negligible), matching LOLLA's
    fixed-horizon done-masked bootstrapping.

    Returns
    -------
    (advantages, returns)
        ``returns = advantages + values`` (the value-loss target).
    """
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    d = np.asarray(dones, dtype=np.float64).reshape(-1)
    n = r.shape[0]
    if v.shape[0] != n or d.shape[0] != n:
        raise PPOTrainError(
            f"GAE inputs must share length; got rewards={n}, values={v.shape[0]}, "
            f"dones={d.shape[0]}"
        )
    adv = np.zeros(n, dtype=np.float64)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        nonterminal = 1.0 - d[t]
        next_value = float(last_value) if t == n - 1 else v[t + 1]
        delta = r[t] + float(gamma) * next_value * nonterminal - v[t]
        gae = delta + float(gamma) * float(gae_lambda) * nonterminal * gae
        adv[t] = gae
    return adv, adv + v


def constraint_observation_from_infos(infos: Sequence[Mapping[str, Any]]) -> Any:
    """Assemble the rollout-batch :class:`~ppo_zt_la.reward.ConstraintObservation`.

    Reads only the env's per-slot ``info["reward_breakdown"]`` dicts
    (Sprint 7.2 :meth:`ZTLAEnv._step_info`):

    * ``J_BLER`` -- exact batch BLER over *scheduled* slots. A slot is
      scheduled iff ``rue_sched > 0``; on a scheduled slot the binary
      first-attempt decode is ``rue_good > 0`` (Wheatley-CSI v1 realizes
      the goodput weight ``q`` as the binary decode bit, manuscript
      Sec. IV), so ``1 - decoded_rate`` is the LOLLA ``eps_bar_k``
      analog without duplicating decode state in the info dict.
    * ``J^p99_URLLC`` surrogate -- URLLC first-attempt failure count per
      batch slot (``urllc_fail`` is already gated on packet presence).
    * ``J_FR`` -- false-reject rate over the batch.
    * ``J_osc`` -- mean ``V^{u,r}`` over the batch.
    """
    from ppo_zt_la.reward import ConstraintObservation

    if len(infos) == 0:
        raise PPOTrainError("constraint observation requires a non-empty rollout")
    sched = 0
    decoded = 0
    urllc_fails = 0
    false_rejects = 0
    osc_sum = 0.0
    for info in infos:
        bd = info["reward_breakdown"]
        if float(bd["rue_sched"]) > 0.0:
            sched += 1
            if float(bd["rue_good"]) > 0.0:
                decoded += 1
        if bool(bd["urllc_fail"]):
            urllc_fails += 1
        if bool(bd["false_reject"]):
            false_rejects += 1
        osc_sum += float(bd["oscillation"])
    n = len(infos)
    bler = 0.0 if sched == 0 else 1.0 - decoded / sched
    return ConstraintObservation(
        bler_mean=float(bler),
        urllc_tail_fail_rate=float(urllc_fails / n),
        false_reject_rate=float(false_rejects / n),
        oscillation=float(osc_sum / n),
    )


def subsample_scenarios(
    scenario_ids: Sequence[str],
    attacks: Sequence[str],
    *,
    max_scenarios: int | None,
    seed: int,
    channels: Sequence[str] | None = None,
) -> list[str]:
    """Deterministic stratified subsample of a scenario pool.

    Default stratification is by attack operator: proportional
    allocation across operators with every operator guaranteed at
    least one scenario (the honest ``null`` leg must stay represented
    -- the false-reject penalty is undefined without honest slots).
    When ``channels`` is provided (Run 4, ``docs/dev/RL_OPTIMIZATION.md``),
    the stratum key becomes ``(attack, channel)`` so every channel x
    operator cell keeps a floor of one scenario; operator-only pools
    left per-cell coverage to the within-operator RNG and starved both
    the gradient signal and, critically, best-checkpoint selection on
    the fading x dynamic-attack strata (the Phase-8 RQ3 finding).
    ``channels=None`` is byte-identical to the pre-Run-4 behavior:
    the same RNG draw sequence produces the same pools, so Run-3
    provenance remains reproducible under this code.

    ``max_scenarios=None`` (or >= pool size) returns the pool
    unchanged. Output order is sorted for byte-stability.
    """
    ids = [str(s) for s in scenario_ids]
    if len(ids) != len(attacks):
        raise PPOTrainError(
            f"scenario_ids ({len(ids)}) and attacks ({len(attacks)}) must share length"
        )
    if channels is not None and len(ids) != len(channels):
        raise PPOTrainError(
            f"scenario_ids ({len(ids)}) and channels ({len(channels)}) must share length"
        )
    if max_scenarios is None or int(max_scenarios) >= len(ids):
        return sorted(ids)

    budget = int(max_scenarios)
    if channels is None:
        keyed = sorted(zip(ids, ((str(a),) for a in attacks), strict=True))
        axis_desc = "attack families"
        knob_hint = "raise train_pool.max_*_scenarios"
    else:
        keyed = sorted(
            zip(
                ids, ((str(a), str(c)) for a, c in zip(attacks, channels, strict=True)), strict=True
            )
        )
        axis_desc = "(attack, channel) cells"
        knob_hint = "raise train_pool.max_*_scenarios or set train_pool.stratify_channels: false"
    by_stratum: dict[tuple[str, ...], list[str]] = {}
    for sid, key in keyed:
        by_stratum.setdefault(key, []).append(sid)
    strata = sorted(by_stratum)
    if budget < len(strata):
        raise PPOTrainError(
            f"max_scenarios={budget} cannot cover the {len(strata)} {axis_desc} "
            f"present; {knob_hint}"
        )

    rng = np.random.default_rng(int(seed))
    total = len(ids)
    # Proportional allocation, floor 1 per stratum, largest-remainder fill.
    quotas = {key: max(1, int(budget * len(by_stratum[key]) / total)) for key in strata}
    while sum(quotas.values()) > budget:
        key = max((k for k in strata if quotas[k] > 1), key=lambda k: quotas[k])
        quotas[key] -= 1
    remainders = sorted(
        strata,
        key=lambda k: (budget * len(by_stratum[k]) / total) - quotas[k],
        reverse=True,
    )
    idx = 0
    while sum(quotas.values()) < budget:
        key = remainders[idx % len(remainders)]
        if quotas[key] < len(by_stratum[key]):
            quotas[key] += 1
        idx += 1

    chosen: list[str] = []
    for key in strata:
        pool = by_stratum[key]
        take = min(quotas[key], len(pool))
        picks = rng.choice(len(pool), size=take, replace=False)
        chosen.extend(pool[i] for i in sorted(int(p) for p in picks))
    return sorted(chosen)


# ---------------------------------------------------------------------------
# Frozen-verifier trust scorer (lazy torch)
# ---------------------------------------------------------------------------


class FrozenVerifierScorer:
    """Sprint 7.2 ``TrustScorer`` over a frozen Phase-5 MoE checkpoint.

    Wraps the same load contract as ``scripts/04_eval_detection.py``:
    rebuild :class:`verifier.models.ZTCSIVerifier` from the checkpoint's
    recorded config, apply the ablation's stream mask, and score with
    :func:`verifier.train.score_bundle` semantics. The detector is
    frozen -- eval mode, ``no_grad`` -- and is never co-trained
    (OFFLINE_DEFENSE.md Sec. 11).
    """

    def __init__(self, checkpoint_path: Path | str) -> None:
        import torch

        from verifier.models import VerifierConfig, ZTCSIVerifier

        path = Path(checkpoint_path)
        if not path.is_file():
            raise PPOTrainError(
                f"frozen verifier checkpoint not found: {path}\n"
                "  Train it first (scripts/03_train_verifier.py)."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or "state_dict" not in payload:
            raise PPOTrainError(
                f"{path}: expected a dict with a 'state_dict' key (train_verifier output)"
            )
        provenance = payload.get("provenance", {}) or {}
        model_cfg = provenance.get("config", {}).get("model", {})
        self.ablation: str = provenance.get("ablation") or "unknown"
        model = ZTCSIVerifier(VerifierConfig(**model_cfg) if model_cfg else VerifierConfig())
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model
        self._stream_mask = model.stream_mask_for(self.ablation)
        self.oracle_mediated: bool = bool(model.oracle_mediated(self._stream_mask))
        self.checkpoint_path = path

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        import torch

        x = torch.as_tensor(np.asarray(feature_matrix), dtype=torch.float32)
        with torch.no_grad():
            out = self._model(x, stream_mask=self._stream_mask)
        return out.trust.detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PPOTrainResult:
    """Outcome of one ``(variant, seed)`` training run."""

    variant: str
    seed: int
    checkpoint_path: Path | None
    resume_path: Path | None
    provenance_path: Path | None
    diagnostics_path: Path | None
    best_iteration: int
    best_objective: float
    best_feasible: bool
    stopped_early: bool
    iterations_run: int
    oracle_mediated: bool
    provenance: dict[str, Any]
    diagnostics: dict[str, Any]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _round(value: float, precision: int) -> float:
    return round(float(value), int(precision))


def _selection_key(feasible: bool, objective: float, violation: float) -> tuple[int, float]:
    """Lexicographic selection: feasibility first, then objective
    (feasible) / negative violation (infeasible)."""
    return (1, float(objective)) if feasible else (0, -float(violation))


def _violation(cobs: Any, *, tau: float, duals_cfg: Any) -> float:
    return (
        max(0.0, float(cobs.bler_mean) - float(tau))
        + max(0.0, float(cobs.urllc_tail_fail_rate) - float(duals_cfg.epsilon_tail))
        + max(0.0, float(cobs.false_reject_rate) - float(duals_cfg.epsilon_fr))
        + max(0.0, float(cobs.oscillation) - float(duals_cfg.epsilon_osc))
    )


def _resolve_device(name: str) -> Any:
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _collect_rollout(
    env: Any,
    model: Any,
    *,
    n_slots: int,
    generator: Any,
    obs: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], np.ndarray | None, float]:
    """Collect ``n_slots`` sequential transitions (resetting across episodes).

    Returns the flat batch arrays, the per-slot info dicts, the carried
    observation for the next iteration, and the bootstrap value for GAE
    (0 when the rollout ends exactly on an episode boundary).
    """
    import torch

    obs_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []
    logp_buf: list[float] = []
    val_buf: list[float] = []
    rew_buf: list[float] = []
    done_buf: list[float] = []
    infos: list[dict[str, Any]] = []

    if obs is None:
        obs, _ = env.reset()
    for _ in range(int(n_slots)):
        with torch.no_grad():
            step = model.act(np.asarray(obs, dtype=np.float32), generator=generator)
        action = step.action.detach().cpu().numpy().astype(np.float64).reshape(-1)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

        obs_buf.append(np.asarray(obs, dtype=np.float32))
        act_buf.append(action)
        logp_buf.append(float(step.log_prob.detach().cpu()))
        val_buf.append(float(step.value.detach().cpu()))
        rew_buf.append(float(reward))
        done_buf.append(1.0 if done else 0.0)
        infos.append(info)

        obs = env.reset()[0] if done else next_obs

    if done_buf[-1] > 0.0:
        last_value = 0.0
    else:
        with torch.no_grad():
            last_value = float(model.value(np.asarray(obs, dtype=np.float32)).detach().cpu())
    carried: np.ndarray | None = obs

    batch = {
        "obs": np.stack(obs_buf, axis=0),
        "actions": np.stack(act_buf, axis=0),
        "log_probs": np.asarray(logp_buf, dtype=np.float64),
        "values": np.asarray(val_buf, dtype=np.float64),
        "rewards": np.asarray(rew_buf, dtype=np.float64),
        "dones": np.asarray(done_buf, dtype=np.float64),
    }
    return batch, infos, carried, last_value


def _evaluate_policy(
    eval_env: Any,
    model: Any,
    *,
    n_episodes: int,
    alpha_w: float,
) -> tuple[float, list[dict[str, Any]]]:
    """Deterministic (Gaussian-mean) eval pass.

    Returns the RUE objective ``mean(RUEgood - alpha_w * RUEwaste)`` and
    the flat per-slot infos (for the constraint observation).
    """
    import torch

    infos: list[dict[str, Any]] = []
    objective_terms: list[float] = []
    for _ in range(int(n_episodes)):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            with torch.no_grad():
                step = model.act(np.asarray(obs, dtype=np.float32), deterministic=True)
            action = step.action.detach().cpu().numpy().astype(np.float64).reshape(-1)
            obs, _reward, terminated, truncated, info = eval_env.step(action)
            done = bool(terminated or truncated)
            bd = info["reward_breakdown"]
            objective_terms.append(float(bd["rue_good"]) - alpha_w * float(bd["rue_waste"]))
            infos.append(info)
    if not infos:
        raise PPOTrainError("evaluation produced no slots")
    return float(np.mean(objective_terms)), infos


def _build_model(cfg: PPOExperimentConfig, *, obs_dim: int, seed: int) -> Any:
    from ppo_zt_la.actor_critic import ActorCriticConfig, ZTActorCritic

    mapping = dict(cfg.model)
    mapping["obs_dim"] = int(obs_dim)
    mapping["init_seed"] = int(seed)
    return ZTActorCritic(ActorCriticConfig.from_mapping(mapping))


def _resolve_output_dir(output_dir: Path | str | None, variant: str) -> Path:
    if output_dir is not None:
        return Path(output_dir) / variant
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "results" / "checkpoints" / "ppo_zt_la" / variant


def _build_provenance(
    *,
    cfg: PPOExperimentConfig,
    variant: str,
    seed: int,
    env: Any,
    reward: Any,
    model: Any,
    history: list[dict[str, Any]],
    eval_history: list[dict[str, Any]],
    best: dict[str, Any],
    iterations_run: int,
    stopped_early: bool,
    resumed_from: int | None,
    dataset_short_sha: str,
    git_commit: str,
    device: str,
) -> dict[str, Any]:
    return {
        "task": "ppo_zt_la_train",
        "phase": 7,
        "sprint": "7.4",
        "name": cfg.name,
        "variant": variant,
        "seed": int(seed),
        "config": {
            "experiment_hash": cfg.config_hash(),
            "ppo": asdict(cfg.ppo),
            "early_stop": asdict(cfg.early_stop),
            "model": asdict(model.config),
            "model_hash": model.config.config_hash(),
            "env_hash": env.config.config_hash(),
            "reward_hash": reward.weights.config_hash(),
        },
        "n_parameters": int(model.num_parameters()),
        "obs_dim": int(model.config.obs_dim),
        "action_dim": int(model.config.action_dim),
        "duals_final": reward.duals.as_dict(),
        "best": best,
        "history": history,
        "eval_history": eval_history,
        "iterations_run": int(iterations_run),
        "stopped_early": bool(stopped_early),
        "resumed_from_iteration": resumed_from,
        "oracle_mediated": bool(env.oracle_mediated),
        "dataset_short_sha": dataset_short_sha,
        "git_commit": git_commit,
        "device": device,
        "lut_preserving": True,
    }


# ---------------------------------------------------------------------------
# The trainer
# ---------------------------------------------------------------------------


def train_ppo_zt_la(
    cfg: PPOExperimentConfig,
    *,
    env: Any,
    eval_env: Any,
    reward: Any,
    variant: str,
    seed: int = 0,
    output_dir: Path | str | None = None,
    dataset_short_sha: str = "",
    git_commit: str = "unknown",
    save: bool = True,
    resume: bool = False,
    verbose: bool = False,
) -> PPOTrainResult:
    """Train one PPO-ZT-LA policy for ``(variant, seed)``.

    Parameters
    ----------
    cfg
        Loaded :class:`PPOExperimentConfig`.
    env, eval_env
        Sprint 7.2 :class:`ppo_zt_la.env.ZTLAEnv` instances over the
        train and held-out eval replay pools. **Contract:** ``env`` must
        have been constructed with the same :class:`ZTReward` instance
        passed as ``reward`` -- the trainer moves the duals on that
        object between rollouts (LOLLA dual cadence) and the env's
        per-slot reward must see them. Dependency-injected so unit tests
        train on synthetic scenarios without the LFS archive.
    reward
        The shared :class:`ppo_zt_la.reward.ZTReward`.
    variant
        Ladder rung name (must be a registered trainable ``ppo`` rung).
    seed
        Per-run seed: weight init (``init_seed``), exploration noise,
        and the minibatch shuffle all derive from it.
    output_dir
        Checkpoint root (default ``results/checkpoints/ppo_zt_la/``);
        the run writes into ``<output_dir>/<variant>/``.
    save
        ``False`` trains in memory and skips all disk writes (unit
        tests).
    resume
        When ``True`` and a ``<stem>.last.pt`` snapshot exists, restore
        model / optimizer / duals / RNG / histories and continue. The
        env replay pools are re-created fresh (their episode counters
        are not serialized), so a resumed run is deterministic but not
        byte-identical to an uninterrupted one; the provenance records
        ``resumed_from_iteration`` so the byte-equality gate excludes it.
    """
    import torch

    rung = cfg.rung(variant)
    if not rung.trainable:
        raise PPOTrainError(
            f"ladder rung {variant!r} is registered but not trainable (kind={rung.kind!r})"
        )

    pcfg = cfg.ppo
    escfg = cfg.early_stop
    device = _resolve_device(pcfg.device)
    if device.type != "cpu":
        raise PPOTrainError(
            "the Sprint 7.4 trainer runs the policy on CPU: the Sprint 7.3 "
            "actor-critic is deliberately RQ5-small (a two-layer MLP), the env "
            "replay is CPU-bound, and byte-equality is gated on the CPU stream. "
            "Set ppo.device: cpu (the verifier, not the policy, is the GPU tenant)."
        )

    torch.manual_seed(int(seed))
    obs_dim = int(env.observation_space.shape[0])
    model = _build_model(cfg, obs_dim=obs_dim, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=pcfg.lr)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    out_dir = _resolve_output_dir(output_dir, variant)
    stem = f"{cfg.name}__{variant}__seed{int(seed)}"
    checkpoint_path = out_dir / f"{stem}.pt"
    resume_path = out_dir / f"{stem}.last.pt"
    provenance_path = out_dir / f"{stem}.provenance.json"
    diagnostics_path = out_dir / f"{stem}.training_diagnostics.json"

    history: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_duals: dict[str, float] | None = None
    best_key: tuple[int, float] | None = None
    best_record: dict[str, Any] = {
        "iteration": -1,
        "objective": float("nan"),
        "feasible": False,
        "violation": float("nan"),
    }
    evals_without_improve = 0
    start_iteration = 0
    resumed_from: int | None = None
    stopped_early = False
    carried_obs: np.ndarray | None = None

    if resume and resume_path.is_file():
        snap = torch.load(resume_path, map_location="cpu", weights_only=False)
        if snap.get("format_version") != _RESUME_FORMAT_VERSION:
            raise PPOTrainError(
                f"unsupported resume format_version {snap.get('format_version')!r} in {resume_path}"
            )
        if snap.get("experiment_hash") != cfg.config_hash():
            raise PPOTrainError(
                f"resume snapshot {resume_path} was written under a different "
                "experiment config (hash mismatch); refusing to silently mix runs"
            )
        model.load_state_dict(snap["model_state_dict"])
        optimizer.load_state_dict(snap["optimizer_state_dict"])
        generator.set_state(snap["generator_state"])
        reward.duals.lambda_b = float(snap["duals"]["lambda_b"])
        reward.duals.lambda_u = float(snap["duals"]["lambda_u"])
        reward.duals.lambda_f = float(snap["duals"]["lambda_f"])
        reward.duals.lambda_o = float(snap["duals"]["lambda_o"])
        reward.duals.n_updates = int(snap["duals"]["n_updates"])
        history = list(snap["history"])
        eval_history = list(snap["eval_history"])
        best_state = snap.get("best_state")
        best_duals = snap.get("best_duals")
        best_record = dict(snap["best_record"])
        if best_state is not None:
            best_key = _selection_key(
                bool(best_record["feasible"]),
                float(best_record["objective"]),
                float(best_record["violation"]),
            )
        evals_without_improve = int(snap["evals_without_improve"])
        start_iteration = int(snap["iteration"]) + 1
        resumed_from = int(snap["iteration"])
        if verbose:
            print(f"  [{variant}/s{seed}] resumed at iteration {start_iteration}", flush=True)

    alpha_w = float(reward.weights.reward.alpha_w)
    tau = float(reward.weights.reward.tau)
    duals_cfg = reward.weights.duals
    prec = int(pcfg.metric_precision)

    iterations_run = start_iteration
    for k in range(start_iteration, pcfg.total_iterations):
        iterations_run = k + 1

        # -- rollout (fixed normalization within the iteration) -----------
        batch, infos, carried_obs, last_value = _collect_rollout(
            env, model, n_slots=pcfg.rollout_slots, generator=generator, obs=carried_obs
        )
        advantages, returns = compute_gae(
            batch["rewards"],
            batch["values"],
            batch["dones"],
            last_value,
            gamma=pcfg.gamma,
            gae_lambda=pcfg.gae_lambda,
        )

        # -- LR anneal with floor ------------------------------------------
        lr_k = annealed_lr(pcfg.lr, k, pcfg.total_iterations, pcfg.lr_floor_frac)
        for group in optimizer.param_groups:
            group["lr"] = lr_k

        # -- PPO epochs -----------------------------------------------------
        obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32)
        act_t = torch.as_tensor(batch["actions"], dtype=torch.float32)
        old_logp_t = torch.as_tensor(batch["log_probs"], dtype=torch.float32)
        old_val_t = torch.as_tensor(batch["values"], dtype=torch.float32)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32)
        ret_t = torch.as_tensor(returns, dtype=torch.float32)

        n = int(obs_t.shape[0])
        mb_size = max(1, n // pcfg.minibatches)
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []

        for _epoch in range(pcfg.epochs):
            perm = torch.randperm(n, generator=generator)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                logp, entropy, value = model.evaluate_actions(obs_t[idx], act_t[idx])
                adv_mb = adv_t[idx]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std(unbiased=False) + 1.0e-8)

                ratio = torch.exp(logp - old_logp_t[idx])
                s1 = ratio * adv_mb
                s2 = torch.clamp(ratio, 1.0 - pcfg.clip_eps, 1.0 + pcfg.clip_eps) * adv_mb
                policy_loss = -torch.min(s1, s2).mean()

                v_clipped = old_val_t[idx] + torch.clamp(
                    value - old_val_t[idx], -pcfg.value_clip_eps, pcfg.value_clip_eps
                )
                v_loss = (
                    0.5 * torch.max((value - ret_t[idx]) ** 2, (v_clipped - ret_t[idx]) ** 2).mean()
                )

                ent = entropy.mean()
                loss = policy_loss + pcfg.value_coef * v_loss - pcfg.entropy_coef * ent

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if pcfg.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), pcfg.grad_clip_norm)
                optimizer.step()

                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(v_loss.detach()))
                entropies.append(float(ent.detach()))
                approx_kls.append(float((old_logp_t[idx] - logp).mean().detach()))

        # -- Welford stats fold (after the epochs; see module docstring) ----
        model.update_obs_stats(batch["obs"])

        # -- Lagrangian dual ascent (once per iteration) ---------------------
        train_cobs = constraint_observation_from_infos(infos)
        duals_snapshot = reward.update_duals(train_cobs)

        if (k + 1) % pcfg.log_every == 0 or k == start_iteration:
            history.append(
                {
                    "iteration": k,
                    "lr": _round(lr_k, prec),
                    "mean_reward": _round(float(np.mean(batch["rewards"])), prec),
                    "policy_loss": _round(float(np.mean(policy_losses)), prec),
                    "value_loss": _round(float(np.mean(value_losses)), prec),
                    "entropy": _round(float(np.mean(entropies)), prec),
                    "approx_kl": _round(float(np.mean(approx_kls)), prec),
                    "bler_mean": _round(train_cobs.bler_mean, prec),
                    "urllc_tail_fail_rate": _round(train_cobs.urllc_tail_fail_rate, prec),
                    "false_reject_rate": _round(train_cobs.false_reject_rate, prec),
                    "oscillation": _round(train_cobs.oscillation, prec),
                    "duals": {kk: _round(vv, prec) for kk, vv in duals_snapshot.items()},
                }
            )

        # -- periodic deterministic eval + selection -------------------------
        if (k + 1) % escfg.eval_every == 0:
            objective, eval_infos = _evaluate_policy(
                eval_env, model, n_episodes=escfg.n_eval_episodes, alpha_w=alpha_w
            )
            eval_cobs = constraint_observation_from_infos(eval_infos)
            violation = _violation(eval_cobs, tau=tau, duals_cfg=duals_cfg)
            feasible = violation <= float(escfg.feasibility_tol)
            key = _selection_key(feasible, objective, violation)
            improved = best_key is None or key > best_key

            eval_history.append(
                {
                    "iteration": k,
                    "objective": _round(objective, prec),
                    "violation": _round(violation, prec),
                    "feasible": bool(feasible),
                    "bler_mean": _round(eval_cobs.bler_mean, prec),
                    "urllc_tail_fail_rate": _round(eval_cobs.urllc_tail_fail_rate, prec),
                    "false_reject_rate": _round(eval_cobs.false_reject_rate, prec),
                    "oscillation": _round(eval_cobs.oscillation, prec),
                    "improved": bool(improved),
                }
            )

            if improved:
                best_key = key
                best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
                best_duals = dict(duals_snapshot)
                best_record = {
                    "iteration": int(k),
                    "objective": _round(objective, prec),
                    "feasible": bool(feasible),
                    "violation": _round(violation, prec),
                }
                evals_without_improve = 0
            else:
                evals_without_improve += 1

            if verbose:
                star = " *" if improved else ""
                print(
                    f"  [{variant}/s{seed}] iter {k + 1:>5}/{pcfg.total_iterations} "
                    f"obj={objective:.5f} viol={violation:.5f} "
                    f"feasible={feasible} lam_b={duals_snapshot['lambda_b']:.3f}{star}",
                    flush=True,
                )

            if (
                not improved
                and escfg.patience_evals is not None
                and (k + 1) >= escfg.min_iterations
                and evals_without_improve >= escfg.patience_evals
            ):
                stopped_early = True
                if verbose:
                    print(
                        f"  [{variant}/s{seed}] early stop at iteration {k + 1} "
                        f"(no eval improvement for {escfg.patience_evals} evals)",
                        flush=True,
                    )
                break

        # -- periodic resume snapshot ----------------------------------------
        if save and pcfg.checkpoint_every > 0 and (k + 1) % pcfg.checkpoint_every == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "format_version": _RESUME_FORMAT_VERSION,
                    "experiment_hash": cfg.config_hash(),
                    "variant": variant,
                    "seed": int(seed),
                    "iteration": int(k),
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "generator_state": generator.get_state(),
                    "duals": reward.duals.as_dict(),
                    "history": history,
                    "eval_history": eval_history,
                    "best_state": best_state,
                    "best_duals": best_duals,
                    "best_record": best_record,
                    "evals_without_improve": int(evals_without_improve),
                },
                resume_path,
            )

    # -- finalize: restore best, freeze normalizer, persist -------------------
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_record = {
            "iteration": int(iterations_run - 1),
            "objective": float("nan"),
            "feasible": False,
            "violation": float("nan"),
        }
    model.obs_normalizer.freeze()

    provenance = _build_provenance(
        cfg=cfg,
        variant=variant,
        seed=seed,
        env=env,
        reward=reward,
        model=model,
        history=history,
        eval_history=eval_history,
        best=best_record,
        iterations_run=iterations_run,
        stopped_early=stopped_early,
        resumed_from=resumed_from,
        dataset_short_sha=dataset_short_sha,
        git_commit=git_commit,
        device=str(device),
    )

    # -- K5/K6 training diagnostics (Sprint R2.2) ------------------------------
    # K5 is the closed-form Gaussian entropy of the *selected checkpoint's*
    # ln-sigma head, read through the same clamp the policy applies at query
    # time (best_state was restored above, so this is the deployed policy).
    with torch.no_grad():
        clamped_log_std = torch.clamp(
            model.policy_head.log_std,
            min=float(model.config.log_std_min),
            max=float(model.config.log_std_max),
        )
    entropy_nats = policy_action_entropy_from_log_std([float(v) for v in clamped_log_std.tolist()])
    diagnostics = build_training_diagnostics(
        task="ppo_zt_la_train",
        learner="ppo",
        name=cfg.name,
        variant=variant,
        seed=int(seed),
        eval_history=eval_history,
        best=best_record,
        iterations_run=iterations_run,
        metric_precision=prec,
        policy_action_entropy=entropy_nats,
    )

    saved_checkpoint: Path | None = None
    saved_resume: Path | None = resume_path if (save and resume_path.is_file()) else None
    saved_provenance: Path | None = None
    saved_diagnostics: Path | None = None
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = model.to_checkpoint_payload()
        payload["duals"] = dict(best_duals) if best_duals is not None else reward.duals.as_dict()
        payload["provenance"] = provenance
        torch.save(payload, checkpoint_path)
        provenance_path.write_text(
            json.dumps(provenance, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        saved_diagnostics = write_training_diagnostics(diagnostics_path, diagnostics)
        saved_checkpoint = checkpoint_path
        saved_provenance = provenance_path

    return PPOTrainResult(
        variant=variant,
        seed=int(seed),
        checkpoint_path=saved_checkpoint,
        resume_path=saved_resume,
        provenance_path=saved_provenance,
        diagnostics_path=saved_diagnostics,
        best_iteration=int(best_record["iteration"]),
        best_objective=float(best_record["objective"]),
        best_feasible=bool(best_record["feasible"]),
        stopped_early=stopped_early,
        iterations_run=int(iterations_run),
        oracle_mediated=bool(env.oracle_mediated),
        provenance=provenance,
        diagnostics=diagnostics,
    )
