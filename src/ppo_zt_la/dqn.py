"""DQN learner ablation over the ZT-LA replay env (Revision Sprint R1.3).

Implements ``train_dqn_zt_la(cfg, ...) -> DQNTrainResult``: a deliberately
*simple* discrete-action deep Q-network trained over the exact Sprint 7.2
:class:`ppo_zt_la.env.ZTLAEnv` replay environment, the exact Sprint 7.1
:class:`ppo_zt_la.reward.ZTReward` Lagrangian reward, and the exact Sprint
7.2 observation vector that PPO-ZT-LA consumes. This is DEFENSE_PEER_REVIEW.md
item 2 (the "why not just DQN" learner ablation): **only the learner differs;
env, reward, and observation are byte-identical to the PPO path.**

Shared-surface contract (the load-bearing R1.3 invariant)
---------------------------------------------------------
* **Env.** The trainer consumes the same :class:`~ppo_zt_la.env.ZTLAEnv`
  instances the PPO driver builds (dependency-injected, identical
  construction); no DQN-specific env subclass or wrapper class exists.
* **Reward + Lagrangian mechanism.** The trainer moves the shared
  :class:`~ppo_zt_la.reward.ZTReward` duals once per iteration from the
  rollout-batch constraint observation via
  :func:`ppo_zt_la.train.constraint_observation_from_infos` -- the same
  dual cadence, the same ``J`` estimators, the same
  :class:`~ppo_zt_la.reward.DualAscentConfig` knobs as PPO-ZT-LA.
* **Observation.** The Q-network reads ``env.observation_space`` width
  directly (Run-4 46-d, or +6 with ``include_fch``; Sprint R1.1) and reuses
  the checkpointed :class:`~ppo_zt_la.actor_critic.RunningObsNormalizer`,
  so normalization semantics and train/deploy parity match the PPO policy.

Discrete action map (LUT-preserving; governing constraint 0.1)
--------------------------------------------------------------
The DQN is discrete over :data:`N_DISCRETE_ACTIONS` = 28 actions -- one
decision level per schedulable entry of the 28-row SINR-to-MCS LUT
(TS 38.214 table-1 MCS indices 0..27; reserved rows 28-31 are never
schedulable). The map is **not** a raw-MCS selector: action ``i`` decodes
to a raw ``(4,)`` env action whose ``delta_ZT`` component is the ``i``-th
level of a fixed 28-point grid over the raw residual box ``[-1, +1]``
(rank-cap / probe / hold pinned to their nominal-off values), and the env
then maps ``LUT(gamma_hat_auth + delta_ZT)`` exactly as it does for PPO.
The final MCS therefore always exits the inner-loop LUT under the
``z_t``-bounded authority budget -- the DQN inherits the Zero-Trust
bounding for free and the emitted MCS is LUT-valid in ``[0, 27]`` by
construction. Granularity note: 28 levels over the raw box give one level
per LUT row at full authority budget; the exact-zero nominal raw action is
not on the grid (nearest levels are ``+-1/27`` raw), so the DEF-G2
bit-exact-passthrough attestation remains a PPO-policy property, not a
DQN one -- deliberate, and recorded in the provenance.

Learner mechanics (kept vanilla on purpose)
-------------------------------------------
Single online network + hard-synced target network, uniform-replay
buffer, epsilon-greedy linear exploration anneal, Huber TD loss, Adam,
constant learning rate. No double-DQN, no dueling, no prioritized replay:
the reviewer question this closes is whether a *simpler* discrete learner
matches the constrained PPO residual, so the baseline stays canonical.
Known property, documented rather than patched: replay-buffer rewards are
computed under the dual variables current at collection time, so under a
moving Lagrangian the buffer is mildly off-policy in the reward -- the
same nonstationarity PPO's on-policy batches see within one iteration,
stretched over the buffer horizon. ``buffer_size`` bounds the staleness.

Training diagnostics (K5/K6 analogs; DEFENSE_PEER_REVIEW.md R1.3 / R2.2)
------------------------------------------------------------------------
Every run writes a byte-stable ``<stem>.training_diagnostics.json``
carrying ``convergence_iteration`` (first feasible eval), the normalized
``auc_learning_curve`` over the deterministic-eval objective, and the
``epsilon_final`` exploration endpoint (the DQN analog of the PPO policy
entropy). As of Sprint R2.2 the pure computations and the payload schema
are owned by :mod:`ppo_zt_la.diagnostics` (one implementation, one key
set, both learners); :func:`convergence_iteration_from_eval_history` and
:func:`auc_learning_curve_from_eval_history` remain re-exported here as
delegating wrappers for backward compatibility, with the AUC wrapper
translating :class:`~ppo_zt_la.diagnostics.TrainingDiagnosticsError`
into :class:`DQNTrainError` (the R1.3-pinned exception surface).

Determinism
-----------
Weight init (``init_seed``), epsilon-greedy draws and minibatch sampling
(one seeded ``numpy`` Generator), and the env's per-episode decode RNG are
all seeded; the provenance and diagnostics JSONs are byte-stable
(``sort_keys=True, indent=2``, trailing newline, metrics rounded), so two
uninterrupted runs at a fixed seed on a fixed device produce byte-identical
JSON artifacts. The torch ``.pt`` checkpoint is not claimed byte-identical
(pickle storage layout). No resume path: the DQN baseline is a short
train-once ablation, and omitting resume keeps the byte-equality claim
unconditional.

Import discipline
-----------------
This module imports torch at load time -- the same discipline as
:mod:`ppo_zt_la.actor_critic`: ``import ppo_zt_la`` stays torch-free
because the package ``__init__`` never imports this module; only the
Sprint R1.3 driver (``scripts/05b_train_dqn.py``) and the unit tests --
which need torch anyway -- do ``from ppo_zt_la.dqn import ...``.

References
----------
* DEFENSE_PEER_REVIEW.md Sprint R1.3 (deliverables, tests, DoD).
* ppo_zt_la.train (config-surface conventions, dual cadence, selection).
* Mnih et al., "Human-level control through deep reinforcement
  learning" (Nature 2015) -- the canonical DQN this baseline replicates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
import yaml
from torch import nn

from ppo_zt_la.actor_critic import RunningObsNormalizer
from ppo_zt_la.diagnostics import (
    TrainingDiagnosticsError,
    build_training_diagnostics,
    write_training_diagnostics,
)
from ppo_zt_la.diagnostics import (
    auc_learning_curve_from_eval_history as _shared_auc_learning_curve,
)
from ppo_zt_la.diagnostics import (
    convergence_iteration_from_eval_history as _shared_convergence_iteration,
)
from ppo_zt_la.train import EarlyStopConfig, PPOSplitConfig, TrainPoolConfig
from ppo_zt_la.train import constraint_observation_from_infos as _constraint_obs_from_infos

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping

__all__ = [
    "N_DISCRETE_ACTIONS",
    "DQNConfig",
    "DQNConfigError",
    "DQNExperimentConfig",
    "DQNRung",
    "DQNTrainError",
    "DQNTrainResult",
    "QNetworkConfig",
    "ZTQNetwork",
    "auc_learning_curve_from_eval_history",
    "convergence_iteration_from_eval_history",
    "discrete_action_table",
    "epsilon_at",
    "load_dqn_config",
    "raw_action_for_index",
    "train_dqn_zt_la",
]

#: One discrete decision level per schedulable SINR-to-MCS LUT row
#: (TS 38.214 table-1 MCS indices 0..27; module docstring).
N_DISCRETE_ACTIONS: int = 28

#: Checkpoint-payload schema version (bumped on breaking layout change).
_CHECKPOINT_FORMAT_VERSION: int = 1

#: Raw-action width of :func:`ppo_zt_la.env.decode_action`
#: (delta_ZT, rank cap, probe, hold). Mirrored by convention -- the env
#: remains the single decode authority at the rollout boundary.
_RAW_ACTION_DIM: int = 4

# LOLLA orthogonal-init default for hidden layers, precomputed at module
# level (RUF009 forbids function calls in dataclass field defaults).
_DEFAULT_HIDDEN_GAIN: float = math.sqrt(2.0)

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


class DQNConfigError(ValueError):
    """A DQN experiment config was malformed or contradictory."""


class DQNTrainError(RuntimeError):
    """The DQN trainer could not run."""


# ---------------------------------------------------------------------------
# Discrete -> raw action map (the only DQN-specific control surface)
# ---------------------------------------------------------------------------


def discrete_action_table() -> np.ndarray:
    """The fixed ``(N_DISCRETE_ACTIONS, 4)`` discrete->raw action table.

    Row ``i`` is the raw env action for discrete action ``i``: the
    ``delta_ZT`` component is the ``i``-th level of a uniform 28-point
    grid over the raw residual box ``[-1, +1]`` and the rank-cap / probe /
    hold components are pinned to ``0.0`` (no cap; guards off under the
    strict ``> 0`` gate of :func:`ppo_zt_la.env.decode_action`). The env
    scales the residual by the ``z_t`` authority budget and maps through
    the inner-loop LUT exactly as it does for the PPO policy, so the
    emitted MCS is LUT-valid in ``[0, 27]`` by construction.
    """
    table = np.zeros((N_DISCRETE_ACTIONS, _RAW_ACTION_DIM), dtype=np.float64)
    table[:, 0] = np.linspace(-1.0, 1.0, N_DISCRETE_ACTIONS, dtype=np.float64)
    return table


def raw_action_for_index(index: int) -> np.ndarray:
    """The raw ``(4,)`` env action for discrete action ``index``."""
    idx = int(index)
    if not (0 <= idx < N_DISCRETE_ACTIONS):
        raise DQNTrainError(
            f"discrete action index must be in [0, {N_DISCRETE_ACTIONS}); got {idx}"
        )
    return discrete_action_table()[idx].copy()


def epsilon_at(iteration: int, *, start: float, final: float, decay_iterations: int) -> float:
    """Linear epsilon-greedy anneal: ``start -> final`` then flat.

    ``epsilon(k) = start + (final - start) * min(1, k / decay_iterations)``.
    Pure so the schedule is unit-testable and reproducible from the
    provenance knobs alone.
    """
    frac = min(1.0, float(iteration) / float(max(int(decay_iterations), 1)))
    return float(start) + (float(final) - float(start)) * frac


# ---------------------------------------------------------------------------
# Q-network (reuses the PPO observation normalizer; RQ5-small)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QNetworkConfig:
    """Hyperparameters for :class:`ZTQNetwork`.

    The Sprint R1.3 driver binds the ``model:`` section of
    ``configs/ppo/dqn_run5.yaml`` here through :meth:`from_mapping`
    (unknown keys rejected -- the same typo guard as the PPO model
    config). ``obs_dim`` and ``init_seed`` are injected by the trainer
    (env width / per-run seed) exactly as in the PPO path.

    The action head width is fixed at :data:`N_DISCRETE_ACTIONS` and is
    deliberately not a YAML knob: the discrete surface is pinned to the
    28-row MCS LUT (module docstring).
    """

    obs_dim: int
    hidden_dim: int = 64
    n_hidden_layers: int = 2
    activation: str = "tanh"
    hidden_gain: float = _DEFAULT_HIDDEN_GAIN
    output_gain: float = 1.0
    obs_clip: float = 10.0
    obs_norm_eps: float = 1.0e-8
    init_seed: int | None = 0

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "obs_dim",
            "hidden_dim",
            "n_hidden_layers",
            "activation",
            "hidden_gain",
            "output_gain",
            "obs_clip",
            "obs_norm_eps",
            "init_seed",
        }
    )

    def __post_init__(self) -> None:
        if int(self.obs_dim) < 1:
            raise DQNConfigError(f"obs_dim must be >= 1; got {self.obs_dim}")
        if int(self.hidden_dim) < 1:
            raise DQNConfigError(f"hidden_dim must be >= 1; got {self.hidden_dim}")
        if int(self.n_hidden_layers) < 1:
            raise DQNConfigError(f"n_hidden_layers must be >= 1; got {self.n_hidden_layers}")
        if self.activation not in _ACTIVATIONS:
            raise DQNConfigError(
                f"activation must be one of {sorted(_ACTIVATIONS)}; got {self.activation!r}"
            )
        for name in ("hidden_gain", "output_gain"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0.0:
                raise DQNConfigError(f"{name} must be finite and > 0; got {val}")
        if not np.isfinite(float(self.obs_clip)) or float(self.obs_clip) <= 0.0:
            raise DQNConfigError(f"obs_clip must be finite and > 0; got {self.obs_clip}")
        if not np.isfinite(float(self.obs_norm_eps)) or float(self.obs_norm_eps) <= 0.0:
            raise DQNConfigError(f"obs_norm_eps must be finite and > 0; got {self.obs_norm_eps}")

    @property
    def n_actions(self) -> int:
        """The fixed discrete action count (see :data:`N_DISCRETE_ACTIONS`)."""
        return N_DISCRETE_ACTIONS

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> QNetworkConfig:
        """Build a config from a YAML-derived mapping (unknown keys fail)."""
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise DQNConfigError(
                f"unknown q-network config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        if "obs_dim" not in mapping:
            raise DQNConfigError("q-network config requires 'obs_dim'")
        return cls(**dict(mapping))

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of this config."""
        blob = json.dumps(asdict(self), sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _orthogonal_linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(int(in_dim), int(out_dim))
    nn.init.orthogonal_(layer.weight, gain=float(gain))
    nn.init.zeros_(layer.bias)
    return layer


class ZTQNetwork(nn.Module):
    """Feedforward Q-network over the shared ZT-LA observation.

    One shallow MLP trunk (same shape family as the PPO actor / critic
    trunks: orthogonal init, tanh default, hidden 64) feeding a linear
    head of :data:`N_DISCRETE_ACTIONS` Q-values. Observations pass
    through the same checkpointed
    :class:`~ppo_zt_la.actor_critic.RunningObsNormalizer` the PPO policy
    uses, so normalization semantics -- and therefore the effective
    observation the learner sees -- are identical across learners.

    Determinism: with ``config.init_seed`` set, construction runs under a
    forked, seeded torch RNG, so two constructions are byte-identical
    regardless of ambient RNG state.
    """

    def __init__(self, config: QNetworkConfig) -> None:
        super().__init__()
        self._cfg = config
        if config.init_seed is None:
            self._build(config)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.init_seed))
                self._build(config)

    def _build(self, config: QNetworkConfig) -> None:
        self.obs_normalizer = RunningObsNormalizer(
            config.obs_dim, clip=config.obs_clip, eps=config.obs_norm_eps
        )
        act_cls = _ACTIVATIONS[config.activation]
        layers: list[nn.Module] = []
        in_dim = int(config.obs_dim)
        for _ in range(int(config.n_hidden_layers)):
            layers.append(_orthogonal_linear(in_dim, config.hidden_dim, config.hidden_gain))
            layers.append(act_cls())
            in_dim = int(config.hidden_dim)
        self.trunk = nn.Sequential(*layers)
        self.q_head = _orthogonal_linear(config.hidden_dim, N_DISCRETE_ACTIONS, config.output_gain)

    # -- bookkeeping --------------------------------------------------------

    @property
    def config(self) -> QNetworkConfig:
        return self._cfg

    def num_parameters(self) -> int:
        """Trainable parameter count (RQ5 small-model bookkeeping)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -- observation plumbing -----------------------------------------------

    def update_obs_stats(self, obs: torch.Tensor | np.ndarray) -> None:
        """Fold raw rollout observations into the Welford normalizer."""
        self.obs_normalizer.update(obs)

    # -- Q queries ------------------------------------------------------------

    def q_values(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Q(o, .) after normalization; shape follows the input batch dim."""
        return self.q_head(self.trunk(self.obs_normalizer.normalize(obs)))

    def greedy_action_index(self, obs: torch.Tensor | np.ndarray) -> int:
        """Deterministic argmax action for one observation (first-max tie)."""
        q = self.q_values(np.asarray(obs, dtype=np.float32).reshape(-1))
        return int(torch.argmax(q).item())

    # -- checkpoint payload (file IO is the Sprint R1.3 driver's job) ----------

    def to_checkpoint_payload(self) -> dict[str, Any]:
        """In-memory checkpoint: config + weights + normalizer stats."""
        return {
            "format_version": _CHECKPOINT_FORMAT_VERSION,
            "learner": "dqn",
            "config": asdict(self._cfg),
            "config_hash": self._cfg.config_hash(),
            "state_dict": self.state_dict(),
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: Mapping[str, Any]) -> ZTQNetwork:
        """Rebuild a Q-network from :meth:`to_checkpoint_payload` output."""
        version = payload.get("format_version")
        if version != _CHECKPOINT_FORMAT_VERSION:
            raise DQNTrainError(
                f"unsupported checkpoint format_version {version!r}; "
                f"expected {_CHECKPOINT_FORMAT_VERSION}"
            )
        if payload.get("learner") != "dqn":
            raise DQNTrainError(
                f"checkpoint learner {payload.get('learner')!r} is not 'dqn'; refusing to "
                "load a non-DQN payload through ZTQNetwork"
            )
        config = QNetworkConfig.from_mapping(payload["config"])
        model = cls(config)
        model.load_state_dict(payload["state_dict"])
        return model


# ---------------------------------------------------------------------------
# DQN optimization config (maps 1:1 to the ``dqn:`` YAML section)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DQNConfig:
    """DQN optimization knobs (maps 1:1 to the ``dqn:`` YAML section).

    Attributes
    ----------
    total_iterations
        Maximum training iterations. Each iteration collects
        ``rollout_slots`` transitions and performs
        ``train_steps_per_iteration`` gradient steps. Early stopping
        (:class:`~ppo_zt_la.train.EarlyStopConfig`) usually terminates
        before this cap.
    rollout_slots
        Transitions collected per iteration -- kept name-identical to the
        PPO knob so the dual-update batch (once per iteration, from these
        transitions' infos) has the same cadence and batch size.
    buffer_size / batch_size / train_steps_per_iteration
        Uniform replay-buffer capacity, TD minibatch size, and gradient
        steps per iteration. Gradient steps are skipped (and logged as
        such) until the buffer holds at least one full minibatch.
    gamma
        Discount factor (matches the PPO 0.99 default).
    lr
        Constant Adam learning rate. Deliberately not annealed: the
        vanilla-DQN baseline stays canonical, and the LR-floor rationale
        (duals still moving under a frozen policy) is guarded here by the
        exploration floor ``epsilon_final`` instead.
    epsilon_start / epsilon_final / epsilon_decay_iterations
        Linear epsilon-greedy anneal knobs (:func:`epsilon_at`).
    target_sync_every
        Hard target-network sync cadence, in iterations.
    grad_clip_norm
        Global gradient-norm clip (``null`` disables).
    device
        ``cpu`` / ``cuda`` / ``auto``. The trainer requires the resolved
        device to be CPU (same byte-equality rationale as the PPO
        trainer; the verifier, not the learner, is the GPU tenant).
    log_every
        Record a history entry every N iterations.
    metric_precision
        Rounding for the byte-stable provenance / diagnostics JSON.
    """

    total_iterations: int = 1500
    rollout_slots: int = 4096
    buffer_size: int = 65536
    batch_size: int = 256
    train_steps_per_iteration: int = 64
    gamma: float = 0.99
    lr: float = 2.5e-4
    epsilon_start: float = 1.0
    epsilon_final: float = 0.05
    epsilon_decay_iterations: int = 500
    target_sync_every: int = 4
    grad_clip_norm: float | None = 10.0
    device: str = "cpu"
    log_every: int = 10
    metric_precision: int = 8

    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "total_iterations",
            "rollout_slots",
            "buffer_size",
            "batch_size",
            "train_steps_per_iteration",
            "gamma",
            "lr",
            "epsilon_start",
            "epsilon_final",
            "epsilon_decay_iterations",
            "target_sync_every",
            "grad_clip_norm",
            "device",
            "log_every",
            "metric_precision",
        }
    )

    def __post_init__(self) -> None:
        int_names = (
            "total_iterations",
            "rollout_slots",
            "buffer_size",
            "batch_size",
            "train_steps_per_iteration",
            "epsilon_decay_iterations",
            "target_sync_every",
            "log_every",
        )
        for name in int_names:
            if int(getattr(self, name)) < 1:
                raise DQNConfigError(f"dqn.{name} must be >= 1; got {getattr(self, name)}")
        if int(self.batch_size) > int(self.buffer_size):
            raise DQNConfigError(
                f"dqn.batch_size ({self.batch_size}) must be <= "
                f"dqn.buffer_size ({self.buffer_size})"
            )
        gamma = float(self.gamma)
        if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise DQNConfigError(f"dqn.gamma must be in (0, 1]; got {gamma}")
        lr = float(self.lr)
        if not np.isfinite(lr) or lr <= 0.0:
            raise DQNConfigError(f"dqn.lr must be finite and > 0; got {lr}")
        eps_s, eps_f = float(self.epsilon_start), float(self.epsilon_final)
        for name, val in (("epsilon_start", eps_s), ("epsilon_final", eps_f)):
            if not np.isfinite(val) or not (0.0 <= val <= 1.0):
                raise DQNConfigError(f"dqn.{name} must be in [0, 1]; got {val}")
        if eps_f > eps_s:
            raise DQNConfigError(
                f"dqn.epsilon_final ({eps_f}) must be <= dqn.epsilon_start ({eps_s})"
            )
        if self.grad_clip_norm is not None:
            gcn = float(self.grad_clip_norm)
            if not np.isfinite(gcn) or gcn <= 0.0:
                raise DQNConfigError(f"dqn.grad_clip_norm must be finite and > 0; got {gcn}")
        if self.device not in ("cpu", "cuda", "auto"):
            raise DQNConfigError(f"dqn.device must be cpu/cuda/auto; got {self.device!r}")
        if int(self.metric_precision) < 1:
            raise DQNConfigError(f"dqn.metric_precision must be >= 1; got {self.metric_precision}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DQNConfig:
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise DQNConfigError(
                f"unknown dqn config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        return cls(**dict(mapping))


# ---------------------------------------------------------------------------
# Experiment config (name / model / dqn / early_stop / split / train_pool /
# ladder) -- section classes shared with ppo_zt_la.train where they overlap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DQNRung:
    """One DQN ladder rung: a pure (env, reward) config selection.

    Every DQN rung is trainable by definition (the non-trainable rungs of
    the Phase-8 dispatch remain registered in the PPO config's ladder;
    this registry only names the DQN learner's own env/reward pairings,
    e.g. the ``include_fch`` off/on pair the R1.3 spec requires).
    """

    name: str
    env_config: str
    reward_config: str
    note: str = ""

    _FIELDS: ClassVar[frozenset[str]] = frozenset({"name", "env_config", "reward_config", "note"})

    def __post_init__(self) -> None:
        if not self.name:
            raise DQNConfigError("dqn ladder rung requires a non-empty name")
        if not self.env_config or not self.reward_config:
            raise DQNConfigError(
                f"dqn ladder rung {self.name!r} must pin both env_config and reward_config YAMLs"
            )

    @classmethod
    def from_mapping(cls, name: str, mapping: Mapping[str, Any]) -> DQNRung:
        unknown = sorted(set(mapping) - (cls._FIELDS - {"name"}))
        if unknown:
            raise DQNConfigError(
                f"dqn ladder rung {name!r}: unknown keys {unknown!r}; "
                f"known: {sorted(cls._FIELDS - {'name'})!r}"
            )
        return cls(name=name, **dict(mapping))


@dataclass(frozen=True)
class DQNExperimentConfig:
    """The resolved ``configs/ppo/dqn_run5.yaml`` surface.

    ``early_stop`` / ``split`` / ``train_pool`` reuse the PPO section
    dataclasses verbatim (:mod:`ppo_zt_la.train`), so the eval-selection
    semantics, the blocked K-fold plan, and the stratified pool
    construction are shared by class, not by convention. ``model`` is the
    raw YAML mapping: ``obs_dim`` (env-derived) and ``init_seed`` (the
    per-run seed) are injected by the trainer and rejected here, exactly
    as in the PPO config.
    """

    name: str
    model: dict[str, Any] = field(default_factory=dict)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    early_stop: EarlyStopConfig = field(default_factory=EarlyStopConfig)
    split: PPOSplitConfig = field(default_factory=PPOSplitConfig)
    train_pool: TrainPoolConfig = field(default_factory=TrainPoolConfig)
    ladder: tuple[DQNRung, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise DQNConfigError("dqn experiment config requires a non-empty name")
        for reserved in ("obs_dim", "init_seed"):
            if reserved in self.model:
                raise DQNConfigError(
                    f"model.{reserved} is injected by the trainer (env width / per-run "
                    "seed) and must not appear in the YAML"
                )
        names = [r.name for r in self.ladder]
        if len(names) != len(set(names)):
            raise DQNConfigError(f"dqn ladder rung names must be unique; got {names!r}")

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of this config.

        Unlike the PPO hash, ``train_pool.stratify_channels`` always
        enters the payload: the DQN config surface postdates the flag, so
        there is no legacy-hash compatibility to preserve.
        """
        payload = {
            "name": self.name,
            "model": dict(self.model),
            "dqn": asdict(self.dqn),
            "early_stop": asdict(self.early_stop),
            "split": asdict(self.split),
            "train_pool": asdict(self.train_pool),
            "ladder": [asdict(r) for r in self.ladder],
        }
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def rung(self, name: str) -> DQNRung:
        for r in self.ladder:
            if r.name == name:
                return r
        raise DQNConfigError(
            f"unknown dqn ladder rung {name!r}; registered: {[r.name for r in self.ladder]!r}"
        )


# -- YAML loading (extends deep-merge; same contract as ppo_zt_la.train) -----


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DQNConfigError(f"dqn config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise DQNConfigError(f"dqn config {path} must be a mapping; got {type(loaded).__name__}")
    return loaded


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    from collections.abc import Mapping as _Mapping

    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, _Mapping) and isinstance(out.get(key), _Mapping):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def _resolve_extends(path: Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    seen = _seen if _seen is not None else set()
    resolved = path.resolve()
    if resolved in seen:
        raise DQNConfigError(f"circular extends chain at {resolved}")
    seen.add(resolved)
    data = _load_yaml(resolved)
    parent_ref = data.pop("extends", None)
    if parent_ref is None:
        return data
    parent_path = (resolved.parent / str(parent_ref)).resolve()
    parent = _resolve_extends(parent_path, _seen=seen)
    return _merge(parent, data)


_KNOWN_SECTIONS = frozenset({"name", "model", "dqn", "early_stop", "split", "train_pool", "ladder"})


def load_dqn_config(path: Path | str) -> DQNExperimentConfig:
    """Load ``configs/ppo/dqn_run5.yaml`` (deep-merged ``extends:`` chain).

    Unknown top-level sections are rejected (fail-fast typo guard, same
    contract as :func:`ppo_zt_la.train.load_ppo_config`). Section-level
    validation errors from the shared PPO section classes propagate as
    their native ``PPOConfigError`` -- the messages already name the
    offending section and knob.
    """
    from collections.abc import Mapping as _Mapping

    merged = _resolve_extends(Path(path))
    unknown = sorted(set(merged) - _KNOWN_SECTIONS)
    if unknown:
        raise DQNConfigError(
            f"unknown top-level sections {unknown!r} in {path}; known: {sorted(_KNOWN_SECTIONS)!r}"
        )
    name = merged.get("name")
    if not isinstance(name, str) or not name:
        raise DQNConfigError(f"dqn config {path} requires a non-empty 'name'")

    def _section(key: str) -> dict[str, Any]:
        raw = merged.get(key, {})
        if raw is None:
            return {}
        if not isinstance(raw, _Mapping):
            raise DQNConfigError(f"section {key!r} must be a mapping; got {type(raw).__name__}")
        return dict(raw)

    ladder_raw = merged.get("ladder", {})
    if ladder_raw is None:
        ladder_raw = {}
    if not isinstance(ladder_raw, _Mapping):
        raise DQNConfigError(
            f"section 'ladder' must be a mapping of rung name -> rung config; "
            f"got {type(ladder_raw).__name__}"
        )
    rungs = tuple(
        DQNRung.from_mapping(str(rname), rval if isinstance(rval, _Mapping) else {})
        for rname, rval in ladder_raw.items()
    )
    if not rungs:
        raise DQNConfigError(f"dqn config {path} registers no ladder rungs")

    return DQNExperimentConfig(
        name=name,
        model=_section("model"),
        dqn=DQNConfig.from_mapping(_section("dqn")),
        early_stop=EarlyStopConfig.from_mapping(_section("early_stop")),
        split=PPOSplitConfig.from_mapping(_section("split")),
        train_pool=TrainPoolConfig.from_mapping(_section("train_pool")),
        ladder=rungs,
    )


# ---------------------------------------------------------------------------
# Training diagnostics (K5/K6 analogs; canonical math lives in
# ppo_zt_la.diagnostics since Sprint R2.2 -- these are compatibility
# wrappers preserving the R1.3 public names and exception surface)
# ---------------------------------------------------------------------------


def convergence_iteration_from_eval_history(
    eval_history: list[dict[str, Any]],
) -> int | None:
    """First feasible deterministic-eval iteration (K6).

    Delegates to
    :func:`ppo_zt_la.diagnostics.convergence_iteration_from_eval_history`
    (the single R2.2 implementation shared with the PPO trainer).
    """
    return _shared_convergence_iteration(eval_history)


def auc_learning_curve_from_eval_history(
    eval_history: list[dict[str, Any]],
) -> float | None:
    """Iteration-normalized trapezoidal AUC of the eval objective (K6).

    Delegates to
    :func:`ppo_zt_la.diagnostics.auc_learning_curve_from_eval_history`,
    translating :class:`TrainingDiagnosticsError` into
    :class:`DQNTrainError` so the R1.3-pinned exception contract on
    non-monotone iteration logs is unchanged.
    """
    try:
        return _shared_auc_learning_curve(eval_history)
    except TrainingDiagnosticsError as exc:
        raise DQNTrainError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Replay buffer (uniform, ring, numpy)
# ---------------------------------------------------------------------------


class _ReplayBuffer:
    """Fixed-capacity uniform ring buffer over flat transitions."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self._capacity = int(capacity)
        self._obs = np.zeros((self._capacity, int(obs_dim)), dtype=np.float32)
        self._next_obs = np.zeros((self._capacity, int(obs_dim)), dtype=np.float32)
        self._actions = np.zeros(self._capacity, dtype=np.int64)
        self._rewards = np.zeros(self._capacity, dtype=np.float64)
        self._dones = np.zeros(self._capacity, dtype=np.float64)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def push(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool
    ) -> None:
        i = self._ptr
        self._obs[i] = np.asarray(obs, dtype=np.float32)
        self._next_obs[i] = np.asarray(next_obs, dtype=np.float32)
        self._actions[i] = int(action)
        self._rewards[i] = float(reward)
        self._dones[i] = 1.0 if done else 0.0
        self._ptr = (i + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, rng: np.random.Generator, batch_size: int) -> dict[str, np.ndarray]:
        if self._size < int(batch_size):
            raise DQNTrainError(
                f"replay buffer holds {self._size} transitions; cannot sample {batch_size}"
            )
        idx = rng.integers(0, self._size, size=int(batch_size))
        return {
            "obs": self._obs[idx],
            "next_obs": self._next_obs[idx],
            "actions": self._actions[idx],
            "rewards": self._rewards[idx],
            "dones": self._dones[idx],
        }


# ---------------------------------------------------------------------------
# Result container + internal helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DQNTrainResult:
    """Outcome of one ``(variant, seed)`` DQN training run."""

    variant: str
    seed: int
    checkpoint_path: Path | None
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


def _round(value: float, precision: int) -> float:
    return round(float(value), int(precision))


def _selection_key(feasible: bool, objective: float, violation: float) -> tuple[int, float]:
    """Feasibility-first lexicographic selection (PPO-trainer parity)."""
    return (1, float(objective)) if feasible else (0, -float(violation))


def _violation(cobs: Any, *, tau: float, duals_cfg: Any) -> float:
    """Total constraint violation (PPO-trainer parity; same four terms)."""
    return (
        max(0.0, float(cobs.bler_mean) - float(tau))
        + max(0.0, float(cobs.urllc_tail_fail_rate) - float(duals_cfg.epsilon_tail))
        + max(0.0, float(cobs.false_reject_rate) - float(duals_cfg.epsilon_fr))
        + max(0.0, float(cobs.oscillation) - float(duals_cfg.epsilon_osc))
    )


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _collect_rollout(
    env: Any,
    model: ZTQNetwork,
    buffer: _ReplayBuffer,
    *,
    n_slots: int,
    epsilon: float,
    rng: np.random.Generator,
    action_table: np.ndarray,
    obs: np.ndarray | None,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray | None]:
    """Collect ``n_slots`` epsilon-greedy transitions into the buffer.

    Returns the per-slot info dicts (for the dual update), the raw
    observation batch (for the Welford fold), and the carried observation
    for the next iteration.
    """
    infos: list[dict[str, Any]] = []
    obs_buf: list[np.ndarray] = []
    if obs is None:
        obs, _ = env.reset()
    for _ in range(int(n_slots)):
        obs_arr = np.asarray(obs, dtype=np.float32)
        if float(rng.random()) < float(epsilon):
            a_idx = int(rng.integers(N_DISCRETE_ACTIONS))
        else:
            with torch.no_grad():
                a_idx = model.greedy_action_index(obs_arr)
        raw_action = action_table[a_idx]
        next_obs, reward, terminated, truncated, info = env.step(raw_action)
        done = bool(terminated or truncated)

        buffer.push(obs_arr, a_idx, float(reward), np.asarray(next_obs, dtype=np.float32), done)
        obs_buf.append(obs_arr)
        infos.append(info)

        obs = env.reset()[0] if done else next_obs
    return infos, np.stack(obs_buf, axis=0), obs


def _evaluate_policy(
    eval_env: Any,
    model: ZTQNetwork,
    *,
    n_episodes: int,
    alpha_w: float,
    action_table: np.ndarray,
) -> tuple[float, list[dict[str, Any]]]:
    """Deterministic greedy eval pass (PPO Gaussian-mean protocol analog)."""
    infos: list[dict[str, Any]] = []
    objective_terms: list[float] = []
    for _ in range(int(n_episodes)):
        obs, _ = eval_env.reset()
        done = False
        while not done:
            with torch.no_grad():
                a_idx = model.greedy_action_index(np.asarray(obs, dtype=np.float32))
            obs, _reward, terminated, truncated, info = eval_env.step(action_table[a_idx])
            done = bool(terminated or truncated)
            bd = info["reward_breakdown"]
            objective_terms.append(float(bd["rue_good"]) - alpha_w * float(bd["rue_waste"]))
            infos.append(info)
    if not infos:
        raise DQNTrainError("evaluation produced no slots")
    return float(np.mean(objective_terms)), infos


def _build_model(cfg: DQNExperimentConfig, *, obs_dim: int, seed: int) -> ZTQNetwork:
    mapping = dict(cfg.model)
    mapping["obs_dim"] = int(obs_dim)
    mapping["init_seed"] = int(seed)
    return ZTQNetwork(QNetworkConfig.from_mapping(mapping))


def _resolve_output_dir(output_dir: Path | str | None, variant: str) -> Path:
    if output_dir is not None:
        return Path(output_dir) / variant
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "results" / "checkpoints" / "dqn_zt_la" / variant


def _build_provenance(
    *,
    cfg: DQNExperimentConfig,
    variant: str,
    seed: int,
    env: Any,
    reward: Any,
    model: ZTQNetwork,
    history: list[dict[str, Any]],
    eval_history: list[dict[str, Any]],
    best: dict[str, Any],
    iterations_run: int,
    stopped_early: bool,
    epsilon_final: float,
    dataset_short_sha: str,
    git_commit: str,
    device: str,
) -> dict[str, Any]:
    prec = int(cfg.dqn.metric_precision)
    return {
        "task": "dqn_zt_la_train",
        "phase": "R1",
        "sprint": "R1.3",
        "learner": "dqn",
        "name": cfg.name,
        "variant": variant,
        "seed": int(seed),
        "config": {
            "experiment_hash": cfg.config_hash(),
            "dqn": asdict(cfg.dqn),
            "early_stop": asdict(cfg.early_stop),
            "model": asdict(model.config),
            "model_hash": model.config.config_hash(),
            "env_hash": env.config.config_hash(),
            "reward_hash": reward.weights.config_hash(),
        },
        "n_parameters": int(model.num_parameters()),
        "obs_dim": int(model.config.obs_dim),
        "n_actions": int(model.config.n_actions),
        "discrete_action_map": {
            "n_actions": N_DISCRETE_ACTIONS,
            "surface": "delta_zt_raw_grid",
            "raw_min": -1.0,
            "raw_max": 1.0,
            "guards": "off",
            "rank_cap": "nominal",
        },
        "duals_final": reward.duals.as_dict(),
        "best": best,
        "history": history,
        "eval_history": eval_history,
        "iterations_run": int(iterations_run),
        "stopped_early": bool(stopped_early),
        "epsilon_final": _round(epsilon_final, prec),
        "oracle_mediated": bool(env.oracle_mediated),
        "dataset_short_sha": dataset_short_sha,
        "git_commit": git_commit,
        "device": device,
        "lut_preserving": True,
    }


def _build_diagnostics(
    *,
    cfg: DQNExperimentConfig,
    variant: str,
    seed: int,
    eval_history: list[dict[str, Any]],
    best: dict[str, Any],
    iterations_run: int,
    epsilon_final: float,
) -> dict[str, Any]:
    """The ``training_diagnostics.json`` payload (R2.2 shared schema).

    ``epsilon_final`` fills the K5 slot (the DQN analog of the PPO
    Gaussian entropy); ``policy_action_entropy`` rides as ``None`` so
    the emitted key set is identical to the PPO trainer's.
    """
    return build_training_diagnostics(
        task="dqn_zt_la_train",
        learner="dqn",
        name=cfg.name,
        variant=variant,
        seed=int(seed),
        eval_history=eval_history,
        best=best,
        iterations_run=iterations_run,
        metric_precision=int(cfg.dqn.metric_precision),
        epsilon_final=float(epsilon_final),
    )


# ---------------------------------------------------------------------------
# The trainer
# ---------------------------------------------------------------------------


def train_dqn_zt_la(
    cfg: DQNExperimentConfig,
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
    verbose: bool = False,
) -> DQNTrainResult:
    """Train one DQN-ZT-LA policy for ``(variant, seed)``.

    Parameters
    ----------
    cfg
        Loaded :class:`DQNExperimentConfig`.
    env, eval_env
        Sprint 7.2 :class:`ppo_zt_la.env.ZTLAEnv` instances over the
        train and held-out eval replay pools -- the SAME class, config
        surface, and construction the PPO driver uses. **Contract:**
        ``env`` must have been constructed with the same
        :class:`~ppo_zt_la.reward.ZTReward` instance passed as
        ``reward`` -- the trainer moves the duals on that object between
        rollouts (the PPO-identical Lagrangian cadence) and the env's
        per-slot reward must see them. Dependency-injected so unit tests
        train on synthetic scenarios without the LFS archive.
    reward
        The shared :class:`ppo_zt_la.reward.ZTReward`.
    variant
        DQN ladder rung name (must be registered in ``cfg.ladder``).
    seed
        Per-run seed: weight init (``init_seed``), epsilon-greedy draws,
        and minibatch sampling all derive from it.
    output_dir
        Checkpoint root (default ``results/checkpoints/dqn_zt_la/``);
        the run writes into ``<output_dir>/<variant>/``.
    save
        ``False`` trains in memory and skips all disk writes (unit tests).
    """
    cfg.rung(variant)  # fail loud on an unregistered rung

    dcfg = cfg.dqn
    escfg = cfg.early_stop
    device = _resolve_device(dcfg.device)
    if device.type != "cpu":
        raise DQNTrainError(
            "the Sprint R1.3 trainer runs the Q-network on CPU: the model is "
            "deliberately RQ5-small, the env replay is CPU-bound, and "
            "byte-equality is gated on the CPU stream. Set dqn.device: cpu "
            "(the verifier, not the learner, is the GPU tenant)."
        )

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    obs_dim = int(env.observation_space.shape[0])
    model = _build_model(cfg, obs_dim=obs_dim, seed=seed)
    target = _build_model(cfg, obs_dim=obs_dim, seed=seed)
    target.load_state_dict(model.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=dcfg.lr)
    buffer = _ReplayBuffer(dcfg.buffer_size, obs_dim)
    action_table = discrete_action_table()

    out_dir = _resolve_output_dir(output_dir, variant)
    stem = f"{cfg.name}__{variant}__seed{int(seed)}"
    checkpoint_path = out_dir / f"{stem}.pt"
    provenance_path = out_dir / f"{stem}.provenance.json"
    diagnostics_path = out_dir / f"{stem}.training_diagnostics.json"

    alpha_w = float(reward.weights.reward.alpha_w)
    tau = float(reward.weights.reward.tau)
    duals_cfg = reward.weights.duals
    prec = int(dcfg.metric_precision)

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
    stopped_early = False
    carried_obs: np.ndarray | None = None
    epsilon_k = float(dcfg.epsilon_start)

    iterations_run = 0
    for k in range(dcfg.total_iterations):
        iterations_run = k + 1
        epsilon_k = epsilon_at(
            k,
            start=dcfg.epsilon_start,
            final=dcfg.epsilon_final,
            decay_iterations=dcfg.epsilon_decay_iterations,
        )

        # -- epsilon-greedy rollout into the replay buffer -----------------
        infos, obs_batch, carried_obs = _collect_rollout(
            env,
            model,
            buffer,
            n_slots=dcfg.rollout_slots,
            epsilon=epsilon_k,
            rng=rng,
            action_table=action_table,
            obs=carried_obs,
        )

        # -- Welford stats fold (post-collection; PPO fold-point parity) ----
        model.update_obs_stats(obs_batch)

        # -- TD gradient steps (skipped until one full minibatch exists) ----
        td_losses: list[float] = []
        q_means: list[float] = []
        n_grad_steps = 0
        if len(buffer) >= dcfg.batch_size:
            for _ in range(dcfg.train_steps_per_iteration):
                batch = buffer.sample(rng, dcfg.batch_size)
                obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32)
                next_t = torch.as_tensor(batch["next_obs"], dtype=torch.float32)
                act_t = torch.as_tensor(batch["actions"], dtype=torch.int64)
                rew_t = torch.as_tensor(batch["rewards"], dtype=torch.float32)
                done_t = torch.as_tensor(batch["dones"], dtype=torch.float32)

                q_all = model.q_values(obs_t)
                q_sa = q_all.gather(1, act_t.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_max = target.q_values(next_t).max(dim=1).values
                    td_target = rew_t + float(dcfg.gamma) * (1.0 - done_t) * next_max
                loss = torch.nn.functional.smooth_l1_loss(q_sa, td_target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if dcfg.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), dcfg.grad_clip_norm)
                optimizer.step()

                td_losses.append(float(loss.detach()))
                q_means.append(float(q_sa.mean().detach()))
                n_grad_steps += 1

        # -- hard target sync -------------------------------------------------
        if (k + 1) % dcfg.target_sync_every == 0:
            target.load_state_dict(model.state_dict())

        # -- Lagrangian dual ascent (once per iteration; PPO cadence) ---------
        train_cobs = _constraint_obs_from_infos(infos)
        duals_snapshot = reward.update_duals(train_cobs)

        if (k + 1) % dcfg.log_every == 0 or k == 0:
            rewards_seen = [float(i["reward_breakdown"]["total"]) for i in infos]
            history.append(
                {
                    "iteration": k,
                    "epsilon": _round(epsilon_k, prec),
                    "mean_reward": _round(float(np.mean(rewards_seen)), prec),
                    "td_loss": _round(float(np.mean(td_losses)) if td_losses else 0.0, prec),
                    "q_mean": _round(float(np.mean(q_means)) if q_means else 0.0, prec),
                    "n_grad_steps": int(n_grad_steps),
                    "buffer_fill": len(buffer),
                    "bler_mean": _round(train_cobs.bler_mean, prec),
                    "urllc_tail_fail_rate": _round(train_cobs.urllc_tail_fail_rate, prec),
                    "false_reject_rate": _round(train_cobs.false_reject_rate, prec),
                    "oscillation": _round(train_cobs.oscillation, prec),
                    "duals": {kk: _round(vv, prec) for kk, vv in duals_snapshot.items()},
                }
            )

        # -- periodic deterministic (greedy) eval + selection ------------------
        if (k + 1) % escfg.eval_every == 0:
            objective, eval_infos = _evaluate_policy(
                eval_env,
                model,
                n_episodes=escfg.n_eval_episodes,
                alpha_w=alpha_w,
                action_table=action_table,
            )
            eval_cobs = _constraint_obs_from_infos(eval_infos)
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
                    f"  [{variant}/s{seed}] iter {k + 1:>5}/{dcfg.total_iterations} "
                    f"obj={objective:.5f} viol={violation:.5f} feasible={feasible} "
                    f"eps={epsilon_k:.3f}{star}",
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
        epsilon_final=epsilon_k,
        dataset_short_sha=dataset_short_sha,
        git_commit=git_commit,
        device=str(device),
    )
    diagnostics = _build_diagnostics(
        cfg=cfg,
        variant=variant,
        seed=seed,
        eval_history=eval_history,
        best=best_record,
        iterations_run=iterations_run,
        epsilon_final=epsilon_k,
    )

    saved_checkpoint: Path | None = None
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
        write_training_diagnostics(diagnostics_path, diagnostics)
        saved_checkpoint = checkpoint_path
        saved_provenance = provenance_path
        saved_diagnostics = diagnostics_path

    return DQNTrainResult(
        variant=variant,
        seed=int(seed),
        checkpoint_path=saved_checkpoint,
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
