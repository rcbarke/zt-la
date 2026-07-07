"""PPO-ZT-LA actor-critic with bounded residual action (Phase 7 Sprint 7.3).

Implements the manuscript Sec. III policy/value networks for the bounded
intrusion-prevention dApp. The actor emits the raw ``(4,)`` action
``a_ZT = (delta_ZT, r_max, b_probe, b_hold)`` in the pre-decode space the
Sprint 7.2 environment consumes (each component nominally in ``[-1, 1]``;
:func:`ppo_zt_la.env.decode_action` scales the residual by the
``z_t``-dependent authority budget and gates the guards). The critic is an
independent value MLP.

LOLLA-informed design (OFFLINE_DEFENSE.md "LOLLA Analysis", adopt-in-7.3)
-------------------------------------------------------------------------
* **Feedforward, small.** Actor and critic are two independent shallow
  MLPs (LOLLA Sec. III-C: two-layer tanh, hidden 64) -- no recurrence.
  The causal history already lives in the Sprint 7.2 observation, and the
  RQ5 O-DU latency budget wants a small forward pass.
* **Near-zero actor init.** The actor output layer is orthogonally
  initialized with gain ``0.01`` and zero bias (LOLLA Sec. III-C), so the
  deterministic initial policy emits ``a_ZT ~= 0`` and, through
  :func:`ppo_zt_la.env.decode_action`, approximates the *nominal*
  zero-intervention action -- the ``C(nominal) == 0`` / DEF-G2 safe-default
  inductive bias (initial policy ~= host OLLA/SALAD controller).
* **Deterministic guard-off at init.** ``decode_action`` gates the probe /
  hold guards on a strict sign test (``a > 0``), so a random near-zero
  mean would coin-flip them at init. The :class:`BoundedResidualHead`
  therefore initializes the guard-component biases to a small *negative*
  constant (``guard_bias_init``), extending LOLLA's ``delta ~= 0``
  safe-default to the discrete guard components: the initial deterministic
  policy is guard-off with certainty, while the bias is small enough for
  the policy to learn to enable guards.
* **State-independent log-sigma + explicit entropy surface.** ``ln sigma``
  is a learnable per-component parameter independent of the observation
  (LOLLA Sec. III-C), clamped to ``[log_std_min, log_std_max]`` for
  numerical stability. :meth:`ZTActorCritic.evaluate_actions` returns the
  closed-form Gaussian entropy so the Sprint 7.4 loss can apply the
  explicit entropy bonus LOLLA flags as critical against premature sigma
  collapse in low-dimensional continuous action spaces.
* **Welford obs-normalization frozen into the checkpoint.**
  :class:`RunningObsNormalizer` maintains Welford/Chan running mean and
  variance as module *buffers*, normalizes as
  ``clip((o - mu) / sqrt(var + eps), -c_o, +c_o)`` (LOLLA Alg. 1 line 5),
  and travels inside ``state_dict`` so the exported policy applies the
  exact training-time normalization -- train/deploy parity, which is also
  the byte-stability discipline and the Foresight online seam (same
  constants online).

Authority-budget parity
-----------------------
:meth:`BoundedResidualHead.authority_budget` /
:meth:`BoundedResidualHead.bounded_delta_db` are torch mirrors of
:func:`ppo_zt_la.env.authority_budget_db` and the residual scaling inside
:func:`ppo_zt_la.env.decode_action`. The env functions remain the single
authority at the rollout boundary; the torch mirrors exist for
per-slot logging / Sprint 7.5 runtime introspection and are pinned to the
env semantics by a byte-parity unit test. The head never selects a raw
MCS index: the final MCS is always ``LUT(gamma_hat_auth + delta_ZT)``
downstream (OFFLINE_DEFENSE.md Sec. 0.1).

Deliberately forfeited guarantee
--------------------------------
LOLLA's Prop. 1 OLLA-subsumption needs ``delta_max >= gamma_max -
gamma_min`` (~31 dB). Our authority budget is deliberately small and
shrinks with ``z_t`` -- the tight bound *is* the security property
(OFFLINE_DEFENSE.md Sprint 7.1 "paper ammunition" note).

Import discipline
-----------------
This module imports torch at load time. That is allowed because
``ppo_zt_la/__init__.py`` does **not** import it: ``import ppo_zt_la``
stays torch-free (OFFLINE_DEFENSE.md Sec. 0.5), and only the Sprint 7.4
trainer / Sprint 7.5 runtime -- which need torch anyway -- do
``from ppo_zt_la.actor_critic import ZTActorCritic``. It does not import
gymnasium or :mod:`ppo_zt_la.env`; the raw-action contract is shared by
convention and enforced by the parity tests.

References
----------
* Closing the Loop Sec. III -- bounded action ``a_ZT``.
* OFFLINE_DEFENSE.md Sprint 7.3 + "LOLLA Analysis" (adopt list).
* LOLLA (arXiv:2606.23110) Sec. III-C / Alg. 1 -- init, normalization,
  entropy, learning-rate-floor context.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping

__all__ = [
    "ACTION_DIM",
    "ActorCriticConfig",
    "ActorCriticConfigError",
    "ActorCriticStateError",
    "BoundedResidualHead",
    "PolicyStep",
    "RunningObsNormalizer",
    "ZTActorCritic",
]


#: The manuscript Sec. III action is exactly
#: ``a_ZT = (delta_ZT, r_max, b_probe, b_hold)`` -- four components, in
#: the raw pre-decode layout of :func:`ppo_zt_la.env.decode_action`.
ACTION_DIM: int = 4

#: Raw-action indices of the discrete guard components (probe, hold).
#: ``decode_action`` gates them on ``a > 0``; see ``guard_bias_init``.
_GUARD_COMPONENTS: tuple[int, int] = (2, 3)

#: Checkpoint-payload schema version (bumped on breaking layout change).
_CHECKPOINT_FORMAT_VERSION: int = 1

# LOLLA orthogonal-init default for hidden layers, precomputed at module
# level (RUF009 forbids function calls in dataclass field defaults).
_DEFAULT_HIDDEN_GAIN: float = math.sqrt(2.0)

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


class ActorCriticConfigError(ValueError):
    """Raised on an invalid actor-critic configuration.

    Fail-loud contract: a bad dimension, gain, or bound must stop the
    Sprint 7.4 trainer at construction, never mid-rollout.
    """


class ActorCriticStateError(RuntimeError):
    """Raised on runtime misuse (e.g. updating a frozen normalizer)."""


# ---------------------------------------------------------------------------
# Configuration (frozen; Sprint 7.4 YAML maps 1:1 via from_mapping)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActorCriticConfig:
    """Hyperparameters for :class:`ZTActorCritic`.

    The Sprint 7.4 driver binds the ``model:`` section of
    ``configs/ppo/ppo_zt_la.yaml`` here through :meth:`from_mapping`
    (unknown keys rejected -- the same typo guard as the env / reward
    configs), so tuning is a YAML edit, never a code change.

    Attributes
    ----------
    obs_dim
        Observation width. Must equal the Sprint 7.2
        ``ZTLAEnv.observation_space`` width (``16 + 3 * rho_window``
        (+1 with the running-BLER scalar)).
    hidden_dim
        Hidden width of the actor / critic MLP trunks (LOLLA Table II
        uses 64; keep small for the RQ5 latency budget).
    n_hidden_layers
        Number of hidden layers per trunk (LOLLA uses 2).
    activation
        Trunk activation: ``tanh`` (LOLLA), ``relu``, or ``gelu``.
    log_std_init
        Initial value of the state-independent ``ln sigma`` parameter
        (per action component).
    log_std_min / log_std_max
        Clamp bounds applied to ``ln sigma`` in the forward pass
        (numerical stability; keeps the entropy surface finite).
    hidden_gain
        Orthogonal-init gain for hidden layers (``sqrt(2)`` -- the
        standard PPO choice; LOLLA cites Saxe orthogonal init).
    actor_output_gain
        Orthogonal-init gain for the actor output layer. LOLLA's
        ``0.01`` yields the near-zero initial policy (safe default).
    critic_output_gain
        Orthogonal-init gain for the critic output layer.
    guard_bias_init
        Initial bias of the probe / hold guard components (raw-action
        indices 2 and 3). Must be ``<= 0``; a small negative value makes
        the deterministic initial policy guard-off with certainty (see
        module docstring). ``0.0`` disables the offset.
    obs_clip
        Symmetric clip ``c_o`` applied after observation normalization
        (LOLLA Alg. 1 line 5).
    obs_norm_eps
        Variance epsilon in the normalizer denominator.
    init_seed
        If not ``None``, network construction runs under a forked,
        seeded torch RNG so two constructions are byte-identical
        regardless of ambient RNG state (checkpoint byte-stability).
        ``None`` defers to the caller's global torch seed.
    """

    obs_dim: int
    hidden_dim: int = 64
    n_hidden_layers: int = 2
    activation: str = "tanh"
    log_std_init: float = -0.5
    log_std_min: float = -5.0
    log_std_max: float = 1.0
    hidden_gain: float = _DEFAULT_HIDDEN_GAIN
    actor_output_gain: float = 0.01
    critic_output_gain: float = 1.0
    guard_bias_init: float = -0.1
    obs_clip: float = 10.0
    obs_norm_eps: float = 1.0e-8
    init_seed: int | None = 0

    #: Fields accepted by :meth:`from_mapping` (typo guard).
    _FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "obs_dim",
            "hidden_dim",
            "n_hidden_layers",
            "activation",
            "log_std_init",
            "log_std_min",
            "log_std_max",
            "hidden_gain",
            "actor_output_gain",
            "critic_output_gain",
            "guard_bias_init",
            "obs_clip",
            "obs_norm_eps",
            "init_seed",
        }
    )

    def __post_init__(self) -> None:
        if int(self.obs_dim) < 1:
            raise ActorCriticConfigError(f"obs_dim must be >= 1; got {self.obs_dim}")
        if int(self.hidden_dim) < 1:
            raise ActorCriticConfigError(f"hidden_dim must be >= 1; got {self.hidden_dim}")
        if int(self.n_hidden_layers) < 1:
            raise ActorCriticConfigError(
                f"n_hidden_layers must be >= 1; got {self.n_hidden_layers}"
            )
        if self.activation not in _ACTIVATIONS:
            raise ActorCriticConfigError(
                f"activation must be one of {sorted(_ACTIVATIONS)}; got {self.activation!r}"
            )
        for name in ("hidden_gain", "actor_output_gain", "critic_output_gain"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0.0:
                raise ActorCriticConfigError(f"{name} must be finite and > 0; got {val}")
        gbias = float(self.guard_bias_init)
        if not np.isfinite(gbias) or gbias > 0.0:
            raise ActorCriticConfigError(
                f"guard_bias_init must be finite and <= 0 (guard-off at init); got {gbias}"
            )
        if not np.isfinite(float(self.obs_clip)) or float(self.obs_clip) <= 0.0:
            raise ActorCriticConfigError(f"obs_clip must be finite and > 0; got {self.obs_clip}")
        if not np.isfinite(float(self.obs_norm_eps)) or float(self.obs_norm_eps) <= 0.0:
            raise ActorCriticConfigError(
                f"obs_norm_eps must be finite and > 0; got {self.obs_norm_eps}"
            )
        lo, hi = float(self.log_std_min), float(self.log_std_max)
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
            raise ActorCriticConfigError(
                f"log_std bounds must be finite with min < max; got [{lo}, {hi}]"
            )
        init = float(self.log_std_init)
        if not np.isfinite(init) or not (lo <= init <= hi):
            raise ActorCriticConfigError(
                f"log_std_init must lie within [log_std_min, log_std_max]; "
                f"got {init} outside [{lo}, {hi}]"
            )

    @property
    def action_dim(self) -> int:
        """The fixed ``a_ZT`` width (see :data:`ACTION_DIM`)."""
        return ACTION_DIM

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ActorCriticConfig:
        """Build a config from a YAML-derived mapping (unknown keys fail)."""
        unknown = sorted(set(mapping) - cls._FIELDS)
        if unknown:
            raise ActorCriticConfigError(
                f"unknown actor-critic config keys {unknown!r}; known: {sorted(cls._FIELDS)!r}"
            )
        if "obs_dim" not in mapping:
            raise ActorCriticConfigError("actor-critic config requires 'obs_dim'")
        return cls(**dict(mapping))

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of this config."""
        payload = asdict(self)
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Welford running observation normalizer (stats live in the checkpoint)
# ---------------------------------------------------------------------------


class RunningObsNormalizer(nn.Module):
    """Welford running mean/variance normalizer with checkpointed stats.

    Statistics accumulate in float64 *buffers* (``count``, ``mean``,
    ``m2``) via the batched Welford/Chan update, so they (a) are
    numerically stable and deterministic, and (b) persist inside
    ``state_dict`` -- the exported policy normalizes with the exact
    training-time constants (LOLLA "baked into the graph"; our
    train/deploy-parity + Foresight seam).

    :meth:`normalize` applies LOLLA Alg. 1 line 5::

        o_tilde = clip((o - mu) / sqrt(var + eps), -c_o, +c_o)

    Before any update (``count == 0``) the transform degrades to the
    plain clip (``mu = 0``, ``var = 1``), so a freshly constructed policy
    is still well-defined.
    """

    count: torch.Tensor
    mean: torch.Tensor
    m2: torch.Tensor
    frozen: torch.Tensor

    def __init__(self, dim: int, *, clip: float, eps: float) -> None:
        super().__init__()
        if int(dim) < 1:
            raise ActorCriticConfigError(f"normalizer dim must be >= 1; got {dim}")
        self._dim = int(dim)
        self._clip = float(clip)
        self._eps = float(eps)
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(self._dim, dtype=torch.float64))
        self.register_buffer("m2", torch.zeros(self._dim, dtype=torch.float64))
        self.register_buffer("frozen", torch.zeros((), dtype=torch.bool))

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def n_observed(self) -> float:
        """Total observations folded into the running statistics."""
        return float(self.count.item())

    @property
    def variance(self) -> torch.Tensor:
        """Population variance; ones before any update (float64)."""
        if float(self.count.item()) < 1.0:
            return torch.ones(self._dim, dtype=torch.float64)
        return self.m2 / self.count.clamp(min=1.0)

    def freeze(self) -> None:
        """Stop accepting updates (inference / export mode)."""
        self.frozen.fill_(True)

    def unfreeze(self) -> None:
        self.frozen.fill_(False)

    def _as_batch(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(obs, dtype=torch.float64)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.dim() != 2 or x.shape[-1] != self._dim:
            raise ActorCriticStateError(
                f"expected observations shaped (batch, {self._dim}) or ({self._dim},); "
                f"got {tuple(x.shape)!r}"
            )
        return x

    @torch.no_grad()
    def update(self, obs: torch.Tensor | np.ndarray) -> None:
        """Fold a batch of raw observations into the running stats.

        Batched Welford (Chan et al.) parallel-combine, float64
        throughout, so the result is independent of ambient RNG state and
        deterministic across runs.
        """
        if bool(self.frozen.item()):
            raise ActorCriticStateError(
                "RunningObsNormalizer is frozen; unfreeze() before update()"
            )
        batch = self._as_batch(obs)
        if not torch.isfinite(batch).all():
            raise ActorCriticStateError("non-finite observation passed to normalizer update")
        n_b = float(batch.shape[0])
        mean_b = batch.mean(dim=0)
        m2_b = ((batch - mean_b) ** 2).sum(dim=0)
        delta = mean_b - self.mean
        total = self.count + n_b
        self.mean.add_(delta * (n_b / total))
        self.m2.add_(m2_b + (delta**2) * (self.count * n_b / total))
        self.count.copy_(total)

    def normalize(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Return the clipped, standardized observation (float32).

        Shape follows the input: ``(dim,) -> (dim,)`` and
        ``(batch, dim) -> (batch, dim)``.
        """
        x = torch.as_tensor(obs, dtype=torch.float64)
        squeeze = x.dim() == 1
        batch = self._as_batch(x)
        std = torch.sqrt(self.variance + self._eps)
        out = torch.clamp((batch - self.mean) / std, min=-self._clip, max=self._clip)
        out32 = out.to(torch.float32)
        return out32.squeeze(0) if squeeze else out32


# ---------------------------------------------------------------------------
# Bounded residual policy head
# ---------------------------------------------------------------------------


class BoundedResidualHead(nn.Module):
    """Gaussian policy head over the raw bounded ``a_ZT`` action.

    Emits the per-component mean of the diagonal Gaussian
    ``pi(a | o) = N(mu(o), diag(sigma^2))`` with a *state-independent*
    learnable ``ln sigma`` (LOLLA Sec. III-C), clamped to the configured
    bounds. Component layout matches
    :func:`ppo_zt_la.env.decode_action`::

        a[0] -> delta_ZT residual (scaled by the z_t authority budget)
        a[1] -> rank cap
        a[2] -> probe guard (> 0: on)
        a[3] -> hold guard  (> 0: on)

    Enforcement of ``delta_ZT in [-b(z_t), +b(z_t)]`` is realized by the
    clamp-then-scale decode (:meth:`bounded_delta_db`, a torch mirror of
    the env decode, parity-tested against it): whatever the Gaussian
    samples, the emitted residual can never exceed the
    monotone-nonincreasing authority budget. The head never produces an
    MCS index.

    Init: orthogonal weights with gain ``actor_output_gain`` (0.01), zero
    bias, then the guard biases set to ``guard_bias_init`` so the
    deterministic initial policy decodes to the nominal action's guard
    state with certainty (module docstring, "Deterministic guard-off").
    """

    def __init__(self, in_dim: int, config: ActorCriticConfig) -> None:
        super().__init__()
        self._cfg = config
        self.mean = nn.Linear(int(in_dim), ACTION_DIM)
        nn.init.orthogonal_(self.mean.weight, gain=float(config.actor_output_gain))
        nn.init.zeros_(self.mean.bias)
        with torch.no_grad():
            for idx in _GUARD_COMPONENTS:
                self.mean.bias[idx] = float(config.guard_bias_init)
        self.log_std = nn.Parameter(
            torch.full((ACTION_DIM,), float(config.log_std_init), dtype=torch.float32)
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mean, log_std)``; ``log_std`` broadcast to mean shape."""
        mu = self.mean(features)
        log_std = torch.clamp(
            self.log_std,
            min=float(self._cfg.log_std_min),
            max=float(self._cfg.log_std_max),
        ).expand_as(mu)
        return mu, log_std

    def distribution(self, features: torch.Tensor) -> torch.distributions.Normal:
        mu, log_std = self.forward(features)
        return torch.distributions.Normal(mu, log_std.exp())

    @staticmethod
    def authority_budget(
        z_t: torch.Tensor | float, *, max_db: float, falloff_p: float
    ) -> torch.Tensor:
        """Torch-facing mirror of :func:`ppo_zt_la.env.authority_budget_db`.

        ``b(z) = max_db * (1 - clip(z, 0, 1))^p`` -- monotone
        nonincreasing; both over- and under-reporting lose authority as
        distrust grows (manuscript Sec. III).

        The power is evaluated through numpy float64 (libm ``pow``), not
        ``torch.pow`` (SLEEF), because torch's vectorized pow differs from
        the env's libm path by 1 ULP at some inputs (e.g. ``0.5 ** 0.5``)
        and the env function is the single authority at the rollout
        boundary. Byte-parity is pinned by ``test_zt_actor_critic.py``.
        Consequently this mirror is *non-differentiable by design*: it
        serves logging / Sprint 7.5 runtime introspection, never the
        policy-gradient path (``z_t`` is an env input, not a learned
        quantity).
        """
        if isinstance(z_t, torch.Tensor):
            z_t = z_t.detach().cpu().numpy()
        z = np.clip(np.asarray(z_t, dtype=np.float64), 0.0, 1.0)
        budget = float(max_db) * (1.0 - z) ** float(falloff_p)
        return torch.as_tensor(budget, dtype=torch.float64)

    @staticmethod
    def bounded_delta_db(
        raw_delta: torch.Tensor | float,
        z_t: torch.Tensor | float,
        *,
        max_db: float,
        falloff_p: float,
    ) -> torch.Tensor:
        """Torch mirror of the residual scaling in ``decode_action``.

        ``delta_ZT = clip(raw, -1, 1) * b(z_t)`` -- the emitted residual
        is bounded by the authority budget regardless of the raw sample.
        Same numpy/libm parity path (and the same non-differentiability
        note) as :meth:`authority_budget`.
        """
        if isinstance(raw_delta, torch.Tensor):
            raw_delta = raw_delta.detach().cpu().numpy()
        raw = np.clip(np.asarray(raw_delta, dtype=np.float64), -1.0, 1.0)
        budget = BoundedResidualHead.authority_budget(
            z_t, max_db=max_db, falloff_p=falloff_p
        ).numpy()
        return torch.as_tensor(raw * budget, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Actor-critic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyStep:
    """One policy query: raw action + diagnostics for the PPO buffer.

    Attributes
    ----------
    action
        Raw ``(..., 4)`` action in the pre-decode space (unsquashed
        Gaussian sample, or the mean when deterministic). The env clips /
        scales it in :func:`ppo_zt_la.env.decode_action`.
    log_prob
        ``(...,)`` joint log-probability of ``action`` under the current
        Gaussian (summed over the 4 components).
    value
        ``(...,)`` critic value estimate.
    mean / log_std
        ``(..., 4)`` distribution parameters (diagnostics; ``log_std``
        already clamped).
    """

    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    mean: torch.Tensor
    log_std: torch.Tensor


def _orthogonal_linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(int(in_dim), int(out_dim))
    nn.init.orthogonal_(layer.weight, gain=float(gain))
    nn.init.zeros_(layer.bias)
    return layer


def _trunk(config: ActorCriticConfig) -> nn.Sequential:
    """Shared trunk shape for actor and critic (independent weights)."""
    act_cls = _ACTIVATIONS[config.activation]
    layers: list[nn.Module] = []
    in_dim = int(config.obs_dim)
    for _ in range(int(config.n_hidden_layers)):
        layers.append(_orthogonal_linear(in_dim, config.hidden_dim, config.hidden_gain))
        layers.append(act_cls())
        in_dim = int(config.hidden_dim)
    return nn.Sequential(*layers)


class ZTActorCritic(nn.Module):
    """Feedforward PPO-ZT-LA policy + value networks (Sprint 7.3).

    Two independent MLP trunks (LOLLA Sec. III-C): the actor trunk feeds
    the :class:`BoundedResidualHead`; the critic trunk feeds a scalar
    value layer. Observations pass through the checkpointed
    :class:`RunningObsNormalizer` on every query; the Sprint 7.4 trainer
    is responsible for calling :meth:`update_obs_stats` on raw rollout
    observations (LOLLA Alg. 1 line 4) and for freezing the normalizer at
    export.

    Determinism: with ``config.init_seed`` set, construction runs under a
    forked, seeded torch RNG, so two constructions are byte-identical
    regardless of ambient RNG state.
    """

    def __init__(self, config: ActorCriticConfig) -> None:
        super().__init__()
        self._cfg = config
        if config.init_seed is None:
            self._build(config)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.init_seed))
                self._build(config)

    def _build(self, config: ActorCriticConfig) -> None:
        self.obs_normalizer = RunningObsNormalizer(
            config.obs_dim, clip=config.obs_clip, eps=config.obs_norm_eps
        )
        self.actor_trunk = _trunk(config)
        self.policy_head = BoundedResidualHead(config.hidden_dim, config)
        self.critic_trunk = _trunk(config)
        self.value_head = _orthogonal_linear(config.hidden_dim, 1, config.critic_output_gain)

    # -- bookkeeping --------------------------------------------------------

    @property
    def config(self) -> ActorCriticConfig:
        return self._cfg

    def num_parameters(self) -> int:
        """Trainable parameter count (RQ5 small-model bookkeeping)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -- observation plumbing -------------------------------------------------

    def update_obs_stats(self, obs: torch.Tensor | np.ndarray) -> None:
        """Fold raw rollout observations into the Welford normalizer."""
        self.obs_normalizer.update(obs)

    def _normalized(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        return self.obs_normalizer.normalize(obs)

    # -- policy / value queries ------------------------------------------------

    def distribution(self, obs: torch.Tensor | np.ndarray) -> torch.distributions.Normal:
        """The Gaussian ``pi(a | o)`` after normalization."""
        features = self.actor_trunk(self._normalized(obs))
        return self.policy_head.distribution(features)

    def value(self, obs: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Critic value ``V(o)`` with the trailing singleton squeezed."""
        features = self.critic_trunk(self._normalized(obs))
        return self.value_head(features).squeeze(-1)

    def act(
        self,
        obs: torch.Tensor | np.ndarray,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> PolicyStep:
        """Query the policy for one raw action plus PPO diagnostics.

        ``deterministic=True`` returns the Gaussian mean (the LOLLA
        evaluation protocol; also the near-nominal initial policy).
        ``generator`` seeds the exploration noise for byte-stable
        rollouts. Gradients are the caller's concern (the trainer wraps
        rollout queries in ``torch.no_grad()``).
        """
        normed = self._normalized(obs)
        features = self.actor_trunk(normed)
        mu, log_std = self.policy_head(features)
        std = log_std.exp()
        if deterministic:
            action = mu
        else:
            noise = torch.randn(mu.shape, dtype=mu.dtype, generator=generator)
            action = mu + std * noise
        dist = torch.distributions.Normal(mu, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.value_head(self.critic_trunk(normed)).squeeze(-1)
        return PolicyStep(action=action, log_prob=log_prob, value=value, mean=mu, log_std=log_std)

    def evaluate_actions(
        self, obs: torch.Tensor | np.ndarray, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPO-update view: ``(log_prob, entropy, value)`` for a batch.

        ``entropy`` is the closed-form diagonal-Gaussian entropy summed
        over components, ``sum_i 0.5 * ln(2 pi e sigma_i^2)`` -- the
        explicit surface for the Sprint 7.4 entropy bonus (LOLLA Eq. 15,
        premature-sigma-collapse guard).
        """
        actions_t = torch.as_tensor(actions, dtype=torch.float32)
        if actions_t.shape[-1] != ACTION_DIM:
            raise ActorCriticStateError(
                f"actions must have trailing dim {ACTION_DIM}; got {tuple(actions_t.shape)!r}"
            )
        dist = self.distribution(obs)
        log_prob = dist.log_prob(actions_t).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, self.value(obs)

    # -- checkpoint payload (file IO is the Sprint 7.4 driver's job) -----------

    def to_checkpoint_payload(self) -> dict[str, Any]:
        """In-memory checkpoint: config + weights + normalizer stats.

        The normalizer buffers ride inside ``state_dict``, so reload
        reproduces training-time normalization exactly (train/deploy
        parity). Serialization to disk (and provenance JSON) is owned by
        the Sprint 7.4 trainer.
        """
        return {
            "format_version": _CHECKPOINT_FORMAT_VERSION,
            "config": asdict(self._cfg),
            "config_hash": self._cfg.config_hash(),
            "state_dict": self.state_dict(),
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: Mapping[str, Any]) -> ZTActorCritic:
        """Rebuild a policy from :meth:`to_checkpoint_payload` output."""
        version = payload.get("format_version")
        if version != _CHECKPOINT_FORMAT_VERSION:
            raise ActorCriticStateError(
                f"unsupported checkpoint format_version {version!r}; "
                f"expected {_CHECKPOINT_FORMAT_VERSION}"
            )
        config = ActorCriticConfig.from_mapping(payload["config"])
        model = cls(config)
        model.load_state_dict(payload["state_dict"])
        return model
