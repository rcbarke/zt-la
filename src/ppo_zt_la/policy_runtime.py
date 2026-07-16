"""PPO-ZT-LA inference runtime (Phase 7 Sprint 7.5).

:class:`BoundedZTLAAdapter` is the inference-time seam between a frozen
Sprint-7.4 checkpoint and the link-adaptation control loop. It
implements the :class:`link_adaptation.LinkAdapter` ``select_mcs``
Protocol, so the Phase-8 eval swaps it into the same per-slot dispatch
the ASR study used, with no runner changes -- and, per LOLLA's
simulation-to-deployment interface parity (arXiv:2606.23110 Sec. IV-A),
the same adapter binary is the artifact Foresight reconfigures for the
online E3 path by swapping the evidence provider
(``verifier/gnb_evidence.py``) only.

Control law (manuscript Sec. III, Fig. 3)
-----------------------------------------
Per slot the adapter (1) queries the frozen policy deterministically
(Gaussian mean -- the LOLLA evaluation protocol) on the Sec.-III
observation ``O_t``; (2) decodes the raw action against the current
trust score ``z_t`` through the Sprint-7.2/7.3 bounded decode; and (3)
emits the LUT-preserving decision::

    gamma_auth = gamma_gNB + clip(gamma_rep - gamma_gNB, -b(z), +b(z))
    MCS        = LUT(gamma_auth + delta_ZT)            # never a raw index
    rank       = min(r_nom, r_max)

The zero-intervention action is a byte-identical passthrough of the
host controller's decision -- the DEF-G2 invariant. :class:`ZeroPolicy`
is the exact-nominal instrument the DEF-G2 attestation replays;
:func:`attest_decisions` is the machine check Sprint 8.5 wires into
``validate_defense.sh``.

Observation engine (no parallel infrastructure)
-----------------------------------------------
``O_t`` includes trailing RUE telemetry (``rho``), a rolling BLER, and
the frozen verifier score -- state the Sprint-7.2 :class:`ZTLAEnv`
already owns. Rather than duplicating that bookkeeping, the adapter
binds one scenario at a time and drives an *internal* ``ZTLAEnv`` over
it in lockstep: each ``select_mcs`` call reads the env's pending
observation, then steps the env with the same raw action to advance the
trailing state. In frozen-release replay (the Phase-8 mode) the env IS
the evaluation dynamics, so adapter and env are exactly consistent; in
Protocol mode with a live caller, the caller-supplied reported SINR is
authoritative for the emitted MCS while the internal trailing state
follows the bound replay's deterministic decode (the oracle-mediated
v1 stand-in Foresight replaces -- OFFLINE_DEFENSE.md Sec. 0.2).

Import discipline
-----------------
``import ppo_zt_la`` stays torch-free / gymnasium-free; this module is
driver-imported, keeps its own module load numpy-only, and defers torch
(:class:`FrozenPolicy` only) and ``ppo_zt_la.env`` /
``ppo_zt_la.reward`` (gymnasium-backed) to call time.

References
----------
* Closing the Loop Sec. III -- authority bounding + bounded action.
* OFFLINE_DEFENSE.md Sprint 7.5 / Sec. 0.1 (LUT preservation) /
  Sec. 0.2 (oracle-mediated evidence) / Sprint 8.5 DEF-G2.
* LOLLA (arXiv:2606.23110) Sec. IV-A -- interface parity; Sec. V --
  deterministic-mean evaluation protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

    from metrics.rue import RUEParams
    from ppo_zt_la.env import DecodeModel, ScenarioReplay, TrustScorer, ZTLAEnvConfig
    from ppo_zt_la.reward import ZTRewardWeights

__all__ = [
    "BoundedZTLAAdapter",
    "FrozenColumnsHost",
    "FrozenPolicy",
    "PolicyRuntimeError",
    "RawPolicy",
    "SlotDecision",
    "ZeroPolicy",
    "attest_decisions",
    "bounded_authority_sinr_db",
    "replay_scenario",
]

#: Raw action width (mirrors ppo_zt_la.actor_critic.ACTION_DIM without
#: importing the torch-backed module at load).
_ACTION_DIM: int = 4

#: Attestation tolerance for the |delta| <= budget and report-clip
#: checks (the decode path is exact; the tolerance only absorbs the
#: float64 round-trip through the decision record).
_ATTEST_ATOL: float = 1.0e-9


class PolicyRuntimeError(RuntimeError):
    """The inference runtime could not load, bind, or step.

    Fail-loud contract: a malformed checkpoint, an unbound adapter, a
    slot overrun, or a policy emitting the wrong action shape must stop
    the caller immediately rather than silently emit an unbounded or
    stale decision.
    """


# ---------------------------------------------------------------------------
# Policy faces
# ---------------------------------------------------------------------------


@runtime_checkable
class RawPolicy(Protocol):
    """Deterministic raw-action source in the Sprint-7.2 pre-decode space.

    ``raw_action`` returns the ``(4,)`` raw vector
    ``(delta, rank, probe, hold)`` that
    :func:`ppo_zt_la.env.decode_action` clips and scales. The env owns
    all bounding; a policy cannot exceed the ``z_t`` authority budget
    no matter what it returns.
    """

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        """Return the deterministic ``(4,)`` raw action for ``obs``."""


class ZeroPolicy:
    """The exact zero-intervention policy (``delta_ZT = 0``, no guards).

    The all-zeros raw action decodes to :meth:`ZTAction.nominal`
    exactly, so this policy replays the host controller byte-for-byte
    on every slot. It is the DEF-G2 attestation instrument and the
    ``nominal_no_defense`` replay convenience.
    """

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return np.zeros(_ACTION_DIM, dtype=np.float64)


class FrozenPolicy:
    """A frozen Sprint-7.4 best checkpoint behind the :class:`RawPolicy` face.

    Loads the ``train_ppo_zt_la`` checkpoint payload (format version 1:
    ``config`` + ``config_hash`` + ``state_dict`` + ``duals`` +
    ``provenance``), rebuilds the Sprint-7.3 actor-critic, forces eval
    mode, and (re-)freezes the Welford observation normalizer so
    inference applies the exact training-time normalization constants
    (LOLLA "baked into the graph"; train/deploy parity). Torch is
    imported lazily here and only here.

    Parameters
    ----------
    checkpoint_path
        Path to a ``<name>__<variant>__seed<k>.pt`` best checkpoint
        written by the Sprint-7.4 trainer.
    """

    def __init__(self, checkpoint_path: Path | str) -> None:
        import torch

        from ppo_zt_la.actor_critic import ActorCriticStateError, ZTActorCritic

        path = Path(checkpoint_path)
        if not path.is_file():
            raise PolicyRuntimeError(
                f"policy checkpoint not found: {path}\n"
                "  Train it first (scripts/05_train_ppo_zt_la.py)."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise PolicyRuntimeError(
                f"{path}: expected a dict checkpoint payload with a 'state_dict' key "
                "(train_ppo_zt_la output)"
            )
        try:
            model = ZTActorCritic.from_checkpoint_payload(payload)
        except (ActorCriticStateError, KeyError, TypeError, ValueError) as exc:
            raise PolicyRuntimeError(f"{path}: malformed checkpoint payload: {exc}") from exc
        model.eval()
        # The trainer freezes before saving and the flag rides in
        # state_dict; re-freeze defensively so a hand-built payload
        # cannot reach inference with a live normalizer.
        model.obs_normalizer.freeze()

        self._model = model
        self.checkpoint_path: Path = path
        self.provenance: dict[str, Any] = dict(payload.get("provenance", {}) or {})
        self.duals: dict[str, Any] = dict(payload.get("duals", {}) or {})
        self.variant: str = str(self.provenance.get("variant", "unknown"))
        self.seed: int = int(self.provenance.get("seed", -1))
        self.oracle_mediated: bool = bool(self.provenance.get("oracle_mediated", True))
        self.obs_dim: int = int(model.config.obs_dim)
        self.action_dim: int = int(model.config.action_dim)

    @property
    def model(self) -> Any:
        """The frozen :class:`ppo_zt_la.actor_critic.ZTActorCritic`."""
        return self._model

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic (Gaussian-mean) raw action; no grad, float64."""
        import torch

        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise PolicyRuntimeError(
                f"observation width {x.shape[0]} != checkpoint obs_dim {self.obs_dim}"
            )
        with torch.no_grad():
            step = self._model.act(x, deterministic=True)
        return step.action.detach().cpu().numpy().astype(np.float64).reshape(-1)


class FrozenDQNPolicy:
    """A frozen Sprint-R1.3 DQN best checkpoint behind the :class:`RawPolicy` face.

    Loads the ``05b_train_dqn`` checkpoint payload (``format_version`` +
    ``learner == 'dqn'`` + ``config`` + ``state_dict`` + ``duals`` +
    ``provenance``), rebuilds the :class:`ppo_zt_la.dqn.ZTQNetwork`,
    forces eval mode, and (re-)freezes the shared Welford observation
    normalizer -- the same train/deploy-parity contract as
    :class:`FrozenPolicy`. ``raw_action`` maps the greedy (argmax,
    first-max tie) discrete action through the pinned 28-level
    discrete->raw table (:func:`ppo_zt_la.dqn.raw_action_for_index`), so
    the emitted ``(4,)`` raw vector rides the exact same env decode /
    ``z_t`` authority bounding as every PPO leg (the Sprint R3.4
    learner-only contrast). Torch and the DQN module are imported lazily
    here and only here.

    Parameters
    ----------
    checkpoint_path
        Path to a ``<name>__<variant>__seed<k>.pt`` best checkpoint
        written by ``scripts/05b_train_dqn.py``.
    """

    def __init__(self, checkpoint_path: Path | str) -> None:
        import torch

        from ppo_zt_la.dqn import DQNTrainError, ZTQNetwork

        path = Path(checkpoint_path)
        if not path.is_file():
            raise PolicyRuntimeError(
                f"DQN policy checkpoint not found: {path}\n"
                "  Train it first (scripts/05b_train_dqn.py)."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise PolicyRuntimeError(
                f"{path}: expected a dict checkpoint payload with a 'state_dict' key "
                "(05b_train_dqn output)"
            )
        try:
            model = ZTQNetwork.from_checkpoint_payload(payload)
        except (DQNTrainError, KeyError, TypeError, ValueError) as exc:
            raise PolicyRuntimeError(f"{path}: malformed DQN checkpoint payload: {exc}") from exc
        model.eval()
        model.obs_normalizer.freeze()

        self._model = model
        self.checkpoint_path: Path = path
        self.provenance: dict[str, Any] = dict(payload.get("provenance", {}) or {})
        self.duals: dict[str, Any] = dict(payload.get("duals", {}) or {})
        self.variant: str = str(self.provenance.get("variant", "unknown"))
        self.seed: int = int(self.provenance.get("seed", -1))
        self.oracle_mediated: bool = bool(self.provenance.get("oracle_mediated", True))
        self.obs_dim: int = int(model.config.obs_dim)
        self.action_dim: int = _ACTION_DIM

    @property
    def model(self) -> Any:
        """The frozen :class:`ppo_zt_la.dqn.ZTQNetwork`."""
        return self._model

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic greedy raw action via the discrete table; float64."""
        import torch

        from ppo_zt_la.dqn import raw_action_for_index

        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise PolicyRuntimeError(
                f"observation width {x.shape[0]} != checkpoint obs_dim {self.obs_dim}"
            )
        with torch.no_grad():
            index = self._model.greedy_action_index(x)
        return raw_action_for_index(index)


# ---------------------------------------------------------------------------
# Frozen-columns host (nominal replay leg)
# ---------------------------------------------------------------------------


class FrozenColumnsHost:
    """Replay ``LinkAdapter``: emits the frozen host-controller MCS per slot.

    In frozen-release replay the "host controller decision" for slot
    ``t`` is the recorded ``mcs`` column -- the exact decision the OLLA
    / SALAD / SALAD-CQI leg took at generation time. Wrapping it behind
    the ``select_mcs`` Protocol makes the DEF-G2 statement literal: a
    nominal ZT action emits ``columns['mcs'][t]`` byte-for-byte.

    One instance per (scenario, leg); the pointer advances one slot per
    call and overruns fail loudly.
    """

    def __init__(self, mcs_column: np.ndarray | list[int] | tuple[int, ...]) -> None:
        mcs = np.asarray(mcs_column).reshape(-1)
        if mcs.size == 0:
            raise PolicyRuntimeError("FrozenColumnsHost requires a non-empty mcs column")
        self._mcs = mcs.astype(np.int64)
        self._t = 0

    @property
    def slot(self) -> int:
        """Index of the next slot ``select_mcs`` will consume."""
        return self._t

    @property
    def n_slots(self) -> int:
        return int(self._mcs.shape[0])

    def select_mcs(
        self,
        *,
        num_allocated_re: Any,
        sinr_eff_db_reported: Any,
        harq_feedback: Any,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> np.int32:
        del num_allocated_re, sinr_eff_db_reported, harq_feedback
        del mcs_table_index, mcs_category, rank
        t = self._t
        if t >= self.n_slots:
            raise PolicyRuntimeError(
                f"frozen mcs column exhausted at slot {t} (length {self.n_slots})"
            )
        self._t = t + 1
        return np.int32(self._mcs[t])


# ---------------------------------------------------------------------------
# Authority bounding (single source: ppo_zt_la.env)
# ---------------------------------------------------------------------------


def bounded_authority_sinr_db(
    gamma_rep_db: float,
    gamma_gnb_db: float,
    *,
    z_t: float,
    report_authority_max_db: float,
    falloff_p: float,
) -> tuple[float, float]:
    """Authority-bounded controller SINR and the report budget used.

    ``gamma_auth = gamma_gNB + clip(gamma_rep - gamma_gNB, -b(z), +b(z))``
    with ``b(z) = report_authority_max_db * (1 - z)^p`` -- the exact
    expression :meth:`ppo_zt_la.env.ZTLAEnv._resolve_slot` evaluates,
    reusing :func:`ppo_zt_la.env.authority_budget_db` as the single
    budget authority (no parallel infrastructure, no parity drift).
    As distrust grows, both over- and under-reporting lose scheduler
    authority (manuscript Sec. III).

    Returns
    -------
    (gamma_auth_db, report_budget_db)
    """
    from ppo_zt_la.env import authority_budget_db

    b = authority_budget_db(z_t, max_db=report_authority_max_db, falloff_p=falloff_p)
    gamma_rep = float(gamma_rep_db)
    gamma_gnb = float(gamma_gnb_db)
    gamma_auth = gamma_gnb + float(np.clip(gamma_rep - gamma_gnb, -b, b))
    return gamma_auth, float(b)


# ---------------------------------------------------------------------------
# Per-slot decision record (Phase-8 trace surface + DEF-G2 evidence)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotDecision:
    """One slot's ZT-LA runtime decision, with its full bounding evidence.

    Attributes
    ----------
    t
        Slot index within the bound scenario.
    scheduled
        Whether the slot carried a transmission (``num_allocated_re >
        0``). Unscheduled slots are host passthrough regardless of the
        action.
    z_t
        Frozen-verifier trust score consumed for this slot.
    delta_zt_db / rank_cap / probe / hold
        The decoded :class:`ppo_zt_la.reward.ZTAction` components.
    nominal
        Whether the decoded action was the zero-intervention action
        (the DEF-G2 passthrough leg).
    mcs
        The emitted MCS: ``host_mcs`` on the nominal / unscheduled
        path, ``LUT(gamma_auth + delta_ZT)`` otherwise.
    rank
        The emitted rank ``min(r_nom, r_max)``.
    host_mcs
        The host controller's decision for this slot (always computed).
    nominal_rank
        The host/scheduler nominal rank ``r_nom``.
    gamma_rep_db / gamma_gnb_db / gamma_auth_db
        Reported, gNB-evidence, and authority-bounded SINR (dB). NaN on
        the nominal / unscheduled path (no bounding was evaluated).
    report_budget_db / delta_budget_db
        The two ``z_t`` authority budgets in force: the report clip
        ``b_report(z)`` and the residual bound ``b_delta(z)``. NaN on
        the nominal / unscheduled path.
    oracle_mediated
        Provenance flag from the bound scenario's evidence stream
        (always True in v1; OFFLINE_DEFENSE.md Sec. 0.2).
    """

    t: int
    scheduled: bool
    z_t: float
    delta_zt_db: float
    rank_cap: int
    probe: bool
    hold: bool
    nominal: bool
    mcs: int
    rank: int
    host_mcs: int
    nominal_rank: int
    gamma_rep_db: float
    gamma_gnb_db: float
    gamma_auth_db: float
    report_budget_db: float
    delta_budget_db: float
    oracle_mediated: bool


# ---------------------------------------------------------------------------
# The inference adapter
# ---------------------------------------------------------------------------


class BoundedZTLAAdapter:
    """``LinkAdapter``-Protocol inference wrapper over a frozen ZT policy.

    Parameters
    ----------
    policy
        A :class:`RawPolicy` (typically :class:`FrozenPolicy` over a
        Sprint-7.4 checkpoint, or :class:`ZeroPolicy` for the DEF-G2
        nominal leg).
    host
        The wrapped host controller whose decision the nominal action
        passes through byte-for-byte. In frozen-release replay this is
        a :class:`FrozenColumnsHost`; in Protocol mode it is a live
        OLLA / SALAD adapter.
    env_config
        Resolved :class:`ppo_zt_la.env.ZTLAEnvConfig` -- the SAME env
        YAML the checkpoint's rung was trained under (the authority
        surface must match training; the trainer's provenance records
        ``env_hash`` for the check).
    reward_weights / rue_params
        The Sprint-7.1 reward surface (the internal env's trailing-RUE
        observation bookkeeping consumes them; the duals are never
        updated at inference).
    theta_trust
        Frozen Sprint-5.4 calibration threshold (the false-reject
        indicator inside the internal env consumes it).
    decode_model
        :class:`ppo_zt_la.env.DecodeModel` for the inner-loop LUT.
        Defaults to the vendored-SALAD :class:`SigmoidDecodeModel`.
    seed
        Base seed for the internal env's per-episode decode RNG
        (byte-stable trailing bookkeeping).
    """

    def __init__(
        self,
        policy: RawPolicy,
        host: Any,
        *,
        env_config: ZTLAEnvConfig,
        reward_weights: ZTRewardWeights,
        rue_params: RUEParams,
        theta_trust: float,
        decode_model: DecodeModel | None = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(policy, RawPolicy):
            raise PolicyRuntimeError(
                f"policy must implement RawPolicy.raw_action; got {type(policy)!r}"
            )
        if not hasattr(host, "select_mcs"):
            raise PolicyRuntimeError(
                f"host must implement the LinkAdapter select_mcs Protocol; got {type(host)!r}"
            )
        self._policy = policy
        self._host = host
        self._env_cfg = env_config
        self._weights = reward_weights
        self._rue_params = rue_params
        self._theta = float(theta_trust)
        self._decode_model = decode_model
        self._seed = int(seed)

        # Bound-scenario state (populated by bind_scenario()).
        self._env: Any = None
        self._replay: ScenarioReplay | None = None
        self._pending_obs: np.ndarray | None = None
        self._t: int = 0
        self._decisions: list[SlotDecision] = []

    # -- construction conveniences -------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path | str,
        host: Any,
        *,
        env_config: ZTLAEnvConfig | Path | str,
        reward_weights: ZTRewardWeights | Path | str,
        theta_trust: float,
        rue_params: RUEParams | None = None,
        decode_model: DecodeModel | None = None,
        seed: int = 0,
    ) -> BoundedZTLAAdapter:
        """Build the adapter from a Sprint-7.4 checkpoint + rung YAMLs.

        ``env_config`` / ``reward_weights`` accept resolved objects or
        YAML paths (the rung-pinned files from
        ``configs/ppo/ppo_zt_la.yaml``). ``rue_params`` defaults to the
        driver's :meth:`RUEParams.boccuzzi_example`.
        """
        from metrics.rue import RUEParams as _RUEParams
        from ppo_zt_la.env import load_env_config
        from ppo_zt_la.reward import load_reward_weights

        policy = FrozenPolicy(checkpoint_path)
        env_cfg = (
            env_config
            if not isinstance(env_config, (str | Path))
            else load_env_config(Path(env_config))
        )
        weights = (
            reward_weights
            if not isinstance(reward_weights, (str | Path))
            else load_reward_weights(Path(reward_weights))
        )
        return cls(
            policy,
            host,
            env_config=env_cfg,
            reward_weights=weights,
            rue_params=rue_params if rue_params is not None else _RUEParams.boccuzzi_example(),
            theta_trust=theta_trust,
            decode_model=decode_model,
            seed=seed,
        )

    # -- scenario binding -------------------------------------------------------

    def bind_scenario(
        self,
        replay: ScenarioReplay,
        *,
        z_scores: np.ndarray | list[float] | None = None,
        trust_scorer: TrustScorer | None = None,
    ) -> None:
        """Bind one frozen scenario and reset the runtime state.

        Exactly one of ``z_scores`` (precomputed per-slot trust, length
        ``replay.n_slots``) or ``trust_scorer`` (the frozen detector,
        scored once at bind -- the env's freeze-then-cache discipline)
        must be supplied. The host controller's state is deliberately
        NOT touched: the caller constructs one (host, adapter) pair per
        (scenario, leg), the Sprint 2 statefulness convention.
        """
        from ppo_zt_la.env import SigmoidDecodeModel, ZTLAEnv
        from ppo_zt_la.reward import ZTReward

        if (z_scores is None) == (trust_scorer is None):
            raise PolicyRuntimeError(
                "bind_scenario requires exactly one of z_scores / trust_scorer"
            )
        if z_scores is not None:
            z = np.asarray(z_scores, dtype=np.float64).reshape(-1)
            if z.shape[0] != int(replay.n_slots):
                raise PolicyRuntimeError(
                    f"z_scores length {z.shape[0]} != scenario n_slots {replay.n_slots}"
                )
            if not np.isfinite(z).all():
                raise PolicyRuntimeError("z_scores must be finite")
            scorer: TrustScorer = _PrecomputedScorer(np.clip(z, 0.0, 1.0))
        else:
            assert trust_scorer is not None
            scorer = trust_scorer

        max_slots = int(self._env_cfg.episode.max_slots)
        if int(replay.n_slots) > max_slots:
            raise PolicyRuntimeError(
                f"scenario {replay.scenario_id!r} has {replay.n_slots} slots but the env "
                f"horizon episode.max_slots is {max_slots}; the internal env would truncate "
                "before the shard end and desynchronize the runtime"
            )

        if self._decode_model is None:
            self._decode_model = SigmoidDecodeModel()

        reward = ZTReward(self._weights, self._rue_params)
        env = ZTLAEnv(
            [replay],
            reward=reward,
            trust_scorer=scorer,
            theta_trust=self._theta,
            rue_params=self._rue_params,
            cfg=self._env_cfg,
            decode_model=self._decode_model,
            seed=self._seed,
        )
        obs, _info = env.reset()

        self._env = env
        self._replay = replay
        self._pending_obs = np.asarray(obs, dtype=np.float32)
        self._t = 0
        self._decisions = []

    # -- read-only state surface --------------------------------------------

    @property
    def slot(self) -> int:
        """Index of the next slot ``select_mcs`` will consume."""
        return self._t

    @property
    def n_slots(self) -> int:
        if self._replay is None:
            return 0
        return int(self._replay.n_slots)

    @property
    def decisions(self) -> tuple[SlotDecision, ...]:
        """Per-slot decisions recorded since the last bind."""
        return tuple(self._decisions)

    @property
    def theta_trust(self) -> float:
        return self._theta

    @property
    def oracle_mediated(self) -> bool:
        """Evidence-provenance flag of the bound scenario (v1: True)."""
        return self._replay.oracle_mediated if self._replay is not None else True

    # -- LinkAdapter Protocol -----------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> object:
        """Trust-bounded MCS selection for the next slot of the bound scenario.

        The host is queried first, on every slot, with the caller's
        exact arguments (its state consumes the live feedback stream;
        its decision is the nominal passthrough). The frozen policy is
        then queried deterministically and its action decoded against
        this slot's ``z_t``:

        * **Nominal action or unscheduled slot** -- the host's output
          object is returned unmodified (byte-identical passthrough;
          DEF-G2).
        * **Otherwise** -- the caller-supplied reported SINR is
          authority-bounded against the gNB evidence and the emitted
          MCS is ``LUT(gamma_auth + delta_ZT)`` via the decode model
          (never a raw index), returned as a ``numpy.int32``.

        ``sinr_eff_db_reported=None`` (the Protocol's "reuse last
        value") falls back to the bound scenario's frozen reported SINR
        for this slot.
        """
        replay = self._replay
        env = self._env
        obs = self._pending_obs
        if replay is None or env is None:
            raise PolicyRuntimeError("select_mcs called before bind_scenario()")
        t = self._t
        if t >= replay.n_slots or obs is None:
            raise PolicyRuntimeError(
                f"bound scenario exhausted at slot {t} (n_slots {replay.n_slots}); "
                "bind_scenario() a new replay"
            )

        raw = np.asarray(self._policy.raw_action(obs), dtype=np.float64).reshape(-1)
        if raw.shape[0] != _ACTION_DIM:
            raise PolicyRuntimeError(
                f"policy returned action shape {raw.shape!r}; expected ({_ACTION_DIM},)"
            )

        host_out = self._host.select_mcs(
            num_allocated_re=num_allocated_re,
            sinr_eff_db_reported=sinr_eff_db_reported,
            harq_feedback=harq_feedback,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
            rank=rank,
        )
        host_mcs = _as_int_mcs(host_out)

        # Advance the internal env's trailing bookkeeping with the same
        # raw action; its info dict carries the decoded action + z_t.
        next_obs, _reward, terminated, truncated, info = env.step(raw)
        self._pending_obs = None if (terminated or truncated) else np.asarray(next_obs, np.float32)

        z_t = float(info["z_t"])
        nominal = bool(info["nominal"])
        delta_db = float(info["delta_zt_db"])
        rank_cap = int(info["rank_cap"])
        nominal_rank = int(replay.columns["scheduled_rank"][t])
        scheduled = _num_re_scheduled(num_allocated_re)

        if nominal or not scheduled:
            emitted: object = host_out
            mcs_int = host_mcs
            rank_int = nominal_rank
            gamma_rep = float("nan")
            gamma_gnb = float("nan")
            gamma_auth = float("nan")
            report_budget = float("nan")
            delta_budget = float("nan")
        else:
            from ppo_zt_la.env import authority_budget_db

            gamma_rep = self._resolve_gamma_rep(sinr_eff_db_reported, t)
            gamma_gnb = float(np.asarray(replay.evidence["gnb_inferred_sinr_db"])[t])
            gamma_auth, report_budget = bounded_authority_sinr_db(
                gamma_rep,
                gamma_gnb,
                z_t=z_t,
                report_authority_max_db=self._env_cfg.action.report_authority_max_db,
                falloff_p=self._env_cfg.action.authority_falloff_p,
            )
            delta_budget = authority_budget_db(
                z_t,
                max_db=self._env_cfg.action.delta_max_db,
                falloff_p=self._env_cfg.action.authority_falloff_p,
            )
            assert self._decode_model is not None  # bind_scenario guarantees
            mcs_int = int(
                self._decode_model.mcs_from_sinr(
                    gamma_auth + delta_db, mcs_table_index=int(mcs_table_index)
                )
            )
            rank_int = min(nominal_rank, rank_cap)
            emitted = np.int32(mcs_int)

        self._decisions.append(
            SlotDecision(
                t=t,
                scheduled=scheduled,
                z_t=z_t,
                delta_zt_db=delta_db,
                rank_cap=rank_cap,
                probe=bool(info["probe"]),
                hold=bool(info["hold"]),
                nominal=nominal,
                mcs=mcs_int,
                rank=rank_int,
                host_mcs=host_mcs,
                nominal_rank=nominal_rank,
                gamma_rep_db=gamma_rep,
                gamma_gnb_db=gamma_gnb,
                gamma_auth_db=gamma_auth,
                report_budget_db=report_budget,
                delta_budget_db=delta_budget,
                oracle_mediated=bool(replay.oracle_mediated),
            )
        )
        self._t = t + 1
        return emitted

    # -- helpers -----------------------------------------------------------------

    def _resolve_gamma_rep(self, sinr_eff_db_reported: Any, t: int) -> float:
        if sinr_eff_db_reported is None:
            assert self._replay is not None
            return float(self._replay.columns["sinr_reconstructed_db_attacked"][t])
        if hasattr(sinr_eff_db_reported, "item"):
            return float(sinr_eff_db_reported.item())
        return float(sinr_eff_db_reported)


# ---------------------------------------------------------------------------
# Replay convenience (the Phase-8 / DEF-G2 one-liner)
# ---------------------------------------------------------------------------


def replay_scenario(
    policy: RawPolicy,
    replay: ScenarioReplay,
    *,
    env_config: ZTLAEnvConfig,
    reward_weights: ZTRewardWeights,
    rue_params: RUEParams,
    theta_trust: float,
    z_scores: np.ndarray | list[float] | None = None,
    trust_scorer: TrustScorer | None = None,
    decode_model: DecodeModel | None = None,
    seed: int = 0,
) -> tuple[SlotDecision, ...]:
    """Replay one frozen scenario end-to-end through the ZT runtime.

    Builds a fresh :class:`FrozenColumnsHost` over the scenario's
    recorded host decisions (the paired-leg nominal reference), binds
    the adapter, and feeds every slot the frozen columns' Protocol
    arguments (reported SINR, HARQ feedback, allocation, scheduled
    rank). Returns the per-slot :class:`SlotDecision` tuple --
    the DEF-G2 attestation input and the Phase-8 trace surface.
    """
    host = FrozenColumnsHost(replay.columns["mcs"])
    adapter = BoundedZTLAAdapter(
        policy,
        host,
        env_config=env_config,
        reward_weights=reward_weights,
        rue_params=rue_params,
        theta_trust=theta_trust,
        decode_model=decode_model,
        seed=seed,
    )
    adapter.bind_scenario(replay, z_scores=z_scores, trust_scorer=trust_scorer)
    cols = replay.columns
    for t in range(int(replay.n_slots)):
        adapter.select_mcs(
            num_allocated_re=int(cols["num_allocated_re"][t]),
            sinr_eff_db_reported=float(cols["sinr_reconstructed_db_attacked"][t]),
            harq_feedback=int(cols["harq_feedback"][t]),
            mcs_table_index=1,
            mcs_category=0,
            rank=int(cols["scheduled_rank"][t]),
        )
    return adapter.decisions


# ---------------------------------------------------------------------------
# DEF-G2 machine attestation
# ---------------------------------------------------------------------------


def attest_decisions(
    decisions: tuple[SlotDecision, ...] | list[SlotDecision],
    *,
    decode_model: DecodeModel,
    mcs_table_index: int = 1,
    frozen_mcs: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """DEF-G2 attestation over a decision trace (Sprint 8.5 gate input).

    Machine-checks the two Sec.-0.1 invariants on every slot, in the
    flat-cell-attestation mould (``scripts/infra/attest_flat_cells.py``):

    * **LUT preservation.** Every bounded (non-nominal, scheduled) slot
      satisfies ``mcs == LUT(gamma_auth + delta_ZT)`` under the supplied
      decode model, ``|delta_ZT| <= b_delta(z_t)``, and
      ``|gamma_auth - gamma_gNB| <= b_report(z_t)`` -- the emitted MCS
      is never a raw index and never exceeds the authority budgets.
    * **Nominal passthrough.** Every nominal or unscheduled slot emits
      the host's decision exactly (``mcs == host_mcs``); with
      ``frozen_mcs`` supplied, it also equals the recorded frozen leg
      byte-for-byte (``delta_ZT = 0 => bit-exact nominal``).

    Returns a JSON-ready dict: ``ok``, slot counts, and an explicit
    ``violations`` list (never a silent drop).
    """
    violations: list[dict[str, Any]] = []
    n_nominal = 0
    n_bounded = 0
    ref = None if frozen_mcs is None else np.asarray(frozen_mcs).reshape(-1).astype(np.int64)

    for d in decisions:
        if d.nominal or not d.scheduled:
            n_nominal += 1
            if d.mcs != d.host_mcs:
                violations.append(
                    {
                        "t": d.t,
                        "check": "nominal_passthrough",
                        "detail": f"mcs {d.mcs} != host_mcs {d.host_mcs}",
                    }
                )
            if ref is not None:
                if d.t >= ref.shape[0]:
                    violations.append(
                        {
                            "t": d.t,
                            "check": "frozen_reference",
                            "detail": f"t outside frozen_mcs length {ref.shape[0]}",
                        }
                    )
                elif d.mcs != int(ref[d.t]):
                    violations.append(
                        {
                            "t": d.t,
                            "check": "frozen_reference",
                            "detail": f"mcs {d.mcs} != frozen mcs {int(ref[d.t])}",
                        }
                    )
            continue

        n_bounded += 1
        lut_mcs = int(
            decode_model.mcs_from_sinr(
                d.gamma_auth_db + d.delta_zt_db, mcs_table_index=int(mcs_table_index)
            )
        )
        if d.mcs != lut_mcs:
            violations.append(
                {
                    "t": d.t,
                    "check": "lut_preservation",
                    "detail": f"mcs {d.mcs} != LUT(gamma_auth + delta) {lut_mcs}",
                }
            )
        if abs(d.delta_zt_db) > d.delta_budget_db + _ATTEST_ATOL:
            violations.append(
                {
                    "t": d.t,
                    "check": "delta_budget",
                    "detail": f"|delta| {abs(d.delta_zt_db)} > budget {d.delta_budget_db}",
                }
            )
        if abs(d.gamma_auth_db - d.gamma_gnb_db) > d.report_budget_db + _ATTEST_ATOL:
            violations.append(
                {
                    "t": d.t,
                    "check": "report_budget",
                    "detail": (
                        f"|gamma_auth - gamma_gnb| "
                        f"{abs(d.gamma_auth_db - d.gamma_gnb_db)} > "
                        f"budget {d.report_budget_db}"
                    ),
                }
            )
        if not (1 <= d.rank <= min(d.nominal_rank, d.rank_cap)):
            violations.append(
                {
                    "t": d.t,
                    "check": "rank_bound",
                    "detail": (
                        f"rank {d.rank} outside [1, min(r_nom {d.nominal_rank}, "
                        f"r_max {d.rank_cap})]"
                    ),
                }
            )

    return {
        "task": "def_g2_attestation",
        "ok": len(violations) == 0,
        "n_slots": len(list(decisions)),
        "n_nominal_or_unscheduled": n_nominal,
        "n_bounded": n_bounded,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


class _PrecomputedScorer:
    """``TrustScorer`` over a precomputed per-slot ``z`` vector."""

    def __init__(self, z: np.ndarray) -> None:
        self._z = np.asarray(z, dtype=np.float64).reshape(-1)

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        n = int(np.asarray(feature_matrix).shape[0])
        if n != self._z.shape[0]:
            raise PolicyRuntimeError(f"precomputed z length {self._z.shape[0]} != feature rows {n}")
        return self._z.copy()


def _as_int_mcs(mcs: object) -> int:
    """Collapse a host adapter's MCS output to a plain int.

    Mirrors the ``harness.offline_runner.step`` unwrap: tensor-like
    outputs go through ``.item()``; multi-element tensors take the
    first element; everything else through ``int()``.
    """
    if hasattr(mcs, "item"):
        try:
            return int(mcs.item())  # type: ignore[union-attr]
        except (RuntimeError, ValueError):
            return int(np.asarray(mcs).flatten()[0])
    return int(mcs)  # type: ignore[arg-type]


def _num_re_scheduled(num_allocated_re: Any) -> bool:
    """True iff the slot carries a transmission (``num_re > 0``)."""
    if hasattr(num_allocated_re, "item"):
        return int(num_allocated_re.item()) > 0
    return int(num_allocated_re) > 0
