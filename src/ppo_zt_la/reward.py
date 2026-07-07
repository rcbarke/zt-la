"""ZT-LA per-slot Lagrangian reward (Phase 7 Sprint 7.1).

Implements the manuscript Sec. III PPO-ZT-LA reward::

    r_ZT_t = RUEgood_t
           - alpha_w * RUEwaste_t
           - lambda_b * [BLERhat_t - tau]_+
           - lambda_u * 1{URLLCFail_t}
           - lambda_f * 1{FalseReject_t}
           - lambda_o * V^{u,r}_{t-w:t}
           - alpha_c * C(a_ZT_t)

with the dual variables ``lambda_b / lambda_u / lambda_f / lambda_o``
updated by projected dual ascent from observed constraint violations
(manuscript Sec. III constrained objective: ``J_BLER <= tau``,
``J^p99_URLLC <= epsilon_tail``, ``J_FR <= epsilon_fr``,
``J_osc <= epsilon_osc``).

Term provenance (reuse, never re-derive)
----------------------------------------
* ``RUEgood_t`` / ``RUEwaste_t`` -- :func:`metrics.rue.rue_good` /
  :func:`metrics.rue.rue_waste` evaluated on a **one-slot window**
  (``|W| = 1`` in Eq. 5/6). This keeps the reward byte-consistent
  with the Eq. 5-7 metric layer the ASR study and Phase 8 report in;
  the reward never duplicates the RUE arithmetic.
* ``BLERhat_t`` -- :func:`metrics.bler_outage.empirical_bler` over
  the trailing ``w``-slot window ending at ``t`` (the rolling BLER
  estimate the hinge regulates toward ``tau``).
* ``1{URLLCFail_t}`` -- the Sprint-5 per-slot semantics from
  :mod:`metrics.deadline`: a URLLC failure is a slot with
  ``urllc_packet_present`` and not ``urllc_deadline_met``.
* ``V^{u,r}_{t-w:t}`` -- MCS/rank instability over the trailing
  window: :func:`metrics.stability.mcs_oscillation_rate` plus
  :func:`metrics.stability.rank_oscillation_rate`. Both are per-slot
  rates in ``[0, 1]``, so the sum is unit-consistent; the split is
  retained on the breakdown for diagnostics.
* ``1{FalseReject_t}`` -- supplied by the environment. Deciding a
  false reject requires the verifier score ``z_t``, the threshold
  ``theta_trust``, and the honest/attacked ground-truth label; none
  of those are reward-local state, so the reward consumes the
  indicator rather than re-deriving trust logic.

Key property (tested, non-negotiable)
-------------------------------------
A lying report can inflate ``RUEsched`` but cannot fabricate decoded
goodput: scheduling a high MCS on an inflated report leaves
``RUEgood`` flat (``q_t = 0`` on a failed decode nulls the slot's
goodput contribution) and opens the waste gap. The reward therefore
cannot be hacked by chasing inflated reports.
``tests/unit/test_zt_reward.py::TestGoodputNonFabrication`` asserts
this on a synthetic over-report leg (OFFLINE_DEFENSE.md Sprint 7.1).

The ``FalseReject`` penalty ``lambda_f`` is what keeps the defense
from becoming a self-inflicted DoS: aggressive quarantine is a
baseline (``HardGuardLinkAdapter``, Sprint 7.5), never the goal.

Import discipline
-----------------
``import ppo_zt_la`` and this module stay torch-free / Sionna-free /
gymnasium-free (OFFLINE_DEFENSE.md Sec. 0.5; same contract as
``import verifier``). The reward is pure numpy so RQ5's latency
accounting and CPU-only CI both hold. Torch enters the package only
through the Sprint 7.3+ modules, imported lazily by their drivers.

Configuration
-------------
Every tuning knob is a field of the frozen config dataclasses below
and resolves from ``configs/ppo/reward_weights.yaml`` via
:func:`load_reward_weights` (``extends:`` deep-merge chain, unknown
top-level sections rejected -- the same fail-fast contract as
``verifier.train.load_experiment_config``). Tuning the reward is a
YAML edit, never a code rewrite.

References
----------
* Closing the Loop Sec. III -- the reward and constrained objective.
* OFFLINE_DEFENSE.md Sprint 7.1 -- deliverable + mandated unit test.
* Boccuzzi 2025 -- RUE family (Eqs. 5-7), reused via metrics.rue.
* Stooke et al. 2020 / Altman 1999 -- Lagrangian constrained RL; the
  Sprint 7.1 dual update is plain projected ascent, the PID variant
  is a Sprint 7.4 config extension.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from metrics.bler_outage import empirical_bler
from metrics.rue import RUEParams, rue_good, rue_sched, rue_waste
from metrics.stability import mcs_oscillation_rate, rank_oscillation_rate

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping

__all__ = [
    "ActionCostWeights",
    "ConstraintObservation",
    "DualAscentConfig",
    "DualVariables",
    "RewardConfigError",
    "RewardTermWeights",
    "ZTAction",
    "ZTReward",
    "ZTRewardBreakdown",
    "ZTRewardWeights",
    "action_cost",
    "load_reward_weights",
    "urllc_fail_indicator",
]


class RewardConfigError(ValueError):
    """Raised on an invalid reward configuration or malformed YAML.

    Fail-loud contract: a bad weight, window, or config section must
    stop the training driver immediately rather than silently train a
    policy against a malformed objective.
    """


# ---------------------------------------------------------------------------
# Window-input convention (mirrors metrics.rue / metrics.stability)
# ---------------------------------------------------------------------------

#: Same dual-form input convention as the metric layer: list of
#: :class:`harness.schema.WheatleyCSIRecord` (convenient path) or dict
#: of column arrays (fast path). Mirrored, not imported, because the
#: metric modules keep their ``_column`` helpers private by design.
_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    """Extract a column as a 1-D numpy array (metric-layer mirror)."""
    if isinstance(window, dict):
        return np.asarray(window[name])
    if isinstance(window, list):
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"Reward input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def _window_len(window: object) -> int:
    """Number of slots in the window."""
    if isinstance(window, dict):
        if not window:
            return 0
        any_col = next(iter(window.values()))
        return int(np.asarray(any_col).shape[0])
    if isinstance(window, list):
        return len(window)
    raise TypeError(
        f"Reward input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


# ---------------------------------------------------------------------------
# Configuration dataclasses (frozen; YAML-mapped 1:1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardTermWeights:
    """Static (non-dual) reward weights and windows.

    Maps 1:1 to the ``reward:`` section of
    ``configs/ppo/reward_weights.yaml``.

    Attributes
    ----------
    alpha_w
        Weight on the per-slot ``RUEwaste_t`` term. Nonnegative.
    alpha_c
        Weight on the action cost ``C(a_ZT_t)``. Nonnegative.
    tau
        Target BLER for the hinge ``[BLERhat_t - tau]_+``. In (0, 1).
        The URLLC operating point; also the ``J_BLER`` constraint
        target for the ``lambda_b`` dual.
    window
        Trailing window length ``w`` (slots) used for ``BLERhat_t``
        and ``V^{u,r}_{t-w:t}``. Must be >= 1. Default 10 matches the
        verifier feature window (Phase 5).
    """

    alpha_w: float = 1.0
    alpha_c: float = 0.1
    tau: float = 0.1
    window: int = 10

    def __post_init__(self) -> None:
        if not (0.0 < self.tau < 1.0):
            raise RewardConfigError(f"tau must be in (0, 1); got {self.tau}")
        if self.window < 1:
            raise RewardConfigError(f"window must be >= 1; got {self.window}")
        for name in ("alpha_w", "alpha_c"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise RewardConfigError(f"{name} must be finite and >= 0; got {val}")


@dataclass(frozen=True)
class ActionCostWeights:
    """Intervention-cost weights for ``C(a_ZT_t)``.

    ``C`` prices deviation from the nominal (host-controller) action::

        C(a) = c_delta * |delta_ZT| / delta_scale_db
             + c_rank_cap * 1{r_max < r_nom}
             + c_probe * 1{probe}
             + c_hold * 1{hold}

    Invariant (tested): ``C(nominal action) == 0``, so the
    ``delta_ZT = 0 => nominal`` inductive bias (Sprint 7.3 weight-init
    contract) is reward-neutral -- the initial policy is not penalized
    for behaving exactly like OLLA/SALAD.

    Maps 1:1 to the ``action_cost:`` section of the YAML.
    """

    c_delta: float = 1.0
    delta_scale_db: float = 3.0
    c_rank_cap: float = 0.5
    c_probe: float = 0.25
    c_hold: float = 0.25

    def __post_init__(self) -> None:
        if not np.isfinite(self.delta_scale_db) or self.delta_scale_db <= 0.0:
            raise RewardConfigError(
                f"delta_scale_db must be finite and > 0; got {self.delta_scale_db}"
            )
        for name in ("c_delta", "c_rank_cap", "c_probe", "c_hold"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise RewardConfigError(f"{name} must be finite and >= 0; got {val}")


@dataclass(frozen=True)
class DualAscentConfig:
    """Dual-variable initialization, learning rates, and targets.

    Projected dual ascent (manuscript Sec. III "dual variables updated
    from observed constraint violations")::

        lambda <- clip(lambda + lr * (J_observed - target), 0, lambda_max)

    Targets: ``lambda_b`` regulates ``J_BLER`` toward
    :attr:`RewardTermWeights.tau` (passed at update time, not stored
    here, so the single ``tau`` source of truth stays in the reward
    section); ``lambda_u`` toward ``epsilon_tail``; ``lambda_f``
    toward ``epsilon_fr``; ``lambda_o`` toward ``epsilon_osc``.

    Maps 1:1 to the ``duals:`` section of the YAML.
    """

    lambda_b_init: float = 1.0
    lambda_u_init: float = 1.0
    lambda_f_init: float = 1.0
    lambda_o_init: float = 1.0
    lr_b: float = 0.01
    lr_u: float = 0.01
    lr_f: float = 0.01
    lr_o: float = 0.01
    epsilon_tail: float = 0.01
    epsilon_fr: float = 0.05
    epsilon_osc: float = 0.1
    lambda_max: float = 100.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.lambda_max) or self.lambda_max <= 0.0:
            raise RewardConfigError(f"lambda_max must be finite and > 0; got {self.lambda_max}")
        for name in (
            "lambda_b_init",
            "lambda_u_init",
            "lambda_f_init",
            "lambda_o_init",
        ):
            val = float(getattr(self, name))
            if not np.isfinite(val) or not (0.0 <= val <= self.lambda_max):
                raise RewardConfigError(
                    f"{name} must be finite and in [0, lambda_max={self.lambda_max}]; got {val}"
                )
        for name in ("lr_b", "lr_u", "lr_f", "lr_o"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise RewardConfigError(f"{name} must be finite and >= 0; got {val}")
        for name in ("epsilon_tail", "epsilon_fr", "epsilon_osc"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise RewardConfigError(f"{name} must be finite and >= 0; got {val}")


@dataclass(frozen=True)
class ZTRewardWeights:
    """Resolved reward configuration bundle.

    Composes the three YAML sections. :attr:`raw` retains the merged
    YAML mapping so provenance can bind to the exact resolved config
    (same discipline as ``verifier.train.VerifierExperimentConfig``).
    """

    name: str = "zt_reward_default"
    reward: RewardTermWeights = field(default_factory=RewardTermWeights)
    action_cost: ActionCostWeights = field(default_factory=ActionCostWeights)
    duals: DualAscentConfig = field(default_factory=DualAscentConfig)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of the resolved config.

        Uses the dataclass fields (not :attr:`raw`) so defaults are
        hashed even when the YAML omits them; ``sort_keys=True`` for
        byte stability.
        """
        payload = {
            "name": self.name,
            "reward": asdict(self.reward),
            "action_cost": asdict(self.action_cost),
            "duals": asdict(self.duals),
        }
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# YAML loading (extends chain, fail-fast; mirrors verifier.train contract)
# ---------------------------------------------------------------------------

_KNOWN_SECTIONS: frozenset[str] = frozenset({"name", "extends", "reward", "action_cost", "duals"})


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise RewardConfigError(
            f"{path}: top-level YAML must be a mapping, got {type(doc).__name__}"
        )
    return dict(doc)


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge ``override`` onto ``base`` (override wins; dicts recurse).

    Semantics identical to ``verifier.train.merge_configs`` (mirrored
    rather than imported to keep this module's import graph
    metrics-only).
    """
    out: dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def _resolve_extends(path: Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load ``path`` and deep-merge its ``extends:`` chain (base first)."""
    seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in seen:
        raise RewardConfigError(f"circular extends chain at {path}")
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
            raise RewardConfigError(f"{path}: extends target not found: {base_path}")
        merged = _merge(merged, _resolve_extends(base_path, _seen=set(seen)))
    return _merge(merged, doc)


def _section(merged: Mapping[str, Any], key: str) -> dict[str, Any]:
    val = merged.get(key, {})
    if not isinstance(val, dict):
        raise RewardConfigError(
            f"config section {key!r} must be a mapping, got {type(val).__name__}"
        )
    return dict(val)


def load_reward_weights(path: Path | str) -> ZTRewardWeights:
    """Load and validate a reward config from YAML.

    Resolves an ``extends:`` chain (deep merge, base first), rejects
    unknown top-level sections (typo guard), and constructs the nested
    frozen configs. Unknown keys inside a section fail via the
    dataclass constructor, wrapped into :class:`RewardConfigError`.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise RewardConfigError(f"reward config not found: {cfg_path}")
    merged = _resolve_extends(cfg_path)

    unknown = sorted(set(merged) - _KNOWN_SECTIONS)
    if unknown:
        raise RewardConfigError(
            f"{cfg_path}: unknown config section(s) {unknown!r}; "
            f"known sections: {sorted(_KNOWN_SECTIONS)!r}"
        )

    try:
        reward = RewardTermWeights(**_section(merged, "reward"))
        cost = ActionCostWeights(**_section(merged, "action_cost"))
        duals = DualAscentConfig(**_section(merged, "duals"))
    except TypeError as exc:
        raise RewardConfigError(f"{cfg_path}: {exc}") from exc

    name = str(merged.get("name", "zt_reward_default"))
    return ZTRewardWeights(name=name, reward=reward, action_cost=cost, duals=duals, raw=merged)


# ---------------------------------------------------------------------------
# Action, action cost, and indicators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZTAction:
    """The manuscript Sec. III action ``a_ZT = (delta_ZT, r_max, b_probe, b_hold)``.

    Attributes
    ----------
    delta_zt_db
        Bounded residual SINR correction (dB) added on top of the
        authority-bounded ``gamma_hat_auth`` before the LUT. The
        Sprint 7.3 ``BoundedResidualHead`` enforces
        ``delta_ZT in [-delta_down(z_t), +delta_up(z_t)]``; the reward
        prices only its magnitude.
    rank_cap
        ``r_max``: cap on the scheduled rank
        (``r_ZT <= min(r_nom, r_max)``).
    probe
        ``b_probe``: schedule a conservative probing transmission.
    hold
        ``b_hold``: hold the previous decision.
    """

    delta_zt_db: float
    rank_cap: int
    probe: bool = False
    hold: bool = False

    @classmethod
    def nominal(cls, nominal_rank: int) -> ZTAction:
        """The zero-intervention action: ``delta_ZT = 0``, no rank cap
        below nominal, no probe, no hold. ``C(nominal) == 0`` and the
        downstream MCS equals the host controller's (the Sprint 7.3 /
        DEF-G2 paired-ablation invariant).
        """
        return cls(delta_zt_db=0.0, rank_cap=int(nominal_rank), probe=False, hold=False)


def action_cost(action: ZTAction, weights: ActionCostWeights, *, nominal_rank: int) -> float:
    """Intervention cost ``C(a_ZT_t)`` (see :class:`ActionCostWeights`).

    Returns ``0.0`` exactly for :meth:`ZTAction.nominal`.
    """
    if not np.isfinite(action.delta_zt_db):
        raise RewardConfigError(f"delta_zt_db must be finite; got {action.delta_zt_db}")
    cost = weights.c_delta * abs(float(action.delta_zt_db)) / weights.delta_scale_db
    if int(action.rank_cap) < int(nominal_rank):
        cost += weights.c_rank_cap
    if action.probe:
        cost += weights.c_probe
    if action.hold:
        cost += weights.c_hold
    return float(cost)


def urllc_fail_indicator(slot_window: _WindowInput) -> bool:  # type: ignore[valid-type]
    """``1{URLLCFail_t}`` for a one-slot window.

    Sprint-5 semantics (:mod:`metrics.deadline`): a URLLC failure is a
    slot with ``urllc_packet_present`` and not ``urllc_deadline_met``.
    Slots without a URLLC packet never fail.
    """
    n = _window_len(slot_window)
    if n != 1:
        raise RewardConfigError(f"urllc_fail_indicator expects a one-slot window; got {n} slots")
    present = bool(_column(slot_window, "urllc_packet_present").astype(np.bool_)[0])
    met = bool(_column(slot_window, "urllc_deadline_met").astype(np.bool_)[0])
    return present and not met


# ---------------------------------------------------------------------------
# Dual variables (projected ascent)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstraintObservation:
    """Observed constraint values ``J`` for one dual-ascent step.

    Typically computed per rollout batch (Sprint 7.4). All values are
    rates/levels in ``[0, +inf)`` and must be finite.

    Attributes
    ----------
    bler_mean
        Observed ``J_BLER`` (mean BLER over the batch).
    urllc_tail_fail_rate
        Observed ``J^p99_URLLC`` surrogate (tail decode-failure rate).
    false_reject_rate
        Observed ``J_FR`` (honest slots rejected).
    oscillation
        Observed ``J_osc`` (mean ``V^{u,r}`` over the batch).
    """

    bler_mean: float
    urllc_tail_fail_rate: float
    false_reject_rate: float
    oscillation: float

    def __post_init__(self) -> None:
        for name in ("bler_mean", "urllc_tail_fail_rate", "false_reject_rate", "oscillation"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val < 0.0:
                raise RewardConfigError(f"{name} must be finite and >= 0; got {val}")


@dataclass
class DualVariables:
    """Mutable Lagrange multipliers with projected dual ascent.

    Deliberately *not* frozen: the duals are the only mutable state in
    the reward path, and they evolve deterministically from the update
    sequence alone (no RNG), preserving the byte-equality re-run gate.
    """

    lambda_b: float
    lambda_u: float
    lambda_f: float
    lambda_o: float
    n_updates: int = 0

    @classmethod
    def from_config(cls, cfg: DualAscentConfig) -> DualVariables:
        """Initialize from :class:`DualAscentConfig` init values."""
        return cls(
            lambda_b=float(cfg.lambda_b_init),
            lambda_u=float(cfg.lambda_u_init),
            lambda_f=float(cfg.lambda_f_init),
            lambda_o=float(cfg.lambda_o_init),
        )

    def update(self, obs: ConstraintObservation, cfg: DualAscentConfig, *, tau: float) -> None:
        """One projected dual-ascent step.

        ``lambda <- clip(lambda + lr * (J - target), 0, lambda_max)``.
        A satisfied constraint (``J <= target``) pushes its dual down
        (never below 0); a violated one pushes it up (never above
        ``lambda_max``).
        """

        def _step(lam: float, lr: float, observed: float, target: float) -> float:
            nxt = lam + lr * (observed - target)
            return float(np.clip(nxt, 0.0, cfg.lambda_max))

        self.lambda_b = _step(self.lambda_b, cfg.lr_b, obs.bler_mean, float(tau))
        self.lambda_u = _step(self.lambda_u, cfg.lr_u, obs.urllc_tail_fail_rate, cfg.epsilon_tail)
        self.lambda_f = _step(self.lambda_f, cfg.lr_f, obs.false_reject_rate, cfg.epsilon_fr)
        self.lambda_o = _step(self.lambda_o, cfg.lr_o, obs.oscillation, cfg.epsilon_osc)
        self.n_updates += 1

    def as_dict(self) -> dict[str, float]:
        """Byte-stable logging form (used by the Sprint 7.4 driver)."""
        return {
            "lambda_b": float(self.lambda_b),
            "lambda_f": float(self.lambda_f),
            "lambda_o": float(self.lambda_o),
            "lambda_u": float(self.lambda_u),
            "n_updates": float(self.n_updates),
        }


# ---------------------------------------------------------------------------
# Per-slot reward
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZTRewardBreakdown:
    """One slot's reward, decomposed term by term.

    Every manuscript term is retained as its own field so DEF-G4
    (goodput non-fabrication) and the Sprint 7.4 training logs can
    bind to components, not just the scalar. ``total`` is the signed
    sum actually fed to PPO.
    """

    rue_good: float
    rue_sched: float
    rue_waste: float
    bler_hat: float
    bler_hinge: float
    urllc_fail: bool
    false_reject: bool
    mcs_oscillation: float
    rank_oscillation: float
    oscillation: float
    action_cost: float
    lambda_b: float
    lambda_u: float
    lambda_f: float
    lambda_o: float
    total: float


class ZTReward:
    """Per-slot Lagrangian reward for PPO-ZT-LA (manuscript Sec. III).

    Parameters
    ----------
    weights
        Resolved :class:`ZTRewardWeights` (from
        :func:`load_reward_weights` or constructed directly in tests).
    rue_params
        :class:`metrics.rue.RUEParams` for the carrier/numerology.
        Passed through unchanged to the Eq. 5-7 functions.
    duals
        Optional pre-existing :class:`DualVariables` (checkpoint
        restore). Defaults to :meth:`DualVariables.from_config`.
    """

    def __init__(
        self,
        weights: ZTRewardWeights,
        rue_params: RUEParams,
        duals: DualVariables | None = None,
    ) -> None:
        self.weights = weights
        self.rue_params = rue_params
        self.duals = duals if duals is not None else DualVariables.from_config(weights.duals)

    def per_slot(
        self,
        *,
        slot_window: _WindowInput,  # type: ignore[valid-type]
        trailing_window: _WindowInput,  # type: ignore[valid-type]
        action: ZTAction,
        nominal_rank: int,
        false_reject: bool,
    ) -> ZTRewardBreakdown:
        """Compute ``r_ZT_t`` for one slot.

        Parameters
        ----------
        slot_window
            Exactly one slot (slot ``t``): the RUE terms and the
            URLLC-fail indicator are per-slot quantities.
        trailing_window
            The trailing window ``[t - w + 1, t]`` (or shorter at the
            start of an episode). Drives ``BLERhat_t`` and
            ``V^{u,r}_{t-w:t}``. Must contain at least one slot.
        action
            The agent's :class:`ZTAction` at ``t``.
        nominal_rank
            The host controller's rank ``r_nom`` at ``t`` (needed to
            price the rank cap).
        false_reject
            ``1{FalseReject_t}`` from the environment: the slot is
            honest and the frozen verifier's ``z_t >= theta_trust``.

        Returns
        -------
        ZTRewardBreakdown
            Term-by-term decomposition; :attr:`ZTRewardBreakdown.total`
            is the PPO reward.
        """
        n_slot = _window_len(slot_window)
        if n_slot != 1:
            raise RewardConfigError(f"per_slot expects a one-slot slot_window; got {n_slot} slots")
        n_trail = _window_len(trailing_window)
        if n_trail < 1:
            raise RewardConfigError("per_slot requires a non-empty trailing_window")

        w = self.weights.reward
        good = rue_good(slot_window, self.rue_params)
        sched = rue_sched(slot_window, self.rue_params)
        waste = rue_waste(slot_window, self.rue_params)

        bler_hat = empirical_bler(trailing_window)
        hinge = max(0.0, bler_hat - w.tau)

        fail = urllc_fail_indicator(slot_window)

        osc_mcs = mcs_oscillation_rate(trailing_window)
        osc_rank = rank_oscillation_rate(trailing_window)
        osc = osc_mcs + osc_rank

        cost = action_cost(action, self.weights.action_cost, nominal_rank=nominal_rank)

        d = self.duals
        total = (
            good
            - w.alpha_w * waste
            - d.lambda_b * hinge
            - d.lambda_u * (1.0 if fail else 0.0)
            - d.lambda_f * (1.0 if false_reject else 0.0)
            - d.lambda_o * osc
            - w.alpha_c * cost
        )

        return ZTRewardBreakdown(
            rue_good=float(good),
            rue_sched=float(sched),
            rue_waste=float(waste),
            bler_hat=float(bler_hat),
            bler_hinge=float(hinge),
            urllc_fail=bool(fail),
            false_reject=bool(false_reject),
            mcs_oscillation=float(osc_mcs),
            rank_oscillation=float(osc_rank),
            oscillation=float(osc),
            action_cost=float(cost),
            lambda_b=float(d.lambda_b),
            lambda_u=float(d.lambda_u),
            lambda_f=float(d.lambda_f),
            lambda_o=float(d.lambda_o),
            total=float(total),
        )

    def update_duals(self, obs: ConstraintObservation) -> dict[str, float]:
        """Apply one projected dual-ascent step from observed
        constraint values (called per rollout batch by the Sprint 7.4
        driver). Returns the post-update :meth:`DualVariables.as_dict`
        snapshot for logging.
        """
        self.duals.update(obs, self.weights.duals, tau=self.weights.reward.tau)
        return self.duals.as_dict()
