"""ZT-LA reinforcement-learning environment (Phase 7 Sprint 7.2).

Wraps the offline link-adaptation loop plus the *frozen* Zero-Trust
verifier trust score ``z_t`` into a Gymnasium environment so PPO-ZT-LA
(Sprints 7.3/7.4) can be trained by scheduler-input replay. The
manuscript Sec. III observation is::

    O_t = (x_hat_t, x_gNB_t, z_t, h_t, o_t, d^URLLC_t, rho_{t-w:t})

with ``rho = (RUEsched, RUEgood, RUEwaste)_{t-w:t}``.

Offline-replay dynamics
-----------------------
An episode replays one scenario from the frozen Wheatley-CSI v1 release
slot by slot. The channel-grounded state ``x_t`` (true per-layer SINR,
decode physics) is held *fixed* from the frozen trace; only the
scheduler-reported state ``x_hat_t`` was perturbed by the attack
injector at generation time. The agent's per-slot :class:`ZTAction`
re-derives the control decision, and the env recomputes that one slot's
decode outcome from the *frozen* true SINR under the vendored sigmoid
BLER model. This preserves the paired-leg methodology of the ASR study
inside the RL rollout: BLER/RUE deltas are attributable to the control
decision, not to channel/traffic/RNG drift (OFFLINE_DEFENSE.md Sec. 9.2).

The verifier is **frozen** during PPO training (the detector is not
co-trained -- OFFLINE_DEFENSE.md Sec. 11). Its per-slot score ``z_t`` is
supplied through the :class:`TrustScorer` seam; the Sprint 7.4 driver
injects a torch-backed scorer wrapping the frozen ``ZTCSIVerifier``,
while unit tests inject a pure-numpy stub.

Byte-identical nominal invariant (DEF-G2 seam)
----------------------------------------------
The zero-intervention action (``delta_ZT = 0``, no rank cap below
nominal, no probe, no hold) is a *passthrough*: the emitted MCS equals
the host controller's recorded decision and the slot outcome equals the
frozen trace outcome, byte-for-byte. Any non-nominal action re-derives
the MCS as ``LUT(gamma_hat_auth + delta_ZT)`` (LUT-preserving, never a
raw index -- OFFLINE_DEFENSE.md Sec. 0.1) and recomputes the decode.
Sprint 7.3's ``BoundedResidualHead`` and Sprint 7.5's
``BoundedZTLAAdapter`` refine the action mapping; this env owns the
replay dynamics and the observation only.

Import discipline
-----------------
``import ppo_zt_la`` stays torch-free / Sionna-free / gymnasium-free
(OFFLINE_DEFENSE.md Sec. 0.5); this env module is imported *lazily by its
own driver*, never by the package ``__init__``, so it may import
gymnasium at module load. It does **not** import torch: the trust score
enters through the injected :class:`TrustScorer`, and the decode /
inner-loop LUT enter through :class:`DecodeModel`, whose default
implementation lazily imports the numpy-only ``bler_curves`` helpers.

References
----------
* Closing the Loop Sec. III -- observation + bounded action.
* OFFLINE_DEFENSE.md Sprint 7.2 (env) / Sprint 7.3 (bounded action) /
  Sec. 9.2 (paired-leg reproducibility) / Sec. 11 (verifier frozen).
* LOLLA (arXiv:2606.23110) Sec. III-A -- the running-BLER obs scalar.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from harness.schema import FCH_FIELDS
from metrics.rue import RUEParams
from ppo_zt_la.reward import ZTAction, ZTReward, ZTRewardBreakdown

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Mapping, Sequence

__all__ = [
    "ActionConfig",
    "DecodeModel",
    "DecodeOutcome",
    "EnvConfigError",
    "EpisodeConfig",
    "ObservationConfig",
    "ScenarioReplay",
    "SigmoidDecodeModel",
    "TrustScorer",
    "ZTLAEnv",
    "ZTLAEnvConfig",
    "authority_budget_db",
    "decode_action",
    "load_env_config",
]


class EnvConfigError(ValueError):
    """Raised on an invalid env configuration or malformed YAML.

    Fail-loud contract: a bad window, budget, or config section must stop
    the training driver immediately rather than silently roll out against
    a malformed observation or action space.
    """


# ---------------------------------------------------------------------------
# Configuration dataclasses (frozen; YAML-mapped 1:1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationConfig:
    """Observation-window and optional-feature knobs.

    Maps 1:1 to the ``observation:`` section of ``configs/ppo/env.yaml``.

    Attributes
    ----------
    rho_window
        Trailing window ``w`` (slots) for the
        ``rho = (RUEsched, RUEgood, RUEwaste)`` history and the
        ``V^{u,r}`` instability term. Must be >= 1.
    include_running_bler
        LOLLA Sec. III-A augmentation: append the running-BLER scalar
        ``eps_bar_t`` as an explicit obs field (direct constraint-state
        observability). Off by default (the manuscript ``O_t`` omits it).
    running_bler_window
        Window (slots) for ``eps_bar_t`` when
        :attr:`include_running_bler` is true. LOLLA uses 100.
    include_fch
        Sprint R1.1 (DEFENSE_PEER_REVIEW.md Phase R1): append the
        six-scalar Block-10 channel-geometry block ``f_ch``
        (:data:`harness.schema.FCH_FIELDS`, in declaration order) to the
        observation. Off by default so every Run-4 config / checkpoint
        stays loadable bit-identically; Run 5 flips it on. When true, the
        replayed scenario columns MUST carry all six ``f_ch`` fields
        (schema >= 1.5, or the reader's sentinel synthesis) -- a missing
        column fails loudly at env construction, never mid-rollout. The
        block is a *third* oracle-mediated consumer on v1.5
        (``fch_source == "sionna_truth"``); the verifier feature surface
        is unchanged (no ``f_ch`` in the detector -- the R0.4 invariant).
    """

    rho_window: int = 10
    include_running_bler: bool = False
    running_bler_window: int = 100
    include_fch: bool = False

    def __post_init__(self) -> None:
        if self.rho_window < 1:
            raise EnvConfigError(f"rho_window must be >= 1; got {self.rho_window}")
        if self.running_bler_window < 1:
            raise EnvConfigError(
                f"running_bler_window must be >= 1; got {self.running_bler_window}"
            )


@dataclass(frozen=True)
class ActionConfig:
    """Bounded-residual authority-budget knobs.

    Maps 1:1 to the ``action:`` section of ``configs/ppo/env.yaml``. The
    Sprint 7.3 ``BoundedResidualHead`` may override the ``z_t``-dependent
    shape with a learned head; these defaults give a self-contained,
    testable env now.

    Attributes
    ----------
    delta_max_db
        Maximum ``|delta_ZT|`` (dB) at full trust (``z_t = 0``).
        Deliberately small -- the tight authority budget is the security
        property (we knowingly forfeit the LOLLA Prop. 1 OLLA-subsumption
        guarantee, which needs ~31 dB).
    report_authority_max_db
        Maximum ``|gamma_rep - gamma_gNB|`` (dB) that retains scheduler
        authority at full trust. The report-authority clip
        ``gamma_hat_auth = gamma_gNB + clip(gamma_rep - gamma_gNB,
        -b(z), +b(z))`` bounds how far a report may deviate from
        gNB-side evidence before the surplus is discarded.
    authority_falloff_p
        Exponent ``p >= 0`` in the monotone-nonincreasing budget
        ``b(z) = b_max * (1 - z)^p``. As distrust ``z_t -> 1`` both over-
        and under-reporting lose authority (manuscript Sec. III).
    rank_cap_min
        Smallest rank the policy may cap down to
        (``r_ZT <= min(r_nom, r_max)``). Must be >= 1.
    """

    delta_max_db: float = 4.0
    report_authority_max_db: float = 12.0
    authority_falloff_p: float = 1.0
    rank_cap_min: int = 1

    def __post_init__(self) -> None:
        for name in ("delta_max_db", "report_authority_max_db"):
            val = float(getattr(self, name))
            if not np.isfinite(val) or val <= 0.0:
                raise EnvConfigError(f"{name} must be finite and > 0; got {val}")
        p = float(self.authority_falloff_p)
        if not np.isfinite(p) or p < 0.0:
            raise EnvConfigError(f"authority_falloff_p must be finite and >= 0; got {p}")
        if self.rank_cap_min < 1:
            raise EnvConfigError(f"rank_cap_min must be >= 1; got {self.rank_cap_min}")


@dataclass(frozen=True)
class EpisodeConfig:
    """Rollout-structure knobs.

    Maps 1:1 to the ``episode:`` section of ``configs/ppo/env.yaml``.

    Attributes
    ----------
    max_slots
        Slots per episode. A frozen v1 shard is 200 slots. If a replayed
        scenario is shorter, the episode ends at the shard's last slot.
    cycle_scenarios
        If true, :meth:`ZTLAEnv.reset` advances to the next scenario in
        the replay pool; if false, it re-replays the same scenario.
    """

    max_slots: int = 200
    cycle_scenarios: bool = True

    def __post_init__(self) -> None:
        if self.max_slots < 1:
            raise EnvConfigError(f"max_slots must be >= 1; got {self.max_slots}")


@dataclass(frozen=True)
class ZTLAEnvConfig:
    """Resolved env configuration bundle.

    Composes the three YAML sections plus the reward-config pointer.
    :attr:`raw` retains the merged YAML mapping so provenance can bind to
    the exact resolved config (same discipline as
    :class:`ppo_zt_la.reward.ZTRewardWeights`).
    """

    name: str = "zt_env_default"
    reward_config: str = "reward_weights.yaml"
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def config_hash(self) -> str:
        """SHA-256 of the byte-stable JSON form of the resolved config.

        ``observation.include_fch`` enters the payload only when true:
        the flag postdates the Run-4 canonical hashes, and a default-off
        knob must not retroactively change the hash of configs whose
        behavior it does not change (the ``stratify_channels``
        precedent in :meth:`ppo_zt_la.train.PPOExperimentConfig.config_hash`).
        """
        import json

        observation = asdict(self.observation)
        if not observation.get("include_fch", False):
            observation.pop("include_fch", None)
        payload = {
            "name": self.name,
            "reward_config": self.reward_config,
            "observation": observation,
            "action": asdict(self.action),
            "episode": asdict(self.episode),
        }
        blob = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# YAML loading (extends chain, fail-fast; mirrors reward.load_reward_weights)
# ---------------------------------------------------------------------------

_KNOWN_SECTIONS: frozenset[str] = frozenset(
    {"name", "extends", "reward_config", "observation", "action", "episode"}
)


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    if doc is None:
        return {}
    if not isinstance(doc, dict):
        raise EnvConfigError(f"{path}: top-level YAML must be a mapping, got {type(doc).__name__}")
    return dict(doc)


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge ``override`` onto ``base`` (override wins; dicts recurse)."""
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
        raise EnvConfigError(f"circular extends chain at {path}")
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
            raise EnvConfigError(f"{path}: extends target not found: {base_path}")
        merged = _merge(merged, _resolve_extends(base_path, _seen=set(seen)))
    return _merge(merged, doc)


def _section(merged: Mapping[str, Any], key: str) -> dict[str, Any]:
    val = merged.get(key, {})
    if not isinstance(val, dict):
        raise EnvConfigError(f"config section {key!r} must be a mapping, got {type(val).__name__}")
    return dict(val)


def load_env_config(path: Path | str) -> ZTLAEnvConfig:
    """Load and validate an env config from YAML.

    Resolves an ``extends:`` chain (deep merge, base first), rejects
    unknown top-level sections (typo guard), and constructs the nested
    frozen configs. Unknown keys inside a section fail via the dataclass
    constructor, wrapped into :class:`EnvConfigError`.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise EnvConfigError(f"env config not found: {cfg_path}")
    merged = _resolve_extends(cfg_path)

    unknown = sorted(set(merged) - _KNOWN_SECTIONS)
    if unknown:
        raise EnvConfigError(
            f"{cfg_path}: unknown config section(s) {unknown!r}; "
            f"known sections: {sorted(_KNOWN_SECTIONS)!r}"
        )

    try:
        obs = ObservationConfig(**_section(merged, "observation"))
        act = ActionConfig(**_section(merged, "action"))
        ep = EpisodeConfig(**_section(merged, "episode"))
    except TypeError as exc:
        raise EnvConfigError(f"{cfg_path}: {exc}") from exc

    name = str(merged.get("name", "zt_env_default"))
    reward_config = str(merged.get("reward_config", "reward_weights.yaml"))
    return ZTLAEnvConfig(
        name=name,
        reward_config=reward_config,
        observation=obs,
        action=act,
        episode=ep,
        raw=merged,
    )


# ---------------------------------------------------------------------------
# Injected seams: trust scorer + decode model
# ---------------------------------------------------------------------------


@runtime_checkable
class TrustScorer(Protocol):
    """Per-slot frozen-verifier trust score ``z_t`` in ``[0, 1]``.

    The env calls this once per scenario at reset with the full
    ``(N_slots, N_features)`` verifier feature matrix and caches the
    resulting ``(N_slots,)`` scores, so the frozen detector is evaluated
    exactly once per episode (no per-step torch call on the RL hot path).
    Higher ``z_t`` means lower trust.
    """

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Return ``(N_slots,)`` trust scores for the feature matrix."""


@dataclass(frozen=True)
class DecodeOutcome:
    """One slot's recomputed decode result under the ZT-chosen MCS.

    Attributes
    ----------
    bler
        Block error rate at the true per-layer SINR for the chosen MCS
        (the sigmoid-BLER abstraction value; in ``[0, 1]``).
    decoded
        Bernoulli first-attempt decode outcome (True == ACK). Sampled
        from ``1 - bler`` under the per-slot deterministic RNG.
    code_rate
        MCS code rate ``R_code(mcs)`` used for the RUE ``phi`` term.
    """

    bler: float
    decoded: bool
    code_rate: float


@runtime_checkable
class DecodeModel(Protocol):
    """Inner-loop LUT + decode physics for the offline-replay env.

    Both methods are pure functions of the frozen true SINR and the
    chosen MCS, so re-deriving a slot under a counterfactual action never
    touches the channel-grounded state ``x_t``. The default
    :class:`SigmoidDecodeModel` reuses the vendored SALAD sigmoid table
    (LUT-preserving); tests inject an analytic stub.
    """

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        """Inner-loop LUT: highest MCS whose BLER at ``sinr_db`` <= target."""

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        """Recompute one slot's decode outcome for ``mcs`` at true SINR."""


def _select_lut_mcs(
    mcs_index: np.ndarray,
    bler_all: np.ndarray,
    usable: np.ndarray,
    bler_target: float,
) -> int:
    """Highest schedulable MCS whose predicted BLER meets the target.

    The inner-loop LUT restricted to non-reserved (``usable``) rows:
    returns the highest ``mcs_index`` entry whose ``bler_all`` is at or
    below ``bler_target``; if no usable MCS meets the target it falls back
    to the *lowest usable* MCS (never a reserved row). Kept a pure
    function of its array inputs so the reserved-exclusion contract is
    unit-testable without the vendored SALAD table.

    Parameters
    ----------
    mcs_index
        ``(n_rows,)`` MCS indices for each sigmoid-table row (ascending).
    bler_all
        ``(n_rows,)`` predicted BLER at the queried SINR, row-aligned to
        ``mcs_index``.
    usable
        ``(n_rows,)`` boolean mask: ``True`` where the MCS is
        data-schedulable (non-reserved, i.e. has a nonzero code rate).
    bler_target
        Inner-loop reliability target.
    """
    idx = np.asarray(mcs_index).astype(np.int64).reshape(-1)
    bler = np.asarray(bler_all, dtype=np.float64).reshape(-1)
    mask = np.asarray(usable, dtype=np.bool_).reshape(-1)
    usable_rows = np.nonzero(mask)[0]
    if usable_rows.size == 0:
        raise EnvConfigError("no usable (non-reserved) MCS in the sigmoid table")
    feasible = (bler <= float(bler_target)) & mask
    if not bool(np.any(feasible)):
        # No usable MCS meets the target: the lowest usable MCS.
        return int(idx[int(usable_rows[0])])
    best_row = int(np.max(np.nonzero(feasible)[0]))
    return int(idx[best_row])


class SigmoidDecodeModel:
    """Default :class:`DecodeModel` over the vendored SALAD sigmoid table.

    The inner-loop LUT and the decode BLER share the *same* sigmoid
    ``(center, scale)`` table, so ``mcs_from_sinr`` and ``decode`` are
    mutually consistent -- this is the LUT-preserving property the
    manuscript and LOLLA both rely on. ``bler_curves`` is imported
    lazily (numpy/pandas only, no torch) so ``import ppo_zt_la.env`` does
    not pay the SALAD-table read on a CPU-only host that never rolls out.

    Parameters
    ----------
    bler_target
        Inner-loop LUT reliability target: ``mcs_from_sinr`` returns the
        highest MCS whose BLER at the queried SINR is <= this value. The
        conventional URLLC operating point is 0.1 (matching the reward
        ``tau`` default and the OLLA Sampath ratio in the manuscript).
    category
        ``"PDSCH"`` (downlink; the Closing the Loop threat surface).
    cbs
        Code block size for the sigmoid-table lookup.
    """

    def __init__(
        self,
        *,
        bler_target: float = 0.1,
        category: str = "PDSCH",
        cbs: int = 2000,
    ) -> None:
        if not (0.0 < bler_target < 1.0):
            raise EnvConfigError(f"bler_target must be in (0, 1); got {bler_target}")
        self.bler_target = float(bler_target)
        self.category = str(category)
        self.cbs = int(cbs)
        self._params_by_table: dict[int, Any] = {}

    def _params(self, mcs_table_index: int) -> Any:
        cached = self._params_by_table.get(mcs_table_index)
        if cached is not None:
            return cached
        from link_adaptation.bler_curves import get_salad_sigmoid_params

        params = get_salad_sigmoid_params(
            category=self.category,
            table_index=int(mcs_table_index),
            cbs=self.cbs,
        )
        self._params_by_table[mcs_table_index] = params
        return params

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        from harness.mcs_tables import mcs_to_code_rate
        from link_adaptation.bler_curves import salad_bler_db

        params = self._params(mcs_table_index)
        mcs_index = np.asarray(params.mcs_index).astype(np.int64)
        # Restrict the LUT to schedulable MCS: reserved rows (MCS 28-31 in
        # TS 38.214 table 1) carry no code rate and must never be chosen
        # for a data transmission -- selecting one would zero the RUE
        # phi / good term. The SALAD sigmoid table fits a curve for some
        # reserved rows, so mask them out by their (zero) code rate.
        usable = np.asarray(
            [
                mcs_to_code_rate(int(m), mcs_table_index=int(mcs_table_index)) > 0.0
                for m in mcs_index
            ],
            dtype=np.bool_,
        )
        # BLER at this SINR for every MCS row (ascending MCS order).
        bler_all = np.asarray(
            salad_bler_db(float(sinr_db), params, mcs=None), dtype=np.float64
        ).reshape(-1)
        return _select_lut_mcs(mcs_index, bler_all, usable, self.bler_target)

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        from harness.mcs_tables import mcs_to_code_rate
        from link_adaptation.bler_curves import salad_bler_db

        params = self._params(mcs_table_index)
        layers = np.asarray(per_layer_sinr_db, dtype=np.float64).reshape(-1)
        # The transport block spans all layers; the weakest layer bounds
        # first-attempt decode, matching the harness decode-view physics.
        eff_sinr = float(np.min(layers)) if layers.size else float("nan")
        bler = float(np.asarray(salad_bler_db(eff_sinr, params, mcs=int(mcs))).reshape(-1)[0])
        decoded = bool(rng.random() >= bler)
        code_rate = float(mcs_to_code_rate(int(mcs), mcs_table_index=int(mcs_table_index)))
        return DecodeOutcome(bler=bler, decoded=decoded, code_rate=code_rate)


# ---------------------------------------------------------------------------
# Authority budget + action decoding (defaults; Sprint 7.3 head may override)
# ---------------------------------------------------------------------------


def authority_budget_db(z_t: float, *, max_db: float, falloff_p: float) -> float:
    """Monotone-nonincreasing authority budget ``b(z) = max_db*(1-z)^p``.

    ``z_t`` is clipped to ``[0, 1]`` first. At full trust (``z = 0``) the
    budget is ``max_db``; at full distrust (``z = 1``) it is ``0`` -- both
    over- and under-reporting authority vanish (manuscript Sec. III).
    """
    z = float(np.clip(z_t, 0.0, 1.0))
    return float(max_db) * float((1.0 - z) ** float(falloff_p))


def decode_action(
    raw_action: np.ndarray,
    *,
    z_t: float,
    nominal_rank: int,
    cfg: ActionConfig,
) -> ZTAction:
    """Decode a raw ``(4,)`` Box action into a :class:`ZTAction`.

    Layout (each component in ``[-1, 1]``)::

        raw_action[0] -> delta_ZT residual (scaled by the z_t budget)
        raw_action[1] -> rank cap (<=0: no cap; >0: cap below nominal)
        raw_action[2] -> probe guard (>0: on)
        raw_action[3] -> hold guard  (>0: on)

    The all-zeros action decodes to :meth:`ZTAction.nominal` exactly, so
    the LOLLA-style near-zero weight init yields the zero-intervention
    (``C(nominal) == 0``) policy -- the DEF-G2 paired-ablation invariant.
    """
    a = np.asarray(raw_action, dtype=np.float64).reshape(-1)
    if a.shape[0] != 4:
        raise EnvConfigError(f"raw_action must have 4 components; got shape {a.shape!r}")

    budget = authority_budget_db(z_t, max_db=cfg.delta_max_db, falloff_p=cfg.authority_falloff_p)
    delta_zt_db = float(np.clip(a[0], -1.0, 1.0)) * budget

    rank_signal = float(a[1])
    if rank_signal > 0.0:
        span = int(nominal_rank) - int(cfg.rank_cap_min)
        drop = round(min(1.0, rank_signal) * max(span, 0))
        rank_cap = max(int(cfg.rank_cap_min), int(nominal_rank) - drop)
    else:
        rank_cap = int(nominal_rank)

    return ZTAction(
        delta_zt_db=delta_zt_db,
        rank_cap=rank_cap,
        probe=bool(a[2] > 0.0),
        hold=bool(a[3] > 0.0),
    )


# ---------------------------------------------------------------------------
# Scenario replay (frozen columns + evidence + per-slot z_t)
# ---------------------------------------------------------------------------

#: Schema-1.4 columns the env consumes for replay / reward. Kept explicit
#: so a malformed scenario fails loudly at load rather than mid-rollout.
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "sinr_true_db",
    "sinr_reconstructed_db_attacked",
    "cqi_attacked",
    "ri_attacked",
    "harq_feedback",
    "bler_predicted",
    "mcs",
    "num_allocated_re",
    "olla_offset_db",
    "salad_sinr_estimate_db",
    "urllc_packet_present",
    "urllc_deadline_met",
    "decoded",
    "rank",
    "num_prb",
    "num_data_symbols",
    "code_rate",
    "is_dl_slot",
    "scheduled_rank",
    "precoder_mismatch_db",
    "per_layer_sinr_db_str",
    "n_useful_layers",
)


@dataclass(frozen=True)
class ScenarioReplay:
    """One frozen scenario prepared for RL replay.

    Attributes
    ----------
    scenario_id
        Stable identifier used to seed the per-episode decode RNG (so
        two runs of the same scenario are byte-identical).
    columns
        Schema-1.4 column arrays for the attacked leg (length
        ``n_slots``).
    evidence
        Oracle-mediated gNB evidence block from
        :func:`verifier.gnb_evidence.gnb_evidence_features`.
    features
        ``(n_slots, n_features)`` verifier feature matrix from
        :func:`verifier.features.build_verifier_features`.
    is_attacked
        ``(n_slots,)`` ground-truth authority-gating labels (for the
        false-reject indicator).
    n_slots
        Number of slots in the scenario.
    oracle_mediated
        Whether the evidence stream is oracle-mediated (always True in
        v1; propagated into eval JSON).
    """

    scenario_id: str
    columns: dict[str, np.ndarray]
    evidence: dict[str, Any]
    features: np.ndarray
    is_attacked: np.ndarray
    n_slots: int
    oracle_mediated: bool

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, np.ndarray],
        *,
        scenario_id: str,
        window: int,
        is_attacked: np.ndarray | None = None,
    ) -> ScenarioReplay:
        """Build a replay from a dict-of-columns (frozen shard or test).

        Reuses :func:`verifier.features.build_verifier_features` and
        :func:`verifier.gnb_evidence.gnb_evidence_features` rather than
        duplicating the feature/evidence contract ("do not create
        parallel infrastructure").
        """
        from verifier.features import build_verifier_features
        from verifier.gnb_evidence import gnb_evidence_features

        cols = {k: np.asarray(v) for k, v in columns.items()}
        missing = [c for c in _REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise EnvConfigError(
                f"scenario {scenario_id!r}: required columns {missing!r} missing; "
                f"present: {sorted(cols.keys())!r}"
            )
        n_slots = int(np.asarray(cols["sinr_true_db"]).shape[0])
        if n_slots < 1:
            raise EnvConfigError(f"scenario {scenario_id!r}: empty (n_slots={n_slots})")

        fv = build_verifier_features(cols, window=window)
        evidence = gnb_evidence_features(cols)

        if is_attacked is not None:
            labels = np.asarray(is_attacked, dtype=np.int64).reshape(-1)
            if labels.shape[0] != n_slots:
                raise EnvConfigError(
                    f"scenario {scenario_id!r}: is_attacked length {labels.shape[0]} "
                    f"!= n_slots {n_slots}"
                )
        else:
            labels = np.asarray(fv.labels, dtype=np.int64).reshape(-1)

        return cls(
            scenario_id=str(scenario_id),
            columns=cols,
            evidence=evidence,
            features=np.asarray(fv.matrix, dtype=np.float64),
            is_attacked=labels,
            n_slots=n_slots,
            oracle_mediated=bool(evidence.get("oracle_mediated", True)),
        )


# ---------------------------------------------------------------------------
# Observation assembly
# ---------------------------------------------------------------------------

#: Fixed non-rho observation block width (see :meth:`ZTLAEnv._observation`).
#: x_hat_t (3) + x_gNB_t (6) + z_t (1) + h_t (3) + o_t (2) + d_URLLC (1).
_BASE_OBS_WIDTH: int = 16


def _obs_width(obs_cfg: ObservationConfig) -> int:
    width = _BASE_OBS_WIDTH + 3 * int(obs_cfg.rho_window)
    if obs_cfg.include_running_bler:
        width += 1
    if obs_cfg.include_fch:
        width += len(FCH_FIELDS)
    return width


# ---------------------------------------------------------------------------
# The environment
# ---------------------------------------------------------------------------


class ZTLAEnv(gym.Env):
    """Offline-replay Gymnasium environment for PPO-ZT-LA (Sprint 7.2).

    Parameters
    ----------
    scenarios
        Ordered replay pool. Each :class:`ScenarioReplay` is one frozen
        scenario; the pool is cycled (or re-replayed) per
        :attr:`EpisodeConfig.cycle_scenarios`.
    reward
        The Sprint 7.1 :class:`ppo_zt_la.reward.ZTReward`. Its duals are
        updated by the Sprint 7.4 driver between rollouts, never by the
        env.
    trust_scorer
        Frozen-verifier :class:`TrustScorer`. Called once per scenario
        at reset to cache per-slot ``z_t``.
    theta_trust
        Frozen calibration threshold. A false reject is an *honest* slot
        with ``z_t >= theta_trust`` (manuscript Sec. VI). Consumed here
        only to compute the ``1{FalseReject_t}`` reward indicator.
    rue_params
        :class:`metrics.rue.RUEParams` for the carrier/numerology.
    cfg
        Resolved :class:`ZTLAEnvConfig`.
    decode_model
        :class:`DecodeModel` for the inner-loop LUT + decode physics.
        Defaults to :class:`SigmoidDecodeModel`.
    seed
        Base seed for the per-episode decode RNG (combined with the
        scenario id and episode index for a byte-stable stream).

    Notes
    -----
    Observation and action are flat :class:`gymnasium.spaces.Box`. The
    raw ``(4,)`` action is decoded into a :class:`ZTAction` by
    :func:`decode_action` using the current slot's ``z_t``; the all-zeros
    action is the zero-intervention (nominal) action, which replays the
    frozen host-controller decision byte-for-byte.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        scenarios: Sequence[ScenarioReplay],
        *,
        reward: ZTReward,
        trust_scorer: TrustScorer,
        theta_trust: float,
        rue_params: RUEParams,
        cfg: ZTLAEnvConfig | None = None,
        decode_model: DecodeModel | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if len(scenarios) == 0:
            raise EnvConfigError("ZTLAEnv requires at least one scenario")
        self._scenarios: tuple[ScenarioReplay, ...] = tuple(scenarios)
        # Sprint R1.1 fail-loud contract: when the f_ch observation block
        # is enabled, every replayed scenario must carry all six Block-10
        # columns (FCH_FIELDS). Validate at construction, never mid-rollout.
        obs_cfg = (cfg if cfg is not None else ZTLAEnvConfig()).observation
        if obs_cfg.include_fch:
            for replay in self._scenarios:
                missing = [name for name in FCH_FIELDS if name not in replay.columns]
                if missing:
                    raise EnvConfigError(
                        f"scenario {replay.scenario_id!r}: include_fch=True but f_ch "
                        f"columns {missing!r} are missing; regenerate the shard under "
                        "schema >= 1.5 or load it through load_trace_hdf5 (which "
                        "synthesizes sentinel columns for pre-1.5 shards)"
                    )
        self._reward = reward
        self._trust_scorer = trust_scorer
        self._theta_trust = float(theta_trust)
        self._rue_params = rue_params
        self._cfg = cfg if cfg is not None else ZTLAEnvConfig()
        self._decode_model: DecodeModel = (
            decode_model if decode_model is not None else SigmoidDecodeModel()
        )
        self._base_seed = int(seed)

        obs_dim = _obs_width(self._cfg.observation)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        # delta / rank / probe / hold, each decoded from [-1, 1].
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Mutable episode state (populated by reset()).
        self._episode_index: int = -1
        self._scenario_ptr: int = -1
        self._replay: ScenarioReplay | None = None
        self._z_scores: np.ndarray | None = None
        self._t: int = 0
        self._rng: np.random.Generator | None = None
        # Trailing rho window buffers (small fixed-length lists).
        self._rho_sched: list[float] = []
        self._rho_good: list[float] = []
        self._rho_waste: list[float] = []
        # Outcome dicts for the trailing reward window (V^{u,r}, BLERhat).
        self._trailing: list[dict[str, np.ndarray]] = []

    # -- provenance -------------------------------------------------------

    @property
    def config(self) -> ZTLAEnvConfig:
        """The resolved env config (for provenance emission)."""
        return self._cfg

    @property
    def oracle_mediated(self) -> bool:
        """Whether the current scenario's evidence is oracle-mediated.

        Propagated into every eval artifact per OFFLINE_DEFENSE.md
        Sec. 0.2 / Sec. 9.8. True in the v1 offline MVP.
        """
        return self._replay.oracle_mediated if self._replay is not None else True

    # -- gymnasium API ----------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Replay a scenario from the start.

        Selects the next (or same) scenario, caches the frozen verifier's
        per-slot ``z_t`` once, and re-pins the decode RNG so the paired-
        leg / byte-equality contract holds across runs.
        """
        super().reset(seed=seed)
        del options
        self._episode_index += 1

        if self._cfg.episode.cycle_scenarios:
            self._scenario_ptr = (self._scenario_ptr + 1) % len(self._scenarios)
        elif self._scenario_ptr < 0:
            self._scenario_ptr = 0
        replay = self._scenarios[self._scenario_ptr]
        self._replay = replay

        # Freeze the detector: score every slot once, cache, clip to [0, 1].
        z = np.asarray(self._trust_scorer.score(replay.features), dtype=np.float64).reshape(-1)
        if z.shape[0] != replay.n_slots:
            raise EnvConfigError(
                f"trust_scorer returned {z.shape[0]} scores for {replay.n_slots} slots"
            )
        self._z_scores = np.clip(z, 0.0, 1.0)

        # Deterministic per-episode decode RNG: base seed + scenario id +
        # episode index -> a stable 64-bit stream so byte-equality holds.
        self._rng = np.random.default_rng(self._episode_seed(replay.scenario_id))

        self._t = 0
        self._rho_sched = []
        self._rho_good = []
        self._rho_waste = []
        self._trailing = []

        obs = self._observation()
        info = {
            "scenario_id": replay.scenario_id,
            "oracle_mediated": replay.oracle_mediated,
            "n_slots": replay.n_slots,
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one slot under ``action`` and return the transition."""
        replay = self._replay
        if replay is None or self._z_scores is None or self._rng is None:
            raise EnvConfigError("step() called before reset()")

        t = self._t
        z_t = float(self._z_scores[t])
        nominal_rank = self._nominal_rank(t)
        zt_action = decode_action(action, z_t=z_t, nominal_rank=nominal_rank, cfg=self._cfg.action)

        slot_dict = self._resolve_slot(t=t, z_t=z_t, action=zt_action, nominal_rank=nominal_rank)

        # Update the trailing reward window (bounded to rho_window).
        self._trailing.append(slot_dict)
        w = int(self._cfg.observation.rho_window)
        if len(self._trailing) > w:
            self._trailing = self._trailing[-w:]

        false_reject = self._false_reject(t=t, z_t=z_t)
        breakdown = self._reward.per_slot(
            slot_window=slot_dict,
            trailing_window=self._concat_trailing(),
            action=zt_action,
            nominal_rank=nominal_rank,
            false_reject=false_reject,
        )

        # Update rho history from this slot's RUE terms.
        self._push_rho(breakdown)

        self._t += 1
        reached_shard_end = self._t >= replay.n_slots
        reached_horizon = self._t >= int(self._cfg.episode.max_slots)
        terminated = bool(reached_shard_end)
        truncated = bool(reached_horizon and not reached_shard_end)
        done = terminated or truncated

        if done:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._observation()

        info = self._step_info(
            t=t, z_t=z_t, action=zt_action, breakdown=breakdown, slot_dict=slot_dict
        )
        return obs, float(breakdown.total), terminated, truncated, info

    # -- slot resolution --------------------------------------------------

    def _resolve_slot(
        self, *, t: int, z_t: float, action: ZTAction, nominal_rank: int
    ) -> dict[str, np.ndarray]:
        """Build the one-slot outcome dict the reward consumes.

        Nominal action == passthrough: copy the frozen host-controller
        outcome byte-for-byte (the DEF-G2 invariant). Non-nominal action:
        re-derive the LUT-preserving MCS and recompute the decode.
        """
        assert self._replay is not None  # step() guards reset
        cols = self._replay.columns
        base = self._frozen_slot_dict(cols, t)

        if _is_nominal(action, nominal_rank):
            return base

        num_re = int(cols["num_allocated_re"][t])
        is_dl = bool(cols["is_dl_slot"][t])
        if num_re <= 0 or not is_dl:
            # Not scheduled this slot: outcome is the frozen (empty) slot.
            return base

        # Non-nominal: authority-bound the reported SINR, add the residual,
        # map through the inner-loop LUT (never a raw index), recompute
        # the decode at the FROZEN true per-layer SINR.
        gamma_rep = float(cols["sinr_reconstructed_db_attacked"][t])
        gamma_gnb = float(np.asarray(self._replay.evidence["gnb_inferred_sinr_db"])[t])
        b = authority_budget_db(
            z_t,
            max_db=self._cfg.action.report_authority_max_db,
            falloff_p=self._cfg.action.authority_falloff_p,
        )
        gamma_auth = gamma_gnb + float(np.clip(gamma_rep - gamma_gnb, -b, b))
        gamma_ctrl = gamma_auth + float(action.delta_zt_db)

        mcs_table_index = 1
        mcs = int(self._decode_model.mcs_from_sinr(gamma_ctrl, mcs_table_index=mcs_table_index))
        rank = int(min(int(cols["scheduled_rank"][t]), int(action.rank_cap)))
        per_layer = self._decode_view_per_layer(cols, t, rank)

        assert self._rng is not None  # step() guards reset
        outcome = self._decode_model.decode(
            mcs=mcs,
            per_layer_sinr_db=per_layer,
            rng=self._rng,
            mcs_table_index=mcs_table_index,
        )

        urllc_present = bool(cols["urllc_packet_present"][t])
        # First-attempt URLLC decode: the packet meets its deadline iff the
        # transport block decoded on this attempt.
        urllc_met = bool(outcome.decoded) if urllc_present else bool(cols["urllc_deadline_met"][t])

        return _one_slot_dict(
            mcs=mcs,
            rank=rank,
            decoded=outcome.decoded,
            code_rate=outcome.code_rate,
            num_prb=int(cols["num_prb"][t]),
            num_data_symbols=int(cols["num_data_symbols"][t]),
            is_dl_slot=is_dl,
            num_allocated_re=num_re,
            urllc_packet_present=urllc_present,
            urllc_deadline_met=urllc_met,
        )

    def _decode_view_per_layer(
        self, cols: Mapping[str, np.ndarray], t: int, rank: int
    ) -> np.ndarray:
        """True per-layer SINR (dB) for the decode, capped to ``rank`` layers.

        Uses the FROZEN ``per_layer_sinr_db_str`` (the channel-grounded
        decode-view vector), so counterfactual control never mutates
        ``x_t``. If a rank cap drops layers, the retained layers are the
        strongest ``rank`` (a cap concentrates power, matching the
        harness spatial model).
        """
        from verifier.gnb_evidence import parse_per_layer_sinr

        layers = parse_per_layer_sinr(cols["per_layer_sinr_db_str"][t])
        layers = np.asarray(layers, dtype=np.float64).reshape(-1)
        if layers.size == 0:
            return np.asarray([float(cols["sinr_true_db"][t])], dtype=np.float64)
        r = max(1, min(int(rank), int(layers.size)))
        # Strongest r layers (descending), matching a rank-cap that keeps
        # the best-conditioned eigenmodes.
        return np.sort(layers)[::-1][:r]

    @staticmethod
    def _frozen_slot_dict(cols: Mapping[str, np.ndarray], t: int) -> dict[str, np.ndarray]:
        """The frozen host-controller outcome for slot ``t`` (nominal path)."""
        return _one_slot_dict(
            mcs=int(cols["mcs"][t]),
            rank=int(cols["rank"][t]),
            decoded=bool(cols["decoded"][t]),
            code_rate=float(cols["code_rate"][t]),
            num_prb=int(cols["num_prb"][t]),
            num_data_symbols=int(cols["num_data_symbols"][t]),
            is_dl_slot=bool(cols["is_dl_slot"][t]),
            num_allocated_re=int(cols["num_allocated_re"][t]),
            urllc_packet_present=bool(cols["urllc_packet_present"][t]),
            urllc_deadline_met=bool(cols["urllc_deadline_met"][t]),
        )

    # -- observation ------------------------------------------------------

    def _observation(self) -> np.ndarray:
        """Assemble ``O_t`` for the current slot ``self._t``.

        Ordering (all float32):
            x_hat_t  : reported SINR, CQI, RI                       (3)
            x_gNB_t  : gNB SINR, scheduled rank, useful layers,
                       precoder mismatch, per-layer mean, min       (6)
            z_t      : trust score                                  (1)
            h_t      : harq feedback, predicted BLER, rolling BLER  (3)
            o_t      : OLLA offset, SALAD SINR estimate             (2)
            d_URLLC  : URLLC packet present                         (1)
            rho win  : (RUEsched, RUEgood, RUEwaste) x w            (3w)
            [running BLER scalar]                          (optional 1)
            [f_ch block, FCH_FIELDS declaration order]     (optional 6)

        The optional blocks append strictly in the order listed, so the
        ``include_fch=False`` path is bit-identical to the Run-4 layout
        and the f_ch block, when enabled, always occupies the final six
        entries (Sprint R1.1).
        """
        replay = self._replay
        z_scores = self._z_scores
        if replay is None or z_scores is None:
            raise EnvConfigError("_observation() called before reset()")
        t = self._t
        cols = replay.columns
        ev = replay.evidence

        x_hat = [
            float(cols["sinr_reconstructed_db_attacked"][t]),
            float(cols["cqi_attacked"][t]),
            float(cols["ri_attacked"][t]),
        ]
        x_gnb = [
            float(np.asarray(ev["gnb_inferred_sinr_db"])[t]),
            float(np.asarray(ev["scheduled_rank"])[t]),
            float(np.asarray(ev["n_useful_layers"])[t]),
            float(np.asarray(ev["precoder_mismatch_db"])[t]),
            float(np.asarray(ev["per_layer_sinr_mean_db"])[t]),
            float(np.asarray(ev["per_layer_sinr_min_db"])[t]),
        ]
        z = [float(z_scores[t])]
        h_t = [
            float(cols["harq_feedback"][t]),
            float(cols["bler_predicted"][t]),
            self._rolling_bler(),
        ]
        o_t = [
            float(cols["olla_offset_db"][t]),
            float(cols["salad_sinr_estimate_db"][t]),
        ]
        d_urllc = [float(bool(cols["urllc_packet_present"][t]))]

        rho = self._rho_block()

        parts = x_hat + x_gnb + z + h_t + o_t + d_urllc + rho
        if self._cfg.observation.include_running_bler:
            parts.append(self._running_bler())
        if self._cfg.observation.include_fch:
            # Block 10 channel-geometry evidence (Sprint R1.1): the six
            # per-slot scalars stamped by the R0.3 runner, appended in
            # FCH_FIELDS declaration order as the terminal obs block.
            parts.extend(float(cols[name][t]) for name in FCH_FIELDS)

        return np.asarray(parts, dtype=np.float32)

    def _rho_block(self) -> list[float]:
        """Flattened trailing ``(RUEsched, RUEgood, RUEwaste)`` window.

        Zero-padded on the left at episode start so the block is always
        ``3 * rho_window`` wide (a fixed observation shape).
        """
        w = int(self._cfg.observation.rho_window)
        sched = self._pad_left(self._rho_sched, w)
        good = self._pad_left(self._rho_good, w)
        waste = self._pad_left(self._rho_waste, w)
        block: list[float] = []
        for i in range(w):
            block.extend((sched[i], good[i], waste[i]))
        return block

    @staticmethod
    def _pad_left(values: Sequence[float], width: int) -> list[float]:
        vals = list(values)[-width:]
        if len(vals) < width:
            vals = [0.0] * (width - len(vals)) + vals
        return vals

    def _rolling_bler(self) -> float:
        """Rolling BLER over the current trailing reward window (h_t feature)."""
        if not self._trailing:
            return 0.0
        from metrics.bler_outage import empirical_bler

        return float(empirical_bler(self._concat_trailing()))

    def _running_bler(self) -> float:
        """LOLLA-style running-BLER scalar over ``running_bler_window`` slots.

        Uses the same trailing outcome buffer; since the buffer is bounded
        to ``rho_window``, this equals the rolling-window BLER when
        ``running_bler_window >= rho_window`` (the default). The knob is
        retained so a future wider buffer can widen it without a code
        change.
        """
        return self._rolling_bler()

    # -- rho / trailing bookkeeping --------------------------------------

    def _push_rho(self, breakdown: ZTRewardBreakdown) -> None:
        w = int(self._cfg.observation.rho_window)
        self._rho_sched.append(float(breakdown.rue_sched))
        self._rho_good.append(float(breakdown.rue_good))
        self._rho_waste.append(float(breakdown.rue_waste))
        if len(self._rho_sched) > w:
            self._rho_sched = self._rho_sched[-w:]
            self._rho_good = self._rho_good[-w:]
            self._rho_waste = self._rho_waste[-w:]

    def _concat_trailing(self) -> dict[str, np.ndarray]:
        """Stack the trailing one-slot dicts into a window dict."""
        if not self._trailing:
            raise EnvConfigError("empty trailing window")
        keys = self._trailing[0].keys()
        return {
            k: np.concatenate([np.asarray(d[k]).reshape(-1) for d in self._trailing]) for k in keys
        }

    # -- helpers ----------------------------------------------------------

    def _nominal_rank(self, t: int) -> int:
        """Host-controller scheduled rank at slot ``t`` (the ``r_nom``)."""
        replay = self._replay
        if replay is None:
            return 1
        idx = min(int(t), replay.n_slots - 1)
        return int(replay.columns["scheduled_rank"][idx])

    def _false_reject(self, *, t: int, z_t: float) -> bool:
        """``1{FalseReject_t}``: honest slot flagged untrusted.

        A false reject is an *honest* slot (``is_attacked == 0``) whose
        frozen trust score ``z_t >= theta_trust`` (manuscript Sec. VI).
        """
        replay = self._replay
        if replay is None:
            return False
        honest = int(replay.is_attacked[t]) == 0
        return bool(honest and (z_t >= self._theta_trust))

    def _episode_seed(self, scenario_id: str) -> int:
        """Byte-stable 63-bit seed from base seed + scenario id + episode."""
        h = hashlib.sha256(
            f"{self._base_seed}:{scenario_id}:{self._episode_index}".encode()
        ).digest()
        return int.from_bytes(h[:8], "big") & 0x7FFFFFFFFFFFFFFF

    def _step_info(
        self,
        *,
        t: int,
        z_t: float,
        action: ZTAction,
        breakdown: ZTRewardBreakdown,
        slot_dict: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "t": int(t),
            "z_t": float(z_t),
            "theta_trust": float(self._theta_trust),
            "delta_zt_db": float(action.delta_zt_db),
            "rank_cap": int(action.rank_cap),
            "probe": bool(action.probe),
            "hold": bool(action.hold),
            "nominal": _is_nominal(action, self._nominal_rank(t)),
            "false_reject": bool(breakdown.false_reject),
            "rue_good": float(breakdown.rue_good),
            "rue_waste": float(breakdown.rue_waste),
            "bler_hat": float(breakdown.bler_hat),
            "oracle_mediated": self.oracle_mediated,
            "reward_breakdown": asdict(breakdown),
        }
        # Sprint 8.1 (Phase-8 defended eval): expose the *resolved* per-slot
        # outcome so the resilient-LA driver can reconstruct a defended-leg
        # column trace (decoded / URLLC / MCS / rank ...) from the SAME
        # frozen-replay decode the env already performed -- no parallel decode
        # infrastructure (OFFLINE_DEFENSE.md Sec. 1). This is a pure additive
        # key: the observation, reward, action, and done flags are unchanged,
        # and the training artifact never serializes info, so byte-equality of
        # every Phase-7 checkpoint/provenance is preserved. Scalars only (the
        # length-1 arrays of ``_one_slot_dict`` are collapsed) to keep the
        # dict cheap on the PPO rollout hot path.
        if slot_dict is not None:
            info["slot_outcome"] = _scalar_slot_outcome(slot_dict)
        return info


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _is_nominal(action: ZTAction, nominal_rank: int) -> bool:
    """True iff ``action`` is the zero-intervention (nominal) action."""
    return bool(
        float(action.delta_zt_db) == 0.0
        and int(action.rank_cap) >= int(nominal_rank)
        and not action.probe
        and not action.hold
    )


#: The keys :func:`_one_slot_dict` packs, in a fixed order. Exposed so the
#: Phase-8 resilient-LA driver and its tests bind to the exact defended-column
#: contract without re-listing the schema (single source of truth).
_SLOT_OUTCOME_KEYS: tuple[str, ...] = (
    "mcs",
    "rank",
    "decoded",
    "code_rate",
    "num_prb",
    "num_data_symbols",
    "is_dl_slot",
    "num_allocated_re",
    "urllc_packet_present",
    "urllc_deadline_met",
)


def _scalar_slot_outcome(slot_dict: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Collapse a :func:`_one_slot_dict` (length-1 arrays) to plain scalars.

    Bool columns become Python ``bool``; ``code_rate`` becomes ``float``;
    the rest become ``int``. Used only for the additive ``info["slot_outcome"]``
    key (Sprint 8.1); the reward path keeps consuming the array form.
    """
    out: dict[str, Any] = {}
    for key in _SLOT_OUTCOME_KEYS:
        value = np.asarray(slot_dict[key]).reshape(-1)[0]
        if key in ("decoded", "is_dl_slot", "urllc_packet_present", "urllc_deadline_met"):
            out[key] = bool(value)
        elif key == "code_rate":
            out[key] = float(value)
        else:
            out[key] = int(value)
    return out


def _one_slot_dict(
    *,
    mcs: int,
    rank: int,
    decoded: bool,
    code_rate: float,
    num_prb: int,
    num_data_symbols: int,
    is_dl_slot: bool,
    num_allocated_re: int,
    urllc_packet_present: bool,
    urllc_deadline_met: bool,
) -> dict[str, np.ndarray]:
    """Pack one slot's outcome into the column dict the reward consumes.

    Carries exactly the keys the reward's metric functions read
    (``metrics.rue`` / ``metrics.bler_outage`` / ``metrics.stability`` /
    ``metrics.deadline``), each a length-1 array so the dict is a valid
    one-slot window.
    """
    return {
        "mcs": np.asarray([int(mcs)], dtype=np.int64),
        "rank": np.asarray([int(rank)], dtype=np.int64),
        "decoded": np.asarray([bool(decoded)], dtype=np.bool_),
        "code_rate": np.asarray([float(code_rate)], dtype=np.float64),
        "num_prb": np.asarray([int(num_prb)], dtype=np.int64),
        "num_data_symbols": np.asarray([int(num_data_symbols)], dtype=np.int64),
        "is_dl_slot": np.asarray([bool(is_dl_slot)], dtype=np.bool_),
        "num_allocated_re": np.asarray([int(num_allocated_re)], dtype=np.int64),
        "urllc_packet_present": np.asarray([bool(urllc_packet_present)], dtype=np.bool_),
        "urllc_deadline_met": np.asarray([bool(urllc_deadline_met)], dtype=np.bool_),
    }
