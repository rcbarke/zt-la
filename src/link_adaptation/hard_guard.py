"""Hard-guard quarantine baseline (Phase 7 Sprint 7.5).

:class:`HardGuardLinkAdapter` is the threshold-quarantine floor of the
Phase-8 defense ablation ladder (manuscript Sec. VI; ladder rung
``hard_guard`` in ``configs/ppo/ppo_zt_la.yaml``): on ``z_t >=
theta_trust`` it clamps the emitted decision to the most conservative
MCS/rank; below the threshold it is a byte-identical passthrough around
the wrapped host controller (OLLA / vanilla SALAD / SALAD-with-CQI).
It is a *baseline, not the desired behavior* -- immediate hard
quarantine is exactly the self-inflicted-DoS failure mode the
PPO-ZT-LA reward's false-reject penalty prices (OFFLINE_DEFENSE.md
Sprint 7.5; manuscript Sec. III).

Protocol conformance
--------------------
The adapter implements the :class:`link_adaptation.LinkAdapter`
``select_mcs`` Protocol, so the Phase-8 eval dispatch (and, with
reconfigured evidence, an online Foresight run) swaps it in wherever a
host controller fits, with no runner changes. The Protocol carries the
MCS decision only; the rank clamp is exposed through
:meth:`HardGuardLinkAdapter.guard_rank` (and the pure
:func:`guarded_rank`) for the Phase-8 replay dispatch, which resolves
rank before MCS exactly as the four-stage scheduler does.

Trust supply
------------
The frozen Phase-5/6 verifier's per-slot trust score ``z_t`` enters as
a *bound per-scenario sequence* (one score per ``select_mcs`` call),
precomputed by the caller from the scenario's verifier feature matrix
-- the same freeze-then-cache discipline as
:meth:`ppo_zt_la.env.ZTLAEnv.reset`. Scores are clipped to ``[0, 1]``
on bind (the env's trust-score contract). The adapter never imports
torch: the frozen detector runs upstream.

Host-state coupling (documented baseline artifact)
--------------------------------------------------
The host controller's ``select_mcs`` is invoked on *every* slot with
the caller's exact arguments, so its internal state (OLLA offset,
SALAD student estimator) keeps consuming the live HARQ stream during
quarantine. While the guard is active, that HARQ stream reflects
transmissions at the clamped conservative MCS rather than the host's
own choice, so the host's state can drift relative to an unguarded
run. This is an inherent property of hard quarantine over a stateful
host loop and part of why the rung is a floor, not a defense claim.

Statefulness follows the Sprint 2 adapter convention: one
``HardGuardLinkAdapter`` (and one host) per (scenario, leg);
:meth:`rebind` resets the guard's slot pointer and decision log for a
new scenario but never touches the host's state.

Import discipline: numpy-only at module load (torch appears solely in
``TYPE_CHECKING`` annotations), matching ``link_adaptation/__init__``.

References
----------
* Closing the Loop Sec. III (Fig. 3) / Sec. VI -- quarantine baseline.
* OFFLINE_DEFENSE.md Sprint 7.5 / Sprint 8.1 / DEF-G3.
* configs/ppo/ppo_zt_la.yaml ``ladder.hard_guard``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

    from link_adaptation import LinkAdapter

__all__ = [
    "GuardDecision",
    "HardGuardError",
    "HardGuardLinkAdapter",
    "guarded_rank",
    "hard_guard_active",
]


class HardGuardError(ValueError):
    """Raised on invalid guard configuration or a slot-supply overrun.

    Fail-loud contract: consuming more slots than the bound trust
    sequence covers, or constructing the guard over malformed scores,
    must stop the caller immediately rather than silently reuse or
    fabricate a trust score.
    """


def hard_guard_active(z_t: float, theta_trust: float) -> bool:
    """True iff the quarantine fires: ``clip(z_t, 0, 1) >= theta_trust``.

    ``z_t`` is clipped to ``[0, 1]`` first (the env's trust-score
    contract), so an out-of-range score cannot silently disarm or
    force the guard. Higher ``z_t`` means lower trust (manuscript
    Sec. III); the boundary ``z_t == theta_trust`` is guarded, matching
    the manuscript Sec. VI false-reject definition (``z_t >=
    theta_trust`` on an honest slot IS a reject).
    """
    z = float(np.clip(float(z_t), 0.0, 1.0))
    return z >= float(theta_trust)


def guarded_rank(
    nominal_rank: int,
    z_t: float,
    *,
    theta_trust: float,
    conservative_rank: int = 1,
) -> int:
    """Rank clamp companion to the MCS guard (pure function).

    Returns ``min(nominal_rank, conservative_rank)`` while the guard is
    active and ``nominal_rank`` otherwise. Exposed separately because
    the ``LinkAdapter`` Protocol carries the MCS decision only; the
    Phase-8 replay dispatch resolves rank before MCS, mirroring the
    four-stage scheduler ordering.
    """
    nominal = int(nominal_rank)
    if nominal < 1:
        raise HardGuardError(f"nominal_rank must be >= 1; got {nominal}")
    if hard_guard_active(z_t, theta_trust):
        return min(nominal, int(conservative_rank))
    return nominal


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


@dataclass(frozen=True)
class GuardDecision:
    """One slot's guard outcome (Phase-8 trace-recording surface).

    Attributes
    ----------
    t
        Slot index within the bound trust sequence.
    z_t
        Clipped trust score consumed for this slot.
    guarded
        Whether the quarantine fired (``z_t >= theta_trust``).
    host_mcs
        The host controller's decision (always computed; the host's
        state evolves every slot regardless of the guard).
    emitted_mcs
        The decision the guard emitted: ``host_mcs`` on passthrough,
        the conservative MCS while guarded.
    """

    t: int
    z_t: float
    guarded: bool
    host_mcs: int
    emitted_mcs: int


class HardGuardLinkAdapter:
    """``theta_trust`` hard-quarantine wrapper around a host ``LinkAdapter``.

    Parameters
    ----------
    host
        The wrapped host controller (OLLA / vanilla SALAD /
        SALAD-with-CQI adapter, or any
        :class:`link_adaptation.LinkAdapter`). Its ``select_mcs`` is
        invoked on every slot with the caller's exact arguments (see
        the module docstring's host-state note).
    trust_scores
        Per-slot frozen-verifier trust scores ``z_t``, one per
        ``select_mcs`` call, clipped to ``[0, 1]`` on bind. Must be a
        non-empty 1-D finite sequence.
    theta_trust
        Frozen Sprint-5.4 calibration threshold. A slot with
        ``z_t >= theta_trust`` is quarantined.
    conservative_mcs
        The clamp target while guarded. Default ``0`` -- the lowest
        TS 38.214 data MCS index (the most conservative schedulable
        operating point).
    conservative_rank
        The rank clamp target while guarded (see :meth:`guard_rank`).
        Default ``1``.
    """

    def __init__(
        self,
        host: LinkAdapter,
        *,
        trust_scores: np.ndarray | list[float] | tuple[float, ...],
        theta_trust: float,
        conservative_mcs: int = 0,
        conservative_rank: int = 1,
    ) -> None:
        if not hasattr(host, "select_mcs"):
            raise HardGuardError(
                f"host must implement the LinkAdapter select_mcs Protocol; got {type(host)!r}"
            )
        theta = float(theta_trust)
        if not np.isfinite(theta):
            raise HardGuardError(f"theta_trust must be finite; got {theta_trust}")
        if int(conservative_mcs) < 0:
            raise HardGuardError(f"conservative_mcs must be >= 0; got {conservative_mcs}")
        if int(conservative_rank) < 1:
            raise HardGuardError(f"conservative_rank must be >= 1; got {conservative_rank}")

        self._host = host
        self._theta = theta
        self._conservative_mcs = int(conservative_mcs)
        self._conservative_rank = int(conservative_rank)
        self._z: np.ndarray = self._validate_scores(trust_scores)
        self._t: int = 0
        self._decisions: list[GuardDecision] = []

    # -- trust binding ------------------------------------------------------

    @staticmethod
    def _validate_scores(
        trust_scores: np.ndarray | list[float] | tuple[float, ...],
    ) -> np.ndarray:
        z = np.asarray(trust_scores, dtype=np.float64).reshape(-1)
        if z.size == 0:
            raise HardGuardError("trust_scores must be non-empty")
        if not np.isfinite(z).all():
            raise HardGuardError("trust_scores must be finite")
        return np.clip(z, 0.0, 1.0)

    def rebind(self, trust_scores: np.ndarray | list[float] | tuple[float, ...]) -> None:
        """Bind a new per-scenario trust sequence.

        Resets the slot pointer and the decision log. The host
        controller's internal state is deliberately NOT touched: per
        the Sprint 2 statefulness convention, the caller constructs one
        (host, guard) pair per (scenario, leg).
        """
        self._z = self._validate_scores(trust_scores)
        self._t = 0
        self._decisions = []

    # -- read-only state surface (trace recorder / tests) --------------------

    @property
    def theta_trust(self) -> float:
        """The frozen quarantine threshold."""
        return self._theta

    @property
    def conservative_mcs(self) -> int:
        """The MCS clamp target while guarded."""
        return self._conservative_mcs

    @property
    def conservative_rank(self) -> int:
        """The rank clamp target while guarded."""
        return self._conservative_rank

    @property
    def slot(self) -> int:
        """Index of the next slot ``select_mcs`` will consume."""
        return self._t

    @property
    def n_slots(self) -> int:
        """Length of the bound trust sequence."""
        return int(self._z.shape[0])

    @property
    def decisions(self) -> tuple[GuardDecision, ...]:
        """Per-slot guard outcomes recorded since the last (re)bind."""
        return tuple(self._decisions)

    # -- rank companion -------------------------------------------------------

    def guard_rank(self, nominal_rank: int, *, t: int) -> int:
        """Rank clamp for slot ``t`` (explicit index; no hidden pointer).

        The ``LinkAdapter`` Protocol returns MCS only, and the
        four-stage scheduler resolves rank *before* MCS, so the Phase-8
        dispatch asks for the rank clamp explicitly ahead of the
        ``select_mcs`` call for the same slot.
        """
        idx = int(t)
        if not (0 <= idx < self.n_slots):
            raise HardGuardError(f"slot {idx} outside the bound trust sequence [0, {self.n_slots})")
        return guarded_rank(
            nominal_rank,
            float(self._z[idx]),
            theta_trust=self._theta,
            conservative_rank=self._conservative_rank,
        )

    # -- LinkAdapter Protocol --------------------------------------------------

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
        """Guarded MCS selection for the next slot in the bound sequence.

        The host is queried first, on every slot, with the caller's
        exact arguments (its state must keep consuming the live HARQ
        stream). Below threshold the host's output object is returned
        *unmodified* -- byte-identical passthrough, the guard analog of
        the DEF-G2 nominal invariant. At or above threshold the
        conservative MCS is emitted as a ``numpy.int32`` (``.item()``-
        compatible with the runner's unwrap).
        """
        t = self._t
        if t >= self.n_slots:
            raise HardGuardError(
                f"trust sequence exhausted at slot {t} (bound length {self.n_slots}); "
                "rebind() a new per-scenario sequence"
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

        z_t = float(self._z[t])
        guarded = hard_guard_active(z_t, self._theta)
        emitted_mcs = self._conservative_mcs if guarded else host_mcs

        self._decisions.append(
            GuardDecision(
                t=t,
                z_t=z_t,
                guarded=guarded,
                host_mcs=host_mcs,
                emitted_mcs=emitted_mcs,
            )
        )
        self._t = t + 1

        if guarded:
            return np.int32(self._conservative_mcs)
        return host_out
