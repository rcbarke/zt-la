"""Outer-Loop Link Adaptation adapter (Phase 2 Sprint 2).

This module exposes :class:`OLLALinkAdapter`, a thin facade over
:class:`sionna.sys.OuterLoopLinkAdaptation` that conforms to the
:class:`link_adaptation.LinkAdapter` protocol.

What OLLA does
--------------
OLLA closes the link-adaptation loop by maintaining an additive SINR
offset ``Delta_t`` that is updated from HARQ feedback (paper Eq. 2)::

    Delta_{t+1} = Delta_t - Delta_down   on ACK
    Delta_{t+1} = Delta_t + Delta_up     on NACK

In steady state the BLER converges to the target ``tau`` when the
ratio :cite:p:`Sampath97`::

    Delta_up / Delta_down = (1 - tau) / tau

Sionna SYS computes ``Delta_down`` automatically from
``Delta_up`` and ``bler_target`` so the two never drift out of sync.
The Sprint 2 acceptance test asserts this exact ratio numerically.

Why a facade
------------
Identical reasons as ``ILLALinkAdapter``: dB <-> linear at the public
boundary, scalar -> tensor expansion, ``None``-SINR support
(reuse last value via Sionna's ``sinr_eff <= 0`` sentinel), and
HARQ-int passthrough.

References
----------
* :class:`sionna.sys.OuterLoopLinkAdaptation` -- ``sionna/sys/
  link_adaptation.py``.
* :cite:`Pedersen05` -- the original ACK/NACK-driven offset rule.
* :cite:`Sampath97` -- the (1-tau)/tau ratio derivation.
* Paper Eq. (2): the per-slot offset update.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch
    from sionna.sys import OuterLoopLinkAdaptation, PHYAbstraction

__all__ = ["OLLALinkAdapter"]


class OLLALinkAdapter:
    """Thin facade around ``sionna.sys.OuterLoopLinkAdaptation``.

    Parameters
    ----------
    phy_abstraction
        Optional pre-built :class:`sionna.sys.PHYAbstraction`. If
        ``None``, a default one is built via
        :func:`link_adaptation.bler_curves.make_phy_abstraction`.
    num_ut
        Number of user terminals tracked by this OLLA instance.
        Closing the Loop's Phase 2 single-UE config sets this to 1
        per Ryan's note in Sec. V about RFSim transport limits;
        Sprint 5+ widens it for paired-UE channel reuse studies.
    bler_target
        BLER target ``tau``. Default ``0.1``.
    delta_up
        SINR-offset increment in dB applied on each NACK. Default
        ``1.0`` matches Sionna SYS and Pedersen 2005. The companion
        ``delta_down`` is derived automatically from this and
        ``bler_target`` -- you cannot set it independently.
    sinr_eff_init, sinr_eff_init_fill, offset_min, offset_max,
    precision, device
        Forwarded to the Sionna constructor verbatim.

    Notes
    -----
    The Sionna OLLA is stateful across calls (the offset persists),
    so a single ``OLLALinkAdapter`` instance is per-(cell, UE-cohort)
    and not safe to share across paired-experiment runs. Sprint 5's
    paired runner constructs one adapter per leg (honest, attacked).
    """

    def __init__(
        self,
        phy_abstraction: PHYAbstraction | None = None,
        *,
        num_ut: int = 1,
        bler_target: float = 0.1,
        delta_up: float = 1.0,
        sinr_eff_init: float = 1.0,
        sinr_eff_init_fill: float = 1.0,
        offset_min: float = -20.0,
        offset_max: float = 20.0,
        precision: str | None = None,
        device: str | None = None,
    ) -> None:
        # Deferred imports -- see module docstring rationale.
        from sionna.sys import OuterLoopLinkAdaptation

        if phy_abstraction is None:
            from link_adaptation.bler_curves import make_phy_abstraction

            phy_abstraction = make_phy_abstraction(
                precision=precision or "single",
                device=device,
            )

        self._phy_abstraction = phy_abstraction
        self._num_ut = int(num_ut)
        self._bler_target = float(bler_target)
        self._delta_up = float(delta_up)

        self._olla: OuterLoopLinkAdaptation = OuterLoopLinkAdaptation(
            phy_abstraction,
            num_ut=self._num_ut,
            bler_target=self._bler_target,
            delta_up=self._delta_up,
            sinr_eff_init=sinr_eff_init,
            sinr_eff_init_fill=sinr_eff_init_fill,
            offset_min=offset_min,
            offset_max=offset_max,
            precision=precision,
            device=device,
        )

    # ------------------------------------------------------------------
    # Read-only state surface (used by the trace recorder)
    # ------------------------------------------------------------------

    @property
    def bler_target(self) -> float:
        """Long-term BLER target ``tau``."""
        return self._bler_target

    @property
    def delta_up(self) -> float:
        """Increment applied to the offset on NACK (dB)."""
        return self._olla.delta_up

    @property
    def delta_down(self) -> float:
        """Decrement applied to the offset on ACK (dB).

        Read-only by design: Sionna derives it as
        ``delta_up * tau / (1 - tau)`` so the (1-tau)/tau ratio
        invariant cannot be violated by setting it directly.
        """
        return self._olla.delta_down

    @property
    def offset(self) -> torch.Tensor:
        """Current SINR offset ``Delta_t`` per UE (dB).

        Surfaced verbatim from Sionna so the harness's trace recorder
        can pin it per-slot without going through a tensor copy.
        """
        return self._olla.offset

    @property
    def sinr_eff_db_last(self) -> torch.Tensor:
        """Last reported effective SINR per UE (dB).

        This is the harness-side ``hat{x}_t`` after attack injection,
        as Sionna stored it for the most recent ``select_mcs`` call.
        """
        return self._olla.sinr_eff_db_last

    @property
    def num_ut(self) -> int:
        """Number of UEs configured at construction."""
        return self._num_ut

    @property
    def phy_abstraction(self) -> PHYAbstraction:
        """The underlying PHYAbstraction (read-only)."""
        return self._phy_abstraction

    def reset(self, *, sinr_eff_init: float = 1.0, sinr_eff_init_fill: float = 0.1) -> None:
        """Re-initialize OLLA state.

        Used by paired-experiment runs to ensure the second leg
        starts from the same offset trajectory as the first. Forwards
        directly to ``OuterLoopLinkAdaptation.reset``.
        """
        self._olla.reset(sinr_eff_init=sinr_eff_init, sinr_eff_init_fill=sinr_eff_init_fill)

    # ------------------------------------------------------------------
    # LinkAdapter protocol
    # ------------------------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor:
        """Select an MCS index given the latest report and HARQ.

        Sionna's underlying OLLA expects ``sinr_eff <= 0`` to mean
        "missing, reuse last value". Our public API uses ``None``
        for the same intent because dB scale cannot represent
        "non-positive linear" cleanly. The conversion is::

            sinr_eff_db_reported = None  ->  sinr_eff_lin = 0.0
            sinr_eff_db_reported = x_db  ->  sinr_eff_lin = 10**(x_db/10)

        which matches Sionna's sentinel convention exactly.

        ``rank`` is accepted for protocol uniformity (Sprint 3
        multi-rank plumbing). The Sionna SYS OLLA we wrap already
        supports ``num_ut > 1`` target shapes, but per-UE rank does
        not feed its offset update; the runner records the value in
        the trace so downstream metrics can stratify by rank.
        """
        # Local imports keep module load cheap on hosts without torch.
        from sionna.phy.utils import db_to_lin

        # rank is consumed for protocol uniformity (Sprint 3); the
        # underlying Sionna OLLA derives its scheduling shape from
        # num_ut at construction time, so we explicitly drop the
        # value here rather than silently letting it shadow.
        del rank

        # HARQ + scheduling tensors first so we can shape SINR to match.
        target_shape = self._target_shape()
        num_re = self._coerce_num_allocated_re(num_allocated_re, target_shape)
        harq_t = self._coerce_harq(harq_feedback, target_shape)
        sinr_lin = self._coerce_sinr_to_linear(
            sinr_eff_db_reported, target_shape, db_to_lin_fn=db_to_lin
        )

        # Sionna OLLA mutates internal offset state and returns
        # a tensor of the same shape as num_re.
        return self._olla(
            num_allocated_re=num_re,
            harq_feedback=harq_t,
            sinr_eff=sinr_lin,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
        )

    # ------------------------------------------------------------------
    # Internal coercion helpers
    # ------------------------------------------------------------------

    def _target_shape(self) -> tuple[int, ...]:
        """Shape that ``num_allocated_re``/``harq_feedback`` must take.

        Sionna OLLA stores its offset with shape
        ``[*batch_size, num_ut]``. We constructed it with
        ``batch_size=None``, so the trailing axis is ``num_ut``.
        """
        return (self._num_ut,)

    @staticmethod
    def _coerce_num_allocated_re(
        num_allocated_re: int | torch.Tensor,
        target_shape: tuple[int, ...],
    ) -> torch.Tensor:
        import torch

        if isinstance(num_allocated_re, torch.Tensor):
            return num_allocated_re.to(dtype=torch.int32)
        return torch.full(target_shape, int(num_allocated_re), dtype=torch.int32)

    @staticmethod
    def _coerce_harq(
        harq_feedback: int | torch.Tensor,
        target_shape: tuple[int, ...],
    ) -> torch.Tensor:
        import torch

        if isinstance(harq_feedback, torch.Tensor):
            return harq_feedback.to(dtype=torch.int32)
        return torch.full(target_shape, int(harq_feedback), dtype=torch.int32)

    @staticmethod
    def _coerce_sinr_to_linear(
        sinr_eff_db_reported: float | torch.Tensor | None,
        target_shape: tuple[int, ...],
        *,
        db_to_lin_fn: Any,
    ) -> torch.Tensor:
        """Convert dB or ``None`` to Sionna's linear-scale sentinel.

        ``None`` -> linear ``0.0`` (Sionna's "missing" sentinel).
        Scalar dB -> tile to ``target_shape``.
        Tensor dB -> ``db_to_lin`` element-wise.
        """
        import torch

        if sinr_eff_db_reported is None:
            return torch.zeros(target_shape, dtype=torch.float32)
        if isinstance(sinr_eff_db_reported, torch.Tensor):
            return db_to_lin_fn(sinr_eff_db_reported)
        # Scalar dB: tile to per-UE shape so Sionna can broadcast.
        scalar_db = torch.full(target_shape, float(sinr_eff_db_reported), dtype=torch.float32)
        return db_to_lin_fn(scalar_db)
