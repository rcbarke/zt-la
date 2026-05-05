"""Inner-Loop Link Adaptation adapter (Phase 2 Sprint 2).

This module exposes :class:`ILLALinkAdapter`, a thin facade over
:class:`sionna.sys.InnerLoopLinkAdaptation` that conforms to the
:class:`link_adaptation.LinkAdapter` protocol.

Why a facade and not just re-export?
------------------------------------
Sionna SYS's ILLA accepts ``sinr_eff`` in **linear** scale, treats
non-positive values as the "user not scheduled / SINR missing"
sentinel, and uses its own keyword ordering. The Sprint 5 harness
will iterate over a list of heterogeneous controllers (ILLA, OLLA,
SALAD, hard-guard wrappers) using a single common method, and the
paper's notation for the reported feedback is in dB. The facade
performs:

1. dB -> linear conversion at the public boundary.
2. Scalar -> tensor expansion so single-UE call sites stay clean.
3. ``None`` SINR rejection -- ILLA has no internal state to reuse;
   asking it to "re-use the last value" would silently fall back
   to a fill MCS and mislead the harness.
4. HARQ acceptance for API uniformity, with a documented no-op
   semantic (ILLA is open-loop with respect to HARQ; only OLLA
   and SALAD close the loop).

The Sionna instance and PHYAbstraction are owned by the adapter so
the harness does not need to interleave their lifetimes with the
controller. A single :class:`ILLALinkAdapter` instance is the right
granularity for a single-UE config; multi-UE support is a Sprint 5+
concern that will widen the inner ``num_ut`` axis.

References
----------
* :class:`sionna.sys.InnerLoopLinkAdaptation` -- ``sionna/sys/
  link_adaptation.py``.
* Paper Sec. II, Eq. (1): the inner-loop MCS rule that ILLA
  implements.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch
    from sionna.sys import InnerLoopLinkAdaptation, PHYAbstraction

__all__ = ["ILLALinkAdapter"]


class ILLALinkAdapter:
    """Thin facade around ``sionna.sys.InnerLoopLinkAdaptation``.

    Parameters
    ----------
    phy_abstraction
        Optional pre-built :class:`sionna.sys.PHYAbstraction`. If
        ``None``, the adapter constructs one via
        :func:`link_adaptation.bler_curves.make_phy_abstraction`
        with default arguments. Sharing a single PHYAbstraction
        across ILLA, OLLA, and the harness is recommended in
        Sprint 5+ to avoid duplicated BLER-table allocations.
    bler_target
        BLER target ``tau``. Default ``0.1``, the long-standing 5G
        downlink convention used by both Sionna and the SALAD paper.
    fill_mcs_value
        MCS index returned for non-scheduled users
        (``num_allocated_re == 0``). Default ``0`` -- the lowest
        MCS, which is what Sionna SYS uses internally.
    precision, device
        Forwarded to the Sionna constructor. ``None`` means "use
        ``sionna.phy.config`` defaults".

    Notes
    -----
    The Sionna import is deferred to construction time so that
    ``import link_adaptation.inner_loop`` stays cheap on CPU-only
    sandboxes that lack ``torch`` / ``sionna``. Once the adapter is
    instantiated, ``select_mcs`` is fast: the heavy work is the
    underlying Sionna BLER-table interpolation, which is amortized
    in PHYAbstraction.
    """

    def __init__(
        self,
        phy_abstraction: PHYAbstraction | None = None,
        *,
        bler_target: float = 0.1,
        fill_mcs_value: int = 0,
        precision: str | None = None,
        device: str | None = None,
    ) -> None:
        # Deferred imports -- see module docstring rationale.
        from sionna.sys import InnerLoopLinkAdaptation

        if phy_abstraction is None:
            from link_adaptation.bler_curves import make_phy_abstraction

            phy_abstraction = make_phy_abstraction(
                precision=precision or "single",
                device=device,
            )

        self._phy_abstraction = phy_abstraction
        self._bler_target = float(bler_target)
        self._fill_mcs_value = int(fill_mcs_value)
        self._illa: InnerLoopLinkAdaptation = InnerLoopLinkAdaptation(
            phy_abstraction,
            bler_target=self._bler_target,
            fill_mcs_value=self._fill_mcs_value,
            precision=precision,
            device=device,
        )

    # ------------------------------------------------------------------
    # Read-only state surface (used by the trace recorder)
    # ------------------------------------------------------------------

    @property
    def bler_target(self) -> float:
        """Long-term BLER target ``tau`` configured at construction."""
        return self._bler_target

    @property
    def phy_abstraction(self) -> PHYAbstraction:
        """The underlying PHYAbstraction (read-only)."""
        return self._phy_abstraction

    # ------------------------------------------------------------------
    # LinkAdapter protocol
    # ------------------------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor = -1,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor:
        """Select an MCS index from a single reported SINR.

        Parameters mirror :class:`link_adaptation.LinkAdapter`. The
        ``harq_feedback`` argument is accepted (so the adapter is
        substitutable for OLLA/SALAD in the harness) but ignored;
        ILLA has no closed-loop offset. Read ``harq_feedback`` once
        below so static analyzers can see it being consumed -- this
        is intentional even though the value is not acted upon.
        ``rank`` is accepted for Sprint 3 protocol uniformity; ILLA
        is open-loop with respect to spatial multiplexing as well
        and the runner records the value into the trace directly.

        Raises
        ------
        ValueError
            If ``sinr_eff_db_reported`` is ``None``. Unlike OLLA and
            SALAD, ILLA has no internal SINR state to reuse, and
            silently falling back to a fill MCS would conceal a
            harness wiring bug.
        """
        # Touch ``harq_feedback`` and ``rank`` so they are not flagged
        # as unused. ILLA is intentionally open-loop with respect to
        # both HARQ and rank, but the parameters are part of the
        # LinkAdapter Protocol.
        del harq_feedback, rank

        if sinr_eff_db_reported is None:
            raise ValueError(
                "ILLALinkAdapter.select_mcs requires a non-None "
                "sinr_eff_db_reported. ILLA has no internal SINR "
                "state to reuse; pass the latest reported SINR."
            )

        # Local imports keep module load cheap on hosts without torch.
        from sionna.phy.utils import db_to_lin

        sinr_lin = self._coerce_sinr_to_linear(sinr_eff_db_reported, db_to_lin)
        num_re = self._coerce_num_allocated_re(num_allocated_re, sinr_lin.shape)

        # Sionna ILLA returns shape == sinr_lin.shape (per-UE MCS).
        return self._illa(
            sinr_eff=sinr_lin,
            num_allocated_re=num_re,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
        )

    # ------------------------------------------------------------------
    # Internal coercion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_sinr_to_linear(
        sinr_eff_db: float | torch.Tensor,
        db_to_lin_fn: Any,
    ) -> torch.Tensor:
        """Convert dB scalar/tensor to a linear-scale tensor.

        Sionna's ILLA requires ``sinr_eff`` to have at least one
        trailing ``num_ut`` axis -- it does
        ``num_ut = sinr_eff.shape[-1]`` internally and crashes with
        ``IndexError: tuple index out of range`` on a 0-dim input.
        Single-UE callers naturally pass a Python ``float``; we
        therefore reshape to ``[1]`` (i.e., one UE) before forwarding.

        Why we route through ``sionna.phy.utils.db_to_lin`` instead of
        ``10 ** (x/10)``: Sionna's helper handles the configured
        precision (single/double) and device placement uniformly with
        the rest of the SYS pipeline, which avoids precision-mismatch
        errors when the harness moves between CPU and GPU.
        """
        import torch

        if isinstance(sinr_eff_db, torch.Tensor):
            t = sinr_eff_db
            # 0-dim scalar tensor -> [1] so the num_ut axis exists.
            if t.ndim == 0:
                t = t.unsqueeze(0)
        else:
            # Scalar dB -> shape [1] (single-UE).
            t = torch.tensor([float(sinr_eff_db)])
        return db_to_lin_fn(t)

    @staticmethod
    def _coerce_num_allocated_re(
        num_allocated_re: int | torch.Tensor,
        sinr_shape: tuple[int, ...],
    ) -> torch.Tensor:
        """Expand a scalar to a tensor matching ``sinr_shape``.

        Sionna's ILLA expects ``num_allocated_re`` to broadcast
        against ``sinr_eff`` along the trailing ``num_ut`` axis. For
        single-UE calls the harness typically passes an ``int``;
        we tile to match ``sinr_shape`` here. ``sinr_shape`` is
        guaranteed to be at least 1-D by
        :meth:`_coerce_sinr_to_linear`, so we never produce a 0-dim
        tensor that Sionna would later reject.
        """
        import torch

        if isinstance(num_allocated_re, torch.Tensor):
            result = num_allocated_re.to(dtype=torch.int32)
            # Belt-and-braces: if a caller hand-rolls a 0-dim tensor,
            # promote it to [1] so the num_ut axis exists.
            if result.ndim == 0:
                result = result.unsqueeze(0)
            return result
        # ``sinr_shape`` is at least ``(1,)`` after the SINR coercion;
        # keep a defensive fallback in case future callers bypass it.
        target_shape = sinr_shape if sinr_shape else (1,)
        return torch.full(target_shape, int(num_allocated_re), dtype=torch.int32)
