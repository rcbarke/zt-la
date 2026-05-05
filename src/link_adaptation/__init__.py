"""Stage 4 -- Scheduler control loop (Sec. II, V).

Phase 2 Sprint 2 wires three link-adaptation baselines behind a single
``LinkAdapter`` Protocol so the Sprint 5 harness can swap them at run
time:

* :class:`link_adaptation.inner_loop.ILLALinkAdapter` -- thin facade
  over ``sionna.sys.InnerLoopLinkAdaptation``.
* :class:`link_adaptation.olla.OLLALinkAdapter`      -- thin facade
  over ``sionna.sys.OuterLoopLinkAdaptation``.
* :class:`link_adaptation.salad.SALADLinkAdapter`    -- adapter over
  the vendored SALAD source tree at ``third_party/salad/``.

All three adapters expose a single public method::

    select_mcs(*, num_allocated_re, sinr_eff_db_reported,
               harq_feedback, mcs_table_index=1, mcs_category=0)
        -> torch.Tensor   # int32 MCS index, shape [..., num_ut]

This contract is intentionally minimal. The harness owns slot timing,
attack injection, and trace recording; the adapters own MCS selection
only. Public units across all three adapters are:

* ``sinr_eff_db_reported`` -- effective SINR in **dB**. ``None`` means
  "re-use the last known value" (mirrors Sionna SYS's ``sinr_eff <= 0``
  sentinel without the linear-scale clash).
* ``harq_feedback``        -- Sionna convention: ``-1`` missing,
  ``0`` NACK, ``1`` ACK. SALAD's native ``is_nack`` flag is the
  inversion of the {0,1} half of this and the SALAD adapter handles
  the conversion internally.

This module does not import torch, Sionna, or SALAD at load time. The
adapters perform those imports lazily so ``import link_adaptation`` is
cheap on CPU-only sandboxes that lack the heavy dependencies.

References
----------
* Paper Eq. (2): ``Delta_{t+1} = Delta_t +/- Delta_{ACK,NACK}``.
* Sionna SYS link adaptation:
  ``sionna.sys.link_adaptation.{InnerLoopLinkAdaptation,
  OuterLoopLinkAdaptation}``.
* SALAD link adaptation: ``third_party/salad/algos/{salad,olla}.py``
  and ``third_party/salad/utils/estimators.py``.

Sprint 0 already wired ``bler_curves``; Sprint 2 adds the three
adapters and the test fixture used by ``tests/unit/test_link_adaptation.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

__all__ = [
    "ACK",
    "MISSING_HARQ",
    "NACK",
    "LinkAdapter",
]

#: Sentinel HARQ-feedback values, mirroring Sionna SYS's convention.
#:
#: We expose them as named constants so adapter call sites and tests
#: do not sprinkle bare integers around (which would invite the
#: SALAD-vs-Sionna inversion bug; see ``SALADLinkAdapter`` for the
#: conversion). Note that SALAD's native ``is_nack`` is the inversion
#: of the ``{NACK, ACK}`` pair below; only the missing sentinel has no
#: SALAD equivalent and is dropped at the SALAD adapter boundary.
MISSING_HARQ: int = -1
NACK: int = 0
ACK: int = 1


@runtime_checkable
class LinkAdapter(Protocol):
    """Common contract for ILLA, OLLA, and SALAD adapters.

    Every controller in Sprint 2 onwards consumes the same three
    inputs and returns the same MCS-index tensor, so the harness can
    iterate over a list of ``LinkAdapter`` instances without knowing
    which controller is which.

    Parameters of :meth:`select_mcs`
    --------------------------------
    num_allocated_re : ``int`` | ``torch.Tensor``
        Number of allocated resource elements for the upcoming slot.
        ``0`` (or a tensor of zeros) means the user is not scheduled,
        in which case all adapters return their configured fill MCS
        without updating internal state.
    sinr_eff_db_reported : ``float`` | ``torch.Tensor`` | ``None``
        Effective SINR in dB as **reported** to the scheduler. This is
        the paper's ``hat{x}_t`` -- the reported state, which may have
        been perturbed by the attack injector before reaching the
        adapter. ``None`` means "re-use the last known value", which
        OLLA and SALAD support natively and which ILLA flags as an
        error (ILLA needs a fresh SINR every slot).
    harq_feedback : ``int`` | ``torch.Tensor``
        ``MISSING_HARQ`` (``-1``) if no HARQ feedback is available
        this slot, ``NACK`` (``0``) for a NACK, ``ACK`` (``1``) for
        an ACK. ILLA ignores this; OLLA uses it to update the SINR
        offset; SALAD uses it to update the student SINR estimator.
    mcs_table_index : ``int``
        3GPP TS 38.214 MCS table index. Default ``1`` -- TS 38.214
        Table 5.1.3.1-2 (256-QAM PDSCH).
    mcs_category : ``int``
        ``0`` for PDSCH (downlink), ``1`` for PUSCH (uplink). Closing
        the Loop's threat model is downlink-side, so PDSCH is the
        default.
    rank : ``int``
        Transmission rank (number of MIMO layers) for the upcoming
        slot. Default ``1`` keeps the Phase 2 single-layer SISO
        contract bit-identical to its pre-Sprint-3 behavior. The
        Sprint 3 multi-rank / multi-UE runner forwards
        ``UEContext.rank`` so adapters that consume rank (e.g. for
        rank-aware MCS caps) can use it; adapters that ignore rank
        accept the kwarg for protocol uniformity. Sionna SYS's
        ``OuterLoopLinkAdaptation`` already exposes a ``num_ut > 1``
        target shape; the OLLA wrapper accepts ``rank`` so callers
        can plumb the value end-to-end without introspecting the
        adapter.

    Returns
    -------
    torch.Tensor
        ``int32`` MCS index. Single-UE callers typically receive a
        zero-dim or one-element tensor; broadcasting batch shapes is
        a Sprint 5+ concern.
    """

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor: ...
