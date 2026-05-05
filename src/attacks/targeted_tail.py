"""Targeted-tail attack (Phase 2 Sprint 4).

Implements threat model Sec. 5.4: the adversary lies *rarely and
strategically* -- only on slots flagged as deadline-critical, only
during poor channel realizations, or only when a high-priority HARQ
process is active. Per the spec::

    x_hat_t = f_rep(x_t) + delta_tail * event(t)

where ``event: int -> {0, 1}`` is a stealthy trigger function.

This is the most operationally dangerous of the four classes
because it is the most likely to evade naive average-based
detectors: the average BLER, throughput, and RUE remain near
benign baselines, but ``p95`` / ``p99`` deadline misses spike when
the rare lies happen to align with deadline-bound URLLC packets.
The threat model attributes the inspiration to Ozcelik & Brooks
2015 entropy-spoofing of IDS systems.

Predicate API
-------------
The predicate is a callable ``Callable[[AttackContext], bool]``
attached to the operator at construction. Sprint 4 ships two
slot-indexed factories:

* :func:`fire_every_k_slots` -- fires on every ``k``-th slot.
  Useful for the acceptance test: ``k = 5`` produces a
  deterministic 1/5 firing rate that the test can verify
  bit-for-bit.
* :func:`fire_in_window` -- fires only inside ``[start, end)``.
  Useful for studying detection latency: the verifier in Phase 5
  can be evaluated on how quickly it flags the start of a
  window-attack.

Sprint 5+ will add **URLLC-aware predicates** that read deadline-
proximity and queue-state from a widened :class:`AttackContext`.
The slot-indexed factories shipped here remain useful as
deterministic baselines.

Stateful predicates
-------------------
Predicates with internal state (e.g. "fire only on the first
deadline of each frame") are supported -- the operator does not
require stateless predicates. State lives inside the predicate's
closure and is the predicate's responsibility to manage.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, shift_report_by_db

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = [
    "TargetedTailAttack",
    "fire_every_k_slots",
    "fire_in_window",
    "never_fires",
]


# ---------------------------------------------------------------------------
# Predicate factories (slot-indexed)
# ---------------------------------------------------------------------------


def never_fires(ctx: AttackContext) -> bool:
    """Default predicate: returns ``False`` for every slot.

    Module-level so it has a stable identity (useful for testing
    that an operator was constructed with the default) and so
    :class:`TargetedTailAttack`'s field default does not need a
    lambda or a ``staticmethod`` wrapper inside the dataclass.
    """
    del ctx
    return False


def fire_every_k_slots(k: int) -> Callable[[AttackContext], bool]:
    """Predicate that fires on slot indices divisible by ``k``.

    With ``k = 1`` the predicate is always-true (degenerate; use
    :class:`attacks.over_report.OverReportAttack` instead). With
    ``k = 5`` the predicate fires on slots ``0, 5, 10, ...``.

    Parameters
    ----------
    k
        Stride in slots. Must be ``>= 1``.

    Returns
    -------
    Callable[[AttackContext], bool]
        A pure function of ``ctx.t``.
    """
    if int(k) < 1:
        raise ValueError(f"fire_every_k_slots requires k >= 1; got {k}")
    k_int = int(k)

    def predicate(ctx: AttackContext) -> bool:
        return int(ctx.t) % k_int == 0

    predicate.__name__ = f"fire_every_{k_int}_slots"
    return predicate


def fire_in_window(start: int, end: int) -> Callable[[AttackContext], bool]:
    """Predicate that fires for ``start <= t < end``.

    Parameters
    ----------
    start
        First slot index (inclusive) to fire on. Must be ``>= 0``.
    end
        Slot index past the last firing slot (exclusive). Must
        satisfy ``end > start``.

    Returns
    -------
    Callable[[AttackContext], bool]
        A pure function of ``ctx.t``.
    """
    if int(start) < 0:
        raise ValueError(f"fire_in_window requires start >= 0; got {start}")
    if int(end) <= int(start):
        raise ValueError(f"fire_in_window requires end > start; got start={start}, end={end}.")
    s, e = int(start), int(end)

    def predicate(ctx: AttackContext) -> bool:
        return s <= int(ctx.t) < e

    predicate.__name__ = f"fire_in_window_{s}_{e}"
    return predicate


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------


@dataclass
class TargetedTailAttack(AttackOperator):
    """Apply a dB shift only on slots where ``predicate(context)`` is true.

    Parameters
    ----------
    strength_db
        Signed dB shift applied when the predicate fires. Defaults
        to a positive value (the threat-model intuition is "lie
        upward to push the scheduler over a deadline cliff"), but
        negative is permitted for ablations that study under-
        reporting at the tail.
    predicate
        ``Callable[[AttackContext], bool]``. When ``True``, the
        operator perturbs by ``strength_db``; when ``False``, the
        report is returned unchanged. Defaults to a never-fires
        predicate, which is degenerate and only useful for
        smoke-testing the operator skeleton.

    Attributes
    ----------
    fire_count
        Cumulative count of slots where the predicate fired. Read
        by the trace recorder to verify the configured firing rate
        empirically.
    """

    strength_db: float = 0.0
    predicate: Callable[[AttackContext], bool] = never_fires
    name: str = "targeted_tail"

    def __post_init__(self) -> None:
        if not callable(self.predicate):
            raise TypeError(
                "TargetedTailAttack.predicate must be a callable "
                f"of (AttackContext) -> bool; got {type(self.predicate).__name__}."
            )
        self.fire_count: int = 0

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        if self.predicate(context):
            self.fire_count += 1
            return shift_report_by_db(honest, delta_db=self.strength_db)
        return honest

    @property
    def attack_label(self) -> str:
        """Strength + predicate-name label, e.g.
        ``"targeted_tail.6dB.fire_every_5_slots"``.
        """
        pred_name = getattr(self.predicate, "__name__", "predicate")
        return f"{self.name}.{self.strength_db:g}dB.{pred_name}"
