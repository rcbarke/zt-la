"""Stage 3 -- Adversarial feedback operators (Sec. III, Table I).

Four reproducible attack classes -- over-reporting, under-reporting,
oscillatory tampering, and targeted-tail -- plus :class:`NullAttack`
(identity, used as the control leg of paired experiments) and the
:class:`AttackInjector` that combines them with the Stage 2 honest
reporter for the harness loop.

Each operator implements the :class:`attacks.base.AttackOperator`
ABC, so the Sprint 5 harness can iterate over a list of mixed
operators without branching on the concrete class. The four threat-
model formalizations from ``docs/threat_model.md`` Sec. 5 map to:

* :class:`OverReportAttack`    -- Sec. 5.1
* :class:`UnderReportAttack`   -- Sec. 5.2
* :class:`OscillatoryAttack`   -- Sec. 5.3
* :class:`TargetedTailAttack`  -- Sec. 5.4

Sub-modules
-----------
* :mod:`attacks.base`           -- :class:`AttackOperator` ABC and
  :class:`AttackContext`, plus :func:`shift_report_by_db` (the
  shared dB-domain perturbation helper).
* :mod:`attacks.null`           -- :class:`NullAttack` identity.
* :mod:`attacks.over_report`    -- :class:`OverReportAttack`.
* :mod:`attacks.under_report`   -- :class:`UnderReportAttack`.
* :mod:`attacks.oscillatory`    -- :class:`OscillatoryAttack`.
* :mod:`attacks.targeted_tail`  -- :class:`TargetedTailAttack` plus
  slot-indexed predicate factories (``fire_every_k_slots``,
  ``fire_in_window``, ``never_fires``).
* :mod:`attacks.injector`       -- :class:`AttackInjector` and
  :class:`InjectionResult` for the harness-side seam.
"""

from __future__ import annotations

from attacks.base import AttackContext, AttackOperator, shift_report_by_db
from attacks.injector import AttackInjector, InjectionResult
from attacks.null import NullAttack
from attacks.oscillatory import OscillatoryAttack
from attacks.over_report import OverReportAttack
from attacks.targeted_tail import (
    TargetedTailAttack,
    fire_every_k_slots,
    fire_in_window,
    never_fires,
)
from attacks.under_report import UnderReportAttack

__all__ = [
    "AttackContext",
    "AttackInjector",
    "AttackOperator",
    "InjectionResult",
    "NullAttack",
    "OscillatoryAttack",
    "OverReportAttack",
    "TargetedTailAttack",
    "UnderReportAttack",
    "fire_every_k_slots",
    "fire_in_window",
    "never_fires",
    "shift_report_by_db",
]
