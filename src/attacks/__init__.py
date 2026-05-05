"""Stage 3 -- Adversarial feedback operators (Sec. III, Table I).

Phase 2 Sprint 4 shipped four reproducible CSI attack classes --
over-reporting, under-reporting, oscillatory tampering, and
targeted-tail -- plus :class:`NullAttack` (identity, used as the
control leg of paired experiments) and the :class:`AttackInjector`
that combines them with the Stage 2 honest reporter for the
harness loop.

Phase 3 Sprint 1 adds five more concrete operators:

* :class:`RIInflateAttack`   -- the rank-shift variant of Sec. 5.1.
* :class:`RIDeflateAttack`   -- the rank-shift variant of Sec. 5.2.
* :class:`PMIRandomizeAttack` -- the precoder-tampering operator
  added to the threat model in Sec. 5.1 / 5.2 variants.
* :class:`HARQTamperAttack`  -- the fifth attack class
  (``docs/threat_model.md`` Sec. 5.5), the displaced threat
  surface that the SALAD-immunity finding from Phase 2 implies.
* :class:`CompositeAttack`   -- a chaining wrapper that applies a
  sequence of operators in declaration order so
  ``over_report + ri_inflate`` is one attack from the harness's
  perspective.

Each operator implements the :class:`attacks.base.AttackOperator`
ABC. Sprint 1 widens that contract with a default
:meth:`apply_harq` method (pass-through) so existing CSI-only
operators are unchanged and only :class:`HARQTamperAttack` /
:class:`CompositeAttack` need to override it.

The threat-model formalizations from ``docs/threat_model.md`` Sec. 5
map to:

* :class:`OverReportAttack`    -- Sec. 5.1 (CSI-only variant)
* :class:`UnderReportAttack`   -- Sec. 5.2 (CSI-only variant)
* :class:`RIInflateAttack`     -- Sec. 5.1 (RI-shift variant)
* :class:`RIDeflateAttack`     -- Sec. 5.2 (RI-shift variant)
* :class:`PMIRandomizeAttack`  -- Sec. 5.1 / 5.2 PMI variants
* :class:`OscillatoryAttack`   -- Sec. 5.3
* :class:`TargetedTailAttack`  -- Sec. 5.4
* :class:`HARQTamperAttack`    -- Sec. 5.5

Sub-modules
-----------
* :mod:`attacks.base`           -- :class:`AttackOperator` ABC,
  :class:`AttackContext`, :class:`HarqTamperResult`, and the
  shared replacement helpers (:func:`shift_report_by_db`,
  :func:`replace_ri`, :func:`replace_pmi`).
* :mod:`attacks.null`           -- :class:`NullAttack` identity.
* :mod:`attacks.over_report`    -- :class:`OverReportAttack`.
* :mod:`attacks.under_report`   -- :class:`UnderReportAttack`.
* :mod:`attacks.ri_inflate`     -- :class:`RIInflateAttack`.
* :mod:`attacks.ri_deflate`     -- :class:`RIDeflateAttack`.
* :mod:`attacks.pmi_randomize`  -- :class:`PMIRandomizeAttack`.
* :mod:`attacks.harq_tamper`    -- :class:`HARQTamperAttack`.
* :mod:`attacks.composite`      -- :class:`CompositeAttack`.
* :mod:`attacks.oscillatory`    -- :class:`OscillatoryAttack`.
* :mod:`attacks.targeted_tail`  -- :class:`TargetedTailAttack` plus
  slot-indexed predicate factories (``fire_every_k_slots``,
  ``fire_in_window``, ``never_fires``).
* :mod:`attacks.injector`       -- :class:`AttackInjector` and
  :class:`InjectionResult` for the harness-side seam.
"""

from __future__ import annotations

from attacks.base import (
    AttackContext,
    AttackOperator,
    HarqTamperResult,
    replace_pmi,
    replace_ri,
    shift_report_by_db,
)
from attacks.composite import CompositeAttack
from attacks.harq_tamper import HARQTamperAttack
from attacks.injector import AttackInjector, InjectionResult
from attacks.null import NullAttack
from attacks.oscillatory import OscillatoryAttack
from attacks.over_report import OverReportAttack
from attacks.pmi_randomize import PMIRandomizeAttack, default_codebook_sizes
from attacks.ri_deflate import RIDeflateAttack
from attacks.ri_inflate import RIInflateAttack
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
    "CompositeAttack",
    "HARQTamperAttack",
    "HarqTamperResult",
    "InjectionResult",
    "NullAttack",
    "OscillatoryAttack",
    "OverReportAttack",
    "PMIRandomizeAttack",
    "RIDeflateAttack",
    "RIInflateAttack",
    "TargetedTailAttack",
    "UnderReportAttack",
    "default_codebook_sizes",
    "fire_every_k_slots",
    "fire_in_window",
    "never_fires",
    "replace_pmi",
    "replace_ri",
    "shift_report_by_db",
]
