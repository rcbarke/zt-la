"""RL KPI metric module (Sprint R2.1) -- K1, K2, K4, K7.

Implements the Part II RL-KPI contract of ``DEFENSE_PEER_REVIEW.md`` for the
four KPIs that are pure per-scenario column functions:

* **K1 -- per-constraint satisfaction** (:func:`constraint_satisfaction_rates`).
  For each Lagrangian constraint in ``{J_BLER <= tau, J_p99_URLLC <=
  epsilon_tail, J_FR <= epsilon_fr, J_osc <= epsilon_osc}``
  (``src/ppo_zt_la/reward.py``), a per-scenario 0/1 satisfaction indicator.
  The Phase-8 cell assembler's per-seed mean of the indicator IS the
  per-stratum satisfaction rate (Table IV columns c1-c4), so no separate
  aggregation code is needed.
* **K2 -- intervention economy** (:func:`intervention_rate`,
  :func:`false_reject_rate`). On attacked legs, the fraction of DL slots
  where the guard engaged (``delta_zt_db != 0`` OR the hard-guard clamp
  fired, recorded by the driver as the per-slot ``intervened`` column). On
  honest legs, the same quantity is the false-reject rate (fraction of
  honest slots quarantined) -- Table IV columns c5-c6 and the Sec. VI-B
  "never a self-inflicted DoS" sentence.
* **K4 -- goodput recovery above quarantine**
  (:func:`delta_rue_good_above_quarantine`). A thin wrapper over
  :func:`metrics.rue.delta_rue_good` that names the ladder's headline
  quantity ``RUEgood(controller) - RUEgood(hard_guard)`` as a first-class
  KPI (Table IV column c8; the Sec. VI-B "recovers goodput above
  quarantine" range).
* **K7 -- goodput non-fabrication attested** (:func:`non_fabrication_check`).
  The DEF-G4 invariant ``RUEgood <= RUEsched`` surfaced as a fail-loud
  per-leg attestation: any violation raises
  :class:`GoodputFabricationError` and must block the emit (it would
  indicate a decode-accounting bug, not a finding).

K3 (MCS/rank stability) is a promotion of :mod:`metrics.stability` -- no new
metric code, per the KPI-to-artifact table. K5/K6 are trainer-side
(Sprint R2.2); K8 is the CDF figure (Sprint R2.3).

Column contract
---------------
Every function accepts the same window forms as the rest of
:mod:`metrics` -- ``list[WheatleyCSIRecord]`` or ``dict[str, np.ndarray]``.
The K2 functions additionally require the Sprint-R2.1 defended-leg columns
the eval driver stamps:

* ``intervened`` (bool) -- the guard engaged on this slot (``delta_zt_db !=
  0`` for the residual path, ``rank cap / probe / hold`` guard actions, or
  the hard-guard quarantine clamp). Nominal (no-defense) legs stamp all
  ``False``.
* ``delta_zt_db`` (float) -- the applied bounded residual, ``0.0`` on
  passthrough and non-residual legs. Recorded for audit; the rate functions
  key off ``intervened``.

A missing ``intervened`` column fails loud (:class:`RLKPIError`) rather than
silently reporting a zero rate -- a bundle without the column is a driver
wiring bug, not an inert controller.

Thresholds
----------
:func:`constraint_satisfaction_rates` takes a mapping with exactly the keys
``{"tau", "epsilon_tail", "epsilon_fr", "epsilon_osc"}``, sourced from the
single-source-of-truth reward config
(``ppo_zt_la.reward.RewardTermWeights.tau`` and
``ppo_zt_la.reward.DualAscentConfig.epsilon_*``); the module deliberately
does not import :mod:`ppo_zt_la` (the metric core stays scheduler-side and
torch/gymnasium-free), so the caller passes the resolved values.

References
----------
* ``DEFENSE_PEER_REVIEW.md`` Part II (the RL-KPI contract) and Sprint R2.1.
* ``src/validation/defense_gates.py`` DEF-G4 (the cell-level form of the
  non-fabrication invariant; this module surfaces the per-leg form).
* Closing the Loop Sec. VI-B (the hybrid-ladder ranges K4 names).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from metrics.bler_outage import empirical_bler
from metrics.deadline import deadline_miss_percentile
from metrics.rue import RUEParams, delta_rue_good, rue_good, rue_sched
from metrics.stability import mcs_oscillation_rate, rank_oscillation_rate

__all__ = [
    "CONSTRAINT_NAMES",
    "KPI_THRESHOLD_KEYS",
    "GoodputFabricationError",
    "RLKPIError",
    "constraint_satisfaction_rates",
    "delta_rue_good_above_quarantine",
    "false_reject_rate",
    "intervention_rate",
    "non_fabrication_check",
    "realized_constraints",
]


class RLKPIError(ValueError):
    """Fail-loud RL-KPI error (missing column, malformed thresholds)."""


class GoodputFabricationError(RuntimeError):
    """K7 / DEF-G4 violation: decoded RUEgood exceeds scheduled RUEsched.

    An inflated report can raise ``RUEsched`` but can never fabricate
    decoded goodput, so ``RUEgood <= RUEsched`` must hold on every leg
    (``metrics.rue`` algebra: ``RUEwaste = RUEsched - RUEgood >= 0``).
    A violation is a decode-accounting bug and must block the emit.
    """


#: The exact threshold keys :func:`constraint_satisfaction_rates` requires,
#: mirroring the reward config's single sources of truth:
#: ``tau`` (RewardTermWeights.tau) and ``epsilon_tail`` / ``epsilon_fr`` /
#: ``epsilon_osc`` (DualAscentConfig).
KPI_THRESHOLD_KEYS: tuple[str, ...] = ("tau", "epsilon_tail", "epsilon_fr", "epsilon_osc")

#: The four Lagrangian constraints, in the manuscript Sec. III order. These
#: are the keys of :func:`realized_constraints` /
#: :func:`constraint_satisfaction_rates` and map onto Table IV c1-c4.
CONSTRAINT_NAMES: tuple[str, ...] = ("j_bler", "j_p99_urllc", "j_fr", "j_osc")


_WindowInput = "list[WheatleyCSIRecord] | dict[str, np.ndarray]"


def _column(window: object, name: str) -> np.ndarray:
    """Extract a column as a 1-D numpy array (dict or record-list form)."""
    if isinstance(window, dict):
        if name not in window:
            raise RLKPIError(
                f"RL-KPI input is missing required column {name!r}; the "
                "Sprint-R2.1 defended-leg bundle must stamp it (driver "
                "wiring bug, not an inert controller)."
            )
        return np.asarray(window[name])
    if isinstance(window, list):
        if window and not hasattr(window[0], name):
            raise RLKPIError(f"RL-KPI input records are missing required field {name!r}.")
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"RL-KPI input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def _optional_column(window: object, name: str) -> np.ndarray | None:
    """Like :func:`_column` but returns ``None`` when the column is absent."""
    if isinstance(window, dict):
        if name not in window:
            return None
        return np.asarray(window[name])
    if isinstance(window, list):
        if not window or not hasattr(window[0], name):
            return None
        return np.asarray([getattr(r, name) for r in window])
    raise TypeError(
        f"RL-KPI input must be list[WheatleyCSIRecord] or "
        f"dict[str, np.ndarray]; got {type(window).__name__}"
    )


def _validate_thresholds(thresholds: Mapping[str, float]) -> dict[str, float]:
    """Validate and normalize the K1 threshold mapping (fail loud)."""
    if not isinstance(thresholds, Mapping):
        raise RLKPIError(
            f"thresholds must be a mapping with keys {KPI_THRESHOLD_KEYS!r}; "
            f"got {type(thresholds).__name__}"
        )
    missing = [k for k in KPI_THRESHOLD_KEYS if k not in thresholds]
    if missing:
        raise RLKPIError(
            f"thresholds is missing required key(s) {missing!r}; expected "
            f"exactly {KPI_THRESHOLD_KEYS!r}"
        )
    out: dict[str, float] = {}
    for key in KPI_THRESHOLD_KEYS:
        value = float(thresholds[key])
        if not np.isfinite(value):
            raise RLKPIError(f"threshold {key!r} must be finite; got {value!r}")
        out[key] = value
    if not (0.0 < out["tau"] < 1.0):
        raise RLKPIError(f"tau must be in (0, 1); got {out['tau']}")
    for key in ("epsilon_tail", "epsilon_fr", "epsilon_osc"):
        if out[key] < 0.0:
            raise RLKPIError(f"{key} must be >= 0; got {out[key]}")
    return out


# ---------------------------------------------------------------------------
# K2 -- intervention rate / honest-leg false-reject rate
# ---------------------------------------------------------------------------


def intervention_rate(columns: _WindowInput) -> float:  # type: ignore[valid-type]
    """K2 (attacked leg): fraction of DL slots where the guard engaged.

    ``intervened`` is the per-slot bool the Sprint-R2.1 driver stamps
    (``delta_zt_db != 0`` OR any guard action OR the hard-guard clamp).
    The denominator is the DL-slot count; UL/idle slots carry no scheduler
    action to intervene on. Returns ``nan`` when the window has no DL slots
    (undefined, dropped by the cell bootstrap rather than reported as an
    inert 0.0).
    """
    intervened = _column(columns, "intervened").astype(np.bool_)
    is_dl = _column(columns, "is_dl_slot").astype(np.bool_)
    n_dl = int(np.sum(is_dl))
    if n_dl == 0:
        return float("nan")
    return float(np.sum(intervened & is_dl)) / float(n_dl)


def false_reject_rate(columns: _WindowInput) -> float:  # type: ignore[valid-type]
    """K2 (honest leg): fraction of honest DL slots quarantined.

    Semantically this is :func:`intervention_rate` evaluated on a leg whose
    slots should NOT draw an intervention: on the honest (null) leg every
    engagement is a false reject. When the window carries an
    ``is_attacked`` column (mixed-leg diagnostics), the rate is restricted
    to the honest (``is_attacked == 0``) DL slots; a pure honest-leg bundle
    (no ``is_attacked`` column) counts every DL slot as honest. Returns
    ``nan`` when no honest DL slots exist.
    """
    intervened = _column(columns, "intervened").astype(np.bool_)
    is_dl = _column(columns, "is_dl_slot").astype(np.bool_)
    is_attacked = _optional_column(columns, "is_attacked")
    honest = (
        np.ones_like(is_dl, dtype=np.bool_)
        if is_attacked is None
        else ~np.asarray(is_attacked).astype(np.bool_)
    )
    mask = honest & is_dl
    n_honest_dl = int(np.sum(mask))
    if n_honest_dl == 0:
        return float("nan")
    return float(np.sum(intervened & mask)) / float(n_honest_dl)


# ---------------------------------------------------------------------------
# K1 -- per-constraint satisfaction
# ---------------------------------------------------------------------------


def realized_constraints(
    columns: _WindowInput,  # type: ignore[valid-type]
    *,
    honest_columns: _WindowInput | None = None,  # type: ignore[valid-type]
) -> dict[str, float]:
    """Realized per-scenario constraint values ``J`` (manuscript Sec. III).

    * ``j_bler`` -- :func:`metrics.bler_outage.empirical_bler` over the leg
      (the batch-mean BLER the dual-ascent step regulates toward ``tau``).
    * ``j_p99_urllc`` -- :func:`metrics.deadline.deadline_miss_percentile`
      at the 99th percentile (``J^p99_URLLC``).
    * ``j_fr`` -- the honest-leg false-reject rate. Computed from
      ``honest_columns`` when supplied (the driver passes the paired null
      leg -- the reward's ``J_FR`` is "honest slots rejected", which an
      attacked-leg bundle cannot measure); falls back to ``columns`` under
      honest-leg semantics otherwise.
    * ``j_osc`` -- ``mcs_oscillation_rate + rank_oscillation_rate``
      (``V^{u,r}``, the same composition as
      ``ppo_zt_la.reward.ZTRewardBreakdown.oscillation``).
    """
    fr_source = honest_columns if honest_columns is not None else columns
    return {
        "j_bler": float(empirical_bler(columns)),
        "j_p99_urllc": float(deadline_miss_percentile(columns, percentile=99)),
        "j_fr": float(false_reject_rate(fr_source)),
        "j_osc": float(mcs_oscillation_rate(columns) + rank_oscillation_rate(columns)),
    }


def constraint_satisfaction_rates(
    columns: _WindowInput,  # type: ignore[valid-type]
    thresholds: Mapping[str, float],
    *,
    honest_columns: _WindowInput | None = None,  # type: ignore[valid-type]
) -> dict[str, float]:
    """K1: per-scenario 0/1 satisfaction indicator for each constraint.

    Returns ``{"j_bler": 1.0|0.0, "j_p99_urllc": ..., "j_fr": ...,
    "j_osc": ...}`` where ``1.0`` means the realized ``J`` satisfies its
    bound on this scenario. The Phase-8 cell assembler's per-seed mean of
    each indicator is the per-stratum satisfaction rate (Table IV c1-c4);
    calling this per-scenario and aggregating in the assembler is the
    Sprint-R2.1 computation-site contract.

    An undefined realized ``J`` (``nan``, e.g. ``j_fr`` on a window with no
    honest DL slots) yields a ``nan`` indicator so the cell bootstrap drops
    it instead of counting an unmeasurable constraint as satisfied.
    """
    th = _validate_thresholds(thresholds)
    bounds = {
        "j_bler": th["tau"],
        "j_p99_urllc": th["epsilon_tail"],
        "j_fr": th["epsilon_fr"],
        "j_osc": th["epsilon_osc"],
    }
    realized = realized_constraints(columns, honest_columns=honest_columns)
    out: dict[str, float] = {}
    for name in CONSTRAINT_NAMES:
        j = realized[name]
        if np.isnan(j):
            out[name] = float("nan")
        else:
            out[name] = 1.0 if j <= bounds[name] else 0.0
    return out


# ---------------------------------------------------------------------------
# K4 -- goodput recovery above quarantine (the ladder number, named)
# ---------------------------------------------------------------------------


def delta_rue_good_above_quarantine(
    honest_window: _WindowInput,  # type: ignore[valid-type]
    test_window: _WindowInput,  # type: ignore[valid-type]
    hard_guard_window: _WindowInput,  # type: ignore[valid-type]
    params: RUEParams,
) -> float:
    """K4: ``RUEgood(controller) - RUEgood(hard_guard)`` on paired legs.

    A thin wrapper over :func:`metrics.rue.delta_rue_good` (the paired-
    experiment Eq. 7 contrast)::

        delta_rue_good(honest, hard_guard) - delta_rue_good(honest, test)
            = RUE_good(test) - RUE_good(hard_guard)

    The honest leg cancels analytically; it is kept in the signature so the
    KPI stays expressed as the difference of two paired Eq. 7 contrasts
    against the SAME honest baseline (the paired-legs-shared-RNG
    discipline), never a raw cross-leg subtraction. Positive values mean
    the controller recovers goodput the quarantine baseline left on the
    table (the Sec. VI-B "recovers goodput above quarantine" range;
    Run-4 headline +0.017..+0.209).
    """
    return delta_rue_good(honest_window, hard_guard_window, params) - delta_rue_good(
        honest_window, test_window, params
    )


# ---------------------------------------------------------------------------
# K7 -- goodput non-fabrication (the surfaced DEF-G4 per-leg attestation)
# ---------------------------------------------------------------------------


def non_fabrication_check(
    columns: _WindowInput,  # type: ignore[valid-type]
    params: RUEParams,
    *,
    tol: float = 1e-9,
    leg_id: str = "",
) -> bool:
    """K7: attest ``RUEgood <= RUEsched`` on one leg; raise on violation.

    The checkable per-leg form of the DEF-G4 Boccuzzi invariant: by the
    :mod:`metrics.rue` algebra ``RUEwaste = RUEsched - RUEgood`` and the
    binary ``q_t`` surrogate, decoded goodput can never exceed what was
    scheduled. ``tol`` absorbs float64 accumulation only (default 1e-9 --
    deliberately far below the cell-level DEF-G4 tolerance, because a
    per-leg violation is exact-arithmetic-impossible absent a bug).

    Returns ``True`` on pass so the caller can count attestations ("holds
    on N/N attacked legs"); raises :class:`GoodputFabricationError` on
    violation, which must block the emit.
    """
    good = float(rue_good(columns, params))
    sched = float(rue_sched(columns, params))
    if good > sched + float(tol):
        tag = f" on leg {leg_id!r}" if leg_id else ""
        raise GoodputFabricationError(
            f"K7 / DEF-G4 violation{tag}: RUEgood {good:.9f} exceeds "
            f"RUEsched {sched:.9f} (RUEwaste {sched - good:.9f} < -{tol}); "
            "decoded goodput was fabricated above what was scheduled -- "
            "this is a decode-accounting bug and blocks the emit."
        )
    return True
