"""Phase 8 Sprint 8.1 -- defended resilient link-adaptation stratified eval driver.

Replays the frozen Wheatley-CSI release test partition through three
link-adaptation controllers under adversarial CSI and emits the Section V
defense-figure inputs:

* ``nominal_no_defense`` -- the recorded host controller (OLLA / vanilla SALAD
  / SALAD-CQI) replayed exactly as frozen; the no-defense reference.
* ``hard_guard`` -- the Sprint 7.5 :class:`HardGuardLinkAdapter` quarantine
  floor: on ``z_t >= theta_trust`` clamp to the most conservative MCS / rank
  and re-decode at the FROZEN true per-layer SINR.
* ``full_ppo_zt_la`` (and ``residual_lut_fixed``) -- the Sprint 7 PPO-ZT-LA
  policy driven through :class:`ppo_zt_la.env.ZTLAEnv`, whose bounded residual
  path re-decodes non-nominal slots at the frozen true SINR under the vendored
  SALAD LUT.

The three legs share one contract: **frozen-release replay only** (no live
channel regen), **paired honest-vs-attacked legs on a shared upstream RNG**,
and a **re-decode at the frozen true per-layer SINR** for every slot whose
emitted MCS/rank differs from the recorded one. Defended-leg decode outcomes
come from the SAME decode the env/guard already performed (the additive
``info["slot_outcome"]`` key for the PPO path; the shared
:class:`SigmoidDecodeModel` for the guard path) -- no parallel decode
infrastructure (OFFLINE_DEFENSE.md Sec. 1).

Output is ``results/rq3/resilient_la_metrics.json``: per-cell metrics
stratified by ``channel x attack_family x strength x baseline_controller x
traffic_profile``, one sub-block per controller, every metric reported as
``{mean, ci_lower, ci_upper, per_seed}`` from a 5000-resample 0.95
paired bootstrap over the cell's shared seeds. Every evidence-dependent cell
carries ``oracle_mediated: true`` (the verifier is oracle-mediated on this
release). An ``emit_summary.json`` sidecar records dispatch provenance.

Determinism / reproducibility spine
-----------------------------------
* FrozenRelease replay only; the test fold is the blocked-K-fold ``test_fold``
  shared with the Phase 5/6 verifier and the Phase 7 trainer.
* Paired legs iterate in ascending shared-seed order; a cell's seed list is the
  determinism handle for its bootstrap.
* Stratified cells are never pooled; a scenario never straddles two cells.
* Per-cell shards are written incrementally under ``<output>/_cells/`` so a
  re-dispatch resumes by completed cell (checkpoint/resume). The merged JSON is
  byte-identical across a fresh run and a resumed run.

The DEF-G1..G5 acceptance gates land in Sprint 8.5; this driver produces the
gate-bindable stratified surface they consume (OFFLINE_DEFENSE.md Sprint 8.1
DoD note).

Sprint R2.1 (DEFENSE_PEER_REVIEW.md Part II) additions
------------------------------------------------------
* Every defended-leg column bundle now carries two per-slot KPI columns in
  addition to the ``_SLOT_OUTCOME_KEYS`` schema: ``delta_zt_db`` (the applied
  bounded residual; ``0.0`` on passthrough / non-residual legs) and
  ``intervened`` (the guard engaged: nonzero residual, any guard action, or
  the hard-guard quarantine clamp).
* Per-scenario RL KPIs (:func:`scenario_rl_kpis`, backed by
  :mod:`metrics.rl_kpis`): K1 constraint-satisfaction indicators, K2
  intervention rate (attacked leg) and honest-leg false-reject rate, and K4
  goodput recovery above quarantine. Emitted per controller per cell as
  ``k1_*`` / ``k2_*`` / ``k4_*`` bootstrap blocks alongside the Sprint-8.1
  metric names.
* K7 (the DEF-G4 goodput non-fabrication invariant) is attested per attacked
  leg via :func:`metrics.rl_kpis.non_fabrication_check`; the pass count is
  surfaced per cell (``attestations.k7_non_fabrication``) and pooled in the
  payload ``meta``. Any violation raises and blocks the emit.
* The paired null (honest) leg is now reconstructed for EVERY controller, not
  only the nominal leg: the honest-leg false-reject rate (K2) and the ``J_FR``
  constraint (K1) are honest-leg quantities by definition.

Usage
-----
``python scripts/06_eval_resilient_la.py --manifest <release_dir> [--config
configs/ppo/ppo_zt_la.yaml] [--output results/rq3] [--controllers
nominal_no_defense hard_guard full_ppo_zt_la] [--max-scenarios-per-cell N]
[--no-checkpoint] [--dry-run]``.

The pure stratify/aggregate core (:func:`resilient_la_cell`,
:func:`scenario_metrics`) is torch-free and gymnasium-free so it unit-tests on
a host without the LFS archive or a trained checkpoint (the Sprint 8.1 DoD).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# -- repo root + src/ on path so we can import both the src packages -------
# -- (ppo_zt_la.*, link_adaptation.*, metrics.*) and the repo-root dataset -
# -- package without an editable install. Mirrors scripts/04 / scripts/05. -
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.splits import attack_family

from attacks.impact.replay import (
    FrozenReleaseError,
    load_frozen_release,
)
from metrics.bler_outage import (
    bler_cliff_events,
    bler_target_deviation,
    empirical_bler,
    outage_probability,
    worst_window_bler,
)
from metrics.deadline import (
    deadline_miss_percentile,
    deadline_miss_rate,
)
from metrics.paired_bootstrap import paired_bootstrap_ci
from metrics.rl_kpis import (
    CONSTRAINT_NAMES,
    constraint_satisfaction_rates,
    delta_rue_good_above_quarantine,
    false_reject_rate,
    intervention_rate,
    non_fabrication_check,
)
from metrics.rue import RUEParams, rue_good, rue_waste
from metrics.stability import (
    mcs_oscillation_rate,
    mcs_variance,
    rank_oscillation_rate,
    recovery_time_slots,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"
_DEFAULT_OUTPUT_NAME = "resilient_la_metrics.json"
_METRIC_PRECISION = 8
_BOOTSTRAP_RESAMPLES = 5000
_CI_LEVEL = 0.95
_MCS_TABLE_INDEX = 1

#: Absolute tolerance (dB) for matching a requested ``--strength-value`` against
#: a scenario's recorded ``strength_value``. The manifest stores floats like
#: ``9.0``; the tolerance guards against float round-trip drift without matching
#: an adjacent operating point (the grid is spaced >= 1.0 dB apart).
_STRENGTH_MATCH_TOL = 1e-6

#: The controller legs this driver knows how to reconstruct. ``residual_lut_fixed``
#: is the ablation rung (wide authority, frozen duals); it shares the PPO path.
_KNOWN_CONTROLLERS: tuple[str, ...] = (
    "nominal_no_defense",
    "hard_guard",
    "residual_lut_fixed",
    "full_ppo_zt_la",
    # Sprint R3.4 Part II prose leg names (DEFENSE_PEER_REVIEW.md Part II
    # preamble): each resolves through _PART2_LEG_DEFAULTS / --leg-spec to
    # a (learner, experiment config, ladder rung) triple so one dispatch
    # carries checkpoints from MULTIPLE experiments (Run-4 + Run-5 + DQN).
    "direct_mcs_rl",
    "dqn",
    "dqn_vanilla",
    "full_ppo_zt_la_9d",
    "full_ppo_zt_la_fch",
)
_PPO_CONTROLLERS: frozenset[str] = frozenset({"residual_lut_fixed", "full_ppo_zt_la"})

#: Sprint R3.4 -- Part II leg aliases: prose leg name -> (learner, experiment
#: config filename relative to the --config directory, ladder rung). The
#: defaults pin the Part II preamble reading verbatim:
#:   * ``direct_mcs_rl``      -- "the LOLLA-style contrast already in the
#:     repo": Run-4's residual_lut_fixed rung (wide authority, frozen duals).
#:   * ``dqn``                -- the f_ch DQN rung; dqn_run5.yaml pins this
#:     pairing explicitly ('R3.4 prose: "dqn" vs "full_ppo_zt_la_fch"').
#:   * ``dqn_vanilla``        -- the no-f_ch DQN rung (appendix contrast:
#:     quantization-vs-information; NOT a Table IV column -- the artifact
#:     builder selects its six registered legs, so this leg riding in the
#:     same payload is additive, never displacing).
#:   * ``full_ppo_zt_la_9d``  -- Run-4's full rung (no f_ch observation).
#:   * ``full_ppo_zt_la_fch`` -- Run-5's full rung (f_ch observation).
#: Every resolved triple is stamped into the payload meta
#: (``meta.rl_kpis.part2_legs``) so Table IV provenance is explicit; re-pin
#: at dispatch with ``--leg-spec LEG=LEARNER:CONFIG:RUNG`` (adjudication
#: surface -- record any re-pin in RL_OPTIMIZATION.md).
_PART2_LEG_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "direct_mcs_rl": ("ppo", "ppo_zt_la_run4.yaml", "residual_lut_fixed"),
    "dqn": ("dqn", "dqn_run5.yaml", "dqn_zt_la_fch"),
    "dqn_vanilla": ("dqn", "dqn_run5.yaml", "dqn_zt_la"),
    "full_ppo_zt_la_9d": ("ppo", "ppo_zt_la_run4.yaml", "full_ppo_zt_la"),
    "full_ppo_zt_la_fch": ("ppo", "ppo_zt_la_run5.yaml", "full_ppo_zt_la"),
}
_LEG_LEARNERS: frozenset[str] = frozenset({"ppo", "dqn"})
_DEFAULT_CONTROLLERS: tuple[str, ...] = (
    "nominal_no_defense",
    "hard_guard",
    "full_ppo_zt_la",
)

#: The defended-column schema, mirrored from ppo_zt_la.env._SLOT_OUTCOME_KEYS.
#: Duplicated here (not imported) so the pure metric core stays gymnasium-free:
#: importing ppo_zt_la.env would pull gymnasium at load. A guard test asserts
#: the two lists agree.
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

#: Per-scenario metric names emitted for EVERY controller, in emit order. Each
#: becomes a ``{name}_{mean,ci_lower,ci_upper,per_seed}`` block per controller
#: per cell.
_METRIC_NAMES: tuple[str, ...] = (
    "empirical_bler",
    "bler_target_deviation",
    "worst_window_bler",
    "retransmission_bursts",
    "outage_probability",
    "deadline_miss_rate",
    "urllc_deadline_miss_p95",
    "urllc_deadline_miss_p99",
    "mcs_variance",
    "mcs_oscillation_rate",
    "rank_oscillation_rate",
    "rue_good",
    "rue_waste",
)

#: Sprint R2.1: per-slot KPI columns stamped into every defended-leg column
#: bundle IN ADDITION to :data:`_SLOT_OUTCOME_KEYS`. ``delta_zt_db`` is the
#: applied bounded residual (0.0 on passthrough / non-residual legs);
#: ``intervened`` records that the guard engaged on the slot (nonzero residual,
#: any guard action, or the hard-guard quarantine clamp). These feed the K2
#: rate functions in :mod:`metrics.rl_kpis`.
_KPI_COLUMN_KEYS: tuple[str, ...] = (
    "delta_zt_db",
    "intervened",
)

#: Sprint R2.1: per-scenario RL KPI names emitted per controller per cell,
#: alongside :data:`_METRIC_NAMES` (kept separate so the Sprint-8.1
#: ``scenario_metrics`` key contract is unchanged). K1 indicators average to
#: the per-stratum satisfaction rates (Table IV c1-c4); K2 is the intervention
#: economy pair (c5-c6); K4 is the ladder headline (c8).
_RL_KPI_METRIC_NAMES: tuple[str, ...] = (
    "k1_sat_j_bler",
    "k1_sat_j_p99_urllc",
    "k1_sat_j_fr",
    "k1_sat_j_osc",
    "k2_intervention_rate",
    "k2_false_reject_rate_honest",
    "k4_delta_rue_good_above_quarantine",
)

#: Fallback K1 constraint bounds when no PPO rung is dispatched. Pinned to the
#: ``ppo_zt_la.reward.DualAscentConfig`` defaults (the single source of truth;
#: duplicated as literals so the driver stays numpy-only at module load).
_DEFAULT_EPSILON_TAIL = 0.01
_DEFAULT_EPSILON_FR = 0.05
_DEFAULT_EPSILON_OSC = 0.1

#: The hard-guard controller name; K4 is the paired contrast against this leg.
_HARD_GUARD_CONTROLLER = "hard_guard"

#: Metrics reported ONLY for the nominal (no-defense) leg. ``recovery_time_slots``
#: compares an attacked trace against its benign (null-leg) counterpart under the
#: SAME controller; that is meaningful for nominal (how long a fooled controller
#: takes to re-converge to its unattacked MCS track), but degenerate for a
#: defended controller, whose benign leg is guard-off passthrough while its
#: attacked leg is guard-on clamp/shift -- the two never re-converge by
#: construction, so recovery saturates to the trace length and measures nothing.
#: We therefore report recovery on the nominal leg only (Sprint 8.1 design note).
_NOMINAL_ONLY_METRIC_NAMES: tuple[str, ...] = ("recovery_time_slots",)

#: Controller for which the nominal-only metrics are computed and emitted.
_NOMINAL_CONTROLLER = "nominal_no_defense"


class DriverError(RuntimeError):
    """Fail-loud driver error (bad config, missing checkpoint, unknown axis)."""


# ---------------------------------------------------------------------------
# Dispatch provenance
# ---------------------------------------------------------------------------


def _git_commit_hash() -> str:
    """Best-effort short-circuited git commit for the emit summary."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def _round(value: float, precision: int = _METRIC_PRECISION) -> float:
    """Round to fixed precision; NaN passes through (byte-stable JSON)."""
    v = float(value)
    return v if v != v else round(v, precision)


def _stable_seed(*parts: str) -> int:
    """Byte-stable 31-bit seed from a ``:``-joined tag (bootstrap streams)."""
    h = hashlib.sha256(":".join(parts).encode("ascii")).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Stratum resolvers (mirror scripts/04_eval_detection.py; adding an axis is a
# resolver entry + a stratify_by edit, no driver-body change).
# ---------------------------------------------------------------------------


def _scalar_str(value: Any) -> str:
    return "na" if value is None else str(value)


def _channel_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("channel"))


def _attack_family_stratum(tup: Mapping[str, Any]) -> str:
    return attack_family(str(tup.get("attack") or "null"))


def _strength_stratum(tup: Mapping[str, Any]) -> str:
    value = tup.get("strength_value")
    if value is None:
        return "na"
    if isinstance(value, float):
        value = round(value, 9)
    vstr = f"{value:g}" if isinstance(value, int | float) else str(value)
    field = tup.get("strength_field")
    return f"{field}={vstr}" if field else vstr


def _baseline_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("baseline"))


def _traffic_stratum(tup: Mapping[str, Any]) -> str:
    return _scalar_str(tup.get("traffic"))


_STRATUM_RESOLVERS: dict[str, Any] = {
    "channel": _channel_stratum,
    "attack_family": _attack_family_stratum,
    "strength": _strength_stratum,
    "baseline_controller": _baseline_stratum,
    "traffic_profile": _traffic_stratum,
}

_DEFAULT_STRATIFY_BY: tuple[str, ...] = (
    "channel",
    "attack_family",
    "strength",
    "baseline_controller",
    "traffic_profile",
)


def _validate_stratify_by(stratify_by: Sequence[str]) -> None:
    unknown = [ax for ax in stratify_by if ax not in _STRATUM_RESOLVERS]
    if unknown:
        raise DriverError(
            f"unknown stratify axes {unknown!r}; known: {sorted(_STRATUM_RESOLVERS)!r}. "
            "Add a resolver in scripts/06_eval_resilient_la.py to introduce a new axis."
        )


def _stratum_of_tuple(tup: Mapping[str, Any], stratify_by: Sequence[str]) -> dict[str, str]:
    return {ax: _STRATUM_RESOLVERS[ax](tup) for ax in stratify_by}


def _stratum_key_str(stratum: Mapping[str, str], stratify_by: Sequence[str]) -> str:
    return "|".join(f"{ax}={stratum[ax]}" for ax in stratify_by)


def _cell_shard_name(cell_key: str) -> str:
    """Filesystem-safe deterministic shard filename for a cell key."""
    digest = hashlib.sha256(cell_key.encode("ascii")).hexdigest()[:16]
    return f"cell_{digest}.json"


# ---------------------------------------------------------------------------
# Per-scenario metric bundle (pure: numpy + metrics only, no torch / gymnasium)
# ---------------------------------------------------------------------------


def scenario_metrics(
    columns: Mapping[str, np.ndarray],
    benign_columns: Mapping[str, np.ndarray] | None,
    *,
    tau: float,
    rue_params: RUEParams,
    window_len: int,
    cliff_multiplier: float = 10.0,
    attack_onset_slot: int = 0,
    mcs_tolerance: int = 1,
    include_recovery: bool = False,
) -> dict[str, float]:
    """Compute the Sprint 8.1 defended-leg metric bundle for one scenario.

    ``columns`` is a defended-leg column dict (the ``_SLOT_OUTCOME_KEYS``
    schema). Returns the universal metrics keyed by :data:`_METRIC_NAMES`.

    ``recovery_time_slots`` is a nominal-only diagnostic (see
    :data:`_NOMINAL_ONLY_METRIC_NAMES`): it is included in the returned dict
    only when ``include_recovery`` is set, in which case ``benign_columns`` is
    the same controller's honest (null-leg) trace. A ``None`` benign leg under
    ``include_recovery`` reports ``nan`` recovery. Defended controllers pass
    ``include_recovery=False`` and never carry a recovery key.
    """
    out: dict[str, float] = {}
    out["empirical_bler"] = float(empirical_bler(columns))
    out["bler_target_deviation"] = float(bler_target_deviation(columns, tau=tau))
    out["worst_window_bler"] = float(worst_window_bler(columns, window_len=window_len))
    out["retransmission_bursts"] = float(
        bler_cliff_events(
            columns,
            window_len=window_len,
            tau=tau,
            cliff_multiplier=cliff_multiplier,
        )
    )
    out["outage_probability"] = float(outage_probability(columns))
    out["deadline_miss_rate"] = float(deadline_miss_rate(columns))
    out["urllc_deadline_miss_p95"] = float(deadline_miss_percentile(columns, percentile=95))
    out["urllc_deadline_miss_p99"] = float(deadline_miss_percentile(columns, percentile=99))
    out["mcs_variance"] = float(mcs_variance(columns))
    out["mcs_oscillation_rate"] = float(mcs_oscillation_rate(columns))
    out["rank_oscillation_rate"] = float(rank_oscillation_rate(columns))
    out["rue_good"] = float(rue_good(columns, rue_params))
    out["rue_waste"] = float(rue_waste(columns, rue_params))
    if include_recovery:
        if benign_columns is None:
            out["recovery_time_slots"] = float("nan")
        else:
            out["recovery_time_slots"] = float(
                recovery_time_slots(
                    columns,
                    benign_columns,
                    attack_onset_slot=attack_onset_slot,
                    mcs_tolerance=mcs_tolerance,
                )
            )
    return out


def scenario_rl_kpis(
    attacked_columns: Mapping[str, np.ndarray],
    honest_columns: Mapping[str, np.ndarray],
    *,
    thresholds: Mapping[str, float],
    rue_params: RUEParams,
    hard_guard_attacked_columns: Mapping[str, np.ndarray] | None = None,
    is_hard_guard: bool = False,
) -> dict[str, float]:
    """Sprint R2.1: the per-scenario K1/K2/K4 KPI bundle for one controller.

    ``attacked_columns`` / ``honest_columns`` are the SAME controller's
    defended-leg column bundles on the paired attacked and null legs (both
    carrying the :data:`_KPI_COLUMN_KEYS`). ``hard_guard_attacked_columns``
    is the hard-guard controller's attacked leg for the same seed -- the K4
    quarantine baseline; when the hard guard is not dispatched K4 is ``nan``
    (dropped by the cell bootstrap, never silently zero). The hard guard's
    own K4 is ``0.0`` by construction.

    Returns the seven :data:`_RL_KPI_METRIC_NAMES` values. Torch-free and
    gymnasium-free (the Sprint 8.1 pure-core discipline).
    """
    sat = constraint_satisfaction_rates(attacked_columns, thresholds, honest_columns=honest_columns)
    out: dict[str, float] = {f"k1_sat_{name}": float(sat[name]) for name in CONSTRAINT_NAMES}
    out["k2_intervention_rate"] = float(intervention_rate(attacked_columns))
    out["k2_false_reject_rate_honest"] = float(false_reject_rate(honest_columns))
    if is_hard_guard:
        k4 = 0.0
    elif hard_guard_attacked_columns is None:
        k4 = float("nan")
    else:
        k4 = float(
            delta_rue_good_above_quarantine(
                honest_columns,
                attacked_columns,
                hard_guard_attacked_columns,
                rue_params,
            )
        )
    out["k4_delta_rue_good_above_quarantine"] = k4
    return out


# ---------------------------------------------------------------------------
# Pure stratified cell aggregation (torch-free; unit-testable -- Sprint 8.1 DoD)
# ---------------------------------------------------------------------------


def _bootstrap_block(
    per_seed: Sequence[float],
    *,
    rng_seed: int,
    precision: int,
) -> dict[str, Any]:
    """One metric's ``{mean, ci_lower, ci_upper, per_seed}`` bootstrap block.

    NaN per-seed values are dropped before bootstrapping (a metric that is
    undefined on a scenario -- e.g. recovery time with no benign leg -- does
    not poison the cell mean). An all-NaN / empty vector yields a nan block.
    """
    arr = np.asarray(list(per_seed), dtype=np.float64)
    finite = arr[~np.isnan(arr)]
    ci = paired_bootstrap_ci(
        finite,
        n_resamples=_BOOTSTRAP_RESAMPLES,
        ci_level=_CI_LEVEL,
        rng_seed=rng_seed,
    )
    return {
        "mean": _round(ci.mean, precision),
        "ci_lower": _round(ci.lower, precision),
        "ci_upper": _round(ci.upper, precision),
        "per_seed": [_round(v, precision) for v in arr.tolist()],
    }


def resilient_la_cell(
    *,
    stratum: Mapping[str, str],
    stratify_by: Sequence[str],
    seeds: Sequence[int],
    per_controller_metrics: Mapping[str, Mapping[str, Sequence[float]]],
    oracle_mediated: bool,
    min_seeds_floor: int,
    precision: int = _METRIC_PRECISION,
    attestations: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one stratified cell from per-controller per-seed metric vectors.

    ``per_controller_metrics[controller][metric]`` is the per-seed vector for
    that ``(controller, metric)`` pair, aligned to ``seeds`` (shared across
    controllers -- the pairing that makes the per-seed contrast well defined).
    Each vector is bootstrapped into a ``{mean, ci_lower, ci_upper, per_seed}``
    block with an independent, deterministic RNG stream keyed by
    ``(cell, controller, metric)``.

    A cell with fewer than ``min_seeds_floor`` seeds is emitted but flagged
    ``below_floor: true`` (never silently dropped -- the Sprint 6.1 discipline),
    and its bootstrap CIs are still computed on whatever seeds are present.

    Sprint R2.1: any :data:`_RL_KPI_METRIC_NAMES` vector present in a
    controller's metric mapping is bootstrapped and emitted alongside the
    Sprint-8.1 names (presence-gated so pre-R2.1 callers and fixtures are
    unchanged). ``attestations``, when provided, is emitted verbatim as the
    cell's ``attestations`` block (the K7 non-fabrication pass count).
    """
    cell_key = _stratum_key_str(stratum, stratify_by)
    n_seeds = len(seeds)
    cell: dict[str, Any] = {
        "stratum": {ax: stratum[ax] for ax in stratify_by},
        "n_seeds": n_seeds,
        "seeds": [int(s) for s in seeds],
        "below_floor": bool(n_seeds < int(min_seeds_floor)),
        "oracle_mediated": bool(oracle_mediated),
        "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "ci_level": _round(_CI_LEVEL, precision),
        "controllers": {},
    }
    for controller in sorted(per_controller_metrics):
        metrics = per_controller_metrics[controller]
        block: dict[str, Any] = {}
        # Universal metrics for every controller, plus any nominal-only metric
        # that this controller actually produced (only the nominal leg carries
        # recovery_time_slots -- defended legs omit it by design).
        names = list(_METRIC_NAMES)
        names += [m for m in _NOMINAL_ONLY_METRIC_NAMES if m in metrics]
        # Sprint R2.1: KPI vectors are presence-gated so pre-R2.1 fixtures
        # (and any caller that assembles only the Sprint-8.1 names) emit
        # byte-identically to before.
        names += [m for m in _RL_KPI_METRIC_NAMES if m in metrics]
        for name in names:
            per_seed = metrics.get(name, [])
            rng_seed = _stable_seed(cell_key, controller, name)
            block[name] = _bootstrap_block(per_seed, rng_seed=rng_seed, precision=precision)
        cell["controllers"][controller] = block
    if attestations is not None:
        cell["attestations"] = {str(k): v for k, v in dict(attestations).items()}
    return cell


# ---------------------------------------------------------------------------
# Defended-leg column reconstruction (import-deferred heavy deps)
# ---------------------------------------------------------------------------

#: SINR (dB) low enough that the inner-loop LUT falls back to its most
#: conservative schedulable MCS. ``mcs_from_sinr`` returns the lowest usable
#: (non-reserved) MCS when no row meets the reliability target, so probing here
#: yields the decode model's representable floor without reaching into its
#: private table.
_CONSERVATIVE_MCS_PROBE_SINR_DB = -30.0


def _resolve_conservative_mcs(
    decode_model: Any,
    requested: int,
    *,
    mcs_table_index: int = _MCS_TABLE_INDEX,
) -> int:
    """Effective hard-guard clamp MCS: ``max(requested, table_floor)``.

    The hard guard quarantines to the *most conservative schedulable* MCS. That
    floor is a property of the decode model's table -- the vendored SALAD
    sigmoid table starts at MCS 3, not 0, so a naive ``conservative_mcs=0``
    default is unrepresentable and the exact-match table lookup raises. Rather
    than hardcode a table-specific integer, derive the floor from the model
    itself via the ``DecodeModel`` Protocol (a low-SINR ``mcs_from_sinr`` probe)
    and never clamp below it. A caller that explicitly requests a higher MCS
    keeps it; the default 0 resolves to the true floor for whatever table is in
    use.
    """
    floor = int(
        decode_model.mcs_from_sinr(
            _CONSERVATIVE_MCS_PROBE_SINR_DB, mcs_table_index=int(mcs_table_index)
        )
    )
    return max(int(requested), floor)


def _nominal_columns(columns: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The nominal (no-defense) leg: the recorded host outcome, verbatim.

    Projects the frozen columns down to the defended-column schema so every
    controller feeds the metric bundle an identically shaped dict. Sprint
    R2.1: the KPI columns are synthesized (no guard exists on this leg, so
    ``delta_zt_db == 0.0`` and ``intervened == False`` on every slot).
    """
    out = {key: np.asarray(columns[key]) for key in _SLOT_OUTCOME_KEYS}
    n = int(out["mcs"].shape[0])
    out["delta_zt_db"] = np.zeros(n, dtype=np.float64)
    out["intervened"] = np.zeros(n, dtype=np.bool_)
    return out


def _hard_guard_columns(
    columns: Mapping[str, np.ndarray],
    z_scores: np.ndarray,
    *,
    theta_trust: float,
    conservative_mcs: int,
    conservative_rank: int,
    decode_model: Any,
    scenario_id: str,
    base_seed: int,
) -> dict[str, np.ndarray]:
    """Reconstruct the hard-guard leg's defended columns.

    On ``z_t >= theta_trust`` the guard clamps to ``conservative_mcs`` /
    ``conservative_rank`` and re-decodes at the FROZEN true per-layer SINR with
    the shared decode model (the same physics the env uses); below threshold it
    passes the host outcome through byte-for-byte. The scheduler-driven
    allocation columns (``num_prb`` / ``num_data_symbols`` / ``is_dl_slot`` /
    ``num_allocated_re``) are host-owned and carried through unchanged on both
    branches, matching the env's non-nominal path.

    The decode RNG is seeded by a stable per-scenario tag so the leg is
    byte-reproducible; the stream is deliberately independent of the PPO env's
    stream (a different controller under the same paired leg).

    Sprint R2.1 KPI columns: the hard guard has no residual path, so
    ``delta_zt_db == 0.0`` on every slot; ``intervened`` is exactly the
    quarantine-clamp flag (``z_t >= theta_trust``).
    """
    from verifier.gnb_evidence import parse_per_layer_sinr

    n = int(np.asarray(columns["mcs"]).shape[0])
    z = np.asarray(z_scores, dtype=np.float64).reshape(-1)
    rng = np.random.default_rng(_stable_seed("hard_guard", str(base_seed), scenario_id))
    out: dict[str, list[Any]] = {key: [] for key in (*_SLOT_OUTCOME_KEYS, *_KPI_COLUMN_KEYS)}
    for t in range(n):
        host_mcs = int(np.asarray(columns["mcs"])[t])
        host_rank = int(np.asarray(columns["rank"])[t])
        num_prb = int(np.asarray(columns["num_prb"])[t])
        num_sym = int(np.asarray(columns["num_data_symbols"])[t])
        is_dl = bool(np.asarray(columns["is_dl_slot"])[t])
        num_re = int(np.asarray(columns["num_allocated_re"])[t])
        urllc_present = bool(np.asarray(columns["urllc_packet_present"])[t])
        guarded = bool(t < z.shape[0] and z[t] >= theta_trust)
        if not guarded:
            out["mcs"].append(host_mcs)
            out["rank"].append(host_rank)
            out["decoded"].append(bool(np.asarray(columns["decoded"])[t]))
            out["code_rate"].append(float(np.asarray(columns["code_rate"])[t]))
            out["urllc_deadline_met"].append(bool(np.asarray(columns["urllc_deadline_met"])[t]))
        else:
            per_layer = parse_per_layer_sinr(np.asarray(columns["per_layer_sinr_db_str"])[t])
            outcome = decode_model.decode(
                mcs=int(conservative_mcs),
                per_layer_sinr_db=per_layer,
                rng=rng,
                mcs_table_index=_MCS_TABLE_INDEX,
            )
            urllc_met = (
                bool(outcome.decoded)
                if urllc_present
                else bool(np.asarray(columns["urllc_deadline_met"])[t])
            )
            out["mcs"].append(int(conservative_mcs))
            out["rank"].append(min(int(conservative_rank), host_rank))
            out["decoded"].append(bool(outcome.decoded))
            out["code_rate"].append(float(outcome.code_rate))
            out["urllc_deadline_met"].append(urllc_met)
        out["num_prb"].append(num_prb)
        out["num_data_symbols"].append(num_sym)
        out["is_dl_slot"].append(is_dl)
        out["num_allocated_re"].append(num_re)
        out["urllc_packet_present"].append(urllc_present)
        out["delta_zt_db"].append(0.0)
        out["intervened"].append(guarded)
    return {key: np.asarray(value) for key, value in out.items()}


def _ppo_columns(
    replay: Any,
    policy: Any,
    *,
    env_config: Any,
    reward: Any,
    trust_scorer: Any,
    theta_trust: float,
    rue_params: RUEParams,
    decode_model: Any,
    seed: int,
) -> dict[str, np.ndarray]:
    """Reconstruct a PPO-ZT-LA leg's defended columns via one env rollout.

    Drives :class:`ppo_zt_la.env.ZTLAEnv` over the single scenario with the
    deterministic (Gaussian-mean) policy action, collecting the additive
    ``info["slot_outcome"]`` per slot. This is the env's own frozen-replay
    re-decode -- the driver adds no decode of its own on the PPO path.

    Sprint R2.1 KPI columns: ``delta_zt_db`` is the env's applied bounded
    residual (``info["delta_zt_db"]``); ``intervened`` is the env's own
    non-nominal flag (``not info["nominal"]``), i.e. nonzero residual OR a
    rank cap below nominal OR the probe/hold guards -- exactly the slots the
    env re-decodes instead of passing the host outcome through.
    """
    from ppo_zt_la.env import ZTLAEnv

    env = ZTLAEnv(
        [replay],
        reward=reward,
        trust_scorer=trust_scorer,
        theta_trust=theta_trust,
        rue_params=rue_params,
        cfg=env_config,
        decode_model=decode_model,
        seed=seed,
    )
    obs, _ = env.reset()
    rows: list[Mapping[str, Any]] = []
    delta_zt: list[float] = []
    intervened: list[bool] = []
    terminated = False
    truncated = False
    while not (terminated or truncated):
        raw_action = np.asarray(policy.raw_action(np.asarray(obs, dtype=np.float64)))
        obs, _reward, terminated, truncated, info = env.step(raw_action)
        rows.append(info["slot_outcome"])
        delta_zt.append(float(info["delta_zt_db"]))
        intervened.append(not bool(info["nominal"]))
    out: dict[str, np.ndarray] = {}
    for key in _SLOT_OUTCOME_KEYS:
        out[key] = np.asarray([row[key] for row in rows])
    out["delta_zt_db"] = np.asarray(delta_zt, dtype=np.float64)
    out["intervened"] = np.asarray(intervened, dtype=np.bool_)
    return out


# ---------------------------------------------------------------------------
# Heavy-path helpers: verifier scorer, policy checkpoints, env/reward config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ControllerBundle:
    """Resolved per-controller runtime handles for one dispatch."""

    name: str
    is_ppo: bool
    policy: Any | None
    env_config: Any | None
    reward: Any | None
    reward_params: RUEParams | None


def _verifier_paths(root: Path, name: str, ablation: str, seed: int) -> tuple[Path, Path]:
    base = root / ablation / f"{name}__{ablation}__seed{seed}"
    return base.with_suffix(".pt"), Path(f"{base}.calibration.json")


def _load_theta_trust(calibration_path: Path) -> float:
    if not calibration_path.is_file():
        raise DriverError(
            f"verifier calibration not found: {calibration_path}\n"
            "  Run scripts/03_train_verifier.py to emit the calibration sidecar."
        )
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if "theta_trust" not in payload:
        raise DriverError(f"{calibration_path}: missing 'theta_trust' key")
    return float(payload["theta_trust"])


def _ppo_checkpoint_path(experiment_name: str, variant: str) -> Path:
    """Frozen-policy checkpoint for one trained rung.

    Mirrors the Sprint 7.4 trainer's naming contract exactly
    (``src/ppo_zt_la/train.py``: ``{cfg.name}__{variant}__seed{seed}``),
    so the eval always resolves the checkpoints of the experiment named
    by ``--config`` -- Run-4 checkpoints for the Run-4 leaf, the Run-3
    canonical names for the base config -- rather than a hard-coded
    experiment name.
    """
    return (
        _REPO_ROOT
        / "results"
        / "checkpoints"
        / "ppo_zt_la"
        / variant
        / f"{experiment_name}__{variant}__seed0.pt"
    )


@dataclass(frozen=True)
class _LegSpec:
    """One resolved Part-II leg alias: where its policy actually lives."""

    leg: str
    learner: str  # "ppo" | "dqn"
    config_path: Path
    rung: str

    def provenance(self, checkpoint: Path, env_yaml: Path, reward_yaml: Path) -> dict[str, Any]:
        return {
            "learner": self.learner,
            "config": str(self.config_path),
            "rung": self.rung,
            "checkpoint": str(checkpoint),
            "env_config": env_yaml.name,
            "reward_config": reward_yaml.name,
        }


def _parse_leg_specs(
    overrides: Sequence[str],
    *,
    config_dir: Path,
) -> dict[str, _LegSpec]:
    """Merge ``--leg-spec LEG=LEARNER:CONFIG:RUNG`` overrides over the defaults."""
    specs: dict[str, _LegSpec] = {
        leg: _LegSpec(leg, learner, (config_dir / cfg).resolve(), rung)
        for leg, (learner, cfg, rung) in _PART2_LEG_DEFAULTS.items()
    }
    for raw in overrides:
        head, sep, tail = raw.partition("=")
        parts = tail.split(":")
        if not sep or len(parts) != 3:
            raise DriverError(
                f"--leg-spec {raw!r}: expected LEG=LEARNER:CONFIG:RUNG "
                "(e.g. dqn=dqn:dqn_run5.yaml:dqn_zt_la)"
            )
        leg, (learner, cfg, rung) = head.strip(), [p.strip() for p in parts]
        if leg not in _PART2_LEG_DEFAULTS:
            raise DriverError(
                f"--leg-spec {raw!r}: {leg!r} is not a Part-II alias leg; "
                f"re-pinnable legs: {sorted(_PART2_LEG_DEFAULTS)!r}"
            )
        if learner not in _LEG_LEARNERS:
            raise DriverError(
                f"--leg-spec {raw!r}: learner must be one of {sorted(_LEG_LEARNERS)!r}"
            )
        if not cfg or not rung:
            raise DriverError(f"--leg-spec {raw!r}: empty CONFIG or RUNG")
        cfg_path = Path(cfg)
        if not cfg_path.is_absolute():
            cfg_path = (config_dir / cfg_path).resolve()
        specs[leg] = _LegSpec(leg, learner, cfg_path, rung)
    return specs


def _dqn_checkpoint_path(root: Path, experiment_name: str, variant: str) -> Path:
    """Frozen DQN best checkpoint; mirrors the 05b naming contract exactly
    (``src/ppo_zt_la/dqn.py``: ``{cfg.name}__{variant}__seed{seed}`` under
    ``<root>/<variant>/``)."""
    return root / variant / f"{experiment_name}__{variant}__seed0.pt"


def _resolve_part2_leg(
    spec: _LegSpec,
    *,
    rue_params: RUEParams,
    dqn_checkpoint_root: Path,
) -> tuple[_ControllerBundle, dict[str, Any]]:
    """Resolve one Part-II alias leg to a runnable bundle + provenance dict.

    The leg's env / reward YAMLs come from ITS OWN experiment config's
    ladder rung (extends-resolved), never from the ``--config`` experiment
    -- the whole point of the alias table is that one dispatch carries the
    Run-4, Run-5, and DQN surfaces simultaneously, each under its own
    pinned env/reward pair.
    """
    from ppo_zt_la.env import load_env_config
    from ppo_zt_la.reward import ZTReward, load_reward_weights

    if not spec.config_path.is_file():
        raise DriverError(f"leg {spec.leg!r}: experiment config not found: {spec.config_path}")
    leg_config_dir = spec.config_path.parent

    if spec.learner == "dqn":
        from ppo_zt_la.dqn import DQNConfigError, load_dqn_config
        from ppo_zt_la.policy_runtime import FrozenDQNPolicy

        try:
            leg_cfg = load_dqn_config(spec.config_path)
        except DQNConfigError as exc:
            raise DriverError(f"leg {spec.leg!r}: {spec.config_path}: {exc}") from exc
        rungs = {rung.name: rung for rung in leg_cfg.ladder}
        rung = rungs.get(spec.rung)
        if rung is None:
            raise DriverError(
                f"leg {spec.leg!r}: rung {spec.rung!r} not in {spec.config_path.name} "
                f"ladder; registered: {sorted(rungs)!r}"
            )
        ckpt = _dqn_checkpoint_path(dqn_checkpoint_root, leg_cfg.name, spec.rung)
        if not ckpt.is_file():
            raise DriverError(
                f"DQN checkpoint not found for leg {spec.leg!r}: {ckpt}\n"
                "  Train it first (scripts/05b_train_dqn.py)."
            )
        env_yaml = leg_config_dir / rung.env_config
        reward_yaml = leg_config_dir / rung.reward_config
        policy: Any = FrozenDQNPolicy(ckpt)
    else:
        from ppo_zt_la.policy_runtime import FrozenPolicy
        from ppo_zt_la.train import PPOConfigError, load_ppo_config

        try:
            leg_cfg = load_ppo_config(spec.config_path)
        except PPOConfigError as exc:
            raise DriverError(f"leg {spec.leg!r}: {spec.config_path}: {exc}") from exc
        rungs = {rung.name: rung for rung in leg_cfg.ladder}
        rung = rungs.get(spec.rung)
        if rung is None:
            raise DriverError(
                f"leg {spec.leg!r}: rung {spec.rung!r} not in {spec.config_path.name} "
                f"ladder; registered: {sorted(rungs)!r}"
            )
        ckpt = _ppo_checkpoint_path(leg_cfg.name, spec.rung)
        if not ckpt.is_file():
            raise DriverError(
                f"PPO checkpoint not found for leg {spec.leg!r}: {ckpt}\n"
                "  Train it first (scripts/05_train_ppo_zt_la.py)."
            )
        env_yaml = leg_config_dir / ((getattr(rung, "env_config", None)) or "env.yaml")
        reward_yaml = leg_config_dir / (
            (getattr(rung, "reward_config", None)) or "reward_weights.yaml"
        )
        policy = FrozenPolicy(ckpt)

    env_config = load_env_config(env_yaml)
    weights = load_reward_weights(reward_yaml)
    reward = ZTReward(weights, rue_params)
    bundle = _ControllerBundle(spec.leg, True, policy, env_config, reward, rue_params)
    return bundle, spec.provenance(ckpt, env_yaml, reward_yaml)


def _resolve_controllers(
    controllers: Sequence[str],
    *,
    config_dir: Path,
    ppo_cfg: Any,
    rue_params: RUEParams,
    leg_specs: Mapping[str, _LegSpec] | None = None,
    dqn_checkpoint_root: Path | None = None,
) -> tuple[list[_ControllerBundle], dict[str, Any]]:
    """Load env/reward config and frozen policy for each requested leg.

    ``ppo_cfg`` is the validated ``PPOExperimentConfig`` (extends-resolved
    by ``load_ppo_config``), so leaf configs such as
    ``ppo_zt_la_run4.yaml`` inherit the base ladder's per-rung env /
    reward pins instead of silently falling back to defaults -- the
    ``full_ppo_zt_la`` rung must evaluate under its own bounded-authority
    env and ``reward_weights_full.yaml``, never the base surfaces.

    Sprint R3.4: the Part-II alias legs (``_PART2_LEG_DEFAULTS`` keys)
    resolve through ``leg_specs`` to their OWN experiment config + rung +
    checkpoint tree (Run-4 / Run-5 / DQN in one dispatch); everything the
    resolution decided is returned in the second element for the payload
    provenance block. Legacy registry names resolve exactly as before.
    """
    from ppo_zt_la.env import load_env_config
    from ppo_zt_la.policy_runtime import FrozenPolicy
    from ppo_zt_la.reward import ZTReward, load_reward_weights

    resolved_specs = (
        leg_specs if leg_specs is not None else _parse_leg_specs([], config_dir=config_dir)
    )
    dqn_root = (
        dqn_checkpoint_root
        if dqn_checkpoint_root is not None
        else _REPO_ROOT / "results" / "checkpoints" / "dqn_zt_la"
    )

    rungs = {rung.name: rung for rung in ppo_cfg.ladder}
    bundles: list[_ControllerBundle] = []
    part2_provenance: dict[str, Any] = {}
    for name in controllers:
        if name not in _KNOWN_CONTROLLERS:
            raise DriverError(f"unknown controller {name!r}; known: {sorted(_KNOWN_CONTROLLERS)!r}")
        if name in _PART2_LEG_DEFAULTS:
            bundle, prov = _resolve_part2_leg(
                resolved_specs[name],
                rue_params=rue_params,
                dqn_checkpoint_root=dqn_root,
            )
            bundles.append(bundle)
            part2_provenance[name] = prov
            continue
        if name not in _PPO_CONTROLLERS:
            bundles.append(_ControllerBundle(name, False, None, None, None, None))
            continue
        rung = rungs.get(name)
        env_yaml = config_dir / ((rung.env_config if rung else None) or "env.yaml")
        reward_yaml = config_dir / ((rung.reward_config if rung else None) or "reward_weights.yaml")
        ckpt = _ppo_checkpoint_path(ppo_cfg.name, name)
        if not ckpt.is_file():
            raise DriverError(
                f"PPO checkpoint not found for rung {name!r}: {ckpt}\n"
                "  Train it first (scripts/05_train_ppo_zt_la.py)."
            )
        env_config = load_env_config(env_yaml)
        weights = load_reward_weights(reward_yaml)
        reward = ZTReward(weights, rue_params)
        policy = FrozenPolicy(ckpt)
        bundles.append(_ControllerBundle(name, True, policy, env_config, reward, rue_params))
    return bundles, part2_provenance


# ---------------------------------------------------------------------------
# JSON IO
# ---------------------------------------------------------------------------


def _resolve_tau(
    bundles: Sequence[_ControllerBundle],
    *,
    default: float = 0.1,
    preferred: str | None = None,
) -> float:
    """URLLC BLER target for the deviation / cliff metrics.

    ``tau`` lives on the PPO reward weights (a single source of truth). The
    nominal / hard_guard bundles carry no reward, so this reads it from the
    first PPO rung regardless of controller order and falls back to the
    manuscript default when no PPO rung is present. Order-independence matters:
    ``bundles[0]`` is whatever the caller passed first (often
    ``nominal_no_defense``), whose ``reward`` is ``None``.

    Sprint R3.4: with mixed Part-II legs on the table (``direct_mcs_rl``
    carries the frozen-duals ``reward_weights_fixed`` surface), first-PPO
    order dependence is no longer safe -- ``preferred`` names the headline
    leg (default dispatch: ``full_ppo_zt_la_fch``) whose reward is the KPI
    threshold source when present; absent, behavior is unchanged.
    """
    if preferred is not None:
        for bundle in bundles:
            if bundle.name == preferred and bundle.is_ppo and bundle.reward is not None:
                return float(bundle.reward.weights.reward.tau)
    for bundle in bundles:
        if bundle.is_ppo and bundle.reward is not None:
            return float(bundle.reward.weights.reward.tau)
    return float(default)


def _resolve_kpi_thresholds(
    bundles: Sequence[_ControllerBundle],
    *,
    tau: float,
    preferred: str | None = None,
) -> dict[str, float]:
    """Sprint R2.1: the K1 constraint bounds, from the reward single source.

    ``tau`` is the already-resolved BLER target (:func:`_resolve_tau`). The
    three epsilons live on the PPO reward weights' ``duals`` section
    (``ppo_zt_la.reward.DualAscentConfig``); read them from the first PPO
    rung, order-independent, and fall back to the pinned
    ``DualAscentConfig`` defaults when no PPO rung is dispatched (e.g. a
    ``nominal_no_defense hard_guard``-only run still reports K1).

    Sprint R3.4: ``preferred`` names the headline leg whose duals section
    is the K1 bound source when present (see :func:`_resolve_tau`) -- the
    frozen-duals ``direct_mcs_rl`` leg must never define the table's
    constraint bounds just because it was listed first.
    """

    def _from(bundle: _ControllerBundle) -> dict[str, float]:
        duals = bundle.reward.weights.duals
        return {
            "tau": float(tau),
            "epsilon_tail": float(duals.epsilon_tail),
            "epsilon_fr": float(duals.epsilon_fr),
            "epsilon_osc": float(duals.epsilon_osc),
        }

    if preferred is not None:
        for bundle in bundles:
            if bundle.name == preferred and bundle.is_ppo and bundle.reward is not None:
                return _from(bundle)
    for bundle in bundles:
        if bundle.is_ppo and bundle.reward is not None:
            return _from(bundle)
    return {
        "tau": float(tau),
        "epsilon_tail": float(_DEFAULT_EPSILON_TAIL),
        "epsilon_fr": float(_DEFAULT_EPSILON_FR),
        "epsilon_osc": float(_DEFAULT_EPSILON_OSC),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _resolve_output_dir(output: Path | None) -> Path:
    return output if output is not None else _REPO_ROOT / "results" / "rq3"


# ---------------------------------------------------------------------------
# argparse
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 Sprint 8.1 defended resilient link-adaptation stratified eval. "
            "Emits results/rq3/resilient_la_metrics.json stratified by channel x "
            "attack_family x strength x baseline_controller x traffic_profile, one "
            "sub-block per controller (nominal / hard_guard / PPO-ZT-LA)."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--manifest",
        type=Path,
        help="Frozen-release directory (release.json manifest) to replay.",
    )
    source.add_argument(
        "--vignette-dir",
        type=Path,
        help=(
            "Vignette directory (smoke path only). Mechanism vignettes are "
            "detection-side artifacts and carry no full-schema replay columns, "
            "so this path only exercises stratum formation, never the replay."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml",
        help="PPO experiment config (ladder + split). Defaults to configs/ppo/ppo_zt_la.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output dir for the metrics JSON + emit_summary.json. Defaults to results/rq3/.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=_DEFAULT_OUTPUT_NAME,
        help=f"Metrics JSON filename. Defaults to {_DEFAULT_OUTPUT_NAME}.",
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=list(_DEFAULT_CONTROLLERS),
        help=(
            "Controller legs to evaluate. Defaults to nominal / hard_guard / "
            "full_ppo_zt_la. Sprint R3.4 Part-II alias legs (direct_mcs_rl, "
            "dqn, full_ppo_zt_la_9d, full_ppo_zt_la_fch) resolve through "
            "--leg-spec to their own experiment config + rung + checkpoint "
            "tree, so one dispatch carries Run-4, Run-5, and DQN policies."
        ),
    )
    parser.add_argument(
        "--leg-spec",
        action="append",
        default=[],
        metavar="LEG=LEARNER:CONFIG:RUNG",
        help=(
            "Re-pin a Part-II alias leg (repeatable), e.g. "
            "dqn=dqn:dqn_run5.yaml:dqn_zt_la. CONFIG is resolved relative "
            "to the --config directory unless absolute. Defaults pin the "
            "DEFENSE_PEER_REVIEW.md Part II preamble reading; every "
            "resolved triple is stamped into meta.rl_kpis.part2_legs, and "
            "any re-pin must be recorded in RL_OPTIMIZATION.md."
        ),
    )
    parser.add_argument(
        "--dqn-checkpoint-root",
        type=Path,
        default=_REPO_ROOT / "results" / "checkpoints" / "dqn_zt_la",
        help="DQN checkpoint root. Defaults to results/checkpoints/dqn_zt_la.",
    )
    parser.add_argument(
        "--emit-urllc-surface",
        action="store_true",
        help=(
            "Sprint R2.3 K8 producer (surface-only mode): re-replay the "
            "ATTACKED legs of every urllc-traffic cell for "
            "--urllc-surface-controllers, pool the per-packet deadline "
            "columns, and write <output>/urllc_packet_surface.json for "
            "scripts/10 --fig-urllc-cdf. Reads the release only; NEVER "
            "touches resilient_la_metrics.json, emit_summary.json, or the "
            "_cells checkpoints, so a completed canonical run is preserved "
            "byte-exactly. Roughly (n_urllc_cells / n_cells) x "
            "(n_surface_controllers / (2 x n_controllers)) of a full eval's "
            "replay cost."
        ),
    )
    parser.add_argument(
        "--urllc-surface-controllers",
        nargs="+",
        default=["nominal_no_defense", "hard_guard", "full_ppo_zt_la_fch"],
        help=(
            "Controller legs pooled into the K8 surface (default: the "
            "URLLC_CDF_DEFAULT_CONTROLLERS trio). Part-II alias legs "
            "resolve through --leg-spec as usual."
        ),
    )
    parser.add_argument(
        "--kpi-source-controller",
        type=str,
        default="full_ppo_zt_la_fch",
        help=(
            "Headline leg whose reward surface defines tau and the K1 "
            "epsilon bounds when present (default full_ppo_zt_la_fch); "
            "otherwise the first PPO leg on the table, as before."
        ),
    )
    parser.add_argument(
        "--verifier-root",
        type=Path,
        default=_REPO_ROOT / "results" / "checkpoints" / "verifier",
        help="Verifier checkpoint root. Defaults to results/checkpoints/verifier.",
    )
    parser.add_argument("--verifier-name", type=str, default="full_fusion")
    parser.add_argument("--verifier-ablation", type=str, default="full_fusion")
    parser.add_argument("--verifier-seed", type=int, default=0)
    parser.add_argument(
        "--conservative-mcs",
        type=int,
        default=0,
        help="Hard-guard clamp MCS on quarantine. Defaults to 0 (most conservative).",
    )
    parser.add_argument(
        "--conservative-rank",
        type=int,
        default=1,
        help="Hard-guard clamp rank on quarantine. Defaults to 1.",
    )
    parser.add_argument(
        "--strength-value",
        type=float,
        nargs="+",
        default=None,
        metavar="DB",
        help=(
            "Restrict evaluation to attacked scenarios at these strength value(s) "
            "(e.g. --strength-value 9.0). Collapses the strength axis to the "
            "canonical operating point the figures report; defended-leg metrics "
            "are strength-invariant, so this is near-lossless for the "
            "defended-vs-nominal panel and cuts runtime by an order of magnitude. "
            "Omit to keep every strength."
        ),
    )
    parser.add_argument(
        "--max-scenarios-per-cell",
        type=int,
        default=0,
        help="Cap paired seeds per cell (0 = no cap). Bounds runtime on the full cube.",
    )
    parser.add_argument(
        "--min-seeds-floor",
        type=int,
        default=2,
        help="Cells below this seed count are flagged below_floor (never dropped).",
    )
    parser.add_argument(
        "--dataset-short-sha",
        type=str,
        default=_DEFAULT_DATASET_SHORT_SHA,
        help=f"Expected frozen-release short SHA. Defaults to {_DEFAULT_DATASET_SHORT_SHA}.",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable per-cell shard checkpoint/resume (recompute every cell).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Enumerate cells + write emit_summary.json only; do not replay or score.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Cell enumeration
# ---------------------------------------------------------------------------


def _enumerate_attacked_cells(
    release: Any,
    *,
    stratify_by: Sequence[str],
    strength_values: Sequence[float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Group the release's non-null attacked scenarios into stratified cells.

    Returns ``cell_key -> {"stratum": {...}, "coords": {...}, "entries":
    [entry, ...]}`` where ``coords`` carries the ``(channel, attack, baseline,
    strength_value)`` needed to re-pair honest-vs-attacked legs, and
    ``entries`` are the attacked scenario manifest entries in ascending seed
    order.

    ``strength_values`` optionally restricts enumeration to attacked scenarios
    whose ``strength_value`` matches one of the given values (within a small
    tolerance). This collapses the strength axis to the canonical operating
    point(s) the figures report -- the defended-leg metrics are strength-
    invariant, so the dose-response lives entirely in the nominal leg and the
    full sweep is redundant compute. ``None`` keeps every strength.
    """
    wanted: tuple[float, ...] | None = None
    if strength_values is not None:
        wanted = tuple(float(v) for v in strength_values)
    cells: dict[str, dict[str, Any]] = {}
    for entry in release.scenarios:
        tup = entry.get("scenario_tuple", {})
        attack = str(tup.get("attack") or "null")
        if attack == "null":
            continue
        if wanted is not None:
            sv = tup.get("strength_value")
            if sv is None or not any(abs(float(sv) - w) <= _STRENGTH_MATCH_TOL for w in wanted):
                continue
        stratum = _stratum_of_tuple(tup, stratify_by)
        key = _stratum_key_str(stratum, stratify_by)
        cell = cells.setdefault(
            key,
            {
                "stratum": stratum,
                "coords": {
                    "channel": tup.get("channel"),
                    "attack": attack,
                    "baseline": tup.get("baseline"),
                    "strength_value": tup.get("strength_value"),
                },
                "entries": [],
            },
        )
        cell["entries"].append(entry)
    for cell in cells.values():
        cell["entries"].sort(key=lambda e: int(e.get("scenario_tuple", {}).get("seed", -1)))
    return cells


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _build_summary(
    *,
    args: argparse.Namespace,
    stratify_by: Sequence[str],
    split_cfg: Mapping[str, Any],
    n_cells: int,
    controllers: Sequence[str],
    oracle_mediated: bool | None,
    wall_clock_s: float,
) -> dict[str, Any]:
    return {
        "task": "resilient_la_eval",
        "phase": 8,
        "sprint": "8.1",
        "config": str(args.config),
        "controllers": list(controllers),
        "dataset_short_sha": args.dataset_short_sha,
        "dry_run": bool(args.dry_run),
        "git_commit": _git_commit_hash(),
        "n_cells": int(n_cells),
        "oracle_mediated": oracle_mediated,
        "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
        "ci_level": _round(_CI_LEVEL),
        "split": dict(split_cfg),
        "strength_values": (
            [float(v) for v in args.strength_value] if args.strength_value is not None else None
        ),
        "stratify_by": list(stratify_by),
        "wall_clock_s": _round(wall_clock_s, 3),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.time()

    from dataclasses import asdict

    from ppo_zt_la.train import PPOConfigError, load_ppo_config

    try:
        ppo_cfg = load_ppo_config(args.config)
    except PPOConfigError as exc:
        raise DriverError(f"bad ppo config {args.config}: {exc}") from exc
    split_cfg = asdict(ppo_cfg.split)
    stratify_by = _DEFAULT_STRATIFY_BY
    _validate_stratify_by(stratify_by)
    config_dir = args.config.parent
    output_dir = _resolve_output_dir(args.output)
    cells_dir = output_dir / "_cells"

    # -- vignette smoke path: stratum formation only, never the replay --------
    if args.vignette_dir is not None:
        summary = _build_summary(
            args=args,
            stratify_by=stratify_by,
            split_cfg=split_cfg,
            n_cells=0,
            controllers=args.controllers,
            oracle_mediated=None,
            wall_clock_s=time.time() - started,
        )
        _write_json(output_dir / "emit_summary.json", summary)
        print(
            "vignette-dir is a stratum-formation smoke path only; mechanism "
            "vignettes carry no full-schema replay columns. Use --manifest for "
            "the real defended eval.",
            file=sys.stderr,
        )
        return 0

    try:
        release = load_frozen_release(args.manifest)
    except FrozenReleaseError as exc:
        raise DriverError(f"failed to load frozen release: {exc}") from exc

    cells = _enumerate_attacked_cells(
        release, stratify_by=stratify_by, strength_values=args.strength_value
    )

    # -- dry run: enumerate + provenance only ---------------------------------
    if args.dry_run:
        summary = _build_summary(
            args=args,
            stratify_by=stratify_by,
            split_cfg=split_cfg,
            n_cells=len(cells),
            controllers=args.controllers,
            oracle_mediated=None,
            wall_clock_s=time.time() - started,
        )
        _write_json(output_dir / "emit_summary.json", summary)
        print(f"[dry-run] enumerated {len(cells)} attacked cells; no replay performed.")
        return 0

    # -- heavy path: verifier scorer, policies, replay ------------------------
    from attacks.impact.rue_emitter import _iter_paired_legs_with_tier
    from ppo_zt_la.env import ScenarioReplay, SigmoidDecodeModel
    from ppo_zt_la.train import FrozenVerifierScorer

    rue_params = RUEParams.boccuzzi_example()
    vckpt, vcalib = _verifier_paths(
        args.verifier_root, args.verifier_name, args.verifier_ablation, args.verifier_seed
    )
    scorer = FrozenVerifierScorer(vckpt)
    theta_trust = _load_theta_trust(vcalib)
    decode_model = SigmoidDecodeModel()
    bundles, part2_legs = _resolve_controllers(
        args.urllc_surface_controllers if args.emit_urllc_surface else args.controllers,
        config_dir=config_dir,
        ppo_cfg=ppo_cfg,
        rue_params=rue_params,
        leg_specs=_parse_leg_specs(args.leg_spec, config_dir=config_dir),
        dqn_checkpoint_root=args.dqn_checkpoint_root,
    )
    if part2_legs:
        print("Part-II leg resolution (meta.rl_kpis.part2_legs):")
        for leg, prov in part2_legs.items():
            print(
                f"  {leg}: {prov['learner']} | {Path(prov['config']).name}:{prov['rung']} -> {prov['checkpoint']}"
            )
    window_len = int(ppo_cfg.split.window)
    tau = _resolve_tau(bundles, preferred=args.kpi_source_controller)
    kpi_thresholds = _resolve_kpi_thresholds(bundles, tau=tau, preferred=args.kpi_source_controller)
    # Resolve the hard-guard clamp MCS against the decode model's representable
    # floor once (the vendored SALAD table starts at MCS 3, so the argparse
    # default of 0 clamps up to the true floor rather than raising on lookup).
    conservative_mcs = _resolve_conservative_mcs(decode_model, args.conservative_mcs)
    if conservative_mcs != args.conservative_mcs:
        print(
            f"hard-guard clamp MCS {args.conservative_mcs} is below the decode "
            f"model's schedulable floor; using MCS {conservative_mcs}.",
            file=sys.stderr,
        )

    if not args.no_checkpoint:
        cells_dir.mkdir(parents=True, exist_ok=True)

    def _columns_to_replay(columns: Mapping[str, np.ndarray], scenario_id: str) -> Any:
        return ScenarioReplay.from_columns(
            dict(columns), scenario_id=scenario_id, window=int(split_cfg.get("window", 10))
        )

    def _leg_columns(
        bundle: _ControllerBundle,
        columns: Mapping[str, np.ndarray],
        scenario_id: str,
        seed: int,
    ) -> dict[str, np.ndarray]:
        if bundle.name == "nominal_no_defense":
            return _nominal_columns(columns)
        replay = _columns_to_replay(columns, scenario_id)
        z_scores = np.clip(np.asarray(scorer.score(replay.features), dtype=np.float64), 0.0, 1.0)
        if bundle.name == "hard_guard":
            return _hard_guard_columns(
                columns,
                z_scores,
                theta_trust=theta_trust,
                conservative_mcs=conservative_mcs,
                conservative_rank=args.conservative_rank,
                decode_model=decode_model,
                scenario_id=scenario_id,
                base_seed=seed,
            )
        return _ppo_columns(
            replay,
            bundle.policy,
            env_config=bundle.env_config,
            reward=bundle.reward,
            trust_scorer=scorer,
            theta_trust=theta_trust,
            rue_params=rue_params,
            decode_model=decode_model,
            seed=seed,
        )

    # ---- Sprint R2.3 K8 producer: surface-only mode -----------------------
    # Re-replays ONLY the attacked legs of urllc-traffic cells for the
    # surface controllers and writes urllc_packet_surface.json. Early
    # return: the canonical metrics/emit_summary/_cells artifacts of a
    # completed run are never touched.
    if args.emit_urllc_surface:
        from attacks.impact.defense_artifacts import (
            build_urllc_packet_surface,
            write_urllc_packet_surface,
        )

        surface_legs: dict[str, dict[str, list[dict[str, list[bool]]]]] = {}
        n_scoped = 0
        for cell_key in sorted(cells):
            stratum = cells[cell_key]["stratum"]
            if not str(stratum.get("traffic_profile", "")).startswith("urllc"):
                continue
            n_scoped += 1
            coords = cells[cell_key]["coords"]
            legs = _iter_paired_legs_with_tier(
                release,
                channel=str(coords["channel"]),
                attack=str(coords["attack"]),
                baseline=str(coords["baseline"]),
                tier=None,
                null_attack="null",
                strength_value=coords["strength_value"],
            )
            if args.max_scenarios_per_cell > 0:
                legs = legs[: args.max_scenarios_per_cell]
            channel = str(coords["channel"])
            for seed, _null_cols, atk_cols in legs:
                for bundle in bundles:
                    atk_id = f"{cell_key}|seed={seed}|leg=attacked"
                    cols = _leg_columns(bundle, atk_cols, atk_id, int(seed))
                    surface_legs.setdefault(channel, {}).setdefault(bundle.name, []).append(
                        {
                            key: [bool(v) for v in np.asarray(cols[key]).tolist()]
                            for key in ("urllc_packet_present", "urllc_deadline_met", "decoded")
                        }
                    )
            if n_scoped % 50 == 0:
                print(f"  [urllc surface] {n_scoped} urllc cells replayed...", flush=True)
        surface = build_urllc_packet_surface(
            surface_legs,
            deadline_window_slots=1,
            meta={
                "git_commit": _git_commit_hash(),
                "dataset_short_sha": args.dataset_short_sha,
                "config": str(Path(args.config).resolve()),
                "controllers": [b.name for b in bundles],
                "part2_legs": part2_legs,
                "scope": (
                    "attacked legs only; urllc traffic-profile cells; all "
                    "channels/families/strengths/baselines in the release"
                ),
                "n_urllc_cells_pooled": int(n_scoped),
                "oracle_mediated": bool(scorer.oracle_mediated),
            },
        )
        surface_path = write_urllc_packet_surface(surface, output_dir=output_dir)
        print(
            f"wrote {surface_path} (K8 per-packet surface; {n_scoped} urllc cells x "
            f"{len(bundles)} controllers; canonical metrics artifacts untouched)"
        )
        return 0

    emitted_cells: dict[str, Any] = {}
    for cell_key in sorted(cells):
        shard_path = cells_dir / _cell_shard_name(cell_key)
        if not args.no_checkpoint and shard_path.is_file():
            emitted_cells[cell_key] = json.loads(shard_path.read_text(encoding="utf-8"))
            continue

        coords = cells[cell_key]["coords"]
        legs = _iter_paired_legs_with_tier(
            release,
            channel=str(coords["channel"]),
            attack=str(coords["attack"]),
            baseline=str(coords["baseline"]),
            tier=None,
            null_attack="null",
            strength_value=coords["strength_value"],
        )
        if args.max_scenarios_per_cell > 0:
            legs = legs[: args.max_scenarios_per_cell]

        seeds: list[int] = []
        per_controller: dict[str, dict[str, list[float]]] = {}
        for b in bundles:
            names = list(_METRIC_NAMES) + list(_RL_KPI_METRIC_NAMES)
            if b.name == _NOMINAL_CONTROLLER:
                names += list(_NOMINAL_ONLY_METRIC_NAMES)
            per_controller[b.name] = {name: [] for name in names}
        k7_checked = 0
        k7_passed = 0
        for seed, null_cols, atk_cols in legs:
            seeds.append(int(seed))
            # Sprint R2.1: reconstruct BOTH paired legs for EVERY controller.
            # The Sprint-8.1 optimization (null leg only for the nominal
            # controller) is deliberately reversed: the honest-leg
            # false-reject rate (K2) and the J_FR constraint (K1) are
            # honest-leg quantities by definition, so every defended
            # controller now needs its null-leg reconstruction too.
            atk_legs: dict[str, dict[str, np.ndarray]] = {}
            null_legs: dict[str, dict[str, np.ndarray]] = {}
            for bundle in bundles:
                atk_id = f"{cell_key}|seed={seed}|leg=attacked"
                null_id = f"{cell_key}|seed={seed}|leg=null"
                atk_legs[bundle.name] = _leg_columns(bundle, atk_cols, atk_id, seed)
                null_legs[bundle.name] = _leg_columns(bundle, null_cols, null_id, seed)
            hard_guard_atk = atk_legs.get(_HARD_GUARD_CONTROLLER)
            for bundle in bundles:
                is_nominal = bundle.name == _NOMINAL_CONTROLLER
                atk_leg = atk_legs[bundle.name]
                null_leg = null_legs[bundle.name]
                metrics = scenario_metrics(
                    atk_leg,
                    null_leg if is_nominal else None,
                    tau=tau,
                    rue_params=rue_params,
                    window_len=window_len,
                    include_recovery=is_nominal,
                )
                # K7 (DEF-G4 surfaced): attest goodput non-fabrication on the
                # attacked leg. A violation raises GoodputFabricationError and
                # blocks the emit -- it would be a decode-accounting bug.
                non_fabrication_check(
                    atk_leg,
                    rue_params,
                    leg_id=f"{cell_key}|seed={seed}|controller={bundle.name}",
                )
                k7_checked += 1
                k7_passed += 1
                metrics.update(
                    scenario_rl_kpis(
                        atk_leg,
                        null_leg,
                        thresholds=kpi_thresholds,
                        rue_params=rue_params,
                        hard_guard_attacked_columns=hard_guard_atk,
                        is_hard_guard=bundle.name == _HARD_GUARD_CONTROLLER,
                    )
                )
                for name in per_controller[bundle.name]:
                    per_controller[bundle.name][name].append(metrics[name])

        cell = resilient_la_cell(
            stratum=cells[cell_key]["stratum"],
            stratify_by=stratify_by,
            seeds=seeds,
            per_controller_metrics=per_controller,
            oracle_mediated=bool(scorer.oracle_mediated),
            min_seeds_floor=args.min_seeds_floor,
            attestations={
                "k7_non_fabrication": {"checked": int(k7_checked), "passed": int(k7_passed)}
            },
        )
        emitted_cells[cell_key] = cell
        if not args.no_checkpoint:
            _write_json(shard_path, cell)

    # Pooled K7 attestation count over the emitted cells (resume-safe: a cell
    # loaded from a pre-R2.1 shard simply contributes nothing).
    k7_totals = {"checked": 0, "passed": 0}
    for cell in emitted_cells.values():
        block = cell.get("attestations", {}).get("k7_non_fabrication")
        if isinstance(block, Mapping):
            k7_totals["checked"] += int(block.get("checked", 0))
            k7_totals["passed"] += int(block.get("passed", 0))

    payload = {
        "cells": emitted_cells,
        "meta": {
            "phase": 8,
            "sprint": "8.1",
            "stratify_by": list(stratify_by),
            "controllers": list(args.controllers),
            "theta_trust": _round(theta_trust),
            "tau": _round(tau),
            "window_len": int(window_len),
            "oracle_mediated": bool(scorer.oracle_mediated),
            "bootstrap_resamples": _BOOTSTRAP_RESAMPLES,
            "ci_level": _round(_CI_LEVEL),
            "dataset_short_sha": args.dataset_short_sha,
            "rl_kpis": {
                "sprint": "R2.1",
                "kpi_thresholds": {k: _round(v) for k, v in kpi_thresholds.items()},
                "kpi_source_controller": args.kpi_source_controller,
                "part2_legs": part2_legs,
                "k7_non_fabrication": k7_totals,
            },
        },
    }
    metrics_path = _write_json(output_dir / args.output_name, payload)

    summary = _build_summary(
        args=args,
        stratify_by=stratify_by,
        split_cfg=split_cfg,
        n_cells=len(emitted_cells),
        controllers=args.controllers,
        oracle_mediated=bool(scorer.oracle_mediated),
        wall_clock_s=time.time() - started,
    )
    _write_json(output_dir / "emit_summary.json", summary)
    print(
        f"wrote {metrics_path} ({len(emitted_cells)} cells; "
        f"{sum(int(c.get('n_seeds', 0)) for c in emitted_cells.values())} paired seeds)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
