"""Training-diagnostics KPIs K5/K6 (Sprint R2.2).

Single authority for the ``training_diagnostics.json`` artifact that
every learner trainer emits alongside its checkpoint + provenance pair:

* **K5 -- policy action entropy at convergence.**
  :func:`policy_action_entropy_from_log_std` computes the closed-form
  differential entropy of the diagonal-Gaussian policy from the
  state-independent (and already clamped) ``ln sigma`` head at the
  selected checkpoint. The DQN learner has no Gaussian head; its K5
  analog is the ``epsilon_final`` exploration endpoint, carried in the
  same schema.
* **K6 -- convergence iteration + learning-curve stability.**
  :func:`convergence_iteration_from_eval_history` (first deterministic
  eval at which the run was feasible, ``None`` = never converged) and
  :func:`auc_learning_curve_from_eval_history` (iteration-normalized
  trapezoidal AUC of the eval objective, a training-stability proxy).
  Both were introduced as the R1.3 DQN pure functions and are lifted
  here so the PPO and DQN trainers consume one implementation;
  :mod:`ppo_zt_la.dqn` re-exports thin delegating wrappers for
  backward compatibility.

One schema, both learners (the Part II K5/K6 acceptance)
--------------------------------------------------------
:func:`build_training_diagnostics` assembles the payload with a single
pinned key set (:data:`TRAINING_DIAGNOSTICS_KEYS`) regardless of
learner. Learner-inapplicable K5 fields are carried as JSON ``null``
(``policy_action_entropy`` for DQN, ``epsilon_final`` for PPO), and
exactly one of the two must be populated -- enforced fail-loud so a
trainer can never silently emit a diagnostics file with no K5 signal.
:func:`validate_training_diagnostics` pins the key-set identity, and
:func:`write_training_diagnostics` owns the byte-stable serialization
(``sort_keys=True, indent=2``, trailing newline) shared with the
provenance contract.

Import discipline
-----------------
This module is pure stdlib (``json`` / ``math`` / ``pathlib``): no
torch, no numpy, no gymnasium. ``ppo_zt_la.train`` imports it at module
load, so it must stay import-light per the package contract
(OFFLINE_DEFENSE.md Sec. 0.5). Callers extract the ``ln sigma`` floats
from their tensors before calling in.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "DIAGNOSTICS_SCHEMA_VERSION",
    "TRAINING_DIAGNOSTICS_KEYS",
    "TrainingDiagnosticsError",
    "auc_learning_curve_from_eval_history",
    "build_training_diagnostics",
    "convergence_iteration_from_eval_history",
    "policy_action_entropy_from_log_std",
    "validate_training_diagnostics",
    "write_training_diagnostics",
]


class TrainingDiagnosticsError(RuntimeError):
    """A training-diagnostics payload could not be built or validated."""


#: Bumped only on a breaking key-set change; additive fields require a bump
#: too, because the key-set identity below is exact (schema drift between
#: learners is the regression this module exists to prevent).
DIAGNOSTICS_SCHEMA_VERSION = 1

#: The pinned key set every learner's ``training_diagnostics.json`` carries.
#: Identical across learners by construction: learner-inapplicable K5
#: fields are present with JSON ``null`` values, never absent.
TRAINING_DIAGNOSTICS_KEYS: tuple[str, ...] = (
    "auc_learning_curve",
    "best",
    "convergence_iteration",
    "epsilon_final",
    "iterations_run",
    "learner",
    "n_evals",
    "name",
    "policy_action_entropy",
    "schema_version",
    "seed",
    "task",
    "variant",
)

# 0.5 * ln(2 * pi * e): the per-component entropy constant of a unit-variance
# Gaussian; the full closed form adds ln(sigma_i) per component.
_HALF_LOG_TWO_PI_E = 0.5 * (1.0 + math.log(2.0 * math.pi))


# ---------------------------------------------------------------------------
# K5 -- policy action entropy at convergence
# ---------------------------------------------------------------------------


def policy_action_entropy_from_log_std(log_std: Sequence[float]) -> float:
    """Closed-form diagonal-Gaussian differential entropy (K5).

    ``H = sum_i 0.5 * ln(2 pi e sigma_i^2) = D * 0.5 * ln(2 pi e) +
    sum_i ln(sigma_i)`` in nats -- the same closed form the PPO entropy
    bonus optimizes (LOLLA Eq. 15), evaluated once at the selected
    checkpoint from the state-independent ``ln sigma`` head.

    Parameters
    ----------
    log_std
        Per-component ``ln sigma`` values, **already clamped** to the
        actor's ``[log_std_min, log_std_max]`` band (the caller reads
        them through the same clamp the policy applies at query time,
        so the reported entropy is the entropy of the deployed policy,
        not of the raw parameter).
    """
    values = [float(v) for v in log_std]
    if not values:
        raise TrainingDiagnosticsError("log_std must be non-empty to compute policy entropy")
    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise TrainingDiagnosticsError(f"log_std[{i}] is not finite: {v!r}")
    return len(values) * _HALF_LOG_TWO_PI_E + math.fsum(values)


# ---------------------------------------------------------------------------
# K6 -- convergence iteration + learning-curve AUC (lifted from R1.3)
# ---------------------------------------------------------------------------


def convergence_iteration_from_eval_history(
    eval_history: list[dict[str, Any]],
) -> int | None:
    """First deterministic-eval iteration at which the run was feasible.

    ``None`` when no eval point satisfied the feasibility tolerance --
    the K6 "never converged" signal, serialized as JSON ``null``.
    """
    for entry in eval_history:
        if bool(entry.get("feasible", False)):
            return int(entry["iteration"])
    return None


def auc_learning_curve_from_eval_history(
    eval_history: list[dict[str, Any]],
) -> float | None:
    """Iteration-normalized trapezoidal AUC of the eval objective.

    With two or more eval points this is the trapezoid integral of
    ``objective`` over ``iteration`` divided by the iteration span (a
    span-invariant mean-objective analog); with exactly one point it is
    that point's objective; with none it is ``None``. Computed manually
    (no ``np.trapezoid``) so the value is bit-reproducible across numpy
    versions.
    """
    points = [(int(e["iteration"]), float(e["objective"])) for e in eval_history]
    if not points:
        return None
    if len(points) == 1:
        return points[0][1]
    area = 0.0
    for (it0, obj0), (it1, obj1) in itertools.pairwise(points):
        if it1 <= it0:
            raise TrainingDiagnosticsError(
                f"eval_history iterations must be strictly increasing; got {it0} -> {it1}"
            )
        area += 0.5 * (obj0 + obj1) * float(it1 - it0)
    span = float(points[-1][0] - points[0][0])
    return area / span


# ---------------------------------------------------------------------------
# The unified payload
# ---------------------------------------------------------------------------


def _round_or_none(value: float | None, precision: int) -> float | None:
    return None if value is None else round(float(value), int(precision))


def build_training_diagnostics(
    *,
    task: str,
    learner: str,
    name: str,
    variant: str,
    seed: int,
    eval_history: list[dict[str, Any]],
    best: Mapping[str, Any],
    iterations_run: int,
    metric_precision: int,
    policy_action_entropy: float | None = None,
    epsilon_final: float | None = None,
) -> dict[str, Any]:
    """Assemble the unified ``training_diagnostics.json`` payload.

    Exactly one of ``policy_action_entropy`` (Gaussian-policy learners;
    K5) and ``epsilon_final`` (epsilon-greedy learners; the K5 analog)
    must be provided; the other rides as ``None`` so the emitted key set
    is identical across learners. K6 (``convergence_iteration``,
    ``auc_learning_curve``) is derived here from ``eval_history`` so no
    trainer can drift on the definition.
    """
    if (policy_action_entropy is None) == (epsilon_final is None):
        raise TrainingDiagnosticsError(
            "exactly one of policy_action_entropy (Gaussian K5) and epsilon_final "
            "(epsilon-greedy K5 analog) must be provided; got "
            f"policy_action_entropy={policy_action_entropy!r}, epsilon_final={epsilon_final!r}"
        )
    prec = int(metric_precision)
    if prec < 1:
        raise TrainingDiagnosticsError(f"metric_precision must be >= 1; got {metric_precision}")
    auc = auc_learning_curve_from_eval_history(eval_history)
    payload: dict[str, Any] = {
        "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "task": str(task),
        "learner": str(learner),
        "name": str(name),
        "variant": str(variant),
        "seed": int(seed),
        "policy_action_entropy": _round_or_none(policy_action_entropy, prec),
        "epsilon_final": _round_or_none(epsilon_final, prec),
        "convergence_iteration": convergence_iteration_from_eval_history(eval_history),
        "auc_learning_curve": _round_or_none(auc, prec),
        "n_evals": len(eval_history),
        "iterations_run": int(iterations_run),
        "best": dict(best),
    }
    validate_training_diagnostics(payload)
    return payload


def validate_training_diagnostics(payload: Mapping[str, Any]) -> None:
    """Fail loud unless ``payload`` carries exactly the pinned key set.

    This is the cross-learner schema gate: PPO and DQN must emit an
    identical key set, so any drift (a missing K5 field, a
    learner-private extra) is rejected here rather than discovered at
    table-assembly time in Phase R3.
    """
    keys = tuple(sorted(payload.keys()))
    if keys != TRAINING_DIAGNOSTICS_KEYS:
        missing = sorted(set(TRAINING_DIAGNOSTICS_KEYS) - set(keys))
        extra = sorted(set(keys) - set(TRAINING_DIAGNOSTICS_KEYS))
        raise TrainingDiagnosticsError(
            "training-diagnostics payload key set does not match the pinned schema "
            f"(version {DIAGNOSTICS_SCHEMA_VERSION}); missing={missing}, extra={extra}"
        )
    if payload["schema_version"] != DIAGNOSTICS_SCHEMA_VERSION:
        raise TrainingDiagnosticsError(
            f"schema_version {payload['schema_version']!r} != {DIAGNOSTICS_SCHEMA_VERSION}"
        )
    if not str(payload["learner"]):
        raise TrainingDiagnosticsError("learner must be a non-empty string")
    if (payload["policy_action_entropy"] is None) == (payload["epsilon_final"] is None):
        raise TrainingDiagnosticsError(
            "exactly one of policy_action_entropy and epsilon_final must be non-null"
        )
    if not isinstance(payload["best"], Mapping):
        raise TrainingDiagnosticsError("best must be a mapping (the trainer's best record)")
    n_evals = int(payload["n_evals"])
    conv = payload["convergence_iteration"]
    if n_evals == 0 and conv is not None:
        raise TrainingDiagnosticsError(
            f"convergence_iteration={conv!r} is impossible with n_evals=0"
        )


def write_training_diagnostics(path: Path | str, payload: Mapping[str, Any]) -> Path:
    """Validate and write ``payload`` byte-stably; return the path.

    Byte-stable JSON per the repo contract: ``sort_keys=True, indent=2``,
    trailing newline -- the same serialization the provenance JSON uses,
    so fixed-seed re-runs are byte-identical.
    """
    validate_training_diagnostics(payload)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(payload), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return out
