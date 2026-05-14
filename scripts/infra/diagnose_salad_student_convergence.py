"""Phase 4 Sprint 9.7 Phase B -- standalone SALAD student-convergence
diagnostic and knowledge-distillation-period characterizer.

Why this exists
---------------
Sprint 9.7 Finding 2 root-caused vanilla SALAD's degraded null-leg
BLER to the ``StudentSINREstimator`` *not converging within a run*:
at ``learning_rate_init=1.0`` the per-slot dB-domain gradient step
degenerates into a bimodal ratchet (down-steps railed near -1.9 dB,
the dominant up-step near +0.1 dB) that cannot track the channel's
true SINR inside a ~140-scheduled-slot run. The SALAD paper's
remedy -- knowledge distillation, where a ``TeacherSINREstimator``
periodically *optimizes* the student's learning rate -- is disabled
in the closing-the-loop adapter.

Phase B's first deliverable is to *confirm in the real environment*
that enabling distillation closes the convergence gap **before any
adapter change is committed**, and to produce the evidence the
research lead needs to choose ``knowledge_distillation_period``.

``trace_salad_controller_state.py --enable-teacher`` is the
in-harness confirmation path (full Sionna runner, real LFS shards,
GPU). This script is the *fast, dependency-light* companion: it
exercises the genuine vendored SALAD estimators directly -- no
Sionna, no torch, no GPU, no LFS-pulled data -- so it runs in
seconds in any environment and isolates exactly the estimator
dynamics Finding 2 is about.

Methodology
-----------
This is the SALAD paper's own Fig. 1 / Fig. 2 oracle methodology
(``salad-main/notebooks/meet_salad.ipynb``): a known ground-truth
SINR trajectory drives a closed loop. Each slot, the *real* vendored
``SALAD`` controller (constructed exactly as ``SALADLinkAdapter``
constructs it -- ILLA + ``StudentSINREstimator`` + bias-score +
integral-error, optionally + ``TeacherSINREstimator``) selects an
MCS from its *current SINR estimate*; the HARQ outcome is then drawn
from the *true* BLER -- SALAD's sigmoid model evaluated at the
*true* SINR for the selected MCS. The estimator's job is to track
the true SINR from ACK/NACK alone. Convergence is measured as the
fraction of the initial estimate-to-truth gap the estimator closes
over the run.

The ground-truth-channel model here is SALAD's own sigmoid table
(``third_party/salad/data/bler_table_sigmoid_fit.csv`` via
``link_adaptation.bler_curves.get_salad_sigmoid_params``). That is
deliberately the *same* model the estimator uses internally -- this
isolates the **estimator convergence dynamics** (the Finding 2
defect) from the SALAD-model-vs-true-channel gap, which is a
separate axis the in-harness Sionna trace covers. Read the verdict
accordingly: a leg that does not converge *here* cannot converge in
the harness either, because here the estimator has the easiest
possible channel (its own model is exactly correct).

What it answers
---------------
  * Is ``learning_rate_init=1.0`` the non-converging baseline?
    -> confirms (or refutes) Finding 2's RCA on the real estimator.
  * Do fixed lower learning rates converge? -> shows the gap is
    closable and the defect is the *rate*, not the *mechanism*.
  * For each candidate ``knowledge_distillation_period``:
      - does KD actually FIRE inside the run? (period > scheduled
        slots => KD never runs; the SALAD repo's own KD notebook
        uses period=200, calibrated for its 1000+ slot runs, but
        closing-the-loop runs are ~140 scheduled slots)
      - how much of the gap does it close?
      - what learning rate does the teacher settle on?
      - how many teacher invocations / candidate-student replays
        does it cost? (the wall-clock proxy for the regen-time
        concern the research-design decision must weigh)

This script does NOT pick ``knowledge_distillation_period`` -- that
is the research lead's faithfulness/wall-clock call. It produces the
table that decision is made from.

Read-only: writes no shard, touches no manifest, constructs nothing
on disk except the optional ``--output`` JSON.

Run
---
::

    # Default: cold-start gap (sinr_init 10 dB, true 18 dB), 140
    # scheduled slots, period sweep, 5 HARQ seeds.
    python scripts/infra/diagnose_salad_student_convergence.py

    # Step trajectory (SALAD Fig. 1 style: true SINR jumps mid-run)
    python scripts/infra/diagnose_salad_student_convergence.py \\
        --true-sinr-db 10 --step-to-db 22 --step-at-frac 0.4

    # Sweep custom periods, more seeds, JSON for offline plotting
    python scripts/infra/diagnose_salad_student_convergence.py \\
        --periods 10,20,35,70,140 --n-seeds 10 \\
        --output results/rq1/salad_student_convergence.json

Exit codes: 0 = ran cleanly (read the verdict + table);
2 = could not load the vendored SALAD source / sigmoid table.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Sprint 9.7 claims seed 17 for the teacher / distillation RNG (seeds
# 0-16 are claimed through Sprint 9.6 -- see configs/sweep/v1.yaml
# ``seed_allocation`` and DEVELOPMENT.md Sprint 9 seed-allocation
# block). This diagnostic is read-only and writes no shard, but it
# uses 17 as its base seed so the numbers are consistent with the
# seed the adapter wiring will claim.
_SPRINT_9_7_BASE_SEED = 17

# Closing-the-loop's offline runner schedules a fixed 140 DL slots
# per shard regardless of traffic shape (Sprint 9.7 diagnostic note:
# ``num_re``, the BLER denominator, depends only on the TDD DL/UL
# pattern). The default run length mirrors that so the period sweep
# is calibrated to the real per-shard convergence budget.
_DEFAULT_SCHEDULED_SLOTS = 140

# Closing-the-loop's offline runner shard length. The TDD pattern
# below has period 40 (28 D + 1 S + 11 U); 200 total slots therefore
# yield exactly 140 scheduled DL slots, matching _DEFAULT_SCHEDULED_SLOTS.
_DEFAULT_TOTAL_SLOTS = 200

# The offline runner's TDD slot pattern -- src/harness/offline_runner.py
# SchedulingConfig.tdd_pattern. SALADLinkAdapter.select_mcs early-returns
# on every non-"D" slot (num_allocated_re == 0), so the vendored SALAD
# controller is only invoked on the "D" slots. Critically, the runner
# overwrites state.last_harq_feedback with -1 (MISSING) on every non-DL
# slot -- so the HARQ outcome of the LAST "D" slot in each TDD period is
# clobbered before the next "D" slot's select_mcs call can consume it.
# ``--feedback-pattern harness`` replays exactly this delivery pattern;
# ``immediate`` (the default) keeps the every-slot delta=0 loop so the
# pre-existing diagnostic output is unchanged.
_TDD_PATTERN = ("D",) * 28 + ("S",) + ("U",) * 11

# SALAD repo's own knowledge-distillation notebook hyperparameters
# (salad-main/notebooks/salad_knowledge_distillation.ipynb). These are
# the canonical teacher settings; the diagnostic uses them verbatim so
# the candidate-period sweep is the ONLY axis under test.
_TEACHER_HYPERPARAMS = {
    "cross_validation": True,
    "n_iter_gd": 500,
    "learning_rate": 0.01,
    "beta_regularization": 0.0,
    "opt_over_last_n_samples": 400,
}
# The SALAD KD notebook sweeps these candidate student learning rates.
_CANDIDATE_LEARNING_RATES = np.arange(0.1, 2.0, 0.1)


def _load_salad() -> tuple[Any, Any]:
    """Import the vendored SALAD ``algos`` and ``utils`` via the same
    sanctioned ``ctl._third_party`` entry point the adapter uses.
    """
    from ctl._third_party import import_salad

    return import_salad()


def _load_sigmoid_params() -> Any:
    """Load the canonical PDSCH / table=1 / CBS=2000 SALAD sigmoid
    params -- the same configuration ``_build_controller`` and the
    Sprint 9.5/9.7 diagnostics use.
    """
    from link_adaptation.bler_curves import get_salad_sigmoid_params

    return get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)


def _true_bler(row: int, sinr_db: float, sigmoid_params: Any) -> float:
    """True BLER for one MCS row at one true SINR, using SALAD's
    sigmoid model -- ``1 - sigmoid((sinr - center) / scale)``.

    This is byte-identical to the per-slot BLER ``StudentSINREstimator``
    computes internally (``utils.interpolators.Sigmoid``), evaluated
    at the *true* SINR rather than the estimate. Using the same model
    for the ground-truth channel isolates the estimator's convergence
    dynamics (Finding 2) from the model-vs-channel gap.
    """
    center = float(sigmoid_params["center"][row])
    scale = float(sigmoid_params["scale"][row])
    z = (float(sinr_db) - center) / scale
    likelihood = 1.0 / (1.0 + np.exp(-z))
    bler = 1.0 - likelihood
    # SALAD's Sigmoid clips to (1e-16, 1 - 1e-16); mirror it.
    return float(np.clip(bler, 1e-16, 1.0 - 1e-16))


def _build_true_sinr_trajectory(args: argparse.Namespace, n: int) -> np.ndarray:
    """Construct the ground-truth SINR trajectory of length ``n``.

    Default: a constant true SINR (the ``stationary`` mobility profile
    that is the closing-the-loop sweep default). ``--step-to-db``
    switches to a two-phase step (the SALAD paper's Fig. 1 abrupt-SINR
    test), which stresses tracking speed harder.

    ``n`` is the trajectory length: the scheduled-slot count in
    ``immediate`` feedback mode, or the total TDD-slot count in
    ``harness`` mode (where only the "D" slots are scheduled).
    """
    if args.step_to_db is None:
        return np.full(n, float(args.true_sinr_db), dtype=np.float64)
    step_at = round(float(args.step_at_frac) * n)
    traj = np.full(n, float(args.true_sinr_db), dtype=np.float64)
    traj[step_at:] = float(args.step_to_db)
    return traj


def _make_controller(
    salad_algos: Any,
    salad_utils: Any,
    sigmoid_params: Any,
    *,
    sinr_init_db: float,
    learning_rate_init: float,
    knowledge_distillation_period: int | None,
) -> Any:
    """Construct a vendored ``SALAD`` controller exactly as
    ``SALADLinkAdapter.__init__`` does -- same student estimator, same
    SALAD hyperparameter defaults -- optionally wiring a
    ``TeacherSINREstimator`` + ``knowledge_distillation_period``.

    When ``knowledge_distillation_period`` is ``None`` the student is
    constructed with ``teacher_estimator=None`` -- byte-identical to
    the current production adapter.
    """
    teacher = None
    if knowledge_distillation_period is not None:
        teacher = salad_utils.TeacherSINREstimator(
            sigmoid_params,
            **_TEACHER_HYPERPARAMS,
        )
    student = salad_utils.StudentSINREstimator(
        bler_sigmoid_params=sigmoid_params,
        sinr_init=float(sinr_init_db),
        learning_rate_init=float(learning_rate_init),
        teacher_estimator=teacher,
        knowledge_distillation_period=knowledge_distillation_period,
        candidate_learning_rates=_CANDIDATE_LEARNING_RATES,
    )
    salad = salad_algos.SALAD(
        bler_target=0.1,
        bler_sigmoid_params=sigmoid_params,
        sinr_estimator=student,
        rho_calibration=0.25,
        prob_probe=0.15,
        k_e=0.02,
        score_window=15,
        bler_target_probe=0.95,
    )
    return salad


def _run_closed_loop(
    salad: Any,
    true_sinr: np.ndarray,
    sigmoid_params: Any,
    *,
    seed: int,
    feedback_pattern: str = "immediate",
) -> dict[str, Any]:
    """Drive one ``SALAD`` controller through a closed loop against
    ``true_sinr`` and return the per-slot trace.

    ``feedback_pattern`` selects how HARQ outcomes reach SALAD:

    * ``immediate`` (default) -- every slot is a scheduled DL call and
      slot ``t`` reports slot ``t-1``'s outcome (delta=0). This is the
      pre-Sprint-9.7 behaviour; the diagnostic output is unchanged.
    * ``harness`` -- replays the closing-the-loop offline runner's TDD
      slot pattern (:data:`_TDD_PATTERN`). The vendored SALAD adapter
      early-returns on every non-"D" slot, so SALAD is invoked only on
      the "D" slots; and the runner overwrites ``last_harq_feedback``
      with -1 on every non-DL slot, so the HARQ outcome of the LAST
      "D" slot of each TDD period is clobbered before the next "D"
      slot can consume it. ``true_sinr`` is then a *total*-slot
      trajectory (its "D" entries are the scheduled slots).

    SALAD's probing RNG is the legacy global ``np.random`` (and, when
    a teacher is wired, so is the teacher's ``np.random.permutation``
    / ``np.random.random``) -- exactly as in the real adapter, which
    pins ``np.random.seed(seed)`` at construction. We pin it here too.
    HARQ outcomes are drawn from a *separate* ``np.random.Generator``
    so the channel's ACK/NACK realisation does not consume from -- and
    therefore does not perturb -- the controller's probing/teacher
    stream. This mirrors how the real harness separates channel/HARQ
    RNG from the controller's RNG.
    """
    if feedback_pattern not in ("immediate", "harness"):
        raise ValueError(
            f"feedback_pattern must be 'immediate' or 'harness', got {feedback_pattern!r}"
        )

    np.random.seed(int(seed))  # noqa: NPY002 -- mirrors SALADLinkAdapter
    harq_rng = np.random.default_rng(int(seed) + 10_000)

    n = len(true_sinr)
    est_hist: list[float] = []
    lr_hist: list[float] = []
    mcs_row_hist: list[int] = []
    is_nack_hist: list[int] = []
    is_probe_hist: list[int] = []
    # Length of SALAD's mcs_unackned FIFO after each scheduled call --
    # the direct read-out of feedback-pairing de-sync. In a healthy
    # delta<=1 loop this stays at 1; if it grows, every HARQ outcome
    # SALAD processes is being attributed to an increasingly stale MCS.
    mcs_unackned_len_hist: list[int] = []
    # Per-scheduled-slot HARQ-feedback delivery: 1 == a real ACK/NACK
    # reached SALAD this call, 0 == the carried feedback was -1
    # (MISSING) so SALAD appended an MCS without resolving one.
    harq_delivered_hist: list[int] = []

    if feedback_pattern == "immediate":
        scheduled_mask = [True] * n
    else:
        scheduled_mask = [_TDD_PATTERN[t % len(_TDD_PATTERN)] == "D" for t in range(n)]

    # Harness HARQ convention: -1 == MISSING, 0 == NACK, 1 == ACK. The
    # offline runner carries this between slots via
    # ``state.last_harq_feedback`` and the SALAD adapter inverts it to
    # SALAD's ``is_nack`` (0 == ACK, 1 == NACK), dropping -1.
    last_harq_feedback = -1
    # SALAD's vendored Sigmoid (utils/interpolators.py) saturates by
    # design: when the stale-MCS pairing pushes the estimate to an
    # extreme, ``np.exp`` overflows and the result is clipped to its
    # asymptote -- the clip is the intended behaviour, the RuntimeWarning
    # is spurious. Silence only the overflow class so the table output
    # stays readable; every other floating-point error still raises.
    with np.errstate(over="ignore"):
        for t in range(n):
            if not scheduled_mask[t]:
                # Non-DL slot. The real adapter's select_mcs
                # early-returns WITHOUT consuming ``harq_feedback``; the
                # runner then sets state.last_harq_feedback = -1. So any
                # real outcome the previous "D" slot produced is
                # clobbered here, unseen.
                last_harq_feedback = -1
                continue

            # Invert the carried HARQ feedback to SALAD's is_nack list,
            # byte-identically to SALADLinkAdapter._harq_to_is_nack_list.
            if last_harq_feedback == -1:
                is_nack_list: list[int] = []
            elif last_harq_feedback == 0:
                is_nack_list = [1]  # NACK
            else:
                is_nack_list = [0]  # ACK
            harq_delivered_hist.append(1 if is_nack_list else 0)
            is_nack_hist.extend(is_nack_list)

            mcs_row = int(salad(is_nack=is_nack_list))

            # The selected MCS is transmitted on THIS slot; its outcome
            # is drawn from the true BLER at this slot's true SINR and
            # carried forward (delta=1 in call-sequence terms, exactly
            # as the runner's state.last_harq_feedback does).
            bler = _true_bler(mcs_row, float(true_sinr[t]), sigmoid_params)
            is_nack_outcome = int(harq_rng.random() < bler)
            last_harq_feedback = 0 if is_nack_outcome == 1 else 1

            mcs_row_hist.append(mcs_row)
            est_hist.append(float(salad.sinr_estimator.sinr))
            lr_hist.append(float(salad.sinr_estimator.learning_rate))
            mcs_unackned_len_hist.append(len(salad.mcs_unackned))
            # SALAD records one is_probe flag per scheduled call.
            if salad.is_probe_hist:
                is_probe_hist.append(int(salad.is_probe_hist[-1]))

    # Empirical BLER over the run: NACKs delivered / HARQ outcomes
    # delivered. This counts the outcomes SALAD actually saw -- in
    # ``harness`` mode the per-period dropped outcome is correctly
    # excluded from both numerator and denominator.
    n_harq = len(is_nack_hist)
    empirical_bler = (sum(is_nack_hist) / n_harq) if n_harq else 0.0

    # learning_rate_hist on the estimator records the KD updates; its
    # length minus 1 (the initial entry) is the number of times KD
    # actually changed the rate. n_slots_seen % period counts firings.
    est = salad.sinr_estimator
    kd_fire_count = int(getattr(est, "n_slots_seen", 0)) // (
        int(est.knowledge_distillation_period)
        if np.isfinite(est.knowledge_distillation_period)
        else 1 << 60
    )

    return {
        "seed": int(seed),
        "feedback_pattern": feedback_pattern,
        "n_scheduled_calls": len(mcs_row_hist),
        "est_hist": est_hist,
        "lr_hist": lr_hist,
        "mcs_row_hist": mcs_row_hist,
        "is_nack_hist": is_nack_hist,
        "is_probe_hist": is_probe_hist,
        "mcs_unackned_len_hist": mcs_unackned_len_hist,
        "harq_delivered_hist": harq_delivered_hist,
        "empirical_bler": empirical_bler,
        "kd_fire_count": kd_fire_count,
        "learning_rate_hist": [float(x) for x in est.learning_rate_hist],
        "final_learning_rate": float(est.learning_rate),
    }


def _summarize_leg(runs: list[dict[str, Any]], true_sinr: np.ndarray) -> dict[str, Any]:
    """Aggregate per-seed runs into the convergence-diagnostic summary."""
    true_mean = float(np.mean(true_sinr))
    # Gap-closed fraction per seed: how much of the |init - truth| gap
    # the FINAL estimate closed. <=0 means it ended no closer (or
    # further) than it started.
    gaps_closed: list[float] = []
    final_ests: list[float] = []
    final_gaps: list[float] = []
    blers: list[float] = []
    est_stds: list[float] = []
    kd_fires: list[int] = []
    final_lrs: list[float] = []
    mcs_unackned_finals: list[int] = []
    harq_delivery_rates: list[float] = []
    for r in runs:
        est = r["est_hist"]
        init_gap = abs(est[0] - true_mean)
        final_gap = abs(est[-1] - true_mean)
        gaps_closed.append(1.0 - (final_gap / init_gap) if init_gap > 1e-9 else float("nan"))
        final_ests.append(est[-1])
        final_gaps.append(final_gap)
        blers.append(r["empirical_bler"])
        est_stds.append(statistics.pstdev(est) if len(est) > 1 else 0.0)
        kd_fires.append(r["kd_fire_count"])
        final_lrs.append(r["final_learning_rate"])
        # mcs_unackned FIFO depth at end of run -- 1 is healthy; > 1
        # means SALAD's HARQ outcomes are being paired with stale MCS.
        ml = r.get("mcs_unackned_len_hist") or [1]
        mcs_unackned_finals.append(int(ml[-1]))
        # Fraction of scheduled calls that actually delivered a real
        # ACK/NACK (vs an empty is_nack from a clobbered -1).
        hd = r.get("harq_delivered_hist") or []
        harq_delivery_rates.append((sum(hd) / len(hd)) if hd else 1.0)

    def _mean(xs: list[float]) -> float:
        clean = [x for x in xs if x == x]  # drop NaN
        return statistics.mean(clean) if clean else float("nan")

    return {
        "n_seeds": len(runs),
        "true_sinr_mean_db": true_mean,
        "init_estimate_db": runs[0]["est_hist"][0],
        "gap_closed_fraction_mean": _mean(gaps_closed),
        "gap_closed_fraction_min": min((x for x in gaps_closed if x == x), default=float("nan")),
        "final_estimate_db_mean": _mean(final_ests),
        "final_gap_to_truth_db_mean": _mean(final_gaps),
        "empirical_bler_mean": _mean(blers),
        "estimate_std_db_mean": _mean(est_stds),
        "kd_fire_count": kd_fires[0] if kd_fires else 0,
        "final_learning_rate_mean": _mean(final_lrs),
        "learning_rate_hist": runs[0]["learning_rate_hist"],
        "mcs_unackned_len_final_mean": _mean([float(x) for x in mcs_unackned_finals]),
        "mcs_unackned_len_final_max": max(mcs_unackned_finals, default=1),
        "harq_delivery_rate_mean": _mean(harq_delivery_rates),
    }


def _verdict(leg: str, s: dict[str, Any], scheduled_slots: int) -> str:
    """One-line interpretation of a leg's convergence behaviour."""
    gc = s["gap_closed_fraction_mean"]
    if leg.startswith("distill_period_"):
        period = int(leg.rsplit("_", 1)[1])
        if period > scheduled_slots:
            return (
                f"KD NEVER FIRES: period {period} > {scheduled_slots} "
                "scheduled slots -- identical to distillation OFF."
            )
        if s["kd_fire_count"] == 0:
            return (
                f"KD NEVER FIRES in this run (period {period}) -- " "identical to distillation OFF."
            )
    if gc != gc:  # NaN
        return "no measurable init-to-truth gap (init estimate already at truth)"
    if gc < 0.05:
        return f"NOT CONVERGING: closed only {gc:.0%} of the gap to truth."
    if gc < 0.5:
        return f"weak: closed {gc:.0%} of the gap."
    return f"converging: closed {gc:.0%} of the gap to truth."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone SALAD student-convergence diagnostic. Drives the "
            "real vendored SALAD controller in a closed loop against a "
            "known true SINR and reports whether the student estimator "
            "converges -- at the production learning_rate_init=1.0, at "
            "fixed lower rates, and with knowledge distillation at a "
            "sweep of candidate periods. Read-only; no Sionna/torch/LFS."
        )
    )
    parser.add_argument(
        "--n-slots",
        type=int,
        default=_DEFAULT_SCHEDULED_SLOTS,
        help=(
            "Scheduled slots in the closed loop in 'immediate' feedback "
            f"mode (default {_DEFAULT_SCHEDULED_SLOTS}, the closing-the-loop "
            "per-shard DL-slot count). Ignored in 'harness' mode, which "
            "uses --n-total-slots."
        ),
    )
    parser.add_argument(
        "--feedback-pattern",
        choices=("immediate", "harness"),
        default="immediate",
        help=(
            "How HARQ outcomes reach SALAD. 'immediate' (default): every "
            "slot is a scheduled DL call with delta=0 feedback -- the "
            "pre-Sprint-9.7 behaviour. 'harness': replay the offline "
            "runner's 28D/1S/11U TDD pattern, including the per-period "
            "dropped last-DL-slot HARQ outcome -- this is the in-harness "
            "delivery pattern the Sionna trace actually sees."
        ),
    )
    parser.add_argument(
        "--n-total-slots",
        type=int,
        default=_DEFAULT_TOTAL_SLOTS,
        help=(
            "Total TDD slots in 'harness' feedback mode (default "
            f"{_DEFAULT_TOTAL_SLOTS}; the 28D/1S/11U pattern yields "
            f"{_DEFAULT_TOTAL_SLOTS * 28 // 40} scheduled DL slots). "
            "Ignored in 'immediate' mode."
        ),
    )
    parser.add_argument(
        "--sinr-init-db",
        type=float,
        default=10.0,
        help="Student cold-start SINR estimate (default 10.0, the salad.yaml value).",
    )
    parser.add_argument(
        "--true-sinr-db",
        type=float,
        default=18.0,
        help=(
            "Ground-truth channel SINR (default 18.0 -- an 8 dB "
            "channel-better-than-cold-start gap for the estimator to close)."
        ),
    )
    parser.add_argument(
        "--step-to-db",
        type=float,
        default=None,
        help=(
            "If set, the true SINR steps to this value partway through "
            "the run (SALAD paper Fig. 1 abrupt-SINR test). Default: "
            "constant true SINR."
        ),
    )
    parser.add_argument(
        "--step-at-frac",
        type=float,
        default=0.4,
        help="Fraction of the run at which --step-to-db takes effect (default 0.4).",
    )
    parser.add_argument(
        "--periods",
        default="10,20,35,70,140,200",
        help=(
            "Comma-separated knowledge_distillation_period candidates to "
            "sweep (default 10,20,35,70,140,200). 200 is the SALAD repo's "
            "own KD-notebook value -- included to show it never fires in a "
            "140-slot run."
        ),
    )
    parser.add_argument(
        "--fixed-lrs",
        default="1.0,0.3,0.1",
        help=(
            "Comma-separated fixed learning_rate_init values to test with "
            "distillation OFF (default 1.0,0.3,0.1). 1.0 is the production "
            "value; 0.3 is the SALAD KD-notebook starting point."
        ),
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Number of HARQ-realisation seeds to average over (default 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON path for the full per-slot traces + summaries.",
    )
    args = parser.parse_args(argv)

    try:
        salad_algos, salad_utils = _load_salad()
    except ImportError as exc:
        print(
            f"error: could not import the vendored SALAD source: {exc}\n"
            "Initialize third_party/salad (git submodule update --init "
            "--recursive, or bash scripts/infra/sync_third_party.sh).",
            file=sys.stderr,
        )
        return 2
    try:
        sigmoid_params = _load_sigmoid_params()
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: could not load the SALAD sigmoid table: {exc}", file=sys.stderr)
        return 2

    fixed_lrs = [float(x) for x in args.fixed_lrs.split(",") if x.strip()]
    periods = [int(x) for x in args.periods.split(",") if x.strip()]
    seeds = [_SPRINT_9_7_BASE_SEED + i for i in range(int(args.n_seeds))]

    # Trajectory length: scheduled-slot count in immediate mode, total
    # TDD-slot count in harness mode (where only "D" slots are calls).
    harness_mode = args.feedback_pattern == "harness"
    n_trajectory = int(args.n_total_slots) if harness_mode else int(args.n_slots)
    true_sinr = _build_true_sinr_trajectory(args, n_trajectory)
    n_scheduled = (
        sum(1 for t in range(n_trajectory) if _TDD_PATTERN[t % len(_TDD_PATTERN)] == "D")
        if harness_mode
        else n_trajectory
    )

    traj_desc = (
        f"constant {args.true_sinr_db:.1f} dB"
        if args.step_to_db is None
        else (
            f"step {args.true_sinr_db:.1f} -> {args.step_to_db:.1f} dB "
            f"at slot {round(args.step_at_frac * n_trajectory)}"
        )
    )

    print("=" * 88)
    print("SALAD student-convergence diagnostic (Sprint 9.7 Phase B)")
    if harness_mode:
        print(
            f"  feedback pattern: HARNESS (28D/1S/11U TDD)   "
            f"total slots: {n_trajectory}   scheduled DL slots: {n_scheduled}"
        )
        print(
            "  -> SALAD invoked on D slots only; the last D slot's HARQ "
            "outcome per period is clobbered by the runner's -1 carry."
        )
    else:
        print(f"  feedback pattern: IMMEDIATE (delta=0)   scheduled slots: {n_scheduled}")
    print(f"  cold-start estimate: {args.sinr_init_db:.1f} dB   true SINR: {traj_desc}")
    print(
        f"  HARQ seeds: {seeds[0]}..{seeds[-1]} ({len(seeds)})   "
        f"true SINR mean: {float(np.mean(true_sinr)):.2f} dB"
    )
    print(
        "  ground-truth channel model = SALAD's own sigmoid table "
        "(isolates estimator convergence; see module docstring)"
    )
    print("=" * 88)

    # Fixed-LR legs (distillation OFF) followed by distillation legs
    # at learning_rate_init=1.0 (the production cold-start rate KD is
    # meant to tune away).
    legs: list[tuple[str, int | None, float]] = [(f"fixed_lr_{lr:g}", None, lr) for lr in fixed_lrs]
    legs += [(f"distill_period_{p}", p, 1.0) for p in periods]
    summaries: dict[str, dict[str, Any]] = {}
    json_legs: list[dict[str, Any]] = []
    print(
        f"  {'leg':<22} {'gap closed':>11} {'final est':>11} "
        f"{'final gap':>10} {'BLER':>7} {'est std':>8} {'KD fires':>9} "
        f"{'final lr':>9} {'unack':>7} {'harq%':>7}"
    )
    print("  " + "-" * 102)
    for leg, period, lr in legs:
        runs = [
            _run_closed_loop(
                _make_controller(
                    salad_algos,
                    salad_utils,
                    sigmoid_params,
                    sinr_init_db=args.sinr_init_db,
                    learning_rate_init=lr,
                    knowledge_distillation_period=period,
                ),
                true_sinr,
                sigmoid_params,
                seed=seed,
                feedback_pattern=args.feedback_pattern,
            )
            for seed in seeds
        ]
        s = _summarize_leg(runs, true_sinr)
        summaries[leg] = s
        gc = s["gap_closed_fraction_mean"]
        gc_str = f"{gc:>10.1%}" if gc == gc else "       n/a"
        print(
            f"  {leg:<22} {gc_str} "
            f"{s['final_estimate_db_mean']:>10.2f} "
            f"{s['final_gap_to_truth_db_mean']:>10.2f} "
            f"{s['empirical_bler_mean']:>7.3f} "
            f"{s['estimate_std_db_mean']:>8.2f} "
            f"{s['kd_fire_count']:>9d} "
            f"{s['final_learning_rate_mean']:>9.2f} "
            f"{s['mcs_unackned_len_final_mean']:>7.1f} "
            f"{s['harq_delivery_rate_mean']:>7.1%}"
        )
        json_legs.append(
            {
                "leg": leg,
                "knowledge_distillation_period": period,
                "learning_rate_init": lr,
                "summary": s,
                "runs": runs,
            }
        )
    print("  " + "-" * 102)
    print()

    # ------------------------------------------------------------------
    # Verdict.
    # ------------------------------------------------------------------
    print("VERDICT")
    print("-" * 88)
    for leg, _period, _lr in legs:
        print(f"  {leg:<22} {_verdict(leg, summaries[leg], n_scheduled)}")
    print()

    # Headline interpretation: the production baseline vs the best
    # distillation leg that actually fires.
    prod_leg = "fixed_lr_1"
    prod = summaries.get(prod_leg)
    firing = {
        leg: s
        for leg, s in summaries.items()
        if leg.startswith("distill_period_") and s["kd_fire_count"] > 0
    }
    print("HEADLINE")
    print("-" * 88)
    if prod is not None:
        gc = prod["gap_closed_fraction_mean"]
        if harness_mode:
            unack = prod["mcs_unackned_len_final_mean"]
            unack_max = prod["mcs_unackned_len_final_max"]
            hd = prod["harq_delivery_rate_mean"]
            print(
                f"  Production baseline (learning_rate_init=1.0, distillation "
                f"OFF) under the HARNESS feedback pattern: closes {gc:.0%} of "
                f"the init-to-truth gap."
            )
            print(
                f"  SALAD's mcs_unackned FIFO ends at depth "
                f"{unack:.1f} (max {unack_max}) instead of 1, and only "
                f"{hd:.0%} of scheduled calls delivered a real ACK/NACK."
            )
            if unack > 1.5 or hd < 0.99:
                print(
                    "  => This reproduces the in-harness Finding 2 "
                    "non-convergence, and localises it: the last DL slot of "
                    "each TDD period has its HARQ outcome clobbered by the "
                    "runner's -1 carry before SALAD can consume it, so "
                    "mcs_unackned grows unbounded (~1 per period) and every "
                    "HARQ outcome is paired with an increasingly stale MCS. "
                    "The root cause is the HARQ-feedback wiring, NOT the "
                    "learning-rate ratchet -- compare this leg's gap-closed "
                    "against the same leg under --feedback-pattern immediate."
                )
            else:
                print(
                    "  => mcs_unackned stayed healthy and HARQ delivery was "
                    "near-complete; the harness feedback pattern alone does "
                    "not explain Finding 2 here. Re-check the TDD pattern / "
                    "scheduled-slot count against the failing cell."
                )
        else:
            print(
                f"  Production baseline (learning_rate_init=1.0, distillation "
                f"OFF): closes {gc:.0%} of the init-to-truth gap. "
                + (
                    "This confirms Sprint 9.7 Finding 2 -- the student does "
                    "not converge within the run."
                    if gc == gc and gc < 0.5
                    else "Finding 2 is NOT reproduced under these parameters "
                    "(immediate feedback, channel == SALAD's own sigmoid "
                    "model). Re-run with --feedback-pattern harness to test "
                    "whether the TDD HARQ-delivery pattern is the actual "
                    "cause."
                )
            )
    if firing:
        best_leg = max(firing, key=lambda k: (firing[k]["gap_closed_fraction_mean"] or -1))
        best = firing[best_leg]
        print(
            f"  Best distillation leg that actually fires: {best_leg} -- "
            f"closes {best['gap_closed_fraction_mean']:.0%} of the gap, "
            f"teacher settles learning rate near "
            f"{best['final_learning_rate_mean']:.2f}, KD fires "
            f"{best['kd_fire_count']}x over the run."
        )
        print(
            "  knowledge_distillation_period is a RESEARCH-DESIGN decision "
            "(faithfulness vs regen wall-clock) owned by the research lead, "
            "NOT this script. The table above is the evidence: a smaller "
            "period closes the gap sooner but pays more teacher invocations "
            "(each = one cross-validation knot-fit + "
            f"{len(_CANDIDATE_LEARNING_RATES)} candidate-student replays)."
        )
    else:
        print(
            "  No swept period fired within the run length -- every "
            "candidate period exceeds the scheduled-slot count. Lower "
            "--periods (or raise --n-slots) to characterise a firing "
            "configuration."
        )
    print()
    print(
        "  Next step: confirm the same conclusion in-harness with\n"
        "    python scripts/infra/trace_salad_controller_state.py "
        "--channel tdl_d --baseline salad --enable-teacher \\\n"
        "        --knowledge-distillation-period <chosen>\n"
        "  before committing the salad.yaml period value."
    )

    if args.output is not None:
        payload = {
            "sprint": "9.7-phase-b",
            "feedback_pattern": args.feedback_pattern,
            "n_slots": int(args.n_slots),
            "n_total_slots": int(args.n_total_slots),
            "n_scheduled_slots": int(n_scheduled),
            "sinr_init_db": float(args.sinr_init_db),
            "true_sinr_trajectory_desc": traj_desc,
            "true_sinr_mean_db": float(np.mean(true_sinr)),
            "seeds": seeds,
            "teacher_hyperparams": _TEACHER_HYPERPARAMS,
            "candidate_learning_rates": [float(x) for x in _CANDIDATE_LEARNING_RATES],
            "legs": json_legs,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote JSON report to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
