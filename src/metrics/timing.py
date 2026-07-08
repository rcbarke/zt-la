"""Runtime / compute-envelope timing metrics (Phase 8 Sprint 8.3).

Pure, torch-free primitives for the RQ5 *compute envelope*: a
high-resolution per-stage forward-compute timer plus a deterministic
percentile summarizer. The Sprint-8.3 driver
(``scripts/08_eval_timing_compute.py``) wraps the three inference stages
of the ZT-LA defended path in :func:`time_call` and reduces the raw
nanosecond samples with :func:`summarize_latency`:

* **feature extraction** -- ``ScenarioReplay.from_columns`` (verifier
  feature + gNB-evidence build); a *batched-per-scenario* numpy pass, so
  its per-slot number is an amortization (total / ``n_slots``).
* **verifier** -- ``FrozenVerifierScorer.score`` (frozen Phase-5 MoE
  forward over the whole scenario feature matrix); also batched, also
  amortized. This stage is ``oracle_mediated`` on the v1 release
  (``OFFLINE_DEFENSE.md`` Sec. 0.2): its evidence is the oracle SINR /
  four-stage-scheduler stand-in, so the number Foresight will re-measure
  under real cuSense DMRS evidence differs, and every timing artifact
  carries the flag.
* **policy** -- ``FrozenPolicy.raw_action`` (deterministic Gaussian-mean
  actor forward); a genuine *per-slot* call in the ``ZTLAEnv`` loop, so
  its number is direct, not amortized.

What this module deliberately does NOT measure
----------------------------------------------
This is a **compute envelope on the eval host**, not wall-clock slot
fidelity. The offline harness has no instrumented slot execution -- the
100 ms shard is a ``mu = 1`` numerology interpretation, not an
instrumented execution-time claim (``OFFLINE_DEFENSE.md`` Sprint 8.3;
Closing the Loop Sec. IV). There is no fronthaul, no E2AP/E3 transport,
no scheduler-grant round trip, and no GPU-resident inline path in scope.
Live-timing (sub-500 us slot budgets, the four-backend progression) is
the entirety of the Foresight/ACAR online tier; the natural online
reference point is LOLLA's measured sub-500 us closed-loop latency
(arXiv:2606.23110 Sec. V-G, Table IV). :func:`compute_envelope_disclaimers`
is the single source of truth for that honesty framing, imported by the
driver and asserted by the Sprint-8.3 tests so the disclaimer can never
silently drift out of the emitted JSON.

Import discipline
-----------------
``import metrics.timing`` stays numpy-only: no torch, no gymnasium, no
Sionna. The heavy callables (the verifier forward, the actor forward,
the feature build) are supplied by the driver as zero-argument closures;
this module only times and summarizes them, so it unit-tests on a
CPU-only host without the LFS archive or a trained checkpoint.

References
----------
* ``OFFLINE_DEFENSE.md`` Sprint 8.3 (compute envelope, live-timing
  deferred), Sec. 0.2 (oracle-mediated evidence), Sec. 9 (reproducibility
  spine: byte-stable JSON, oracle-mediation flagged).
* Closing the Loop Sec. IV / Sec. VII -- the offline harness has no
  instrumented wall-clock slot execution.
* LOLLA (arXiv:2606.23110) Sec. V-G / Table IV -- the online sub-500 us
  latency result this offline envelope defers to.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter_ns

import numpy as np

__all__ = [
    "STAGE_NAMES",
    "TimingError",
    "compute_envelope_disclaimers",
    "feature_extraction_latency",
    "per_slot_amortized_ns",
    "policy_latency",
    "summarize_latency",
    "time_call",
    "verifier_latency",
]

#: The three inference stages of the ZT-LA defended path, in data-path
#: order. ``feature_extraction`` and ``verifier`` are batched-per-scenario
#: (their per-slot summary is amortized); ``policy`` is per-slot.
STAGE_NAMES: tuple[str, ...] = ("feature_extraction", "verifier", "policy")

#: Nanoseconds per microsecond (the reporting unit; medians/p95/p99 are
#: emitted in microseconds to match LOLLA's Table IV reporting scale).
_NS_PER_US: float = 1000.0

#: Fixed rounding precision for byte-stable JSON (matches the ASR/defense
#: emit precision so two runs produce byte-identical summaries).
_DEFAULT_PRECISION: int = 6


class TimingError(RuntimeError):
    """Fail-loud timing error (empty sample, non-finite, bad repeat count).

    Raised rather than returning a sentinel so a mis-wired driver stage
    surfaces immediately instead of silently emitting a NaN latency.
    """


def compute_envelope_disclaimers() -> tuple[str, ...]:
    """The honesty framing every timing artifact must carry, verbatim.

    Single source of truth for the RQ5 scope statement so the driver's
    emitted JSON and the Sprint-8.3 tests reference the same strings; a
    test asserts these appear in ``timing_compute_metrics.json`` (the
    disclaimer can never be dropped without breaking a gate).
    """
    return (
        "compute_envelope_only: per-stage forward-compute latency measured on "
        "the eval host; NOT wall-clock slot fidelity.",
        "no_instrumented_slot_execution: the offline harness does not execute "
        "slots on a timed clock; the 100 ms shard is a mu=1 numerology "
        "interpretation, not an execution-time claim.",
        "no_fronthaul_or_transport_timing: no Open Fronthaul, PTP/G.8275.1, "
        "E2AP/E3 transport, scheduler-grant round trip, or GPU-resident inline "
        "path is in scope.",
        "host_dependent: absolute microseconds depend on the eval CPU, thread "
        "count, and library build; compare stage ratios, not absolute values.",
        "oracle_mediated_evidence: the verifier stage consumes the v1 "
        "oracle-mediated gNB evidence stand-in; real cuSense DMRS evidence will "
        "re-measure this stage (Foresight/ACAR).",
        "live_timing_deferred_to_foresight_acar: the online sub-500 us slot "
        "budget and the four-backend inference progression are the online tier; "
        "cf. LOLLA arXiv:2606.23110 Sec. V-G / Table IV.",
    )


def time_call(
    fn: Callable[[], object],
    *,
    repeats: int,
    warmup: int = 0,
) -> np.ndarray:
    """Time ``repeats`` invocations of a zero-argument callable.

    ``fn`` is called ``warmup`` times untimed (to page in lazy imports,
    warm allocator arenas, and let any first-call JIT settle), then
    ``repeats`` times with :func:`time.perf_counter_ns` bracketing each
    call. The callable's return value is discarded -- bind stage
    arguments in the driver with a closure or ``functools.partial``, so
    this module never imports the heavy stage dependencies.

    Parameters
    ----------
    fn
        Zero-argument callable performing one stage invocation.
    repeats
        Number of timed invocations (``>= 1``).
    warmup
        Number of untimed warmup invocations (``>= 0``).

    Returns
    -------
    numpy.ndarray
        ``(repeats,)`` float64 array of elapsed nanoseconds per call.

    Raises
    ------
    TimingError
        If ``repeats < 1`` or ``warmup < 0``.
    """
    if repeats < 1:
        raise TimingError(f"repeats must be >= 1; got {repeats}")
    if warmup < 0:
        raise TimingError(f"warmup must be >= 0; got {warmup}")

    for _ in range(int(warmup)):
        fn()

    samples = np.empty(int(repeats), dtype=np.float64)
    for i in range(int(repeats)):
        start = perf_counter_ns()
        fn()
        samples[i] = float(perf_counter_ns() - start)
    return samples


def per_slot_amortized_ns(
    batched_ns: np.ndarray | Sequence[float],
    n_slots: int,
) -> np.ndarray:
    """Amortize batched-per-scenario nanosecond samples to per-slot.

    The feature-extraction and verifier stages run once over an entire
    scenario (a vectorized numpy pass / a batched torch forward), so
    their per-slot cost is the batched cost divided by the scenario's
    slot count. Reported per-slot latencies for those two stages are
    explicitly amortized this way, never a timed per-slot call -- the
    driver labels the summary ``amortization: "per_slot_from_batched"``
    so no reader mistakes it for a slot-clocked measurement.

    Raises
    ------
    TimingError
        If ``n_slots < 1``.
    """
    if n_slots < 1:
        raise TimingError(f"n_slots must be >= 1 for amortization; got {n_slots}")
    return np.asarray(batched_ns, dtype=np.float64) / float(n_slots)


def summarize_latency(
    samples_ns: np.ndarray | Sequence[float],
    *,
    precision: int = _DEFAULT_PRECISION,
) -> dict[str, float | int | str]:
    """Reduce nanosecond samples to a byte-stable microsecond summary.

    Reports ``n`` and the mean / population std / min / p50 / p95 / p99 /
    max in microseconds, matching LOLLA's Table IV median-and-tail
    reporting scale. Percentiles use ``numpy``'s default linear
    interpolation (deterministic), and every value is rounded to
    ``precision`` decimals so two runs over identical inputs produce
    byte-identical JSON (the Sec. 9.5 determinism contract).

    Parameters
    ----------
    samples_ns
        Non-empty, finite nanosecond samples (from :func:`time_call`).
    precision
        Decimal places for the byte-stable rounding.

    Returns
    -------
    dict
        ``{n, unit, mean, std, min, p50, p95, p99, max}`` with ``unit``
        the string ``"microseconds"`` and every numeric value already in
        microseconds.

    Raises
    ------
    TimingError
        If ``samples_ns`` is empty or contains a non-finite value.
    """
    arr = np.asarray(samples_ns, dtype=np.float64).reshape(-1)
    if arr.size < 1:
        raise TimingError("summarize_latency requires at least one sample")
    if not np.isfinite(arr).all():
        raise TimingError("latency samples must all be finite")

    us = arr / _NS_PER_US
    pcts = np.percentile(us, [50.0, 95.0, 99.0])

    def _r(value: float) -> float:
        return round(float(value), int(precision))

    return {
        "n": int(us.size),
        "unit": "microseconds",
        "mean": _r(np.mean(us)),
        "std": _r(np.std(us)),
        "min": _r(np.min(us)),
        "p50": _r(pcts[0]),
        "p95": _r(pcts[1]),
        "p99": _r(pcts[2]),
        "max": _r(np.max(us)),
    }


# ---------------------------------------------------------------------------
# Named stage wrappers
# ---------------------------------------------------------------------------
#
# Thin, documented aliases over :func:`time_call` that name the three
# defended-path stages (the module-extension-map contract in
# OFFLINE_DEFENSE.md Sec. 1). They stay torch-free: the driver supplies the
# stage as a zero-argument closure, so the heavy dependency (torch for the
# verifier / policy forward, the feature build for extraction) lives in the
# driver, not here.


def feature_extraction_latency(
    build_fn: Callable[[], object],
    *,
    repeats: int,
    warmup: int = 0,
) -> np.ndarray:
    """Time the verifier-feature + gNB-evidence build stage.

    ``build_fn`` performs one ``ScenarioReplay.from_columns`` (or an
    equivalent feature build) for a single scenario. Batched-per-scenario:
    amortize with :func:`per_slot_amortized_ns` for a per-slot figure.
    """
    return time_call(build_fn, repeats=repeats, warmup=warmup)


def verifier_latency(
    score_fn: Callable[[], object],
    *,
    repeats: int,
    warmup: int = 0,
) -> np.ndarray:
    """Time the frozen-verifier MoE forward stage (oracle-mediated in v1).

    ``score_fn`` performs one ``FrozenVerifierScorer.score`` over a
    scenario's feature matrix. Batched-per-scenario: amortize for a
    per-slot figure. The evidence is oracle-mediated on the v1 release, so
    the driver flags every verifier summary ``oracle_mediated: true``.
    """
    return time_call(score_fn, repeats=repeats, warmup=warmup)


def policy_latency(
    act_fn: Callable[[], object],
    *,
    repeats: int,
    warmup: int = 0,
) -> np.ndarray:
    """Time the frozen-policy deterministic actor forward stage.

    ``act_fn`` performs one ``FrozenPolicy.raw_action`` on a single-slot
    observation. This is a genuine per-slot call in the ``ZTLAEnv`` loop,
    so its summary is reported directly, never amortized.
    """
    return time_call(act_fn, repeats=repeats, warmup=warmup)
