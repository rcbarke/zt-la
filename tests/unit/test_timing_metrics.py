"""Unit tests for :mod:`metrics.timing` (Phase 8 Sprint 8.3).

Covers the pure, torch-free compute-envelope primitives:

* :func:`metrics.timing.time_call`         -- sample count, warmup exclusion,
  fail-loud on bad repeat/warmup counts.
* :func:`metrics.timing.summarize_latency` -- ns->us conversion, percentile
  correctness, byte-stable determinism, fail-loud on empty / non-finite.
* :func:`metrics.timing.per_slot_amortized_ns` -- batched->per-slot division.
* :func:`metrics.timing.compute_envelope_disclaimers` -- the honesty framing
  is present and names the Foresight/ACAR + LOLLA deferral.
* the named stage wrappers -- thin aliases over ``time_call``.

Why no torch requirement
------------------------
The module supplies zero-argument callables that this test builds by hand
(closures over Python state); nothing here imports torch / gymnasium /
Sionna, so the correctness check runs on a CPU-only host (the Sprint-8.3
DoD -- the compute-envelope core is testable without a checkpoint).
"""

from __future__ import annotations

import numpy as np
import pytest

from metrics.timing import (
    STAGE_NAMES,
    TimingError,
    compute_envelope_disclaimers,
    feature_extraction_latency,
    per_slot_amortized_ns,
    policy_latency,
    summarize_latency,
    time_call,
    verifier_latency,
)

# ---------------------------------------------------------------------------
# time_call
# ---------------------------------------------------------------------------


def test_time_call_returns_one_sample_per_repeat() -> None:
    calls: list[int] = []
    samples = time_call(lambda: calls.append(1), repeats=7, warmup=0)
    assert samples.shape == (7,)
    assert samples.dtype == np.float64
    # 7 timed calls, no warmup.
    assert len(calls) == 7
    # perf_counter_ns deltas are non-negative.
    assert np.all(samples >= 0.0)


def test_time_call_warmup_is_untimed() -> None:
    calls: list[int] = []
    samples = time_call(lambda: calls.append(1), repeats=3, warmup=4)
    # 4 warmup + 3 timed = 7 total invocations, but only 3 samples.
    assert len(calls) == 7
    assert samples.shape == (3,)


def test_time_call_rejects_bad_counts() -> None:
    with pytest.raises(TimingError):
        time_call(lambda: None, repeats=0)
    with pytest.raises(TimingError):
        time_call(lambda: None, repeats=1, warmup=-1)


# ---------------------------------------------------------------------------
# summarize_latency
# ---------------------------------------------------------------------------


def test_summarize_latency_converts_ns_to_us_and_computes_percentiles() -> None:
    # 1000 ns -> 1.0 us, etc. A tight, hand-checkable sample.
    samples_ns = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
    summary = summarize_latency(samples_ns)
    assert summary["unit"] == "microseconds"
    assert summary["n"] == 5
    assert summary["min"] == 1.0
    assert summary["max"] == 5.0
    assert summary["mean"] == 3.0
    # numpy linear-interpolation percentiles on [1,2,3,4,5].
    assert summary["p50"] == 3.0
    assert summary["p95"] == pytest.approx(4.8)
    assert summary["p99"] == pytest.approx(4.96)


def test_summarize_latency_is_byte_stable() -> None:
    rng = np.random.default_rng(0)
    samples = rng.uniform(500.0, 5000.0, size=64)
    a = summarize_latency(samples)
    b = summarize_latency(samples.copy())
    # Same inputs -> identical dict (the determinism contract).
    assert a == b


def test_summarize_latency_rejects_empty_and_nonfinite() -> None:
    with pytest.raises(TimingError):
        summarize_latency(np.array([]))
    with pytest.raises(TimingError):
        summarize_latency(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(TimingError):
        summarize_latency(np.array([1.0, np.inf]))


# ---------------------------------------------------------------------------
# per_slot_amortized_ns
# ---------------------------------------------------------------------------


def test_per_slot_amortized_divides_by_slot_count() -> None:
    batched = np.array([2000.0, 4000.0])
    out = per_slot_amortized_ns(batched, n_slots=200)
    assert out[0] == pytest.approx(10.0)
    assert out[1] == pytest.approx(20.0)


def test_per_slot_amortized_rejects_zero_slots() -> None:
    with pytest.raises(TimingError):
        per_slot_amortized_ns(np.array([1.0]), n_slots=0)


# ---------------------------------------------------------------------------
# disclaimers (the honesty framing is load-bearing, not decorative)
# ---------------------------------------------------------------------------


def test_disclaimers_are_present_and_name_the_deferral() -> None:
    disclaimers = compute_envelope_disclaimers()
    assert len(disclaimers) >= 5
    assert all(isinstance(d, str) and d for d in disclaimers)
    blob = " ".join(disclaimers).lower()
    # Compute-envelope-only, not slot fidelity.
    assert "compute_envelope_only" in blob
    assert "not wall-clock slot fidelity" in blob
    # Live timing is deferred to the online tier, cited to LOLLA.
    assert "live_timing_deferred_to_foresight_acar" in blob
    assert "lolla" in blob
    # The oracle-mediation caveat travels with the envelope.
    assert "oracle_mediated" in blob


# ---------------------------------------------------------------------------
# named stage wrappers
# ---------------------------------------------------------------------------


def test_named_wrappers_time_the_supplied_callable() -> None:
    for wrapper in (feature_extraction_latency, verifier_latency, policy_latency):
        seen: list[int] = []
        samples = wrapper(lambda s=seen: s.append(1), repeats=5, warmup=1)
        assert samples.shape == (5,)
        assert len(seen) == 6  # 1 warmup + 5 timed


def test_stage_names_are_the_three_defended_path_stages() -> None:
    assert STAGE_NAMES == ("feature_extraction", "verifier", "policy")
