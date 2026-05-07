"""Phase 3 Sprint 8.4 -- ``_resolve_n_jobs`` GPU-aware dispatch cap.

Sprint 8.3 wired CDL-A from 1x1 SISO to 2x4 MIMO + ue_rank=2. The
post-patch validate_v1 ``--resume`` step ships a uniformly-heavy
CDL-A set, which in turn made the historical ``n_jobs=-1 == "all
logical CPUs"`` default OOM the GPU on the i9-14900K + RTX 4090
reference workstation (32 workers x ~750 MiB > 24 GiB). See the
2026-05-07 ``v1_final.log`` OOM trace for the empirical evidence.

The fix lives in ``scripts/01_generate_wheatley_csi.py``:
:func:`_resolve_n_jobs` reads ``torch.cuda.mem_get_info()`` at startup
and clamps ``n_jobs`` to whatever the GPU can host concurrently. These
tests pin its semantics so a future refactor cannot silently regress
to "all CPUs" against a device that cannot fit them.

Acceptance gates:

  (1) Explicit positive ``n_jobs`` is returned verbatim regardless of
      GPU state (caller-knows-best escape hatch).
  (2) ``n_jobs == 1`` is returned verbatim (serial-mode debug, must
      never trigger CUDA driver init in the parent).
  (3) ``n_jobs <= 0`` with a CUDA device available clamps to
      ``min(cpu_count, free_gpu_mib // per_worker_mib)``.
  (4) ``n_jobs <= 0`` with CUDA unavailable falls back to
      ``os.cpu_count()`` (preserves CPU-only / CI behavior).
  (5) Env overrides ``WHEATLEY_PER_WORKER_GPU_MIB`` and
      ``WHEATLEY_GPU_HEADROOM_MIB`` flow through correctly.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
sys.path.insert(0, str(_REPO_ROOT / "src"))


def _load_script_module() -> Any:
    """Re-load the script under a fresh module name.

    Mirrors the trick used by tests/unit/test_build_sinr_source.py and
    tests/unit/test_provenance_roundtrip.py: the script's filename
    starts with a digit so it is not importable via normal import
    machinery. We use ``spec_from_file_location`` instead.
    """
    spec = importlib.util.spec_from_file_location(
        "wheatley_csi_script_resolve_n_jobs", _SCRIPT_PATH
    )
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"failed to spec-load {_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script_mod() -> Any:
    return _load_script_module()


# ---------------------------------------------------------------------------
# (1) explicit positive n_jobs is honored verbatim
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("requested", [2, 4, 8, 16, 64])
def test_explicit_positive_n_jobs_is_honored(script_mod: Any, requested: int) -> None:
    """A user who asks for N workers gets N workers.

    The GPU-aware clamp is for the historical ``-1`` default only;
    explicit positive values are an escape hatch for users with
    multi-GPU rigs, smaller MIMO grids, or CPU-only workloads.
    """
    assert script_mod._resolve_n_jobs(requested) == requested


# ---------------------------------------------------------------------------
# (2) n_jobs == 1 is honored verbatim and must not touch CUDA
# ---------------------------------------------------------------------------


def test_serial_mode_does_not_query_cuda(script_mod: Any) -> None:
    """Serial debug mode must short-circuit before any CUDA call.

    The whole point of n_jobs=1 is "let me reproduce the bug in a
    single process / debugger / strace"; if this path tried to import
    torch and init a CUDA context, it would defeat the purpose on a
    box where CUDA itself is the problem.
    """
    # If _resolve_n_jobs reached torch, the patch target would record
    # a call. We assert it didn't.
    with patch("torch.cuda.is_available") as is_avail:
        out = script_mod._resolve_n_jobs(1)
    assert out == 1
    assert is_avail.call_count == 0


# ---------------------------------------------------------------------------
# (3) GPU-aware clamp: n_jobs <= 0 + CUDA available -> min(cpu, gpu)
# ---------------------------------------------------------------------------


def test_gpu_clamp_when_gpu_is_the_binding_constraint(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """24 GiB free GPU, 1 GiB per worker, 1 GiB headroom -> 23 workers.

    On a 32-CPU host (the reference i9-14900K), the historical default
    would have spawned 32 workers; the GPU budget caps that to 23.
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    free_bytes = 24 * 1024 * 1024 * 1024  # 24 GiB free
    total_bytes = 24 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=32),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    # (24576 MiB free - 1024 MiB headroom) // 1024 MiB per_worker == 23
    assert out == 23


def test_cpu_clamp_when_cpu_is_the_binding_constraint(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """80 GiB free GPU, 1 GiB per worker, 8 CPUs -> 8 workers.

    On a small-CPU CI box behind a fat data-center GPU, the GPU budget
    is irrelevant; cpu_count is the binding constraint.
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    free_bytes = 80 * 1024 * 1024 * 1024
    total_bytes = 80 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=8),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    assert out == 8


def test_gpu_clamp_floors_at_one_even_under_severe_pressure(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Almost no free GPU memory still produces n_jobs >= 1.

    A degenerate ``n_jobs=0`` would cause ``joblib.Parallel`` to raise
    ``ValueError``; the resolver must guarantee at least one worker so
    the user sees a meaningful per-scenario OOM (or success) rather
    than a confusing dispatcher crash.
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    free_bytes = 100 * 1024 * 1024  # 100 MiB free, way under headroom
    total_bytes = 24 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=32),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    assert out == 1


# ---------------------------------------------------------------------------
# (4) CPU-only / CUDA-unavailable fallback
# ---------------------------------------------------------------------------


def test_cpu_only_host_falls_back_to_cpu_count(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No CUDA -> historical "all logical CPUs" semantics, unchanged.

    CI runners and CPU-only smoke boxes must not silently serialize
    after the Sprint 8.4 patch.
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    with (
        patch("os.cpu_count", return_value=12),
        patch("torch.cuda.is_available", return_value=False),
    ):
        out = script_mod._resolve_n_jobs(-1)
    assert out == 12


def test_torch_query_failure_falls_back_to_cpu_count(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken / partially-initialized CUDA driver does not break dispatch.

    If ``mem_get_info`` raises (driver mismatch, OOM during query
    itself, MIG slice without telemetry, ...) we keep the historical
    behavior so the sweep still runs. The resolver is best-effort;
    a hard failure here would lock the user out of even single-GPU
    debugging.
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    with (
        patch("os.cpu_count", return_value=16),
        patch("torch.cuda.is_available", return_value=True),
        patch(
            "torch.cuda.mem_get_info",
            side_effect=RuntimeError("driver query failed"),
        ),
    ):
        out = script_mod._resolve_n_jobs(-1)
    assert out == 16


# ---------------------------------------------------------------------------
# (5) Env overrides flow through
# ---------------------------------------------------------------------------


def test_per_worker_mib_override(script_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2 GiB per-worker estimate halves the GPU cap.

    Operationally this is the knob you reach for first when a future
    sprint adds a heavier per-scenario footprint (e.g. dual-pol
    arrays, larger PMI codebooks) before the empirical default is
    re-tuned.
    """
    monkeypatch.setenv("WHEATLEY_PER_WORKER_GPU_MIB", "2048")
    monkeypatch.delenv("WHEATLEY_GPU_HEADROOM_MIB", raising=False)
    free_bytes = 24 * 1024 * 1024 * 1024
    total_bytes = 24 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=32),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    # (24576 - 1024) // 2048 == 11
    assert out == 11


def test_headroom_mib_override(script_mod: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bumping headroom shrinks the budget by exactly that amount.

    Useful when the user knows another GPU resident is about to
    allocate (e.g. a soon-to-be-launched CSI verifier training run).
    """
    monkeypatch.delenv("WHEATLEY_PER_WORKER_GPU_MIB", raising=False)
    monkeypatch.setenv("WHEATLEY_GPU_HEADROOM_MIB", "4096")
    free_bytes = 24 * 1024 * 1024 * 1024
    total_bytes = 24 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=32),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    # (24576 - 4096) // 1024 == 20
    assert out == 20


def test_malformed_env_override_does_not_break_dispatch(
    script_mod: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garbage env values fall back to defaults rather than crashing.

    Sprint 8.4 specifically does not want a typo in the operator's
    shell rc file to halt the v1 closure; the resolver swallows the
    parse error, logs to stderr, and proceeds with default budgets.
    """
    monkeypatch.setenv("WHEATLEY_PER_WORKER_GPU_MIB", "not-an-int")
    monkeypatch.setenv("WHEATLEY_GPU_HEADROOM_MIB", "also-not-an-int")
    free_bytes = 24 * 1024 * 1024 * 1024
    total_bytes = 24 * 1024 * 1024 * 1024
    with (
        patch("os.cpu_count", return_value=32),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.mem_get_info", return_value=(free_bytes, total_bytes)),
    ):
        out = script_mod._resolve_n_jobs(-1)
    # Falls back to defaults (1024 MiB per worker, 1024 MiB headroom)
    # so the result must equal the default-config result above.
    assert out == 23
