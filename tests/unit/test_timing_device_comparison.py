"""Sprint R-timing: CPU-vs-GPU device-comparison + batch-sweep joins.

Covers the pure-core aggregators added to
``scripts/08_eval_timing_compute.py`` for the ``--device both`` /
``--policy-batch-sweep`` paths:

* ``build_batch_sweep_report`` -- summarizes the per-device actor batch
  sweep and reports the per-item CPU/GPU crossover. This is where the
  CPU-vs-GPU comparison lives: the per-stage in-loop timing is CPU-only by
  construction (batch-1 forwards of the shallow MoE / width-64 actor are
  launch-overhead-dominated on GPU), so the batched sweep carries the
  device story.

These are torch-free pure functions, so they unit-test without a GPU, a
checkpoint, or the LFS archive -- the same DoD as the existing Sprint-8.3
smoke tests. The device *placement* / CUDA-sync paths are exercised on the
GPU host in the integration run; here we pin the joins' arithmetic and
fail-loud contracts.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_DRIVER_PATH = _REPO_ROOT / "scripts" / "08_eval_timing_compute.py"


def _load_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("timing_compute_driver_dev", _DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()


# ---------------------------------------------------------------------------
# build_batch_sweep_report
# ---------------------------------------------------------------------------


def test_batch_sweep_crossover_is_legible() -> None:
    """Per-item latency: CPU flat, GPU dominated by a fixed launch cost, so
    the GPU wins per-item only once the batch is large enough. The join must
    surface the crossover via gpu_faster_per_item."""

    # CPU: ~200 ns/item regardless of batch (total scales with batch).
    # GPU: ~20000 ns fixed launch + ~5 ns/item (total ~ 20000 + 5*batch).
    def cpu_total(b: int) -> list[float]:
        return [200.0 * b, 200.0 * b]

    def gpu_total(b: int) -> list[float]:
        return [20_000.0 + 5.0 * b, 20_000.0 + 5.0 * b]

    per_device_batches = {
        "cpu": {b: cpu_total(b) for b in (1, 64, 256, 1024)},
        "cuda": {b: gpu_total(b) for b in (1, 64, 256, 1024)},
    }
    report = _DRIVER.build_batch_sweep_report(per_device_batches)
    assert report["batch_sizes"] == [1, 64, 256, 1024]
    # Batch 1: CPU 200/item vs GPU 20005/item -> CPU wins.
    assert report["per_batch"]["1"]["gpu_faster_per_item"] is False
    # Batch 1024: CPU 200/item vs GPU (20000+5120)/1024 ~= 24.5/item -> GPU wins.
    assert report["per_batch"]["1024"]["gpu_faster_per_item"] is True
    # Per-item speedup at 1024 is CPU/GPU > 1.
    assert report["per_batch"]["1024"]["cpu_over_gpu_per_item_speedup"] > 1.0


def test_batch_sweep_single_device_has_no_speedup_field() -> None:
    """With only one device swept, the per-item speedup field is omitted (no
    fabricated cross-device number)."""
    report = _DRIVER.build_batch_sweep_report({"cpu": {1: [200.0], 64: [12800.0]}})
    entry = report["per_batch"]["1"]
    assert "cpu_over_gpu_per_item_speedup" not in entry
    assert "cpu" in entry and "per_item" in entry["cpu"]


# ---------------------------------------------------------------------------
# device resolution fail-loud
# ---------------------------------------------------------------------------


def test_resolve_device_rejects_unknown() -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER._resolve_device("tpu")


def test_resolve_device_cuda_without_runtime_fails_loud() -> None:
    """--device cuda on a host with no CUDA must fail loud, never silently
    fall back to CPU and mislabel the emit."""
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CUDA present; the fail-loud branch is unreachable on this host")
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER._resolve_device("cuda")


# ---------------------------------------------------------------------------
# Controller family routing
# ---------------------------------------------------------------------------


def test_controller_family_registry_partitions_learners() -> None:
    """Every timeable controller maps to exactly one family; the two families
    are disjoint and cover the learned set."""
    assert _DRIVER._CONTROLLER_FAMILY["full_ppo_zt_la"] == "ppo"
    assert _DRIVER._CONTROLLER_FAMILY["residual_lut_fixed"] == "ppo"
    assert _DRIVER._CONTROLLER_FAMILY["dqn_zt_la"] == "dqn"
    assert _DRIVER._CONTROLLER_FAMILY["dqn_zt_la_fch"] == "dqn"
    assert _DRIVER._PPO_CONTROLLERS.isdisjoint(_DRIVER._DQN_CONTROLLERS)
    assert _DRIVER._LEARNED_CONTROLLERS == (_DRIVER._PPO_CONTROLLERS | _DRIVER._DQN_CONTROLLERS)


def test_timeless_controllers_are_not_in_the_learned_set() -> None:
    """nominal_no_defense and hard_guard have no learned forward and must not
    be timeable (they belong in prose as ~0 marginal compute)."""
    assert "nominal_no_defense" not in _DRIVER._LEARNED_CONTROLLERS
    assert "hard_guard" not in _DRIVER._LEARNED_CONTROLLERS


def test_dqn_checkpoint_path_uses_dqn_tree_and_prefix() -> None:
    """DQN checkpoints resolve under dqn_zt_la/<variant>/ with the DQN
    experiment prefix -- not the PPO tree."""
    p = _DRIVER._dqn_checkpoint_path("dqn_run5", "dqn_zt_la_fch")
    parts = p.parts
    assert "dqn_zt_la" in parts
    assert "ppo_zt_la" not in parts
    assert p.name == "dqn_run5__dqn_zt_la_fch__seed0.pt"


def test_ppo_checkpoint_path_uses_ppo_tree() -> None:
    p = _DRIVER._ppo_checkpoint_path("ppo_zt_la_run5", "full_ppo_zt_la")
    assert "ppo_zt_la" in p.parts
    assert p.name == "ppo_zt_la_run5__full_ppo_zt_la__seed0.pt"


def test_dqn_batch_sweep_uses_qvalues_forward() -> None:
    """The DQN batch sweep must time q_values (the discrete analog), not the
    PPO-only ``act`` method. A tiny stub model records which method ran."""
    torch = pytest.importorskip("torch")

    class _StubQNet:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def to(self, _device: object) -> object:
            return self

        def q_values(self, x: object) -> object:
            self.calls.append("q_values")
            return torch.zeros(1)

        def act(self, x: object, deterministic: bool = True) -> object:  # pragma: no cover
            self.calls.append("act")
            return torch.zeros(1)

    class _StubPolicy:
        def __init__(self, model: object) -> None:
            self._model = model
            self.obs_dim = 46

    model = _StubQNet()
    _DRIVER._policy_batch_sweep(
        policy=_StubPolicy(model),
        obs_dim=46,
        device=torch.device("cpu"),
        repeats=2,
        warmup=1,
        family="dqn",
    )
    assert "q_values" in model.calls
    assert "act" not in model.calls
