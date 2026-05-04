"""Phase 1 environment tests.

These mirror ``scripts/sanity_check.py`` but as pytest cases so that CI and
``pytest tests/unit/test_environment.py`` both gate on a working install.
The CLI script remains the canonical interactive smoke test; this module is
the automation surface.
"""

from __future__ import annotations

import importlib

import pytest


# ---------------------------------------------------------------------------
# Import surface — the wheatley-csi venv must expose the full Sionna 2.0.x
# stack plus the RL and dataset libraries used downstream.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "module",
    [
        "torch",
        "numpy",
        "scipy",
        "sionna",
        "sionna.rt",
        "mitsuba",
        "drjit",
        "gymnasium",
        "stable_baselines3",
        "hydra",
        "h5py",
        "pyarrow",
    ],
)
def test_required_module_imports(module: str) -> None:
    """Every dep listed in requirements.txt must import cleanly."""
    mod = importlib.import_module(module)
    assert hasattr(mod, "__version__") or module == "sionna.rt"


# ---------------------------------------------------------------------------
# Sionna version pin — guards against accidental Sionna 1.x fallback,
# which has a different (TensorFlow-based) API surface.
# ---------------------------------------------------------------------------
def test_sionna_version_is_2_x() -> None:
    import sionna

    major = int(sionna.__version__.split(".")[0])
    assert major >= 2, (
        f"Sionna {sionna.__version__} is too old. Closing the Loop requires "
        "Sionna 2.0+ for its PyTorch backend. Run "
        "`pip install --upgrade sionna sionna-rt`."
    )


# ---------------------------------------------------------------------------
# closing-the-loop package — top-level + every sub-package must import.
# ---------------------------------------------------------------------------
def test_ctl_package_metadata() -> None:
    import ctl

    assert ctl.__version__
    assert isinstance(ctl.STAGES, tuple)
    assert "channel" in ctl.STAGES
    assert "ppo_zt_la" in ctl.STAGES


@pytest.mark.parametrize(
    "subpkg",
    [
        "channel",
        "feedback",
        "attacks",
        "link_adaptation",
        "verifier",
        "ppo_zt_la",
        "metrics",
        "harness",
        "srk_integration",
    ],
)
def test_ctl_subpackage_imports(subpkg: str) -> None:
    """Every stage sub-package must be importable after `pip install -e .`."""
    importlib.import_module(subpkg)


# ---------------------------------------------------------------------------
# PyTorch device — informational only; failing this should not break the
# pipeline since CPU dataset generation is a supported (if slow) path.
# ---------------------------------------------------------------------------
def test_torch_round_trip() -> None:
    import torch

    x = torch.randn(32, 32)
    y = (x @ x.T).sum().item()
    assert isinstance(y, float)


@pytest.mark.gpu
def test_torch_cuda_available() -> None:
    """Marked `gpu` so it's skipped on CPU-only CI runners."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    x = torch.randn(32, 32, device="cuda")
    assert (x @ x.T).sum().item()
