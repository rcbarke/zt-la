"""Integration tests for the Sprint 7.5 inference runtime.

Exercises the pieces the unit tests treat with injected stubs, wired
the way Phase 8 will wire them:

* **Import discipline.** ``import ppo_zt_la.policy_runtime`` and
  ``import link_adaptation.hard_guard`` are numpy-only at module load
  (no torch, no gymnasium) -- verified in a fresh interpreter, the same
  contract as ``import verifier`` / ``import ppo_zt_la``
  (OFFLINE_DEFENSE.md Sec. 0.5).
* **Vendored-SALAD LUT replay.** The default
  :class:`SigmoidDecodeModel` drives the bounded path end-to-end on a
  synthetic scenario and the DEF-G2 attestation passes (gated on the
  ``third_party/salad`` sigmoid table).
* **Vignette non-replayability contract.** Mechanism vignettes are
  detection-side artifacts: no ``FAMILY_COLUMN_SETS`` family carries
  the replay-only schema-1.4 columns, so
  :meth:`ScenarioReplay.from_columns` must fail loudly on a vignette,
  naming the missing columns. Asserted both on a simulated
  materialized column dict (runs everywhere) and on the on-disk
  vignette (loud LFS remediation error when it is a pointer stub --
  the Sprint 7.4 smoke-test pattern). Full-column replay comes only
  from the HDF5 shards via ``--manifest``.

No LFS archive or verifier checkpoint required; torch is never
imported here (the frozen-checkpoint path is covered by
``tests/unit/test_policy_runtime.py``).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")

from dataset.wheatley_csi.loaders import (  # noqa: E402
    LoaderError,
    load_columns_from_vignette,
)

from metrics.rue import RUEParams  # noqa: E402
from ppo_zt_la.env import ScenarioReplay, SigmoidDecodeModel, load_env_config  # noqa: E402
from ppo_zt_la.policy_runtime import (  # noqa: E402
    attest_decisions,
    replay_scenario,
)
from ppo_zt_la.reward import load_reward_weights  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
_ENV_YAML = _REPO_ROOT / "configs" / "ppo" / "env.yaml"
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"
_VIGNETTE = _REPO_ROOT / "data_samples" / "over_report_olla_awgn_9db_s0.json"
_SALAD_TABLE = _REPO_ROOT / "third_party" / "salad" / "data" / "bler_table_sigmoid_fit.csv"


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        head = fh.read(64)
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def _make_columns(n: int = 16, *, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    per_layer = np.asarray(
        [
            f"{a:.3f},{b:.3f}"
            for a, b in zip(rng.uniform(5, 20, n), rng.uniform(5, 20, n), strict=True)
        ],
        dtype=object,
    )
    return {
        "sinr_true_db": rng.uniform(5, 20, n),
        "sinr_reconstructed_db_attacked": rng.uniform(5, 20, n),
        "cqi_attacked": rng.integers(1, 15, n).astype(np.float64),
        "ri_attacked": rng.integers(1, 4, n),
        "pmi_attacked": rng.integers(0, 8, n).astype(np.float64),
        "harq_feedback": rng.integers(0, 2, n),
        "bler_predicted": rng.uniform(0.0, 0.2, n),
        "mcs": rng.integers(0, 27, n),
        "num_allocated_re": rng.integers(100, 300, n),
        "olla_offset_db": rng.uniform(-2, 2, n),
        "salad_sinr_estimate_db": rng.uniform(5, 20, n),
        "urllc_packet_present": rng.integers(0, 2, n).astype(bool),
        "urllc_deadline_met": rng.integers(0, 2, n).astype(bool),
        "decoded": rng.integers(0, 2, n).astype(bool),
        "rank": rng.integers(1, 4, n),
        "num_prb": rng.integers(10, 50, n),
        "num_data_symbols": np.full(n, 12),
        "code_rate": rng.uniform(0.3, 0.9, n),
        "is_dl_slot": np.ones(n, dtype=bool),
        "scheduled_rank": rng.integers(1, 4, n),
        "precoder_mismatch_db": rng.uniform(0.0, 3.0, n),
        "per_layer_sinr_db_str": per_layer,
        "n_useful_layers": rng.integers(1, 4, n).astype(np.float64),
    }


class _ConstantPolicy:
    def __init__(self, raw: list[float]) -> None:
        self._raw = np.asarray(raw, dtype=np.float64)

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return self._raw.copy()


# ---------------------------------------------------------------------------
# Import discipline (fresh interpreter; the Sec. 0.5 contract)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    ["ppo_zt_la.policy_runtime", "link_adaptation.hard_guard"],
)
def test_module_load_is_numpy_only(module: str) -> None:
    """Module load must not pull torch or gymnasium (lazy-import contract)."""
    code = (
        f"import importlib, sys; importlib.import_module({module!r}); "
        "heavy = [m for m in ('torch', 'gymnasium', 'sionna') if m in sys.modules]; "
        "sys.exit(1 if heavy else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(_SRC_ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"{module} pulled a heavy dependency at module load: {proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Vendored-SALAD LUT replay (default decode model)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    _is_lfs_pointer(_SALAD_TABLE) or not _SALAD_TABLE.is_file(),
    reason="third_party/salad sigmoid table not materialized",
)
def test_bounded_replay_with_vendored_lut_attests() -> None:
    replay = ScenarioReplay.from_columns(_make_columns(16), scenario_id="salad_lut", window=10)
    decode = SigmoidDecodeModel()
    decisions = replay_scenario(
        _ConstantPolicy([0.8, 0.0, 0.0, 0.0]),
        replay,
        env_config=load_env_config(_ENV_YAML),
        reward_weights=load_reward_weights(_REWARD_YAML),
        rue_params=RUEParams.boccuzzi_example(),
        theta_trust=0.5,
        z_scores=np.full(replay.n_slots, 0.25),
        decode_model=decode,
    )
    assert len(decisions) == replay.n_slots
    assert any(not d.nominal for d in decisions)
    report = attest_decisions(decisions, decode_model=decode)
    assert report["ok"] is True, report["violations"]
    # The LUT never emits a reserved (zero-code-rate) row.
    from harness.mcs_tables import mcs_to_code_rate

    for d in decisions:
        if not d.nominal and d.scheduled:
            assert mcs_to_code_rate(d.mcs, mcs_table_index=1) > 0.0


# ---------------------------------------------------------------------------
# Vignette contract: mechanism vignettes are detection-side artifacts.
# No FAMILY_COLUMN_SETS entry (attacks/impact/vignette_emit.py) carries
# the replay-only columns (num_allocated_re, num_prb, num_data_symbols,
# code_rate, is_dl_slot, rank, urllc_packet_present), so
# ScenarioReplay.from_columns must fail loudly on a vignette, naming
# the missing columns. Full-column replay exists only in the HDF5
# shards (the --manifest path); byte-for-byte vignette DEF-G2 was a
# false premise and is NOT asserted here.
# ---------------------------------------------------------------------------

_REPLAY_ONLY_COLUMNS = (
    "num_allocated_re",
    "num_prb",
    "num_data_symbols",
    "code_rate",
    "is_dl_slot",
    "rank",
    "urllc_packet_present",
)


def test_mechanism_vignette_is_not_replayable_fail_loud() -> None:
    """A materialized-shaped column dict (mechanism families only) must
    be rejected by ``from_columns`` with the missing replay columns
    named. Runs everywhere -- this simulates exactly what the
    materialized branch of the on-disk test sees, so a sandbox host
    exercises the same assertion path as the LFS-enabled host."""
    from ppo_zt_la.env import EnvConfigError

    columns = _make_columns(16)
    for name in _REPLAY_ONLY_COLUMNS:
        columns.pop(name)
    with pytest.raises(EnvConfigError, match="required columns") as excinfo:
        ScenarioReplay.from_columns(columns, scenario_id="mech_vignette_sim", window=10)
    for name in _REPLAY_ONLY_COLUMNS:
        assert name in str(excinfo.value)


def test_vignette_loads_but_is_not_replayable_or_loud_lfs_failure() -> None:
    """On-disk mechanism vignette: loads cleanly when materialized, and
    ``from_columns`` fails loudly naming the missing replay columns; an
    unmaterialized LFS stub raises the standard remediation error."""
    from ppo_zt_la.env import EnvConfigError

    if not _VIGNETTE.is_file():
        pytest.skip(f"vignette not present: {_VIGNETTE}")
    if _is_lfs_pointer(_VIGNETTE):
        with pytest.raises(LoaderError, match="LFS pointer"):
            load_columns_from_vignette(_VIGNETTE)
        return

    columns = load_columns_from_vignette(_VIGNETTE)
    assert "sinr_true_db" in columns  # detection-side payload is present
    with pytest.raises(EnvConfigError, match="required columns"):
        ScenarioReplay.from_columns(columns, scenario_id=_VIGNETTE.stem, window=10)
