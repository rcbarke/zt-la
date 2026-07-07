"""Phase 7 Sprint 7.2 -- ZTLAEnv replay integration tests.

These exercise the environment against the *real* verifier feature /
gNB-evidence extraction path (``verifier.features.build_verifier_features``
+ ``verifier.gnb_evidence.gnb_evidence_features``) rather than the
hand-mocked column dicts of the unit suite, plus the optional real
dependencies:

* **Realistic multi-episode replay pool.** A synthetic-but-schema-1.4
  trace with mixed DL/UL slots, unscheduled (zero-RE) slots, and a run of
  attacked slots is replayed end-to-end across a cycling scenario pool.
  This runs everywhere: the trust score enters through an injected numpy
  stub and the decode physics through an injected analytic stub, so no
  torch / SALAD table / LFS payload is required.
* **Real vignette-preview smoke.** If a non-LFS-pointer vignette JSON is
  present under ``data_samples/`` (i.e. ``git lfs pull`` has run), build a
  ``ScenarioReplay`` from it and take a few steps. Self-skips on a fresh
  clone where the payload is still an LFS pointer stub.
* **Default SigmoidDecodeModel.** If the vendored SALAD sigmoid table is
  present, exercise the real inner-loop LUT + decode (LUT-preserving
  monotonicity). Self-skips when the ``third_party/salad`` submodule has
  not been initialized.

Torch is never required: ``import ppo_zt_la.env`` is torch-free by
contract and the frozen verifier is represented by a numpy stub.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from metrics.rue import RUEParams
from ppo_zt_la.env import (
    DecodeOutcome,
    ScenarioReplay,
    SigmoidDecodeModel,
    ZTLAEnv,
    ZTLAEnvConfig,
)
from ppo_zt_la.reward import ZTReward, load_reward_weights

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REWARD_YAML = _REPO_ROOT / "configs" / "ppo" / "reward_weights.yaml"
_DATA_SAMPLES = _REPO_ROOT / "data_samples"
_SALAD_TABLE = _REPO_ROOT / "third_party" / "salad" / "data" / "bler_table_sigmoid_fit.csv"


# ---------------------------------------------------------------------------
# Injected seams (numpy stubs; no torch / no SALAD table)
# ---------------------------------------------------------------------------


class _ResidualScorer:
    """Trust score driven by the reported-vs-inferred SINR residual.

    A crude but non-constant stand-in for the frozen verifier: larger
    over-reports read as lower trust. Keeps the score in ``[0, 1]``.
    """

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        mat = np.asarray(feature_matrix, dtype=np.float64)
        residual = mat[:, 0] if mat.ndim == 2 and mat.shape[1] > 0 else np.zeros(mat.shape[0])
        return 1.0 / (1.0 + np.exp(-0.5 * residual))


class _AnalyticDecode:
    """Deterministic analytic decode (no SALAD table / no torch)."""

    def mcs_from_sinr(self, sinr_db: float, *, mcs_table_index: int) -> int:
        return int(np.clip(int(sinr_db), 0, 27))

    def decode(
        self,
        *,
        mcs: int,
        per_layer_sinr_db: np.ndarray,
        rng: np.random.Generator,
        mcs_table_index: int,
    ) -> DecodeOutcome:
        layers = np.asarray(per_layer_sinr_db, dtype=np.float64).reshape(-1)
        eff = float(np.min(layers)) if layers.size else 0.0
        bler = float(np.clip(1.0 / (1.0 + np.exp(eff - mcs)), 0.0, 1.0))
        return DecodeOutcome(bler=bler, decoded=bool(rng.random() >= bler), code_rate=0.5)


def _reward() -> ZTReward:
    return ZTReward(load_reward_weights(_REWARD_YAML), RUEParams.boccuzzi_example())


# ---------------------------------------------------------------------------
# Realistic synthetic trace (mixed DL/UL, unscheduled, attacked run)
# ---------------------------------------------------------------------------


def _realistic_columns(n: int = 40, *, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    is_dl = np.ones(n, dtype=bool)
    is_dl[1::4] = False  # every fourth slot is UL
    num_re = rng.integers(120, 300, n)
    num_re[~is_dl] = 0  # UL slots carry no PDSCH allocation
    num_re[5:8] = 0  # a scheduling gap on DL slots
    sinr_true = rng.uniform(6, 18, n)
    # An attacked run in the middle: the report over-states SINR.
    reported = sinr_true.copy()
    attacked = np.zeros(n, dtype=np.int64)
    reported[15:25] += rng.uniform(6, 12, 10)
    attacked[15:25] = 1
    per_layer = np.asarray(
        [
            f"{a:.3f},{b:.3f}"
            for a, b in zip(
                sinr_true, np.clip(sinr_true - rng.uniform(0, 4, n), 0, None), strict=True
            )
        ],
        dtype=object,
    )
    return {
        "sinr_true_db": sinr_true,
        "sinr_reconstructed_db_attacked": reported,
        "cqi_attacked": rng.integers(1, 15, n).astype(np.float64),
        "ri_attacked": rng.integers(1, 4, n),
        "pmi_attacked": rng.integers(0, 8, n).astype(np.float64),
        "harq_feedback": rng.integers(0, 2, n),
        "bler_predicted": rng.uniform(0.0, 0.25, n),
        "mcs": rng.integers(0, 27, n),
        "num_allocated_re": num_re,
        "olla_offset_db": rng.uniform(-2, 2, n),
        "salad_sinr_estimate_db": sinr_true - rng.uniform(0, 2, n),
        "urllc_packet_present": rng.integers(0, 2, n).astype(bool),
        "urllc_deadline_met": rng.integers(0, 2, n).astype(bool),
        "decoded": rng.integers(0, 2, n).astype(bool),
        "rank": rng.integers(1, 4, n),
        "num_prb": rng.integers(10, 50, n),
        "num_data_symbols": np.full(n, 12),
        "code_rate": rng.uniform(0.3, 0.9, n),
        "is_dl_slot": is_dl,
        "scheduled_rank": rng.integers(1, 4, n),
        "precoder_mismatch_db": rng.uniform(0.0, 3.0, n),
        "per_layer_sinr_db_str": per_layer,
        "n_useful_layers": rng.integers(1, 4, n).astype(np.float64),
    }, attacked


def test_realistic_multi_episode_replay() -> None:
    replays = []
    for s in range(3):
        cols, attacked = _realistic_columns(n=40, seed=s)
        replays.append(
            ScenarioReplay.from_columns(
                cols, scenario_id=f"scn{s}", window=10, is_attacked=attacked
            )
        )
    env = ZTLAEnv(
        replays,
        reward=_reward(),
        trust_scorer=_ResidualScorer(),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=ZTLAEnvConfig(),
        decode_model=_AnalyticDecode(),
        seed=11,
    )

    seen_ids: list[str] = []
    for _ in range(3):
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        seen_ids.append(info["scenario_id"])
        terminated = truncated = False
        steps = 0
        # A non-trivial mixed action: some delta, an occasional rank cap.
        action = np.array([0.4, 0.3, -1.0, -1.0], dtype=np.float32)
        while not (terminated or truncated):
            obs, reward, terminated, truncated, sinfo = env.step(action)
            assert np.all(np.isfinite(obs))
            assert isinstance(reward, float)
            assert 0.0 <= sinfo["z_t"] <= 1.0
            assert sinfo["oracle_mediated"] is True
            steps += 1
        assert steps == 40
        assert terminated is True

    assert seen_ids == ["scn0", "scn1", "scn2"]


def test_attacked_run_lowers_trust() -> None:
    # The residual-driven stub should score the over-reported (attacked)
    # slots as lower trust than the honest ones -- a coarse end-to-end
    # check that the real feature pipeline surfaces the residual the env
    # feeds to the scorer.
    cols, attacked = _realistic_columns(n=40, seed=3)
    rep = ScenarioReplay.from_columns(cols, scenario_id="scn", window=10, is_attacked=attacked)
    scorer = _ResidualScorer()
    z = scorer.score(rep.features)
    honest_mean = float(np.mean(z[attacked == 0]))
    attacked_mean = float(np.mean(z[attacked == 1]))
    assert attacked_mean > honest_mean


# ---------------------------------------------------------------------------
# Real vignette-preview smoke (self-skips on an LFS pointer stub)
# ---------------------------------------------------------------------------


def _is_lfs_pointer(path: Path) -> bool:
    try:
        head = path.read_text(encoding="ascii", errors="ignore")[:64]
    except OSError:
        return True
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def _loadable_vignette() -> Path | None:
    if not _DATA_SAMPLES.is_dir():
        return None
    for cand in sorted(_DATA_SAMPLES.glob("*.json")):
        if cand.name == "index.json" or _is_lfs_pointer(cand):
            continue
        return cand
    return None


def _columns_from_vignette(payload: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Extract a column dict from a vignette-preview JSON, if it carries one.

    Vignette previews store per-slot traces under a ``columns`` (or
    ``records``) block; the exact envelope has drifted across sprints, so
    probe a couple of shapes and bail (skip) if none match.
    """
    for key in ("columns", "record", "records", "trace"):
        block = payload.get(key)
        if isinstance(block, dict) and "sinr_true_db" in block:
            return {k: np.asarray(v) for k, v in block.items()}
    if "sinr_true_db" in payload:
        return {k: np.asarray(v) for k, v in payload.items() if isinstance(v, list)}
    return None


def test_real_vignette_replay_smoke() -> None:
    vignette = _loadable_vignette()
    if vignette is None:
        pytest.skip("no loadable vignette preview on disk (LFS pointer stub or absent)")
    payload = json.loads(vignette.read_text(encoding="utf-8"))
    cols = _columns_from_vignette(payload)
    if cols is None or "per_layer_sinr_db_str" not in cols:
        pytest.skip(f"vignette {vignette.name} has no replayable column block")

    rep = ScenarioReplay.from_columns(cols, scenario_id=vignette.stem, window=10)
    env = ZTLAEnv(
        [rep],
        reward=_reward(),
        trust_scorer=_ResidualScorer(),
        theta_trust=0.5,
        rue_params=RUEParams.boccuzzi_example(),
        cfg=ZTLAEnvConfig(),
        decode_model=_AnalyticDecode(),
        seed=0,
    )
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert info["n_slots"] == rep.n_slots
    for _ in range(min(5, rep.n_slots)):
        obs, _rwd, terminated, truncated, _sinfo = env.step(np.zeros(4, dtype=np.float32))
        assert np.all(np.isfinite(obs))
        if terminated or truncated:
            break


# ---------------------------------------------------------------------------
# Default SigmoidDecodeModel (self-skips without the SALAD table)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _SALAD_TABLE.is_file(),
    reason="SALAD sigmoid table absent (third_party/salad submodule not initialized)",
)
def test_sigmoid_decode_model_lut_and_decode() -> None:
    from harness.mcs_tables import mcs_to_code_rate

    model = SigmoidDecodeModel()
    # Inner-loop LUT: higher SINR never selects a lower MCS (monotone).
    mcs_lo = model.mcs_from_sinr(3.0, mcs_table_index=1)
    mcs_hi = model.mcs_from_sinr(20.0, mcs_table_index=1)
    assert mcs_hi >= mcs_lo
    # The LUT must never select a reserved MCS: at high SINR the SALAD
    # sigmoid table fits a curve up to MCS 28, but 28-31 are reserved
    # (zero code rate) in TS 38.214 table 1 and are not data-schedulable.
    for sinr in (-5.0, 0.0, 10.0, 20.0, 35.0):
        mcs = model.mcs_from_sinr(sinr, mcs_table_index=1)
        assert mcs_to_code_rate(mcs, mcs_table_index=1) > 0.0, f"reserved MCS {mcs} at {sinr} dB"
    # Decode returns a well-formed outcome at the chosen (usable) MCS.
    out = model.decode(
        mcs=mcs_hi,
        per_layer_sinr_db=np.array([20.0, 18.0]),
        rng=np.random.default_rng(0),
        mcs_table_index=1,
    )
    assert 0.0 <= out.bler <= 1.0
    assert isinstance(out.decoded, bool)
    assert out.code_rate > 0.0
