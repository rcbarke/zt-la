"""Unit tests for the Sprint 5.2 MoE detector (:mod:`verifier.models`).

Covers the Zero-Trust CSI Verifier architecture: construction from the
feature contract, the ``(B, n_features) -> (B,)`` trust map staying in
``[0, 1]``, per-expert interpretability outputs, ablation masking (masked
experts get zero gate weight and their evidence is zeroed), graceful
renormalization over surviving experts, seeded-init determinism, and the
RQ5 small-model size guard.

Torch requirement
-----------------
Unlike the feature/ablation front end, the detector is torch-backed. These
tests ``importorskip("torch")`` so a torch-free CI host skips them cleanly
while the RTX-4090 workstation runs them for real. Everything here is
CPU-only and tiny (batch <= 16), so no GPU is required.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from verifier.ablations import (  # noqa: E402  (after importorskip guard)
    ABLATION_NAMES,
    STREAM_ORDER,
    active_streams,
)
from verifier.features import FEATURE_NAMES, FEATURE_STREAMS  # noqa: E402
from verifier.models import (  # noqa: E402
    EXPERT_STREAMS,
    VerifierConfig,
    VerifierOutput,
    ZTCSIVerifier,
)

N_FEATURES = len(FEATURE_NAMES)
N_EXPERTS = len(STREAM_ORDER)


def _random_batch(batch: int = 8, *, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.standard_normal((batch, N_FEATURES)), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Construction / contract
# ---------------------------------------------------------------------------


def test_config_derives_expert_dims_from_feature_contract() -> None:
    dims = VerifierConfig().expert_dims()
    assert dims == {s: len(FEATURE_STREAMS[s]) for s in STREAM_ORDER}
    # channel_ref=2, four_stage_spatial=3, reported=3, harq_bler=5, controller_state=4
    assert sum(dims.values()) == N_FEATURES


def test_config_rejects_bad_hyperparams() -> None:
    with pytest.raises(ValueError, match="activation"):
        VerifierConfig(activation="silu")
    with pytest.raises(ValueError, match="hidden"):
        VerifierConfig(expert_hidden=0)
    with pytest.raises(ValueError, match="dropout"):
        VerifierConfig(dropout=1.0)


def test_expert_streams_cover_partition_in_order() -> None:
    # One expert per stream, keyed by stream, in STREAM_ORDER.
    assert tuple(EXPERT_STREAMS.values()) == STREAM_ORDER
    model = ZTCSIVerifier.default()
    assert tuple(model.experts.keys()) == STREAM_ORDER


def test_model_is_small_for_odu_latency() -> None:
    # RQ5 size sanity: the O-DU-resident detector stays tiny.
    model = ZTCSIVerifier.default()
    assert model.num_parameters() < 2000


# ---------------------------------------------------------------------------
# Forward-pass contract
# ---------------------------------------------------------------------------


def test_forward_shapes_and_trust_range() -> None:
    model = ZTCSIVerifier(VerifierConfig(seed=0)).eval()
    x = _random_batch(16, seed=1)
    out = model(x)
    assert isinstance(out, VerifierOutput)
    assert out.trust.shape == (16,)
    assert out.expert_scores.shape == (16, N_EXPERTS)
    assert out.gate_weights.shape == (16, N_EXPERTS)
    # Trust and per-expert scores are probabilities.
    assert torch.all(out.trust >= 0.0) and torch.all(out.trust <= 1.0)
    assert torch.all(out.expert_scores >= 0.0) and torch.all(out.expert_scores <= 1.0)


def test_gate_weights_sum_to_one_full_fusion() -> None:
    model = ZTCSIVerifier(VerifierConfig(seed=0)).eval()
    out = model(_random_batch(8, seed=2))
    row_sums = out.gate_weights.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_forward_rejects_wrong_width() -> None:
    model = ZTCSIVerifier.default()
    # R1.4 re-worded the width error to name the config-resolved feature
    # contract (harq_history-aware) instead of the frozen FEATURE_NAMES.
    with pytest.raises(ValueError, match="feature-contract order"):
        model(torch.zeros((4, N_FEATURES + 1)))


def test_trust_score_matches_forward_trust() -> None:
    model = ZTCSIVerifier(VerifierConfig(seed=3)).eval()
    x = _random_batch(6, seed=4)
    torch.testing.assert_close(model.trust_score(x), model(x).trust)


# ---------------------------------------------------------------------------
# Ablation masking + graceful degradation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ablation", sorted(ABLATION_NAMES))
def test_ablation_masks_inactive_experts(ablation: str) -> None:
    model = ZTCSIVerifier(VerifierConfig(seed=5)).eval()
    mask = model.stream_mask_for(ablation)
    out = model(_random_batch(8, seed=6), stream_mask=mask)
    active = set(active_streams(ablation))
    for k, stream in enumerate(STREAM_ORDER):
        if stream in active:
            continue
        # Inactive experts contribute exactly zero mixing weight.
        assert torch.all(out.gate_weights[:, k] == 0.0)
    # Surviving experts still renormalize to a valid distribution.
    row_sums = out.gate_weights.sum(dim=1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    assert torch.all(out.trust >= 0.0) and torch.all(out.trust <= 1.0)


def test_single_stream_trust_equals_that_experts_probability() -> None:
    # With one active expert the gate must put weight 1 on it, so the fused
    # trust equals that expert's own anomaly probability.
    model = ZTCSIVerifier(VerifierConfig(seed=7)).eval()
    x = _random_batch(8, seed=8)
    for ablation in ("srs_dmrs_only", "harq_only", "reported_only"):
        mask = model.stream_mask_for(ablation)
        out = model(x, stream_mask=mask)
        k = STREAM_ORDER.index(active_streams(ablation)[0])
        torch.testing.assert_close(out.trust, out.expert_scores[:, k], atol=1e-6, rtol=0)
        torch.testing.assert_close(
            out.gate_weights[:, k], torch.ones_like(out.gate_weights[:, k]), atol=1e-6, rtol=0
        )


def test_masked_expert_evidence_is_zeroed_not_leaked() -> None:
    # Perturbing only an inactive stream's features must not change the
    # single-active-expert trust (its evidence was zeroed before the expert).
    model = ZTCSIVerifier(VerifierConfig(seed=9)).eval()
    x = _random_batch(8, seed=10)
    mask = model.stream_mask_for("harq_only")
    base = model(x, stream_mask=mask).trust
    # Corrupt the channel_ref columns (an inactive stream under harq_only).
    x2 = x.clone()
    for name in FEATURE_STREAMS["channel_ref"]:
        x2[:, FEATURE_NAMES.index(name)] += 100.0
    perturbed = model(x2, stream_mask=mask).trust
    torch.testing.assert_close(base, perturbed, atol=1e-6, rtol=0)


def test_empty_mask_raises() -> None:
    model = ZTCSIVerifier.default()
    with pytest.raises(ValueError, match="at least one"):
        model(_random_batch(4), stream_mask=torch.zeros(N_EXPERTS))


def test_wrong_mask_length_raises() -> None:
    model = ZTCSIVerifier.default()
    with pytest.raises(ValueError, match="entries"):
        model(_random_batch(4), stream_mask=torch.ones(N_EXPERTS + 1))


# ---------------------------------------------------------------------------
# Oracle provenance
# ---------------------------------------------------------------------------


def test_oracle_mediated_tracks_active_streams() -> None:
    model = ZTCSIVerifier.default()
    assert model.oracle_mediated() is True  # default all-active
    assert model.oracle_mediated(model.stream_mask_for("srs_dmrs_only")) is True
    assert model.oracle_mediated(model.stream_mask_for("harq_only")) is False
    assert model.oracle_mediated(model.stream_mask_for("reported_only")) is False


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_seeded_init_is_reproducible() -> None:
    a = ZTCSIVerifier(VerifierConfig(seed=42))
    b = ZTCSIVerifier(VerifierConfig(seed=42))
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert na == nb
        torch.testing.assert_close(pa, pb)


def test_seeded_init_does_not_perturb_global_rng() -> None:
    # fork_rng isolation: constructing a seeded model must not move the
    # global torch RNG stream (so the trainer's own seeding is untouched).
    torch.manual_seed(123)
    before = torch.randn(4)
    torch.manual_seed(123)
    _ = ZTCSIVerifier(VerifierConfig(seed=7))
    after = torch.randn(4)
    torch.testing.assert_close(before, after)


def test_forward_is_deterministic_in_eval() -> None:
    model = ZTCSIVerifier(VerifierConfig(seed=11)).eval()
    x = _random_batch(8, seed=12)
    torch.testing.assert_close(model(x).trust, model(x).trust)


# ---------------------------------------------------------------------------
# Sprint R1.4 -- HARQ/BLER history-window sibling detector (item 5b)
# ---------------------------------------------------------------------------

from verifier.features import (  # noqa: E402  (sprint-scoped import block)
    HARQ_HISTORY_WINDOWS,
    feature_names_for,
    feature_streams_for,
)


def test_default_config_is_frozen_v1_contract() -> None:
    """harq_history=None constructs the pre-R1.4 architecture bit-for-bit:
    same n_features, same expert dims, same state-dict keys and shapes.
    """
    model = ZTCSIVerifier(VerifierConfig(seed=0))
    assert model.config.harq_history is None
    assert model.n_features == N_FEATURES
    assert model.feature_names == FEATURE_NAMES
    dims = VerifierConfig().expert_dims()
    assert dims["harq_bler"] == len(FEATURE_STREAMS["harq_bler"])
    sd = model.state_dict()
    assert sd["experts.harq_bler.net.0.weight"].shape == (16, 5)
    assert sd["gate.net.0.weight"].shape == (16, N_FEATURES)


@pytest.mark.parametrize("history", HARQ_HISTORY_WINDOWS)
def test_history_sibling_widths(history: int) -> None:
    cfg = VerifierConfig(seed=0, harq_history=history)
    names = feature_names_for(history)
    streams = feature_streams_for(history)
    model = ZTCSIVerifier(cfg)
    assert model.n_features == len(names) == (N_FEATURES - 3) + 3 * history
    assert cfg.expert_dims()["harq_bler"] == 2 + 3 * history
    sd = model.state_dict()
    assert sd["experts.harq_bler.net.0.weight"].shape == (16, 2 + 3 * history)
    assert sd["gate.net.0.weight"].shape == (16, len(names))
    # Non-HARQ experts keep their frozen widths.
    for stream in STREAM_ORDER:
        if stream != "harq_bler":
            assert cfg.expert_dims()[stream] == len(streams[stream])
            assert cfg.expert_dims()[stream] == len(FEATURE_STREAMS[stream])


def test_history_sibling_forward_and_masking() -> None:
    history = 10
    cfg = VerifierConfig(seed=1, harq_history=history)
    model = ZTCSIVerifier(cfg)
    model.eval()
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.standard_normal((6, model.n_features)), dtype=torch.float32)
    out = model(x)
    assert isinstance(out, VerifierOutput)
    assert out.trust.shape == (6,)
    assert torch.all((out.trust >= 0.0) & (out.trust <= 1.0))
    # harq_only ablation still resolves through the same masks.
    mask = model.stream_mask_for("harq_only")
    out_h = model(x, stream_mask=mask)
    assert out_h.trust.shape == (6,)
    # Frozen-width input fails loud against the sibling.
    bad = torch.zeros((2, N_FEATURES), dtype=torch.float32)
    with pytest.raises(ValueError, match="feature-contract"):
        model(bad)


def test_history_config_rejects_bad_length() -> None:
    with pytest.raises(ValueError, match="harq_history"):
        VerifierConfig(harq_history=7)


def test_history_sibling_stays_small_for_odu_latency() -> None:
    # RQ5 guard: even the widest sibling (x=20 -> 74 features) stays a
    # shallow MLP ensemble, well under the O-DU latency budget class.
    model = ZTCSIVerifier(VerifierConfig(harq_history=20))
    assert model.num_parameters() < 5000
