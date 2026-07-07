"""Unit tests for the Sprint 7.3 actor-critic (:mod:`ppo_zt_la.actor_critic`).

Covers, per OFFLINE_DEFENSE.md Sprint 7.3 + the "LOLLA Analysis" adopt list:

* **Config.** Defaults construct; every validator raises
  :class:`ActorCriticConfigError`; ``from_mapping`` round-trips and rejects
  unknown keys (typo guard); ``config_hash`` is byte-stable and
  knob-sensitive; ``action_dim`` is pinned to the manuscript ``a_ZT`` = 4.
* **Welford normalizer.** Running mean/variance match numpy over
  multi-batch streams (order-of-batching invariant); ``normalize`` clips to
  ``+/- c_o`` and degrades to the plain clip before any update; ``freeze``
  blocks updates loudly; stats survive a ``state_dict`` round-trip
  (train/deploy parity -- the stats live in the checkpoint).
* **BoundedResidualHead.** Near-zero orthogonal init (gain 0.01) with
  guard biases strictly negative (deterministic guard-off at init);
  ``log_std`` clamped in the forward pass; the torch authority-budget /
  residual-scaling mirrors are **byte-parity** with
  :func:`ppo_zt_la.env.authority_budget_db` / ``decode_action`` semantics,
  and the emitted residual never exceeds the budget.
* **ZTActorCritic.** Seeded construction is deterministic (byte-identical
  state dicts) and seed-sensitive; the deterministic initial policy decodes
  to the zero-intervention action's MCS (the DEF-G2
  ``delta_ZT ~= 0 => MCS identical to the host controller`` paired-ablation
  invariant); ``act`` / ``evaluate_actions`` agree on log-probs; entropy
  matches the closed-form diagonal Gaussian; gradients flow through actor,
  ``log_std``, and critic; the checkpoint payload round-trips to identical
  outputs; and the RQ5 small-model guard holds.

Torch requirement
-----------------
The actor-critic is torch-backed, so these tests ``importorskip("torch")``
(the Sprint 5.2 detector-test convention): a torch-free CI host skips them
cleanly while the RTX-4090 workstation runs them for real. Everything is
CPU-only and tiny (batch <= 16). The env-parity tests additionally gate on
gymnasium because :mod:`ppo_zt_la.env` imports it at module load.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ppo_zt_la.actor_critic import (  # noqa: E402  (after importorskip guard)
    ACTION_DIM,
    ActorCriticConfig,
    ActorCriticConfigError,
    ActorCriticStateError,
    BoundedResidualHead,
    PolicyStep,
    RunningObsNormalizer,
    ZTActorCritic,
)

OBS_DIM = 46  # default env width: 16 + 3 * rho_window(10)


def _config(**overrides: object) -> ActorCriticConfig:
    kwargs: dict[str, object] = {"obs_dim": OBS_DIM, "init_seed": 0}
    kwargs.update(overrides)
    return ActorCriticConfig(**kwargs)  # type: ignore[arg-type]


def _obs_batch(batch: int = 8, *, seed: int = 0, dim: int = OBS_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((batch, dim))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_defaults_construct_and_pin_action_dim() -> None:
    cfg = _config()
    assert cfg.action_dim == ACTION_DIM == 4
    assert cfg.hidden_dim == 64  # LOLLA Table II
    assert cfg.n_hidden_layers == 2
    assert cfg.activation == "tanh"
    assert cfg.actor_output_gain == pytest.approx(0.01)  # near-zero init
    assert cfg.guard_bias_init < 0.0  # deterministic guard-off


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("obs_dim", 0, "obs_dim"),
        ("hidden_dim", 0, "hidden_dim"),
        ("n_hidden_layers", 0, "n_hidden_layers"),
        ("activation", "silu", "activation"),
        ("hidden_gain", 0.0, "hidden_gain"),
        ("actor_output_gain", -0.01, "actor_output_gain"),
        ("critic_output_gain", float("nan"), "critic_output_gain"),
        ("guard_bias_init", 0.5, "guard_bias_init"),
        ("obs_clip", 0.0, "obs_clip"),
        ("obs_norm_eps", 0.0, "obs_norm_eps"),
        ("log_std_min", 2.0, "log_std"),  # min >= max
        ("log_std_init", 5.0, "log_std_init"),  # outside bounds
    ],
)
def test_config_rejects_bad_hyperparams(field: str, value: object, match: str) -> None:
    with pytest.raises(ActorCriticConfigError, match=match):
        _config(**{field: value})


def test_config_from_mapping_round_trips_and_rejects_unknown_keys() -> None:
    cfg = _config(hidden_dim=32, log_std_init=-1.0)
    from dataclasses import asdict

    rebuilt = ActorCriticConfig.from_mapping(asdict(cfg))
    assert rebuilt == cfg

    with pytest.raises(ActorCriticConfigError, match="unknown"):
        ActorCriticConfig.from_mapping({"obs_dim": OBS_DIM, "hiden_dim": 32})
    with pytest.raises(ActorCriticConfigError, match="obs_dim"):
        ActorCriticConfig.from_mapping({"hidden_dim": 32})


def test_config_hash_byte_stable_and_knob_sensitive() -> None:
    a = _config()
    b = _config()
    assert a.config_hash() == b.config_hash()
    assert len(a.config_hash()) == 64
    assert a.config_hash() != _config(hidden_dim=32).config_hash()
    assert a.config_hash() != _config(guard_bias_init=-0.2).config_hash()


# ---------------------------------------------------------------------------
# RunningObsNormalizer (Welford; stats live in the checkpoint)
# ---------------------------------------------------------------------------


def test_normalizer_matches_numpy_across_batches() -> None:
    norm = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    chunks = [_obs_batch(5, seed=s) * (s + 1) + s for s in range(4)]
    for chunk in chunks:
        norm.update(chunk)
    stream = np.concatenate(chunks, axis=0)
    assert norm.n_observed == pytest.approx(stream.shape[0])
    np.testing.assert_allclose(norm.mean.numpy(), stream.mean(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(norm.variance.numpy(), stream.var(axis=0), rtol=1e-12, atol=1e-12)


def test_normalizer_batching_order_invariant() -> None:
    stream = _obs_batch(12, seed=7)
    a = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    a.update(stream)
    b = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    for row in stream:
        b.update(row)  # single-vector updates accepted
    np.testing.assert_allclose(a.mean.numpy(), b.mean.numpy(), atol=1e-10)
    np.testing.assert_allclose(a.variance.numpy(), b.variance.numpy(), atol=1e-10)


def test_normalizer_identity_clip_before_update_and_clips_after() -> None:
    clip = 3.0
    norm = RunningObsNormalizer(OBS_DIM, clip=clip, eps=1.0e-8)
    raw = np.full(OBS_DIM, 100.0)
    out = norm.normalize(raw)
    assert out.shape == (OBS_DIM,)
    # count == 0: mu = 0, var = 1 -> plain clip.
    assert torch.all(out == clip)

    norm.update(_obs_batch(16, seed=3))
    normed = norm.normalize(_obs_batch(16, seed=4) * 50.0)
    assert normed.dtype == torch.float32
    assert float(normed.abs().max()) <= clip + 1e-6


def test_normalizer_freeze_blocks_update_and_round_trips_state() -> None:
    norm = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    norm.update(_obs_batch(8, seed=1))
    norm.freeze()
    with pytest.raises(ActorCriticStateError, match="frozen"):
        norm.update(_obs_batch(2, seed=2))

    clone = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    clone.load_state_dict(norm.state_dict())
    assert bool(clone.frozen.item())
    np.testing.assert_array_equal(clone.mean.numpy(), norm.mean.numpy())
    np.testing.assert_array_equal(clone.m2.numpy(), norm.m2.numpy())
    x = _obs_batch(4, seed=5)
    np.testing.assert_array_equal(clone.normalize(x).numpy(), norm.normalize(x).numpy())


def test_normalizer_rejects_bad_shapes_and_nonfinite() -> None:
    norm = RunningObsNormalizer(OBS_DIM, clip=10.0, eps=1.0e-8)
    with pytest.raises(ActorCriticStateError, match="shaped"):
        norm.update(np.zeros((2, OBS_DIM + 1)))
    bad = np.zeros(OBS_DIM)
    bad[0] = np.nan
    with pytest.raises(ActorCriticStateError, match="non-finite"):
        norm.update(bad)


# ---------------------------------------------------------------------------
# BoundedResidualHead
# ---------------------------------------------------------------------------


def test_head_init_near_zero_with_guards_deterministically_off() -> None:
    model = ZTActorCritic(_config())
    head = model.policy_head
    # Orthogonal rows scaled by 0.01 -> per-component |mu| <= 0.01 * sqrt(h).
    bound = 0.01 * math.sqrt(model.config.hidden_dim)
    weight_row_norms = head.mean.weight.detach().norm(dim=1)
    assert torch.all(weight_row_norms <= bound + 1e-6)
    bias = head.mean.bias.detach()
    assert bias[0] == 0.0 and bias[1] == 0.0
    assert bias[2] == pytest.approx(model.config.guard_bias_init)
    assert bias[3] == pytest.approx(model.config.guard_bias_init)

    # Deterministic mean over a spread of observations: residual/rank tiny,
    # guard components strictly negative (probe/hold decode to off).
    step = model.act(_obs_batch(16, seed=11), deterministic=True)
    mean = step.action.detach()
    assert float(mean[:, :2].abs().max()) < 0.1
    assert torch.all(mean[:, 2] < 0.0)
    assert torch.all(mean[:, 3] < 0.0)


def test_head_log_std_clamped_in_forward() -> None:
    cfg = _config(log_std_min=-1.0, log_std_max=0.0, log_std_init=-0.5)
    model = ZTActorCritic(cfg)
    with torch.no_grad():
        model.policy_head.log_std.fill_(10.0)  # push beyond the clamp
    _, log_std = model.policy_head(torch.zeros(3, cfg.hidden_dim))
    assert torch.all(log_std == 0.0)  # clamped to log_std_max


def test_head_bounded_delta_never_exceeds_budget() -> None:
    for z in (0.0, 0.25, 0.5, 0.9, 1.0):
        budget = float(BoundedResidualHead.authority_budget(z, max_db=4.0, falloff_p=1.0).item())
        for raw in (-5.0, -1.0, -0.3, 0.0, 0.3, 1.0, 5.0):
            delta = float(
                BoundedResidualHead.bounded_delta_db(raw, z, max_db=4.0, falloff_p=1.0).item()
            )
            assert abs(delta) <= budget + 1e-12
    # Full distrust: authority vanishes for any raw sample.
    assert float(
        BoundedResidualHead.bounded_delta_db(1.0, 1.0, max_db=4.0, falloff_p=2.0).item()
    ) == pytest.approx(0.0)


def test_head_authority_budget_parity_with_env() -> None:
    env_mod = pytest.importorskip("ppo_zt_la.env")  # gymnasium-gated
    for p in (0.5, 1.0, 2.0):
        for z in (-0.5, 0.0, 0.1, 0.33, 0.5, 0.77, 1.0, 1.5):
            expected = env_mod.authority_budget_db(z, max_db=4.0, falloff_p=p)
            got = float(BoundedResidualHead.authority_budget(z, max_db=4.0, falloff_p=p).item())
            assert got == expected  # byte parity (both float64 paths)


def test_head_residual_scaling_parity_with_env_decode() -> None:
    env_mod = pytest.importorskip("ppo_zt_la.env")  # gymnasium-gated
    cfg = env_mod.ActionConfig(delta_max_db=4.0, authority_falloff_p=1.0)
    for z in (0.0, 0.4, 0.9):
        for raw0 in (-2.0, -0.7, 0.0, 0.7, 2.0):
            action = env_mod.decode_action(
                np.array([raw0, 0.0, -1.0, -1.0]), z_t=z, nominal_rank=2, cfg=cfg
            )
            mirrored = float(
                BoundedResidualHead.bounded_delta_db(
                    raw0, z, max_db=cfg.delta_max_db, falloff_p=cfg.authority_falloff_p
                ).item()
            )
            assert mirrored == action.delta_zt_db  # byte parity


# ---------------------------------------------------------------------------
# ZTActorCritic -- determinism, near-nominal init, PPO surfaces
# ---------------------------------------------------------------------------


def test_seeded_construction_is_deterministic_and_seed_sensitive() -> None:
    a = ZTActorCritic(_config(init_seed=123))
    b = ZTActorCritic(_config(init_seed=123))
    for (ka, ta), (kb, tb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert ka == kb
        assert torch.equal(ta, tb)
    c = ZTActorCritic(_config(init_seed=124))
    weights_differ = any(
        not torch.equal(ta, tc)
        for ta, tc in zip(a.state_dict().values(), c.state_dict().values(), strict=True)
    )
    assert weights_differ


def test_seeded_construction_ignores_ambient_rng_state() -> None:
    torch.manual_seed(999)
    a = ZTActorCritic(_config(init_seed=7))
    torch.manual_seed(31337)
    b = ZTActorCritic(_config(init_seed=7))
    for ta, tb in zip(a.state_dict().values(), b.state_dict().values(), strict=True):
        assert torch.equal(ta, tb)


def test_initial_deterministic_policy_is_near_nominal_through_env_decode() -> None:
    """The DEF-G2 chain: near-zero init => decode ~= ZTAction.nominal.

    The initial deterministic action must decode to no rank cap, no
    probe, no hold, and a residual within the tiny init envelope -- the
    guard components deterministically (negative bias), the rank cap
    because the near-zero rank signal rounds to a zero drop.
    """
    env_mod = pytest.importorskip("ppo_zt_la.env")  # gymnasium-gated
    cfg = env_mod.ActionConfig()
    model = ZTActorCritic(_config())
    step = model.act(_obs_batch(16, seed=21), deterministic=True)
    for row in step.action.detach().numpy():
        for nominal_rank in (1, 2, 4):
            action = env_mod.decode_action(row, z_t=0.0, nominal_rank=nominal_rank, cfg=cfg)
            assert action.probe is False
            assert action.hold is False
            assert action.rank_cap == nominal_rank
            assert abs(action.delta_zt_db) <= 0.1 * cfg.delta_max_db


def test_initial_residual_leaves_lut_mcs_at_host_decision() -> None:
    """delta_ZT ~= 0 => MCS identical to the zero-residual host decision.

    Evaluated through a 1-dB-binned analytic LUT at bin centers (the
    knife-edge-free view of the invariant): the initial policy's residual
    (|delta| <= ~0.4 dB at the 4 dB budget) never moves the selected MCS
    relative to delta_ZT = 0. The exact-zero action's byte-identical
    passthrough is asserted at the env level in test_zt_env.py.
    """

    def lut(sinr_db: float) -> int:
        return int(np.clip(math.floor(sinr_db + 5.0), 0, 27))

    model = ZTActorCritic(_config())
    step = model.act(_obs_batch(16, seed=33), deterministic=True)
    raw_deltas = step.action.detach().numpy()[:, 0]
    budget = 4.0  # full trust, ActionConfig default delta_max_db
    for gamma_auth in np.arange(-4.5, 22.5, 1.0):  # bin centers
        base_mcs = lut(float(gamma_auth))
        for raw in raw_deltas:
            delta = float(np.clip(raw, -1.0, 1.0)) * budget
            assert lut(float(gamma_auth) + delta) == base_mcs


def test_act_and_evaluate_actions_agree() -> None:
    model = ZTActorCritic(_config())
    obs = _obs_batch(8, seed=2)
    gen = torch.Generator().manual_seed(0)
    step = model.act(obs, generator=gen)
    assert isinstance(step, PolicyStep)
    assert step.action.shape == (8, ACTION_DIM)
    assert step.log_prob.shape == (8,)
    assert step.value.shape == (8,)

    log_prob, entropy, value = model.evaluate_actions(obs, step.action.detach())
    np.testing.assert_allclose(log_prob.detach().numpy(), step.log_prob.detach().numpy(), rtol=1e-6)
    np.testing.assert_allclose(value.detach().numpy(), step.value.detach().numpy(), rtol=1e-6)
    assert torch.all(entropy > 0.0)


def test_entropy_matches_closed_form_gaussian() -> None:
    model = ZTActorCritic(_config(log_std_init=-0.5))
    _, entropy, _ = model.evaluate_actions(_obs_batch(4, seed=9), torch.zeros(4, ACTION_DIM))
    expected = ACTION_DIM * (0.5 * math.log(2.0 * math.pi * math.e) + (-0.5))
    np.testing.assert_allclose(entropy.detach().numpy(), expected, rtol=1e-5)


def test_sampling_is_generator_seeded_and_deterministic_mode_returns_mean() -> None:
    model = ZTActorCritic(_config())
    obs = _obs_batch(4, seed=6)
    s1 = model.act(obs, generator=torch.Generator().manual_seed(42))
    s2 = model.act(obs, generator=torch.Generator().manual_seed(42))
    assert torch.equal(s1.action, s2.action)
    s3 = model.act(obs, generator=torch.Generator().manual_seed(43))
    assert not torch.equal(s1.action, s3.action)

    det = model.act(obs, deterministic=True)
    assert torch.equal(det.action, det.mean)


def test_gradients_flow_through_actor_log_std_and_critic() -> None:
    model = ZTActorCritic(_config())
    obs = _obs_batch(8, seed=4)
    actions = torch.as_tensor(_obs_batch(8, seed=5, dim=ACTION_DIM), dtype=torch.float32)
    log_prob, entropy, value = model.evaluate_actions(obs, actions)
    loss = -(log_prob.mean()) - 0.01 * entropy.mean() + 0.5 * (value**2).mean()
    loss.backward()
    assert model.policy_head.mean.weight.grad is not None
    assert float(model.policy_head.mean.weight.grad.abs().sum()) > 0.0
    assert model.policy_head.log_std.grad is not None
    assert float(model.policy_head.log_std.grad.abs().sum()) > 0.0
    assert model.value_head.weight.grad is not None
    assert float(model.value_head.weight.grad.abs().sum()) > 0.0


def test_normalization_is_applied_and_checkpointed() -> None:
    model = ZTActorCritic(_config())
    obs = _obs_batch(8, seed=13) * 25.0 + 100.0  # far from zero-mean/unit-var
    before = model.act(obs, deterministic=True).action.detach()
    model.update_obs_stats(obs)
    after = model.act(obs, deterministic=True).action.detach()
    assert not torch.equal(before, after)  # stats changed the policy input

    payload = model.to_checkpoint_payload()
    clone = ZTActorCritic.from_checkpoint_payload(payload)
    assert clone.obs_normalizer.n_observed == model.obs_normalizer.n_observed
    np.testing.assert_array_equal(
        clone.act(obs, deterministic=True).action.detach().numpy(), after.numpy()
    )


def test_checkpoint_payload_round_trip_and_version_guard() -> None:
    model = ZTActorCritic(_config(hidden_dim=32))
    model.update_obs_stats(_obs_batch(8, seed=17))
    payload = model.to_checkpoint_payload()
    assert payload["config_hash"] == model.config.config_hash()

    clone = ZTActorCritic.from_checkpoint_payload(payload)
    obs = _obs_batch(4, seed=18)
    np.testing.assert_array_equal(
        clone.act(obs, deterministic=True).action.detach().numpy(),
        model.act(obs, deterministic=True).action.detach().numpy(),
    )
    np.testing.assert_array_equal(
        clone.value(obs).detach().numpy(), model.value(obs).detach().numpy()
    )

    bad = dict(payload)
    bad["format_version"] = 999
    with pytest.raises(ActorCriticStateError, match="format_version"):
        ZTActorCritic.from_checkpoint_payload(bad)


def test_evaluate_actions_rejects_wrong_action_width() -> None:
    model = ZTActorCritic(_config())
    with pytest.raises(ActorCriticStateError, match="trailing dim"):
        model.evaluate_actions(_obs_batch(2, seed=1), torch.zeros(2, ACTION_DIM + 1))


def test_obs_dim_mismatch_fails_loudly() -> None:
    model = ZTActorCritic(_config())
    with pytest.raises(ActorCriticStateError, match="shaped"):
        model.act(np.zeros((2, OBS_DIM + 3)))


def test_rq5_small_model_guard() -> None:
    """O-DU-resident latency budget: the default policy stays tiny."""
    model = ZTActorCritic(_config())
    assert model.num_parameters() < 50_000
