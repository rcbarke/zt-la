"""Unit tests for the Sprint R3.4 Part-II six-leg dispatch in ``06_eval``.

Covers, against REAL (tiny) torch checkpoints written through the trainers'
own payload contracts:

* ``FrozenDQNPolicy``: loads a ``05b``-format checkpoint, emits a ``(4,)``
  raw action that is exactly a row of the pinned 28-level discrete table,
  enforces the observation-width contract, and refuses PPO payloads.
* ``_parse_leg_specs``: Part-II defaults, ``--leg-spec`` re-pins, and the
  fail-loud paths (unknown leg, malformed spec, unknown learner).
* ``_resolve_controllers``: one dispatch resolves legacy names plus all four
  alias legs across THREE experiments (Run-4 PPO, Run-5 PPO, DQN), emits
  bundles under the prose leg names, returns the provenance block, and
  fails loud naming the leg on a missing checkpoint or unknown rung.
* ``_resolve_tau`` / ``_resolve_kpi_thresholds``: the ``preferred``
  headline source wins over list order; legacy behavior unchanged when the
  preferred leg is absent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from ppo_zt_la.dqn import (  # noqa: E402
    N_DISCRETE_ACTIONS,
    QNetworkConfig,
    ZTQNetwork,
    discrete_action_table,
)
from ppo_zt_la.policy_runtime import FrozenDQNPolicy, PolicyRuntimeError  # noqa: E402


def _load_driver() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "06_eval_resilient_la.py"
    spec = importlib.util.spec_from_file_location("six_leg_driver", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass field-type resolution needs this
    spec.loader.exec_module(module)
    return module


_DRIVER = _load_driver()

_OBS_DIM_9D = 12  # tiny stand-ins; contract is width-match, not the real 46/52
_OBS_DIM_FCH = 18


# ---------------------------------------------------------------------------
# Checkpoint fixtures (real torch payloads through the trainers' contracts)
# ---------------------------------------------------------------------------


def _write_dqn_checkpoint(path: Path, *, obs_dim: int, variant: str) -> None:
    model = ZTQNetwork(
        QNetworkConfig(obs_dim=obs_dim, hidden_dim=8, n_hidden_layers=1, init_seed=0)
    )
    payload = model.to_checkpoint_payload()
    payload["duals"] = {"lambda_tail": 0.0}
    payload["provenance"] = {"variant": variant, "seed": 0, "oracle_mediated": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _write_ppo_checkpoint(path: Path, *, obs_dim: int, variant: str) -> None:
    from ppo_zt_la.actor_critic import ActorCriticConfig, ZTActorCritic

    model = ZTActorCritic(
        ActorCriticConfig(obs_dim=obs_dim, hidden_dim=8, n_hidden_layers=1, init_seed=0)
    )
    model.obs_normalizer.freeze()
    payload = model.to_checkpoint_payload()
    payload["duals"] = {}
    payload["provenance"] = {"variant": variant, "seed": 0, "oracle_mediated": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


# ---------------------------------------------------------------------------
# FrozenDQNPolicy
# ---------------------------------------------------------------------------


def test_frozen_dqn_policy_raw_action_is_table_row(tmp_path: Path) -> None:
    ckpt = tmp_path / "dqn_run5__dqn_zt_la_fch__seed0.pt"
    _write_dqn_checkpoint(ckpt, obs_dim=_OBS_DIM_FCH, variant="dqn_zt_la_fch")
    policy = FrozenDQNPolicy(ckpt)
    assert policy.obs_dim == _OBS_DIM_FCH
    assert policy.variant == "dqn_zt_la_fch"
    action = policy.raw_action(np.zeros(_OBS_DIM_FCH))
    assert action.shape == (4,)
    table = discrete_action_table()
    assert any(np.array_equal(action, table[i]) for i in range(N_DISCRETE_ACTIONS))
    # deterministic: same obs -> same row
    assert np.array_equal(action, policy.raw_action(np.zeros(_OBS_DIM_FCH)))


def test_frozen_dqn_policy_enforces_obs_width(tmp_path: Path) -> None:
    ckpt = tmp_path / "d.pt"
    _write_dqn_checkpoint(ckpt, obs_dim=_OBS_DIM_FCH, variant="dqn_zt_la_fch")
    policy = FrozenDQNPolicy(ckpt)
    with pytest.raises(PolicyRuntimeError, match="observation width"):
        policy.raw_action(np.zeros(_OBS_DIM_FCH + 1))


def test_frozen_dqn_policy_rejects_ppo_payload(tmp_path: Path) -> None:
    ckpt = tmp_path / "ppo.pt"
    _write_ppo_checkpoint(ckpt, obs_dim=_OBS_DIM_9D, variant="full_ppo_zt_la")
    with pytest.raises(PolicyRuntimeError, match="malformed DQN checkpoint"):
        FrozenDQNPolicy(ckpt)


def test_frozen_dqn_policy_missing_checkpoint_fails_loud(tmp_path: Path) -> None:
    with pytest.raises(PolicyRuntimeError, match="not found"):
        FrozenDQNPolicy(tmp_path / "absent.pt")


# ---------------------------------------------------------------------------
# _parse_leg_specs
# ---------------------------------------------------------------------------


def test_leg_spec_defaults_pin_part2_reading(tmp_path: Path) -> None:
    specs = _DRIVER._parse_leg_specs([], config_dir=tmp_path)
    assert set(specs) == {
        "direct_mcs_rl",
        "dqn",
        "dqn_vanilla",
        "full_ppo_zt_la_9d",
        "full_ppo_zt_la_fch",
    }
    assert specs["direct_mcs_rl"].learner == "ppo"
    assert specs["direct_mcs_rl"].rung == "residual_lut_fixed"
    assert specs["direct_mcs_rl"].config_path.name == "ppo_zt_la_run4.yaml"
    assert specs["dqn"].learner == "dqn"
    assert specs["dqn"].rung == "dqn_zt_la_fch"
    assert specs["dqn_vanilla"].learner == "dqn"
    assert specs["dqn_vanilla"].rung == "dqn_zt_la"
    assert specs["full_ppo_zt_la_9d"].config_path.name == "ppo_zt_la_run4.yaml"
    assert specs["full_ppo_zt_la_fch"].config_path.name == "ppo_zt_la_run5.yaml"


def test_leg_spec_override_repins(tmp_path: Path) -> None:
    specs = _DRIVER._parse_leg_specs(["dqn=dqn:dqn_run5.yaml:dqn_zt_la"], config_dir=tmp_path)
    assert specs["dqn"].rung == "dqn_zt_la"


@pytest.mark.parametrize(
    "raw",
    [
        "nominal_no_defense=ppo:x.yaml:full_ppo_zt_la",  # not an alias leg
        "dqn=notalearner:x.yaml:rung",  # unknown learner
        "dqn=dqn:x.yaml",  # malformed (2 parts)
        "dqn",  # no '='
        "dqn=dqn::rung",  # empty CONFIG
    ],
)
def test_leg_spec_fail_loud(tmp_path: Path, raw: str) -> None:
    with pytest.raises(_DRIVER.DriverError):
        _DRIVER._parse_leg_specs([raw], config_dir=tmp_path)


# ---------------------------------------------------------------------------
# _resolve_controllers: six legs, three experiments, one dispatch
# ---------------------------------------------------------------------------


def _fake_experiment_tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Configs + checkpoints for run4/run5 PPO and DQN, tiny but real."""
    cfg_dir = tmp_path / "configs"
    ppo_root = tmp_path / "ck" / "ppo_zt_la"
    dqn_root = tmp_path / "ck" / "dqn_zt_la"
    cfg_dir.mkdir(parents=True)

    def _rung(name: str, env: str, reward: str) -> SimpleNamespace:
        return SimpleNamespace(name=name, env_config=env, reward_config=reward)

    run4 = SimpleNamespace(
        name="ppo_zt_la_run4",
        ladder=[
            _rung("residual_lut_fixed", "env_residual.yaml", "reward_fixed.yaml"),
            _rung("full_ppo_zt_la", "env.yaml", "reward_full.yaml"),
        ],
    )
    run5 = SimpleNamespace(
        name="ppo_zt_la_run5",
        ladder=[_rung("full_ppo_zt_la", "env_fch.yaml", "reward_full.yaml")],
    )
    dqn5 = SimpleNamespace(
        name="dqn_run5",
        ladder=[
            _rung("dqn_zt_la", "env.yaml", "reward_full.yaml"),
            _rung("dqn_zt_la_fch", "env_fch.yaml", "reward_full.yaml"),
        ],
    )
    for fname in (
        "ppo_zt_la_run4.yaml",
        "ppo_zt_la_run5.yaml",
        "dqn_run5.yaml",
        "env.yaml",
        "env_fch.yaml",
        "env_residual.yaml",
        "reward_full.yaml",
        "reward_fixed.yaml",
    ):
        (cfg_dir / fname).write_text("{}\n", encoding="utf-8")

    _write_ppo_checkpoint(
        ppo_root / "residual_lut_fixed" / "ppo_zt_la_run4__residual_lut_fixed__seed0.pt",
        obs_dim=_OBS_DIM_9D,
        variant="residual_lut_fixed",
    )
    _write_ppo_checkpoint(
        ppo_root / "full_ppo_zt_la" / "ppo_zt_la_run4__full_ppo_zt_la__seed0.pt",
        obs_dim=_OBS_DIM_9D,
        variant="full_ppo_zt_la",
    )
    _write_ppo_checkpoint(
        ppo_root / "full_ppo_zt_la" / "ppo_zt_la_run5__full_ppo_zt_la__seed0.pt",
        obs_dim=_OBS_DIM_FCH,
        variant="full_ppo_zt_la",
    )
    _write_dqn_checkpoint(
        dqn_root / "dqn_zt_la_fch" / "dqn_run5__dqn_zt_la_fch__seed0.pt",
        obs_dim=_OBS_DIM_FCH,
        variant="dqn_zt_la_fch",
    )
    _write_dqn_checkpoint(
        dqn_root / "dqn_zt_la" / "dqn_run5__dqn_zt_la__seed0.pt",
        obs_dim=_OBS_DIM_9D,
        variant="dqn_zt_la",
    )

    # loaders keyed by config filename; env/reward loads return sentinels
    def fake_load_ppo(path: Path | str) -> SimpleNamespace:
        return {"ppo_zt_la_run4.yaml": run4, "ppo_zt_la_run5.yaml": run5}[Path(path).name]

    def fake_load_dqn(path: Path | str) -> SimpleNamespace:
        return {"dqn_run5.yaml": dqn5}[Path(path).name]

    return cfg_dir, ppo_root, dqn_root, fake_load_ppo, fake_load_dqn, run5


@pytest.fixture()
def six_leg_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_dir, ppo_root, dqn_root, fake_ppo, fake_dqn, run5 = _fake_experiment_tree(tmp_path)

    import ppo_zt_la.dqn as dqn_mod
    import ppo_zt_la.env as env_mod
    import ppo_zt_la.reward as reward_mod
    import ppo_zt_la.train as train_mod

    monkeypatch.setattr(train_mod, "load_ppo_config", fake_ppo)
    monkeypatch.setattr(dqn_mod, "load_dqn_config", fake_dqn)
    monkeypatch.setattr(
        env_mod, "load_env_config", lambda p: SimpleNamespace(env_yaml=Path(p).name)
    )

    def fake_weights(p: Path | str) -> SimpleNamespace:
        tau = 0.1 if "full" in Path(p).name else 0.2
        return SimpleNamespace(
            reward=SimpleNamespace(tau=tau),
            duals=SimpleNamespace(epsilon_tail=0.01, epsilon_fr=0.02, epsilon_osc=0.03),
        )

    monkeypatch.setattr(reward_mod, "load_reward_weights", fake_weights)
    monkeypatch.setattr(reward_mod, "ZTReward", lambda w, r: SimpleNamespace(weights=w, rue=r))
    monkeypatch.setattr(
        _DRIVER,
        "_ppo_checkpoint_path",
        lambda name, var: ppo_root / var / f"{name}__{var}__seed0.pt",
    )
    return cfg_dir, dqn_root, run5


_SIX = (
    "nominal_no_defense",
    "hard_guard",
    "direct_mcs_rl",
    "dqn",
    "full_ppo_zt_la_9d",
    "full_ppo_zt_la_fch",
)


def test_resolve_controllers_six_legs_one_dispatch(six_leg_env) -> None:
    cfg_dir, dqn_root, run5 = six_leg_env
    bundles, prov = _DRIVER._resolve_controllers(
        list(_SIX),
        config_dir=cfg_dir,
        ppo_cfg=run5,
        rue_params=None,
        leg_specs=_DRIVER._parse_leg_specs([], config_dir=cfg_dir),
        dqn_checkpoint_root=dqn_root,
    )
    assert [b.name for b in bundles] == list(_SIX)
    assert [b.is_ppo for b in bundles] == [False, False, True, True, True, True]
    # cross-experiment checkpoints in ONE dispatch
    assert "ppo_zt_la_run4__residual_lut_fixed" in prov["direct_mcs_rl"]["checkpoint"]
    assert "ppo_zt_la_run4__full_ppo_zt_la" in prov["full_ppo_zt_la_9d"]["checkpoint"]
    assert "ppo_zt_la_run5__full_ppo_zt_la" in prov["full_ppo_zt_la_fch"]["checkpoint"]
    assert "dqn_run5__dqn_zt_la_fch" in prov["dqn"]["checkpoint"]
    # each leg carries ITS OWN experiment's env pin, not --config's
    by_name = {b.name: b for b in bundles}
    assert by_name["direct_mcs_rl"].env_config.env_yaml == "env_residual.yaml"
    assert by_name["full_ppo_zt_la_9d"].env_config.env_yaml == "env.yaml"
    assert by_name["full_ppo_zt_la_fch"].env_config.env_yaml == "env_fch.yaml"
    assert by_name["dqn"].env_config.env_yaml == "env_fch.yaml"
    # the DQN bundle's policy is the DQN runtime with the widened obs
    assert isinstance(by_name["dqn"].policy, FrozenDQNPolicy)
    assert by_name["dqn"].policy.obs_dim == _OBS_DIM_FCH
    assert by_name["full_ppo_zt_la_9d"].policy.obs_dim == _OBS_DIM_9D


def test_resolve_controllers_missing_checkpoint_names_leg(six_leg_env, tmp_path: Path) -> None:
    cfg_dir, _dqn_root, run5 = six_leg_env
    with pytest.raises(_DRIVER.DriverError, match=r"DQN checkpoint not found"):
        _DRIVER._resolve_controllers(
            ["dqn"],
            config_dir=cfg_dir,
            ppo_cfg=run5,
            rue_params=None,
            leg_specs=_DRIVER._parse_leg_specs([], config_dir=cfg_dir),
            dqn_checkpoint_root=tmp_path / "empty",
        )


def test_resolve_controllers_unknown_rung_fails_loud(six_leg_env) -> None:
    cfg_dir, dqn_root, run5 = six_leg_env
    with pytest.raises(_DRIVER.DriverError, match="rung 'nope'"):
        _DRIVER._resolve_controllers(
            ["dqn"],
            config_dir=cfg_dir,
            ppo_cfg=run5,
            rue_params=None,
            leg_specs=_DRIVER._parse_leg_specs(["dqn=dqn:dqn_run5.yaml:nope"], config_dir=cfg_dir),
            dqn_checkpoint_root=dqn_root,
        )


def test_legacy_names_unchanged(six_leg_env) -> None:
    cfg_dir, dqn_root, run5 = six_leg_env
    bundles, prov = _DRIVER._resolve_controllers(
        ["nominal_no_defense", "hard_guard", "full_ppo_zt_la"],
        config_dir=cfg_dir,
        ppo_cfg=run5,
        rue_params=None,
        leg_specs=_DRIVER._parse_leg_specs([], config_dir=cfg_dir),
        dqn_checkpoint_root=dqn_root,
    )
    assert prov == {}
    assert [b.name for b in bundles] == ["nominal_no_defense", "hard_guard", "full_ppo_zt_la"]
    assert "ppo_zt_la_run5__full_ppo_zt_la" in str(bundles[2].policy.checkpoint_path)


# ---------------------------------------------------------------------------
# KPI source preference
# ---------------------------------------------------------------------------


def _bundle(name: str, tau: float | None) -> SimpleNamespace:
    reward = None
    if tau is not None:
        reward = SimpleNamespace(
            weights=SimpleNamespace(
                reward=SimpleNamespace(tau=tau),
                duals=SimpleNamespace(
                    epsilon_tail=tau + 0.001, epsilon_fr=tau + 0.002, epsilon_osc=tau + 0.003
                ),
            )
        )
    return SimpleNamespace(name=name, is_ppo=reward is not None, reward=reward)


_SEVEN = (
    "nominal_no_defense",
    "hard_guard",
    "direct_mcs_rl",
    "dqn",
    "dqn_vanilla",
    "full_ppo_zt_la_9d",
    "full_ppo_zt_la_fch",
)


def test_resolve_controllers_seven_legs_one_dispatch(six_leg_env) -> None:
    """Both DQN rungs ride one dispatch as distinct legs (no artifact split)."""
    cfg_dir, dqn_root, run5 = six_leg_env
    bundles, prov = _DRIVER._resolve_controllers(
        list(_SEVEN),
        config_dir=cfg_dir,
        ppo_cfg=run5,
        rue_params=None,
        leg_specs=_DRIVER._parse_leg_specs([], config_dir=cfg_dir),
        dqn_checkpoint_root=dqn_root,
    )
    assert [b.name for b in bundles] == list(_SEVEN)
    assert "dqn_run5__dqn_zt_la_fch" in prov["dqn"]["checkpoint"]
    assert "dqn_run5__dqn_zt_la__seed0" in prov["dqn_vanilla"]["checkpoint"]
    assert prov["dqn"]["checkpoint"] != prov["dqn_vanilla"]["checkpoint"]
    by_name = {b.name: b for b in bundles}
    # each DQN leg carries its own rung's env pin and obs width
    assert by_name["dqn"].env_config.env_yaml == "env_fch.yaml"
    assert by_name["dqn_vanilla"].env_config.env_yaml == "env.yaml"
    assert by_name["dqn"].policy.obs_dim == _OBS_DIM_FCH
    assert by_name["dqn_vanilla"].policy.obs_dim == _OBS_DIM_9D
    assert isinstance(by_name["dqn_vanilla"].policy, FrozenDQNPolicy)


def test_kpi_preference_beats_list_order() -> None:
    bundles = [
        _bundle("nominal_no_defense", None),
        _bundle("direct_mcs_rl", 0.2),  # frozen-duals leg listed first
        _bundle("full_ppo_zt_la_fch", 0.1),
    ]
    assert _DRIVER._resolve_tau(bundles, preferred="full_ppo_zt_la_fch") == pytest.approx(0.1)
    th = _DRIVER._resolve_kpi_thresholds(bundles, tau=0.1, preferred="full_ppo_zt_la_fch")
    assert th["epsilon_tail"] == pytest.approx(0.101)


def test_kpi_preference_absent_falls_back_to_first_ppo() -> None:
    bundles = [_bundle("nominal_no_defense", None), _bundle("direct_mcs_rl", 0.2)]
    assert _DRIVER._resolve_tau(bundles, preferred="full_ppo_zt_la_fch") == pytest.approx(0.2)
    assert _DRIVER._resolve_tau(bundles) == pytest.approx(0.2)  # legacy unchanged


# ---------------------------------------------------------------------------
# Sprint R2.3 wiring: surface-mode collector feeds the pure K8 builder
# ---------------------------------------------------------------------------


def test_urllc_surface_collector_shape_feeds_builder() -> None:
    """The 06 collector's per-leg dict satisfies build_urllc_packet_surface."""
    from attacks.impact.defense_artifacts import build_urllc_packet_surface

    leg = {
        "urllc_packet_present": [True, False, True, True],
        "urllc_deadline_met": [True, False, False, True],
        "decoded": [True, True, False, True],
    }
    surface = build_urllc_packet_surface(
        {"tdl_c": {"full_ppo_zt_la_fch": [leg, leg]}}, deadline_window_slots=1
    )
    block = surface["packets"]["tdl_c"]["full_ppo_zt_la_fch"]
    assert block["n_packets"] == 6  # 3 packets per leg x 2 legs
    assert block["n_met"] + block["n_missed"] + block["n_censored"] == 6
    assert len(block["slack_slots"]) == 6
    assert surface["meta"]["kpi"] == "K8"


def test_surface_mode_cli_flags_parse() -> None:
    argv = [
        "--manifest",
        "m.json",
        "--dataset-short-sha",
        "x",
        "--emit-urllc-surface",
        "--urllc-surface-controllers",
        "nominal_no_defense",
        "dqn_vanilla",
    ]
    args = _DRIVER._parse_args(argv)
    assert args.emit_urllc_surface is True
    assert args.urllc_surface_controllers == ["nominal_no_defense", "dqn_vanilla"]
    default = _DRIVER._parse_args(["--manifest", "m.json", "--dataset-short-sha", "x"])
    assert default.emit_urllc_surface is False
    assert default.urllc_surface_controllers == [
        "nominal_no_defense",
        "hard_guard",
        "full_ppo_zt_la_fch",
    ]
