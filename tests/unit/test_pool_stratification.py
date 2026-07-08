"""Sprint 8.2 -- channel-stratified replay-pool subsampling.

Covers the Run-4 pool changes (``docs/dev/RL_OPTIMIZATION.md``):

* ``subsample_scenarios(channels=None)`` is byte-identical to the
  pre-Run-4 attack-only implementation (an inline legacy oracle
  reproduces the original algorithm verbatim), so Run-3 provenance
  stays reproducible under the new code.
* ``channels=...`` stratifies by ``(attack, channel)`` with a floor of
  one scenario per cell, deterministically, with sorted byte-stable
  output.
* ``TrainPoolConfig`` accepts / validates ``stratify_channels`` and
  rejects unknown keys as before.
* ``PPOExperimentConfig.config_hash`` is unchanged for legacy configs
  (flag absent or false) and changes when the flag is true.

Import discipline: this module imports ``ppo_zt_la.train`` only, which
must load torch/gymnasium-free.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from ppo_zt_la.train import (
    PPOTrainError,
    TrainPoolConfig,
    load_ppo_config,
    subsample_scenarios,
)

# ---------------------------------------------------------------------------
# Inline legacy oracle: the pre-Run-4 attack-only algorithm, verbatim.
# ---------------------------------------------------------------------------


def _legacy_subsample(scenario_ids, attacks, *, max_scenarios, seed):
    ids = [str(s) for s in scenario_ids]
    if max_scenarios is None or int(max_scenarios) >= len(ids):
        return sorted(ids)
    budget = int(max_scenarios)
    by_attack: dict[str, list[str]] = {}
    for sid, attack in sorted(zip(ids, attacks, strict=True)):
        by_attack.setdefault(str(attack), []).append(sid)
    families = sorted(by_attack)
    rng = np.random.default_rng(int(seed))
    total = len(ids)
    quotas = {fam: max(1, int(budget * len(by_attack[fam]) / total)) for fam in families}
    while sum(quotas.values()) > budget:
        fam = max((f for f in families if quotas[f] > 1), key=lambda f: quotas[f])
        quotas[fam] -= 1
    remainders = sorted(
        families,
        key=lambda f: (budget * len(by_attack[f]) / total) - quotas[f],
        reverse=True,
    )
    idx = 0
    while sum(quotas.values()) < budget:
        fam = remainders[idx % len(remainders)]
        if quotas[fam] < len(by_attack[fam]):
            quotas[fam] += 1
        idx += 1
    chosen: list[str] = []
    for fam in families:
        pool = by_attack[fam]
        take = min(quotas[fam], len(pool))
        picks = rng.choice(len(pool), size=take, replace=False)
        chosen.extend(pool[i] for i in sorted(int(p) for p in picks))
    return sorted(chosen)


def _synthetic_pool(seed: int, n: int = 400):
    """Deterministic synthetic (id, attack, channel) pool with skew."""
    rng = np.random.default_rng(seed)
    attacks_menu = [
        "null",
        "over_report",
        "under_report",
        "oscillatory",
        "targeted_tail",
        "ri_inflate",
        "harq_tamper",
    ]
    channels_menu = ["awgn", "cdl_a", "tdl_c", "tdl_d", "urban_canyon_multiue"]
    ids = [f"scn_{i:05d}" for i in range(n)]
    attacks = [attacks_menu[int(rng.integers(len(attacks_menu)))] for _ in range(n)]
    channels = [channels_menu[int(rng.integers(len(channels_menu)))] for _ in range(n)]
    return ids, attacks, channels


class TestLegacyEquivalence:
    """channels=None must reproduce the pre-Run-4 pools bit-for-bit."""

    @pytest.mark.parametrize("case_seed", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("budget", [7, 32, 128, 399])
    def test_matches_legacy_oracle(self, case_seed: int, budget: int) -> None:
        ids, attacks, _ = _synthetic_pool(case_seed)
        got = subsample_scenarios(ids, attacks, max_scenarios=budget, seed=case_seed)
        want = _legacy_subsample(ids, attacks, max_scenarios=budget, seed=case_seed)
        assert got == want

    def test_none_budget_returns_sorted_pool(self) -> None:
        ids, attacks, _ = _synthetic_pool(7, n=25)
        assert subsample_scenarios(ids, attacks, max_scenarios=None, seed=0) == sorted(ids)

    def test_legacy_error_message_contract(self) -> None:
        ids, attacks, _ = _synthetic_pool(0, n=50)
        with pytest.raises(PPOTrainError, match="cannot cover"):
            subsample_scenarios(ids, attacks, max_scenarios=2, seed=0)


class TestChannelStratification:
    def test_floor_one_per_channel_operator_cell(self) -> None:
        ids, attacks, channels = _synthetic_pool(11)
        present = {(a, c) for a, c in zip(attacks, channels, strict=True)}
        budget = max(len(present), 64)
        out = subsample_scenarios(ids, attacks, max_scenarios=budget, seed=3, channels=channels)
        assert len(out) == budget
        meta = {i: (a, c) for i, a, c in zip(ids, attacks, channels, strict=True)}
        covered = {meta[sid] for sid in out}
        assert covered == present

    def test_deterministic_and_seed_sensitive(self) -> None:
        ids, attacks, channels = _synthetic_pool(5)
        a = subsample_scenarios(ids, attacks, max_scenarios=90, seed=3, channels=channels)
        b = subsample_scenarios(ids, attacks, max_scenarios=90, seed=3, channels=channels)
        c = subsample_scenarios(ids, attacks, max_scenarios=90, seed=4, channels=channels)
        assert a == b
        assert a == sorted(a)
        assert a != c

    def test_proportionality_tracks_cell_mass(self) -> None:
        ids = [f"s{i:04d}" for i in range(300)]
        attacks = ["over_report"] * 200 + ["oscillatory"] * 100
        channels = (["awgn"] * 150 + ["cdl_a"] * 50) + (["awgn"] * 20 + ["cdl_a"] * 80)
        out = subsample_scenarios(ids, attacks, max_scenarios=60, seed=0, channels=channels)
        meta = {i: (a, c) for i, a, c in zip(ids, attacks, channels, strict=True)}
        counts = Counter(meta[sid] for sid in out)
        # every cell floored, largest cell gets the largest quota
        assert set(counts) == {
            ("over_report", "awgn"),
            ("over_report", "cdl_a"),
            ("oscillatory", "awgn"),
            ("oscillatory", "cdl_a"),
        }
        assert counts[("over_report", "awgn")] == max(counts.values())
        assert min(counts.values()) >= 1
        assert sum(counts.values()) == 60

    def test_budget_below_cell_count_names_the_knob(self) -> None:
        ids, attacks, channels = _synthetic_pool(2)
        n_cells = len({(a, c) for a, c in zip(attacks, channels, strict=True)})
        with pytest.raises(PPOTrainError, match="stratify_channels"):
            subsample_scenarios(ids, attacks, max_scenarios=n_cells - 1, seed=0, channels=channels)

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(PPOTrainError, match="channels"):
            subsample_scenarios(
                ["a", "b"], ["null", "null"], max_scenarios=1, seed=0, channels=["awgn"]
            )


class TestTrainPoolConfig:
    def test_default_off_and_accepts_flag(self) -> None:
        assert TrainPoolConfig().stratify_channels is False
        cfg = TrainPoolConfig.from_mapping(
            {"max_train_scenarios": 2048, "max_eval_scenarios": 256, "stratify_channels": True}
        )
        assert cfg.stratify_channels is True

    def test_non_bool_rejected(self) -> None:
        from ppo_zt_la.train import PPOConfigError

        with pytest.raises(PPOConfigError, match="stratify_channels"):
            TrainPoolConfig(stratify_channels="yes")  # type: ignore[arg-type]

    def test_unknown_keys_still_rejected(self) -> None:
        from ppo_zt_la.train import PPOConfigError

        with pytest.raises(PPOConfigError, match="unknown train_pool"):
            TrainPoolConfig.from_mapping({"stratify_channel": True})


class TestConfigHashStability:
    def _write(self, tmp_path, body: str):
        path = tmp_path / "cfg.yaml"
        path.write_text(body, encoding="utf-8")
        return path

    _BASE = (
        "name: hash_probe\n"
        "train_pool:\n"
        "  max_train_scenarios: 512\n"
        "  max_eval_scenarios: 64\n"
        "  sample_seed: 0\n"
    )

    def test_flag_absent_and_false_hash_identically(self, tmp_path) -> None:
        h_absent = load_ppo_config(self._write(tmp_path, self._BASE)).config_hash()
        h_false = load_ppo_config(
            self._write(tmp_path, self._BASE + "  stratify_channels: false\n")
        ).config_hash()
        assert h_absent == h_false

    def test_flag_true_changes_hash(self, tmp_path) -> None:
        h_absent = load_ppo_config(self._write(tmp_path, self._BASE)).config_hash()
        h_true = load_ppo_config(
            self._write(tmp_path, self._BASE + "  stratify_channels: true\n")
        ).config_hash()
        assert h_absent != h_true
