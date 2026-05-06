"""Phase 3 Sprint 6 unit tests -- ``_build_sinr_source`` dispatch.

The runner's :func:`_build_sinr_source` (in
``scripts/01_generate_wheatley_csi.py``) is the gateway between the
sweep materializer and the offline harness's SINR source. Sprint 6
made it the load-bearing piece for v1-grade dataset honesty: instead
of always returning a Gaussian surrogate (Sprint 5's
``StochasticSinrSource``), it now dispatches on the channel YAML's
``source_family`` field to one of three constructors:

  ``"phy"``       -> :class:`channel.SionnaPHYDrivenSinrSource` (TDL/CDL/AWGN
                     via Sionna PHY's ``generate_cfr``).
  ``"rt"``        -> :class:`channel.SionnaRTSinrSource` (Sionna RT scene
                     via the urban_street_canyon / indoor_anechoic /
                     free_space_los presets).
  ``"analytic"``  -> the legacy Sprint 5 fallback
                     (:class:`harness.ConstantSinrSource` for AWGN,
                     :class:`harness.StochasticSinrSource` otherwise).

Why this matters: every channel YAML in ``configs/channels/`` stamps
a non-analytic ``source_family`` as of Sprint 6, so the v1 overnight
goes through the PHY or RT branch (and therefore generates channel-
grounded SINR traces, not noise drawn from a Gaussian surrogate). The
analytic branch is preserved only for unit tests and emergency-degraded
runs; if a future v1.yaml drift removes ``source_family`` from a
channel YAML, that channel silently regresses to the Gaussian
surrogate. These tests are the regression gate against that drift.

Acceptance gates:

  (1) Analytic branch (always runs, does not need Sionna): AWGN spec
      produces a ConstantSinrSource; non-AWGN produces a
      StochasticSinrSource with the documented per-channel std-dev.
  (2) PHY branch (skip-gated on torch/sionna.phy): a ScenarioSpec with
      a Hydra-instantiable ``channel_config`` block produces a
      SionnaPHYDrivenSinrSource. The source's ``sinr_db(t)`` is
      callable and returns a finite float (the cache was populated).
  (3) RT branch (skip-gated on torch/sionna.rt): a ScenarioSpec with
      ``source_family: rt`` and ``scene_preset: free_space_los``
      produces a SionnaRTSinrSource. ``sinr_db(t)`` returns a finite
      float. Free-space LoS is the cheapest preset to keep CI wall-
      clock low; urban_street_canyon is exercised by the dryrun's
      end-to-end gate (test_tier_a_dryrun.py).
  (4) Error gates: unknown ``source_family``, missing
      ``channel_config`` block on a phy spec, missing or unknown
      ``scene_preset`` on an rt spec all raise clear errors.

All tests are unit-scope (no joblib, no end-to-end runner). The
end-to-end RT exercise lives in ``tests/integration/test_tier_a_dryrun.py``
where the dryrun's path-solver cache hit-rate is asserted.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"

# The src tree must be importable so ScenarioSpec resolves before we
# load the script (the script's top-level imports include channel
# package modules).
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Skip gates (mirror tests/integration/test_smoke_sweep.py's pattern)
# ---------------------------------------------------------------------------


def _have_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAVE_TORCH = _have_module("torch")
_HAVE_SIONNA_PHY = _HAVE_TORCH and _have_module("sionna.phy")
_HAVE_SIONNA_RT = _HAVE_TORCH and _have_module("sionna.rt")


# ---------------------------------------------------------------------------
# Script import (the script's filename starts with a digit so it is
# not directly importable; mirror the trick from
# tests/unit/test_provenance_roundtrip.py)
# ---------------------------------------------------------------------------


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("wheatley_csi_script", _SCRIPT_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover -- unreachable
        raise RuntimeError(f"failed to spec-load {_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wheatley_csi_script"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script_mod() -> Any:
    return _load_script_module()


# ---------------------------------------------------------------------------
# Spec factories
# ---------------------------------------------------------------------------


def _build_minimal_spec(
    *,
    channel_name: str,
    channel_cfg: dict[str, Any],
    seed: int = 0,
    n_slots: int = 8,
) -> Any:
    """Build a minimal :class:`ScenarioSpec` for SINR-source unit
    testing.

    The harness's full ScenarioSpec carries attack / baseline /
    traffic blocks too, but ``_build_sinr_source`` reads only
    ``channel_name``, ``channel_cfg``, ``seed``, and ``n_slots``.
    Stub the rest with empty dicts so the test focuses on the
    dispatch contract.
    """
    from harness.sweep import ScenarioSpec

    return ScenarioSpec(
        tier="A",
        channel_name=channel_name,
        channel_cfg=channel_cfg,
        attack_name="null",
        attack_cfg={"name": "null_attack", "operator": {}},
        strength_value=0.0,
        strength_field="strength_db",
        baseline_name="olla",
        baseline_cfg={"name": "olla"},
        traffic_name="urllc_low_rate_udp",
        traffic_cfg={"name": "urllc_low_rate_udp"},
        mobility_name="stationary",
        mobility_overlay=None,
        seed=int(seed),
        n_slots=int(n_slots),
        hdf5_compression=None,
        output_root="/tmp/dummy",
    )


# ---------------------------------------------------------------------------
# (1) Analytic branch (always runs)
# ---------------------------------------------------------------------------


class TestAnalyticBranch:
    """Sprint 5 fallback: ``source_family: analytic`` (or missing)."""

    def test_awgn_returns_constant_sinr_source(self, script_mod: Any) -> None:
        from harness import ConstantSinrSource

        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={"source_family": "analytic", "mean_snr_db_grid": [12.0]},
        )
        src = script_mod._build_sinr_source(spec, np_random_seed=0)
        assert isinstance(src, ConstantSinrSource)
        assert src.sinr_db(0) == pytest.approx(12.0)
        assert src.sinr_db(99) == pytest.approx(12.0)

    def test_tdl_c_returns_stochastic_source(self, script_mod: Any) -> None:
        from harness import StochasticSinrSource

        spec = _build_minimal_spec(
            channel_name="tdl_c",
            channel_cfg={"source_family": "analytic", "mean_snr_db_grid": [11.0]},
        )
        src = script_mod._build_sinr_source(spec, np_random_seed=0)
        assert isinstance(src, StochasticSinrSource)
        # The stochastic source's mean is honored.
        samples = [float(src.sinr_db(t)) for t in range(50)]
        empirical_mean = sum(samples) / len(samples)
        assert 8.0 <= empirical_mean <= 14.0  # generous window for n=50

    def test_missing_source_family_falls_back_to_analytic(self, script_mod: Any) -> None:
        """A channel YAML that omits ``source_family`` (e.g. a hand-
        crafted test fixture) defaults to the analytic branch. This
        keeps unit-test fixtures terse without conflating their
        intent."""
        from harness import ConstantSinrSource

        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={"mean_snr_db_grid": [12.0]},  # no source_family
        )
        src = script_mod._build_sinr_source(spec, np_random_seed=0)
        assert isinstance(src, ConstantSinrSource)


# ---------------------------------------------------------------------------
# (2) PHY branch
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _HAVE_SIONNA_PHY,
    reason="torch/sionna.phy not installed; the PHY branch needs the DSP stack",
)
class TestPhyBranch:
    """``source_family: phy`` -> SionnaPHYDrivenSinrSource."""

    def test_phy_branch_returns_sionna_phy_driven_source(self, script_mod: Any) -> None:
        from channel import SionnaPHYDrivenSinrSource

        # AWGNConfig: minimal valid PHY-instantiable channel config.
        channel_config = {
            "_target_": "channel.sionna_models.AWGNConfig",
            "carrier_frequency": 3.5e9,
            "num_ut": 1,
            "num_ut_ant": 1,
            "num_bs": 1,
            "num_bs_ant": 1,
        }
        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={
                "source_family": "phy",
                "channel_config": channel_config,
                "mean_snr_db_grid": [12.0],
            },
            n_slots=4,  # small for CI speed
        )
        src = script_mod._build_sinr_source(spec, np_random_seed=0)
        assert isinstance(src, SionnaPHYDrivenSinrSource)

        # The cache was populated; sinr_db returns a finite float.
        sinr0 = float(src.sinr_db(0))
        assert sinr0 == sinr0  # not NaN
        # AWGN at mean_snr_db=12 should land near 12 (PHY-driven AWGN
        # has unit-magnitude h, so post-EESM SINR ~= mean SNR with no
        # subcarrier dispersion).
        assert 6.0 <= sinr0 <= 18.0

    def test_phy_branch_seeds_are_honored(self, script_mod: Any) -> None:
        """Two sources built with the same seed produce identical
        ``sinr_db(0)``; different seeds diverge. This is the
        reproducibility contract paired-leg runs depend on."""
        channel_config = {
            "_target_": "channel.sionna_models.TDLConfig",
            "carrier_frequency": 3.5e9,
            "num_ut": 1,
            "num_ut_ant": 1,
            "num_bs": 1,
            "num_bs_ant": 1,
            "model": "C",
            "delay_spread": 100e-9,
            "min_speed": 0.0,
            "max_speed": 0.0,
        }
        spec = _build_minimal_spec(
            channel_name="tdl_c",
            channel_cfg={
                "source_family": "phy",
                "channel_config": channel_config,
                "mean_snr_db_grid": [12.0],
            },
            n_slots=4,
        )
        src_a = script_mod._build_sinr_source(spec, np_random_seed=42)
        src_b = script_mod._build_sinr_source(spec, np_random_seed=42)
        src_c = script_mod._build_sinr_source(spec, np_random_seed=43)
        assert float(src_a.sinr_db(0)) == pytest.approx(float(src_b.sinr_db(0)))
        # Different-seed divergence is statistical; assert at least
        # one sampled slot differs to avoid a brittle exact-inequality.
        diffs = [abs(float(src_a.sinr_db(t)) - float(src_c.sinr_db(t))) for t in range(4)]
        assert (
            max(diffs) > 1e-6
        ), "different seeds produced identical SINR traces; PHY source did not reseed correctly"


# ---------------------------------------------------------------------------
# (3) RT branch
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _HAVE_SIONNA_RT,
    reason="torch/sionna.rt not installed; the RT branch needs the DSP stack",
)
class TestRtBranch:
    """``source_family: rt`` -> SionnaRTSinrSource."""

    def test_rt_branch_returns_sionna_rt_source(self, script_mod: Any) -> None:
        from channel import SionnaRTSinrSource

        spec = _build_minimal_spec(
            channel_name="cdl_a_rt",
            channel_cfg={
                "source_family": "rt",
                # free_space_los is the cheapest preset; urban_canyon
                # is exercised by the dryrun's end-to-end gate.
                "scene_preset": "free_space_los",
                "mean_snr_db_grid": [12.0],
            },
            n_slots=4,
        )
        src = script_mod._build_sinr_source(spec, np_random_seed=0)
        assert isinstance(src, SionnaRTSinrSource)
        sinr0 = float(src.sinr_db(0))
        assert sinr0 == sinr0  # not NaN

    def test_rt_branch_uses_path_solver_cache(self, script_mod: Any) -> None:
        """Two RT sources built with the same (scene_preset, num_slots,
        seed) tuple share the path solver via the process-local cache.
        This is the Sprint 5 amortization contract lifted to the
        runner's constructor; the dryrun's hit-rate gate depends on
        it."""
        from channel.sionna_rt_scenes import (
            rt_path_solver_call_count,
            rt_path_solver_clear_cache,
            rt_path_solver_hit_count,
        )

        rt_path_solver_clear_cache()

        spec = _build_minimal_spec(
            channel_name="cdl_a_rt",
            channel_cfg={
                "source_family": "rt",
                "scene_preset": "free_space_los",
                "mean_snr_db_grid": [12.0],
            },
            n_slots=4,
        )
        # Build N sources with the same seed -> 1 path-solver call,
        # N-1 cache hits.
        n = 4
        for _ in range(n):
            script_mod._build_sinr_source(spec, np_random_seed=0)

        assert rt_path_solver_call_count() == 1
        assert rt_path_solver_hit_count() == n - 1


# ---------------------------------------------------------------------------
# (4) Error gates
# ---------------------------------------------------------------------------


class TestErrorGates:
    """Configuration mistakes surface as clear errors, not silent
    fallbacks. This is the contract that protects v1 dataset honesty:
    a YAML drift that breaks ``_build_sinr_source`` should fail loudly
    rather than quietly regress to the Gaussian surrogate."""

    def test_unknown_source_family_raises(self, script_mod: Any) -> None:
        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={"source_family": "magic", "mean_snr_db_grid": [12.0]},
        )
        with pytest.raises(ValueError, match=r"unknown source_family"):
            script_mod._build_sinr_source(spec, np_random_seed=0)

    def test_phy_branch_missing_channel_config_raises(self, script_mod: Any) -> None:
        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={"source_family": "phy", "mean_snr_db_grid": [12.0]},
        )
        with pytest.raises(ValueError, match=r"missing the 'channel_config'"):
            script_mod._build_sinr_source(spec, np_random_seed=0)

    def test_phy_branch_channel_config_without_target_raises(self, script_mod: Any) -> None:
        spec = _build_minimal_spec(
            channel_name="awgn",
            channel_cfg={
                "source_family": "phy",
                "channel_config": {"num_ut": 1},  # no _target_
                "mean_snr_db_grid": [12.0],
            },
        )
        with pytest.raises(ValueError, match=r"missing the 'channel_config'"):
            script_mod._build_sinr_source(spec, np_random_seed=0)

    def test_rt_branch_missing_scene_preset_raises(self, script_mod: Any) -> None:
        spec = _build_minimal_spec(
            channel_name="cdl_a_rt",
            channel_cfg={"source_family": "rt", "mean_snr_db_grid": [12.0]},
        )
        with pytest.raises(ValueError, match=r"missing or has empty 'scene_preset'"):
            script_mod._build_sinr_source(spec, np_random_seed=0)

    def test_rt_branch_unknown_scene_preset_raises(self, script_mod: Any) -> None:
        # Skip-gated: importing the preset registry needs Sionna RT.
        if not _HAVE_SIONNA_RT:
            pytest.skip("sionna.rt not installed; preset registry import gates")
        spec = _build_minimal_spec(
            channel_name="cdl_a_rt",
            channel_cfg={
                "source_family": "rt",
                "scene_preset": "atlantis",  # not a real preset
                "mean_snr_db_grid": [12.0],
            },
        )
        with pytest.raises(ValueError, match=r"unknown scene_preset"):
            script_mod._build_sinr_source(spec, np_random_seed=0)


# ---------------------------------------------------------------------------
# (5) v1 channel YAMLs all stamp a non-analytic source_family
# ---------------------------------------------------------------------------


class TestV1ChannelYAMLsAreGrounded:
    """Sprint 6 dataset-honesty gate: every shipped channel YAML
    declares a non-analytic ``source_family``. A drift that removes
    or empties this field (e.g. a future YAML edit) would silently
    regress that channel to the Gaussian surrogate during v1
    generation, so the gate must surface here.
    """

    def test_every_channel_yaml_has_non_analytic_source_family(self) -> None:
        import yaml

        configs_root = _REPO_ROOT / "configs" / "channels"
        yamls = sorted(configs_root.glob("*.yaml"))
        assert yamls, f"no channel YAMLs found under {configs_root}"

        for path in yamls:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert "source_family" in cfg, (
                f"{path.name} is missing source_family; v1 generation "
                "would fall back to the Gaussian surrogate for this channel"
            )
            sf = str(cfg["source_family"]).lower()
            assert sf in {"phy", "rt"}, (
                f"{path.name} has source_family={sf!r}; expected 'phy' or 'rt' "
                "for v1-grade dataset honesty (the analytic fallback is "
                "reserved for unit tests and degraded-host runs only)"
            )

    def test_rt_channel_yamls_declare_known_scene_preset(self) -> None:
        """Every channel YAML with ``source_family: rt`` must name a
        scene_preset the runner knows how to dispatch on. Catches the
        misconfiguration where someone adds an RT-flavor channel but
        forgets to register the preset."""
        import yaml

        # Hardcoded list of known presets -- the runner's registry is
        # only constructable when Sionna RT is installed, but the YAML
        # validation should run on hosts without sionna too.
        known = {"urban_street_canyon", "indoor_anechoic", "free_space_los"}
        configs_root = _REPO_ROOT / "configs" / "channels"
        for path in sorted(configs_root.glob("*.yaml")):
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if str(cfg.get("source_family", "")).lower() != "rt":
                continue
            preset = cfg.get("scene_preset", "")
            assert preset in known, (
                f"{path.name} has source_family=rt but scene_preset="
                f"{preset!r}; expected one of {sorted(known)}"
            )

    def test_phy_channel_yamls_have_numeric_channel_config_fields(self) -> None:
        """Sprint 6 regression gate: PyYAML safe_load parses
        scientific-notation literals like ``3.5e9`` and ``100e-9`` as
        STRINGS rather than floats under YAML 1.1, which causes
        Sionna PHY to crash deep inside the channel constructor with
        ``TypeError: unsupported operand type(s) for /: 'float' and 'str'``
        (CDL) or ``TypeError: new(): invalid data type 'str'`` (TDL).

        This test parses every PHY channel YAML and asserts that the
        ``channel_config`` block's known-numeric fields parse as
        ``int``/``float``. The shipped YAMLs use ``3.5e+9`` /
        ``1.0e-7`` form to dodge the issue; this gate catches
        regressions if a future YAML edit accidentally reintroduces
        the bad form. Defense in depth alongside the runtime
        coercion in :func:`scripts/01_generate_wheatley_csi.py::
        _coerce_channel_config_numerics`.
        """
        import yaml

        # Fields the dataclasses (AWGNConfig, TDLConfig, CDLConfig)
        # consume as native floats. Listed here rather than imported
        # so this test runs without Sionna.
        numeric_fields = (
            "carrier_frequency",
            "delay_spread",
            "min_speed",
            "max_speed",
        )
        configs_root = _REPO_ROOT / "configs" / "channels"
        for path in sorted(configs_root.glob("*.yaml")):
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if str(cfg.get("source_family", "")).lower() != "phy":
                continue
            cc = cfg.get("channel_config")
            if not isinstance(cc, dict):
                continue
            for key in numeric_fields:
                if key not in cc:
                    continue
                val = cc[key]
                if val is None:  # max_speed: null is allowed
                    continue
                assert isinstance(val, (int | float)) and not isinstance(val, bool), (
                    f"{path.name}: channel_config.{key}={val!r} parsed as "
                    f"{type(val).__name__}; expected int/float. PyYAML 5.x "
                    "parses scientific notation like '3.5e9' as a string "
                    "(YAML 1.1 requires both an explicit '+'/'-' after 'e' "
                    "AND a decimal point in the mantissa). Use '3.5e+9' or "
                    "'1.0e-7' style instead."
                )


# ---------------------------------------------------------------------------
# (6) Defensive numeric coercion helper
# ---------------------------------------------------------------------------


class TestCoerceChannelConfigNumerics:
    """Sprint 6 added :func:`_coerce_channel_config_numerics` as a
    runtime safety net for the PyYAML scientific-notation issue
    (see TestV1ChannelYAMLsAreGrounded above for the parse-time
    detection gate). Even if a YAML edit reintroduces ``3.5e9``
    style strings, the runner coerces them transparently before
    handing the dict to :func:`hydra.utils.instantiate`.

    This test class exercises the helper in isolation."""

    def test_coerces_string_floats_to_floats(self, script_mod: Any) -> None:
        block = {
            "_target_": "channel.sionna_models.TDLConfig",
            "carrier_frequency": "3.5e9",  # PyYAML-parsed-as-string
            "delay_spread": "100e-9",  # likewise
            "num_ut": 1,
            "min_speed": 0.0,
            "max_speed": None,
            "model": "C",  # genuine string, must be preserved
            "direction": "downlink",  # likewise
        }
        out = script_mod._coerce_channel_config_numerics(block)
        assert isinstance(out["carrier_frequency"], float)
        assert out["carrier_frequency"] == pytest.approx(3.5e9)
        assert isinstance(out["delay_spread"], float)
        assert out["delay_spread"] == pytest.approx(100e-9)
        # Pass-through fields preserved
        assert out["num_ut"] == 1
        assert isinstance(out["num_ut"], int)
        assert out["min_speed"] == 0.0
        assert out["max_speed"] is None
        assert out["model"] == "C"
        assert out["direction"] == "downlink"
        assert out["_target_"] == "channel.sionna_models.TDLConfig"

    def test_passes_through_well_formed_block(self, script_mod: Any) -> None:
        """No-op when every field is already correctly typed (the
        post-fix shipped YAMLs)."""
        block = {
            "_target_": "channel.sionna_models.AWGNConfig",
            "carrier_frequency": 3.5e9,  # already float
            "num_ut": 1,
        }
        out = script_mod._coerce_channel_config_numerics(block)
        assert out == block
        assert isinstance(out["carrier_frequency"], float)

    def test_does_not_coerce_non_numeric_strings(self, script_mod: Any) -> None:
        """Strings that float() rejects are passed through verbatim."""
        block = {
            "_target_": "channel.sionna_models.TDLConfig",
            "model": "C",
            "direction": "downlink",
        }
        out = script_mod._coerce_channel_config_numerics(block)
        assert out == block

    def test_preserves_none(self, script_mod: Any) -> None:
        """``max_speed: null`` parses as ``None`` and must stay
        ``None`` -- TDLConfig/CDLConfig accept ``Optional[float]``
        and the runner normalizes None to min_speed downstream."""
        block = {"max_speed": None, "min_speed": 0.0}
        out = script_mod._coerce_channel_config_numerics(block)
        assert out["max_speed"] is None
        assert out["min_speed"] == 0.0
