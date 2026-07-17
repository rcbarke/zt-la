"""Sprint R3.5 regression: the figure-driver CLI must accept every
opt-in flag its dispatch body consumes.

Root cause pinned here: the R3.5 staging added the ``fig_fch_delta``
dispatch block guarded by ``getattr(args, "fig_fch_delta", False)`` but
omitted the matching ``parser.add_argument`` -- and the ``getattr``
default silently masked the omission in every no-flag smoke run, while
``--fig-fch-delta`` on the real CLI died with ``unrecognized
arguments``. The guard is now direct attribute access (fail-loud), and
this test round-trips each opt-in flag through ``_parse_args`` so a
dispatch/parser mismatch fails in CI instead of on the workstation.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "10_make_paper_figures.py"


def _load_driver():
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("driver_10_cli", _SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(_REPO_ROOT / "scripts"))


@pytest.mark.parametrize(
    ("flag", "attr"),
    [
        ("--fig-defense", "fig_defense"),
        ("--fig-urllc-cdf", "fig_urllc_cdf"),
        ("--fig-fch-delta", "fig_fch_delta"),
    ],
)
def test_opt_in_figure_flags_round_trip(flag: str, attr: str) -> None:
    """Each opt-in figure flag parses, defaults False, and sets its
    namespace attribute when passed."""
    mod = _load_driver()
    default_ns = mod._parse_args([])
    assert getattr(default_ns, attr) is False
    flagged_ns = mod._parse_args([flag])
    assert getattr(flagged_ns, attr) is True


def test_r35_final_cli_line_parses() -> None:
    """The exact R3.5 final-figures invocation (the one that failed on
    is-win-14) must parse without SystemExit."""
    mod = _load_driver()
    ns = mod._parse_args(
        [
            "--fig-defense",
            "--fig-urllc-cdf",
            "--fig-fch-delta",
            "--defense-controllers",
            (
                "nominal_no_defense,hard_guard,direct_mcs_rl,dqn,"
                "full_ppo_zt_la_9d,full_ppo_zt_la_fch"
            ),
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
        ]
    )
    assert ns.fig_defense and ns.fig_urllc_cdf and ns.fig_fch_delta
    assert ns.skip_fig_1 and ns.skip_fig_2 and ns.skip_fig_3 and ns.skip_fig_4
    assert ns.defense_controllers.split(",")[-1] == "full_ppo_zt_la_fch"
