"""
Closing the Loop — top-level `ctl` package.

This package serves three roles:

1. **Version source.** ``ctl.__version__`` is the canonical project version,
   imported by ``pyproject.toml`` via ``[tool.setuptools.dynamic]``.

2. **Stage registry.** ``ctl.STAGES`` enumerates the seven pipeline stages in
   the order they appear in the INFOCOM 2026 paper, so harness code can
   iterate over them without hard-coding strings.

3. **Convenience re-exports.** Once Phase 2+ stage code lands, this module
   will re-export the most commonly used helpers (e.g.,
   ``ctl.attacks.OverReportAttack``) so ad-hoc notebooks can ``import ctl``
   and reach everything from a single entry point. For now, only the
   metadata is wired; the sub-packages are imported lazily.

Sub-packages exposed at the top of ``src/`` (each is its own importable
package thanks to the src-layout config in ``pyproject.toml``):

  * ``channel``           — Stage 1: Sionna PHY/RT channel-grounded state
  * ``feedback``          — Stage 2: honest UE-side CSI report construction
  * ``attacks``           — Stage 3: adversarial feedback operators
  * ``link_adaptation``   — Stage 4: ILLA / OLLA / SALAD / hard-guard
  * ``verifier``          — Stage 5: ZT-LA intrusion detection
  * ``ppo_zt_la``         — Stage 6: ZT-LA intrusion prevention
  * ``metrics``           — Stage 7: BLER / RUE / detection / timing KPIs
  * ``harness``           — experiment orchestration (offline + SRK runners)
  * ``srk_integration``   — MAC injector, CUDA channel hooks, FlexRIC xApp
"""

from __future__ import annotations

from ctl._version import __version__

__all__ = ["STAGES", "__version__"]

# Canonical pipeline stage list — matches §V of the paper and the
# `scripts/0X_*` numbering. Used by harness code to iterate stages and
# by sanity_check.py to verify all sub-packages are importable.
STAGES: tuple[str, ...] = (
    "channel",
    "feedback",
    "attacks",
    "link_adaptation",
    "verifier",
    "ppo_zt_la",
    "metrics",
    "harness",
    "srk_integration",
)
