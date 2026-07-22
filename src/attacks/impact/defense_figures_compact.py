"""Sprint R3.6 -- publication-optimized Section V IPS figures (Figs. 6-7).

Why this module exists
----------------------
The Sprint-8.4 :func:`attacks.impact.defense_artifacts.make_fig_defense`
grid (``fig_5_defense_ladder``) and the Sprint-R2.3/R3.5 pair
(``fig_urllc_deadline_slack_cdf`` / ``fig_fch_delta``) are correct and
gated, but they are *authored* at 12.5-14.7 in wide and *rendered* at
0.40-0.50 ``\\textwidth`` in the two-column manuscript. The resulting
3.6-4.1x down-scale is the legibility complaint, not the data: a 9 pt
panel title lands on the page at roughly 2.2 pt. On top of that, the
six-controller x three-family x five-channel grid draws on the order of
3.2e2 bars plus frontier/ladder glyphs to carry an argument with four
propositions:

1. the bounded residual is selected under flat fading;
2. the verifier-gated guard is selected under frequency selectivity;
3. an independent discrete learner (DQN) reproduces that boundary;
4. selection is adjudicated on (BLER, p99 deadline miss, RUEgood).

This module renders exactly those four propositions at the size the
manuscript actually prints, so ``\\includegraphics[width=\\textwidth]``
reproduces the authored point sizes 1:1 and no reader has to zoom.

Scope discipline (identical to defense_artifacts)
-------------------------------------------------
Nothing here replays the release, loads a checkpoint, or imports torch /
gymnasium. Every builder is a deterministic post-process of the frozen,
already-gated JSON surfaces, reusing the Sprint-8.4 loaders, the pinned
regime membership, and the pinned per-stratum ``ladder_verdict`` --
this module never re-adjudicates a cell and never re-pools across the
ladder boundary. Requirements relax to fit real data, never the reverse:
a leg or regime the surface does not carry fails loud listing what is
present.

Float budget
------------
* :func:`make_fig_ladder_adjudication` -- manuscript Fig. 6. Two panels:
  (a) the per-stratum adjudication map (channel x attack family, filled
  by the pinned ladder choice, annotated with the best learned rung's
  goodput recovery above quarantine), and (b) the learner-independence
  scatter (PPO vs DQN recovery per stratum) that shows the
  frequency-selective strata collapsing onto y = x. Supersedes
  ``fig_5_defense_ladder`` in the manuscript; the Sprint-8.4 builder
  stays in place and stays gated as the full-detail artifact.
* :func:`make_fig_action_class_boundary` -- manuscript Fig. 7. Two
  panels: (a) the f_ch attribution null as per-channel paired-delta
  forest rows, and (b) the deadline-miss crossing that replaces the
  two-panel slack CDF with the quantity the prose actually cites.
  Supersedes ``fig_fch_delta`` / ``fig_urllc_deadline_slack_cdf`` in the
  manuscript; both Sprint-R2.3/R3.5 builders stay in place and stay
  gated as the full-distribution artifacts.

Both builders emit a byte-stable ``<stem>_metrics.json`` sidecar so the
DEF-G5 claim anchors and the rendered marks share one source of truth.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from attacks.impact.defense_artifacts import (
    _CHANNEL_ORDER,
    _FAMILY_ORDER,
    DQN_CONTROLLER,
    HARD_GUARD_CONTROLLER,
    NOMINAL_CONTROLLER,
    PPO_FCH_CONTROLLER,
    URLLC_REGIME_FLAT,
    URLLC_REGIME_FREQ_SEL,
    VERDICT_MIXED,
    VERDICT_NA,
    VERDICT_TIE,
    DefenseArtifactError,
    load_defended_rue_metrics,
    load_resilient_la_metrics,
    load_urllc_packet_surface,
    load_urllc_regime_membership,
    select_defense_figure_cells,
)
from attacks.impact.defense_artifacts import (
    _channel_label as channel_label,
)
from attacks.impact.defense_artifacts import (
    _family_label as family_label,
)
from attacks.impact.defense_artifacts import (
    _ordered as _ordered,
)
from attacks.impact.defense_artifacts import (
    _urllc_curve_summary as urllc_curve_summary,
)
from attacks.impact.defense_artifacts import (
    _urllc_pool_regime as urllc_pool_regime,
)
from attacks.impact.defense_artifacts import (
    _write_json as write_json,
)

__all__ = [
    "COMPACT_SCHEMA_VERSION",
    "FIG_BOUNDARY_FILENAME_STEM",
    "FIG_LADDER_FILENAME_STEM",
    "LADDER_LEARNED_CONTROLLERS",
    "FigureGeometry",
    "make_fig_action_class_boundary",
    "make_fig_ladder_adjudication",
    "regime_of_channel",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPACT_SCHEMA_VERSION: str = "r36.v1"

FIG_LADDER_FILENAME_STEM: str = "fig_ladder_adjudication"
FIG_BOUNDARY_FILENAME_STEM: str = "fig_action_class_boundary"

#: The learned rungs whose goodput recovery above quarantine the
#: adjudication map reports. Order is preference order for the
#: tie-breaking display only -- it never changes the pinned verdict.
LADDER_LEARNED_CONTROLLERS: tuple[str, ...] = (
    PPO_FCH_CONTROLLER,
    "full_ppo_zt_la_9d",
    "full_ppo_zt_la",
    DQN_CONTROLLER,
    "dqn_vanilla",
    "direct_mcs_rl",
)

#: Palette. Deliberately three inks plus grey: the whole point of the
#: redesign is that the reader resolves the categorical ladder choice at
#: printed size, so hue does the work that bar height used to.
_INK_RESIDUAL: str = "#c0392b"
_INK_GUARD: str = "#1f6fb4"
_INK_TIE: str = "#b8bcc2"
_INK_RULE: str = "#444444"
_INK_MUTED: str = "#888888"

#: f_ch forest axes: ``(metric_key, short_label, colour)``.
_FCH_AXES: tuple[tuple[str, str, str], ...] = (
    ("empirical_bler", "BLER", "#c0392b"),
    ("urllc_deadline_miss_p99", "p99 miss", "#e08214"),
    ("rue_good", "RUE good", "#1f6fb4"),
)

#: Deadline-miss crossing curve styles: ``(colour, linestyle, marker)``.
_MISS_STYLES: dict[str, tuple[str, str, str]] = {
    NOMINAL_CONTROLLER: ("#7f7f7f", ":", "^"),
    HARD_GUARD_CONTROLLER: (_INK_GUARD, "--", "s"),
    PPO_FCH_CONTROLLER: (_INK_RESIDUAL, "-", "o"),
    "full_ppo_zt_la": (_INK_RESIDUAL, "-", "o"),
    "full_ppo_zt_la_9d": ("#9467bd", "-", "D"),
    DQN_CONTROLLER: ("#2ca02c", "-.", "v"),
}

_MISS_LABELS: dict[str, str] = {
    NOMINAL_CONTROLLER: "no defense",
    HARD_GUARD_CONTROLLER: "hard guard",
    PPO_FCH_CONTROLLER: "PPO-ZT-LA",
    "full_ppo_zt_la": "PPO-ZT-LA",
    "full_ppo_zt_la_9d": "PPO-ZT-LA (no f_ch)",
    DQN_CONTROLLER: "DQN-ZT-LA",
}

_REGIME_ORDER: tuple[str, str] = (URLLC_REGIME_FLAT, URLLC_REGIME_FREQ_SEL)
_REGIME_TICK_LABELS: dict[str, str] = {
    URLLC_REGIME_FLAT: "flat",
    URLLC_REGIME_FREQ_SEL: "frequency-selective",
}


@dataclass(frozen=True)
class FigureGeometry:
    """Authored figure geometry, in inches, at the printed size.

    ``width_in`` defaults to the IEEEtran two-column ``\\textwidth``
    (7.16 in) so a ``figure*`` included at ``width=\\textwidth`` renders
    the authored point sizes 1:1. Author at the size you print at --
    that single change removes most of the legibility deficit before any
    mark is dropped.
    """

    width_in: float = 7.16
    height_in: float = 2.30
    base_fontsize: float = 7.0


_LADDER_GEOMETRY: FigureGeometry = FigureGeometry(width_in=7.16, height_in=2.30)
_BOUNDARY_GEOMETRY: FigureGeometry = FigureGeometry(width_in=7.16, height_in=2.05)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    return isinstance(value, (int | float)) and math.isfinite(float(value))


def _mean_of(cell: Mapping[str, Any], controller: str, metric: str) -> float:
    """``cell.absolute[controller][metric].mean`` or NaN (never a guess)."""
    absolute = cell.get("absolute", {})
    if not isinstance(absolute, Mapping):
        return float("nan")
    block = absolute.get(controller, {})
    if not isinstance(block, Mapping):
        return float("nan")
    metric_block = block.get(metric, {})
    if not isinstance(metric_block, Mapping):
        return float("nan")
    value = metric_block.get("mean")
    return float(value) if _finite(value) else float("nan")


def regime_of_channel(channel: str, regimes: Mapping[str, Sequence[str]]) -> str:
    """Pinned regime membership for ``channel``; unpinned fails loud.

    The flat / frequency-selective split IS the manuscript claim, so it
    is read from the versioned ``urllc_cdf_regimes:`` block rather than
    inferred from a channel name. A channel the map does not pin cannot
    be placed on either side of the boundary and must not be guessed.
    """
    for regime in _REGIME_ORDER:
        if channel in set(regimes.get(regime, ())):
            return regime
    raise DefenseArtifactError(
        f"channel {channel!r} is in neither pinned regime "
        f"(urllc_cdf_regimes.flat / .frequency_selective); pin its membership "
        "in configs/paper/claim_anchor_map.yaml before rendering the boundary "
        "figures -- refusing to place it by name inference."
    )


def _ordered_channels_by_regime(
    channels: Sequence[str], regimes: Mapping[str, Sequence[str]]
) -> tuple[list[str], int]:
    """Sort flat-block first, canonical order within each; ``(ordered, n_flat)``.

    Within a regime the canonical Sprint-8.4 channel order is preserved
    so the redesigned figures and the frozen ``fig_5`` grid list channels
    identically; an unknown channel sorts after the known ones rather
    than being dropped.
    """
    ordered_all = _ordered(list(channels), _CHANNEL_ORDER)
    flat = [c for c in ordered_all if regime_of_channel(c, regimes) == URLLC_REGIME_FLAT]
    fsel = [c for c in ordered_all if regime_of_channel(c, regimes) == URLLC_REGIME_FREQ_SEL]
    return [*flat, *fsel], len(flat)


def _best_learned_recovery(
    cell: Mapping[str, Any],
    *,
    learned: Sequence[str],
    guard: str,
) -> tuple[str | None, float]:
    """Best ``RUEgood`` recovery above quarantine over the learned rungs.

    Returned whether or not the rung was admitted, so an abstention cell
    still reports what was on offer -- that is the number that makes
    guard selection legible as a *decision* rather than a blank.
    """
    guard_good = _mean_of(cell, guard, "rue_good")
    if not _finite(guard_good):
        return None, float("nan")
    best_leg: str | None = None
    best_delta = float("-inf")
    for leg in learned:
        leg_good = _mean_of(cell, leg, "rue_good")
        if not _finite(leg_good):
            continue
        delta = float(leg_good) - float(guard_good)
        if delta > best_delta:
            best_leg, best_delta = leg, delta
    if best_leg is None:
        return None, float("nan")
    return best_leg, best_delta


def _fmt_delta(value: float, digits: int = 3) -> str:
    """Signed fixed-point, but never a signed zero.

    ``f"{-0.00034728:+.3f}"`` renders ``-0.000``, which reads as a typo in a
    printed figure. A magnitude that rounds away is displayed unsigned.
    """
    if not _finite(value):
        return "--"
    rounded = round(float(value), digits)
    if rounded == 0.0:
        return f"{0.0:.{digits}f}"
    return f"{rounded:+.{digits}f}"


def _choice_kind(ladder_choice: str, *, guard: str, learned: Sequence[str]) -> str:
    """Map the pinned ``ladder_choice`` to a display category, fail-loud.

    The Sprint-8.2 surface writes a LEG NAME here (``hard_guard``,
    ``full_ppo_zt_la_fch``, ...), but the emitter also defines the
    categorical labels ``tie`` / ``na`` / ``mixed``. Both are accepted.
    Anything else is a producer drift and must not be silently binned into
    the grey "tie" swatch -- a mislabeled cell in this figure is a
    mis-stated adjudication.
    """
    if ladder_choice == guard:
        return "guard"
    if ladder_choice in set(learned):
        return "residual"
    if ladder_choice in (VERDICT_TIE, VERDICT_NA, VERDICT_MIXED):
        return "tie"
    raise DefenseArtifactError(
        f"unrecognized ladder_choice {ladder_choice!r}: it is neither the guard "
        f"leg ({guard!r}), a learned rung ({sorted(set(learned))!r}), nor a "
        f"categorical verdict ({[VERDICT_TIE, VERDICT_NA, VERDICT_MIXED]!r}). "
        "Refusing to bin an unknown verdict into the tie swatch."
    )


def _apply_axis_chrome(ax: Any, *, fontsize: float) -> None:
    ax.tick_params(labelsize=fontsize - 0.5, length=2.0, width=0.6, pad=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.7)


# ---------------------------------------------------------------------------
# Fig. 6 -- ladder adjudication
# ---------------------------------------------------------------------------


def make_fig_ladder_adjudication(
    *,
    defense_source: Path,
    anchor_map: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    baseline_controller: str = "olla",
    strength_value: float = 9.0,
    traffic_profile: str | None = None,
    learned_controllers: Sequence[str] = LADDER_LEARNED_CONTROLLERS,
    ppo_leg: str = PPO_FCH_CONTROLLER,
    dqn_leg: str = DQN_CONTROLLER,
    guard_leg: str = HARD_GUARD_CONTROLLER,
    geometry: FigureGeometry = _LADDER_GEOMETRY,
    stem: str = FIG_LADDER_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit manuscript Fig. 6: the per-stratum adjudication at printed size.

    Panel (a) is a channel x attack-family map filled by the PINNED
    ``ladder_verdict.ladder_choice`` and annotated with the best learned
    rung's ``RUEgood`` recovery above quarantine; the channel axis is
    grouped by the pinned observability regime with a rule at the
    boundary, so propositions (1) and (2) read off the fill colour and
    proposition (4) reads off the annotation. Panel (b) plots the same
    per-stratum recovery for the continuous PPO rung against the
    discrete DQN rung with a ``y = x`` reference: the frequency-selective
    strata collapse onto the diagonal, which is proposition (3).

    No re-adjudication happens here. The verdict is read, not recomputed;
    a cell whose ``ladder_verdict`` block is missing fails loud rather
    than defaulting to a category.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    from attacks.impact.figures import (
        configure_matplotlib_for_reproducibility,
        save_figure_canonically,
        sha256_of_file,
    )

    configure_matplotlib_for_reproducibility()

    learned = tuple(str(c) for c in learned_controllers)
    if not learned:
        raise DefenseArtifactError("learned_controllers must be a non-empty sequence.")

    payload = load_defended_rue_metrics(Path(defense_source))
    regimes = load_urllc_regime_membership(Path(anchor_map))
    selected = select_defense_figure_cells(
        payload.get("cells", {}),
        baseline_controller=baseline_controller,
        strength_value=strength_value,
        traffic_profile=traffic_profile,
    )

    channels, n_flat = _ordered_channels_by_regime(sorted({c for c, _f in selected}), regimes)
    families = _ordered(sorted({f for _c, f in selected}), _FAMILY_ORDER)

    fs = geometry.base_fontsize
    fig = plt.figure(figsize=(geometry.width_in, geometry.height_in))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.32, 1.0],
        wspace=0.30,
        left=0.088,
        right=0.985,
        top=0.795,
        bottom=0.185,
    )

    # ---- panel (a): adjudication map --------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    verdict_counts: dict[str, int] = {"residual": 0, "guard": 0, "tie": 0, "na": 0}
    cell_records: dict[str, dict[str, Any]] = {}

    for yi, channel in enumerate(channels):
        for xi, family in enumerate(families):
            cell = selected.get((channel, family))
            key = f"{channel}|{family}"
            if cell is None:
                ax.add_patch(
                    Rectangle(
                        (xi - 0.5, yi - 0.5),
                        1.0,
                        1.0,
                        facecolor="white",
                        edgecolor="#aaaaaa",
                        hatch="///",
                        linewidth=0.5,
                    )
                )
                ax.text(
                    xi, yi, "n/a", ha="center", va="center", fontsize=fs - 1.2, color=_INK_MUTED
                )
                verdict_counts["na"] += 1
                continue
            verdict = cell.get("ladder_verdict")
            if not isinstance(verdict, Mapping) or "ladder_choice" not in verdict:
                raise DefenseArtifactError(
                    f"cell {key!r} carries no ladder_verdict.ladder_choice; this "
                    "figure reads the pinned Sprint-8.2 adjudication and refuses "
                    "to recompute or default it."
                )
            choice = str(verdict["ladder_choice"])
            kind = _choice_kind(choice, guard=guard_leg, learned=learned)
            best_leg, best_delta = _best_learned_recovery(cell, learned=learned, guard=guard_leg)
            face = {"residual": _INK_RESIDUAL, "guard": _INK_GUARD, "tie": _INK_TIE}[kind]
            ax.add_patch(
                Rectangle(
                    (xi - 0.5, yi - 0.5),
                    1.0,
                    1.0,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=1.2,
                )
            )
            label = _fmt_delta(best_delta)
            ax.text(
                xi,
                yi,
                label,
                ha="center",
                va="center",
                fontsize=fs,
                color="white",
                fontweight="bold",
            )
            verdict_counts[kind] += 1
            cell_records[key] = {
                "channel": channel,
                "attack_family": family,
                "regime": regime_of_channel(channel, regimes),
                "ladder_choice": choice,
                "choice_kind": kind,
                "best_learned_leg": best_leg,
                "best_learned_delta_rue_good": (
                    round(float(best_delta), 8) if _finite(best_delta) else None
                ),
            }

    if n_flat and n_flat < len(channels):
        ax.axhline(n_flat - 0.5, color="black", linewidth=1.4)
        ax.text(
            len(families) - 0.42,
            (n_flat - 1) / 2.0,
            "flat",
            rotation=90,
            va="center",
            ha="left",
            fontsize=fs - 0.4,
            color=_INK_RULE,
        )
        ax.text(
            len(families) - 0.42,
            n_flat + (len(channels) - n_flat - 1) / 2.0,
            "frequency-selective",
            rotation=90,
            va="center",
            ha="left",
            fontsize=fs - 0.4,
            color=_INK_RULE,
        )
    ax.set_xlim(-0.5, len(families) - 0.5)
    ax.set_ylim(len(channels) - 0.5, -0.5)
    ax.set_xticks(range(len(families)))
    ax.set_xticklabels([family_label(f) for f in families], fontsize=fs)
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels([channel_label(c) for c in channels], fontsize=fs)
    ax.tick_params(length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        r"(a) Ladder choice; cell = best learned $\Delta$RUE$^{good}$",
        fontsize=fs + 0.8,
        pad=4,
    )

    # ---- panel (b): learner independence ----------------------------------
    ax2 = fig.add_subplot(grid[0, 1])
    points: list[dict[str, Any]] = []
    for (channel, family), cell in sorted(selected.items()):
        guard_good = _mean_of(cell, guard_leg, "rue_good")
        ppo_good = _mean_of(cell, ppo_leg, "rue_good")
        dqn_good = _mean_of(cell, dqn_leg, "rue_good")
        if not (_finite(guard_good) and _finite(ppo_good) and _finite(dqn_good)):
            continue
        points.append(
            {
                "channel": channel,
                "attack_family": family,
                "regime": regime_of_channel(channel, regimes),
                "ppo_delta": round(float(ppo_good - guard_good), 8),
                "dqn_delta": round(float(dqn_good - guard_good), 8),
            }
        )
    if not points:
        plt.close(fig)
        raise DefenseArtifactError(
            f"no selected cell carries all of {guard_leg!r}, {ppo_leg!r}, "
            f"{dqn_leg!r} on rue_good; pass legs matching the surface."
        )

    xs_flat = [p["ppo_delta"] for p in points if p["regime"] == URLLC_REGIME_FLAT]
    ys_flat = [p["dqn_delta"] for p in points if p["regime"] == URLLC_REGIME_FLAT]
    xs_fsel = [p["ppo_delta"] for p in points if p["regime"] == URLLC_REGIME_FREQ_SEL]
    ys_fsel = [p["dqn_delta"] for p in points if p["regime"] == URLLC_REGIME_FREQ_SEL]

    span = max(
        0.02,
        1.12 * max(abs(v) for p in points for v in (p["ppo_delta"], p["dqn_delta"])),
    )
    ax2.plot([-span, span], [-span, span], color="#777777", linewidth=1.0, linestyle="--", zorder=1)
    ax2.axhline(0.0, color=_INK_RULE, linewidth=0.7, zorder=1)
    ax2.axvline(0.0, color=_INK_RULE, linewidth=0.7, zorder=1)
    ax2.plot(
        xs_flat,
        ys_flat,
        "o",
        markersize=5.0,
        color=_INK_RESIDUAL,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="none",
        zorder=3,
    )
    ax2.plot(
        xs_fsel,
        ys_fsel,
        "s",
        markersize=5.0,
        markerfacecolor="none",
        markeredgecolor=_INK_GUARD,
        markeredgewidth=1.1,
        linestyle="none",
        zorder=3,
    )
    ax2.text(
        -span * 0.93,
        -span * 0.80,
        "y = x",
        fontsize=fs - 0.8,
        color="#777777",
        rotation=45,
        rotation_mode="anchor",
    )
    if xs_fsel:
        # Anchor on the extreme frequency-selective point and label into
        # the structurally empty off-diagonal corner, so the callout can
        # never land on data whatever the surface's spread turns out to be.
        idx = int(np.argmax(np.abs(np.asarray(xs_fsel)) + np.abs(np.asarray(ys_fsel))))
        ax2.annotate(
            "freq.-selective strata\ncollapse onto y = x",
            xy=(xs_fsel[idx], ys_fsel[idx]),
            xytext=(-0.94 * span, 0.62 * span),
            fontsize=fs - 0.8,
            color=_INK_GUARD,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": _INK_GUARD, "linewidth": 0.7, "shrinkB": 3.0},
        )
    ax2.set_xlim(-span, span)
    ax2.set_ylim(-span, span)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"PPO-ZT-LA $\Delta$RUE$^{good}$", fontsize=fs)
    ax2.set_ylabel(r"DQN $\Delta$RUE$^{good}$", fontsize=fs)
    ax2.grid(alpha=0.22, linewidth=0.4)
    _apply_axis_chrome(ax2, fontsize=fs)
    ax2.set_title(
        "(b) Boundary is the action class,\nnot the learner",
        fontsize=fs + 0.8,
        pad=4,
    )

    handles: list[Any] = [
        Patch(facecolor=_INK_RESIDUAL, label="bounded residual selected"),
        Patch(facecolor=_INK_GUARD, label="hard guard (abstention)"),
        Line2D(
            [],
            [],
            marker="o",
            color=_INK_RESIDUAL,
            linestyle="none",
            markersize=4.5,
            label="flat stratum",
        ),
        Line2D(
            [],
            [],
            marker="s",
            markerfacecolor="none",
            markeredgecolor=_INK_GUARD,
            linestyle="none",
            markersize=4.5,
            label="freq.-selective stratum",
        ),
    ]
    if verdict_counts["tie"]:
        handles.insert(2, Patch(facecolor=_INK_TIE, label="tie (defers to quarantine)"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=len(handles),
        fontsize=fs - 0.2,
        frameon=False,
        handlelength=1.3,
        columnspacing=1.3,
        handletextpad=0.5,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = save_figure_canonically(fig, output_dir / stem, formats=formats)
    plt.close(fig)

    sidecar = write_json(
        output_dir / f"{stem}_metrics.json",
        {
            "schema_version": COMPACT_SCHEMA_VERSION,
            "sprint": "R3.6",
            "figure": "manuscript_fig_6",
            "source": Path(defense_source).name,
            "anchor_map": Path(anchor_map).name,
            "baseline_controller": baseline_controller,
            "strength_value": float(strength_value),
            "traffic_profile": traffic_profile,
            "geometry_in": [geometry.width_in, geometry.height_in],
            "guard_leg": guard_leg,
            "ppo_leg": ppo_leg,
            "dqn_leg": dqn_leg,
            "learned_controllers": list(learned),
            "regime_membership_pinned": {r: list(regimes[r]) for r in _REGIME_ORDER},
            "channels": list(channels),
            "families": list(families),
            "verdict_counts": dict(verdict_counts),
            "cells": cell_records,
            "learner_agreement_points": points,
        },
    )
    return {
        "paths": paths,
        "sha256": {fmt: sha256_of_file(p) for fmt, p in paths.items()},
        "sidecar_path": sidecar,
        "n_panels": 2,
        "n_marks": len(cell_records) + verdict_counts["na"] + len(points),
        "verdict_counts": dict(verdict_counts),
        "channels": list(channels),
        "families": list(families),
    }


# ---------------------------------------------------------------------------
# Fig. 7 -- measured action-class boundary
# ---------------------------------------------------------------------------


def _collect_fch_deltas(
    payload: Mapping[str, Any], *, base_leg: str, fch_leg: str
) -> dict[str, dict[str, list[float]]]:
    """Per-channel, per-axis paired ``fch - base`` deltas from RQ3 cells."""
    per_channel: dict[str, dict[str, list[float]]] = {}
    for cell in payload.get("cells", {}).values():
        legs = cell.get("controllers", {})
        if not isinstance(legs, Mapping):
            continue
        base, fch = legs.get(base_leg), legs.get(fch_leg)
        if not isinstance(base, Mapping) or not isinstance(fch, Mapping):
            continue
        channel = str(cell.get("stratum", {}).get("channel", "?"))
        for metric, _label, _colour in _FCH_AXES:
            va = base.get(metric, {}).get("mean") if isinstance(base.get(metric), Mapping) else None
            vb = fch.get(metric, {}).get("mean") if isinstance(fch.get(metric), Mapping) else None
            if not (_finite(va) and _finite(vb)):
                continue
            per_channel.setdefault(channel, {}).setdefault(metric, []).append(float(vb) - float(va))
    return per_channel


def make_fig_action_class_boundary(
    *,
    metrics_path: Path,
    urllc_source: Path,
    anchor_map: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    base_leg: str = "full_ppo_zt_la_9d",
    fch_leg: str = PPO_FCH_CONTROLLER,
    miss_controllers: Sequence[str] = (
        NOMINAL_CONTROLLER,
        HARD_GUARD_CONTROLLER,
        PPO_FCH_CONTROLLER,
    ),
    show_cells: bool = True,
    geometry: FigureGeometry = _BOUNDARY_GEOMETRY,
    stem: str = FIG_BOUNDARY_FILENAME_STEM,
) -> dict[str, Any]:
    """Emit manuscript Fig. 7: the measured action-class boundary.

    Panel (a) renders the f_ch attribution null as one forest row per
    (channel, objective axis): faint per-cell deltas behind an IQR bar
    and a median tick on a shared zero-anchored axis. A null result
    should *look* like a null -- mass on the zero line -- which a
    per-cell scatter strip at 0.4 ``\\textwidth`` cannot show.

    Panel (b) replaces the two-panel slack CDF with the quantity the
    prose actually cites: the per-regime URLLC deadline-miss rate on a
    log axis, so the bounded residual's crossing from best-on-flat to
    worse-than-no-defense under frequency selectivity is a single
    visible line crossing rather than a comparison between two dense
    step plots. Miss rates are pooled WITHIN a pinned regime, never
    across the ladder boundary.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    from attacks.impact.figures import (
        configure_matplotlib_for_reproducibility,
        save_figure_canonically,
        sha256_of_file,
    )

    configure_matplotlib_for_reproducibility()

    regimes = load_urllc_regime_membership(Path(anchor_map))
    rq3 = load_resilient_la_metrics(Path(metrics_path))
    per_channel = _collect_fch_deltas(rq3, base_leg=base_leg, fch_leg=fch_leg)
    if not per_channel:
        raise DefenseArtifactError(
            f"{metrics_path}: no cell carries both {base_leg!r} and {fch_leg!r}; "
            "the f_ch attribution panel needs the paired six-leg surface."
        )
    channels, n_flat = _ordered_channels_by_regime(sorted(per_channel), regimes)

    fs = geometry.base_fontsize
    fig = plt.figure(figsize=(geometry.width_in, geometry.height_in))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.25, 1.0],
        wspace=0.34,
        left=0.085,
        right=0.985,
        top=0.795,
        bottom=0.200,
    )

    # ---- panel (a): f_ch attribution forest -------------------------------
    ax = fig.add_subplot(grid[0, 0])
    ax.axvline(0.0, color=_INK_RULE, linewidth=0.9, linestyle="--", zorder=1)
    row_offsets = np.linspace(-0.26, 0.26, len(_FCH_AXES))
    fch_summary: dict[str, dict[str, Any]] = {}
    for yi, channel in enumerate(channels):
        for ai, (metric, _label, colour) in enumerate(_FCH_AXES):
            deltas = per_channel.get(channel, {}).get(metric, [])
            if not deltas:
                continue
            y = yi + float(row_offsets[ai])
            arr = np.asarray(sorted(deltas), dtype=np.float64)
            q1, med, q3 = (float(v) for v in np.percentile(arr, [25, 50, 75]))
            worst = float(max(arr.tolist(), key=abs))
            if show_cells:
                ax.plot(
                    arr,
                    np.full(arr.shape, y),
                    ".",
                    markersize=1.6,
                    color=colour,
                    alpha=0.30,
                    zorder=2,
                )
            ax.hlines(y, q1, q3, color=colour, linewidth=1.6, zorder=3)
            ax.plot([med], [y], "|", markersize=6.5, color=colour, markeredgewidth=1.8, zorder=4)
            fch_summary.setdefault(metric, {})[channel] = {
                "n": int(arr.size),
                "median": round(med, 8),
                "q1": round(q1, 8),
                "q3": round(q3, 8),
                "worst": round(worst, 8),
            }
    if n_flat and n_flat < len(channels):
        ax.axhline(n_flat - 0.5, color="black", linewidth=1.0)
    # Reserve a clear strip below the last row for the axis legend, so it
    # can never overlap a forest row however many channels the surface has.
    ax.set_ylim(len(channels) - 0.5 + 0.95, -0.5)
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels([channel_label(c) for c in channels], fontsize=fs)
    ax.set_xlabel(
        r"$f_{ch}$ effect: paired PPO$_{f_{ch}}-$PPO objective delta",
        fontsize=fs,
    )
    ax.grid(axis="x", alpha=0.22, linewidth=0.4)
    _apply_axis_chrome(ax, fontsize=fs)
    ax.set_title(
        "(a) Added channel state does not move the frontier",
        fontsize=fs + 0.8,
        pad=4,
    )
    ax.legend(
        handles=[
            Line2D([], [], color=colour, linewidth=1.8, label=label)
            for _metric, label, colour in _FCH_AXES
        ],
        loc="lower center",
        ncol=len(_FCH_AXES),
        fontsize=fs - 1.0,
        frameon=False,
        handlelength=1.2,
        borderaxespad=0.15,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    # ---- panel (b): deadline-miss crossing --------------------------------
    ax2 = fig.add_subplot(grid[0, 1])
    packets = load_urllc_packet_surface(Path(urllc_source)).get("packets", {})
    if not isinstance(packets, Mapping) or not packets:
        plt.close(fig)
        raise DefenseArtifactError(
            f"{urllc_source}: empty 'packets' block; run the 06_eval per-packet "
            "URLLC emit before rendering the boundary figure."
        )
    unpinned = sorted(
        c
        for c in packets
        if c not in set(regimes[URLLC_REGIME_FLAT]) | set(regimes[URLLC_REGIME_FREQ_SEL])
    )
    if unpinned:
        plt.close(fig)
        raise DefenseArtifactError(
            f"channels {unpinned!r} carry URLLC packets but are in neither pinned "
            "regime; refusing to pool them silently."
        )

    miss_controllers = tuple(str(c) for c in miss_controllers)
    miss_rates: dict[str, dict[str, float]] = {}
    for regime in _REGIME_ORDER:
        _present, pooled = urllc_pool_regime(
            packets, regime_channels=regimes[regime], controllers=miss_controllers
        )
        for ctrl in miss_controllers:
            rate = float(urllc_curve_summary(pooled[ctrl])["miss_rate"])
            miss_rates.setdefault(ctrl, {})[regime] = rate

    for ctrl in miss_controllers:
        colour, linestyle, marker = _MISS_STYLES.get(ctrl, (_INK_MUTED, "-", "o"))
        ys = [100.0 * miss_rates[ctrl][r] for r in _REGIME_ORDER]
        if not all(math.isfinite(y) for y in ys):
            continue
        ax2.plot(
            [0, 1],
            ys,
            color=colour,
            linestyle=linestyle,
            marker=marker,
            markersize=5.0,
            linewidth=1.5,
            zorder=3,
            label=_MISS_LABELS.get(ctrl, ctrl),
        )
        for xi, y in zip((0, 1), ys, strict=True):
            ax2.annotate(
                f"{y:.3g}%",
                (xi, y),
                textcoords="offset points",
                xytext=(-5, 0) if xi == 0 else (5, 0),
                ha="right" if xi == 0 else "left",
                va="center",
                fontsize=fs - 0.8,
                color=colour,
            )
    ax2.set_yscale("log")
    ax2.set_xlim(-0.42, 1.42)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([_REGIME_TICK_LABELS[r] for r in _REGIME_ORDER], fontsize=fs)
    ax2.set_ylabel("URLLC deadline-miss rate (%)", fontsize=fs)
    ax2.grid(axis="y", alpha=0.22, linewidth=0.4)
    _apply_axis_chrome(ax2, fontsize=fs)
    # The upper-left corner carries the no-defense / hard-guard curves and
    # the flat-endpoint data labels; the lower-right is structurally empty
    # (every curve rises toward the frequency-selective end, and the
    # x=1 labels are offset outward past the axes), so the legend lives
    # there and never overlaps a mark.
    ax2.legend(
        fontsize=fs - 0.7,
        frameon=False,
        loc="lower right",
        handlelength=1.6,
        borderaxespad=0.4,
        labelspacing=0.25,
    )
    ax2.set_title(
        "(b) PPO crosses from best to worse\nthan no defense",
        fontsize=fs + 0.8,
        pad=4,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = save_figure_canonically(fig, output_dir / stem, formats=formats)
    plt.close(fig)

    sidecar = write_json(
        output_dir / f"{stem}_metrics.json",
        {
            "schema_version": COMPACT_SCHEMA_VERSION,
            "sprint": "R3.6",
            "figure": "manuscript_fig_7",
            "fch_source": Path(metrics_path).name,
            "urllc_source": Path(urllc_source).name,
            "anchor_map": Path(anchor_map).name,
            "geometry_in": [geometry.width_in, geometry.height_in],
            "base_leg": base_leg,
            "fch_leg": fch_leg,
            "miss_controllers": list(miss_controllers),
            "regime_membership_pinned": {r: list(regimes[r]) for r in _REGIME_ORDER},
            "channels": list(channels),
            "fch_deltas": fch_summary,
            "deadline_miss_rate": {
                ctrl: {r: round(miss_rates[ctrl][r], 8) for r in _REGIME_ORDER}
                for ctrl in miss_controllers
            },
        },
    )
    return {
        "paths": paths,
        "sha256": {fmt: sha256_of_file(p) for fmt, p in paths.items()},
        "sidecar_path": sidecar,
        "n_panels": 2,
        "channels": list(channels),
        "deadline_miss_rate": {ctrl: dict(miss_rates[ctrl]) for ctrl in miss_controllers},
    }
