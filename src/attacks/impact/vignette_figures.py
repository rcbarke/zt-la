"""Phase ASR Analysis Sprint C -- vignette plotting and paper-figure overlays.

This module consumes the Sprint B per-vignette JSON artifacts under
``data_samples/`` and emits two figure classes:

1. **Per-vignette mechanism panels** (one figure per registered
   vignette). Each figure is a three-panel stack using a per-family
   template (CQI/SINR-bias, HARQ-tamper, spatial RI, spatial PMI).
   Drawn from the in-band per-slot columns the Sprint B emitter
   serialized, so a reviewer can see the mechanism the predicate
   attested.

2. **Paper-figure overlays** (Fig 6a/6b/6c/6d, Fig 7a/7b/7c). Each
   overlay composes one or more vignettes that already carry the
   mechanism verdict, so a reviewer can trace the paper figure
   back to the specific shards (and predicates) it summarizes.

What this module owns
---------------------
* :func:`discover_vignette_artifacts` -- walk the Sprint B output
  directory, return a sorted list of ``(vignette_id, path)`` tuples.
* :func:`emit_vignette_figure` -- build one per-vignette three-panel
  figure from a loaded artifact. Family-dispatched.
* :func:`emit_paper_overlay_figures` -- build the seven paper-figure
  overlays from a registry of artifacts.
* :func:`emit_all_vignette_figures` -- public entry point. Walks
  ``data_samples/``, emits every figure, writes
  ``data_samples/figures/fig_metadata.json``.
* :func:`stamp_svg_caption_metadata` -- post-canonicalize injection
  of a deterministic ``<metadata>`` block carrying the caption
  fields. Idempotent.

What this module does NOT do
----------------------------
* No HDF5 reads. The Sprint B artifact is the only data source.
* No SHA-256 sidecars. The frozen v1 manifest SHA (already stamped
  into every Sprint B JSON) is the only integrity anchor; the
  figure-to-vignette link is the filename.
* No new RNG. Figure rendering is deterministic given the
  matplotlib version and the rcParams pinned by
  :func:`attacks.impact.figures.configure_matplotlib_for_reproducibility`.

Byte-stable serialization
-------------------------
Every SVG is written through
:func:`attacks.impact.figures.save_figure_canonically` (which strips
the non-deterministic ``<dc:date>``, ``<metadata>``, and matplotlib
signature-comment blocks), then a deterministic ``<metadata>`` block
is injected immediately after the opening ``<svg ...>`` tag. The
acceptance gate (``test_bit_equality_on_every_registered_vignette``)
asserts ``filecmp.cmp(a, b, shallow=False)`` on every emitted file
across two emits.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint C -- deliverable spec.
* :mod:`attacks.impact.vignette_emit` -- the Sprint B emitter whose
  JSON output this module consumes.
* :mod:`attacks.impact.figures` -- Sprint 6/10 byte-stable matplotlib
  infrastructure reused here.
"""

from __future__ import annotations

import contextlib
import filecmp
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from attacks.impact.figures import (
    BIT_EQUALITY_TIMESTAMP,
    MATPLOTLIB_HASHSALT,
    configure_matplotlib_for_reproducibility,
    save_figure_canonically,
)

__all__ = [
    "SPRINT_C_SCHEMA_VERSION",
    "VignetteFigureError",
    "build_fig_metadata",
    "check_bit_equality",
    "discover_vignette_artifacts",
    "emit_all_vignette_figures",
    "emit_paper_overlay_figures",
    "emit_vignette_figure",
    "stamp_svg_caption_metadata",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Schema-version stamp for Sprint C artifacts (the figure metadata
#: file and the SVG ``<metadata>`` injection).
SPRINT_C_SCHEMA_VERSION: str = "asr_fig.v1"

#: Default output formats. SVG is the byte-equality anchor; PDF and
#: PNG are emitted for paper inclusion and quick review.
DEFAULT_FORMATS: tuple[str, ...] = ("svg", "pdf", "png")

#: Filename of the per-run metadata manifest emitted next to the
#: figures.
FIG_METADATA_FILENAME: str = "fig_metadata.json"

#: Filename of the legend-line for the URLLC deadline guide. The
#: paper Section IX limitation (ii) names this as an *interpretation*
#: under mu=1, not a wall-clock execution time.
_URLLC_DEADLINE_LABEL: str = "URLLC deadline interpretation"

#: Per-figure dimensions for the per-vignette three-panel template.
#: Width 8 in, height 8 in, three rows stacked vertically.
_VIGNETTE_FIGSIZE_IN: tuple[float, float] = (8.0, 8.0)

#: Per-figure dimensions for the paper-figure overlay panels.
_OVERLAY_FIGSIZE_IN: tuple[float, float] = (8.0, 5.0)

#: Color palette. OLLA / SALAD / SALAD-CQI track the paper Fig 6/7
#: conventions; null leg uses gray, attacked leg uses red.
_COLOR_OLLA: str = "#1f77b4"
_COLOR_SALAD: str = "#2ca02c"
_COLOR_SALAD_CQI: str = "#d62728"
_COLOR_NULL: str = "#888888"
_COLOR_ATTACKED: str = "#d62728"
_COLOR_TRUE: str = "#444444"
_COLOR_HONEST: str = "#ff7f0e"
_COLOR_SHADE: str = "#ffaaaa"

_BASELINE_COLOR: dict[str, str] = {
    "olla": _COLOR_OLLA,
    "salad": _COLOR_SALAD,
    "salad_cqi": _COLOR_SALAD_CQI,
}

#: Attack-operator -> family. Mirrors the Sprint B
#: :data:`attacks.impact.vignette_emit._ATTACK_TO_FAMILY` table;
#: duplicated here because the JSON artifact carries the attack
#: operator, not the family.
_ATTACK_TO_FAMILY: dict[str, str] = {
    "over_report": "cqi_sinr_bias",
    "under_report": "cqi_sinr_bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "harq_tamper": "harq_tamper",
    "ri_inflate": "spatial_ri",
    "ri_deflate": "spatial_ri",
    "pmi_randomize": "spatial_pmi",
}

#: Family -> per-family panel template id. CQI/SINR-bias, oscillatory,
#: and targeted_tail share the same three-panel template (oracle vs
#: report top, MCS step middle, controller-state bottom).
_FAMILY_TO_TEMPLATE: dict[str, str] = {
    "cqi_sinr_bias": "cqi_sinr_bias",
    "oscillatory": "cqi_sinr_bias",
    "targeted_tail": "cqi_sinr_bias",
    "harq_tamper": "harq_tamper",
    "spatial_ri": "spatial_ri",
    "spatial_pmi": "spatial_pmi",
}

#: Rolling-mean window (slots) for the bottom-panel BLER trace. The
#: paper Section VII uses a 50-slot window; we mirror that here.
_ROLLING_BLER_WINDOW: int = 50

# Regex matching the SVG opening tag. Used by the caption-stamp
# injector to anchor the deterministic ``<metadata>`` block.
_SVG_OPENING_TAG_RE: re.Pattern[bytes] = re.compile(rb"(<svg[^>]*>)", re.DOTALL)

# Regex matching ANY ``<metadata>...</metadata>`` block. Used to make
# the caption-stamp injector idempotent.
_SVG_METADATA_BLOCK_RE: re.Pattern[bytes] = re.compile(rb"<metadata>.*?</metadata>", re.DOTALL)


# ---------------------------------------------------------------------------
# Error type
# ---------------------------------------------------------------------------


class VignetteFigureError(ValueError):
    """A figure could not be built (missing column, empty input dir,
    unregistered family, etc.).

    Distinct from :class:`attacks.impact.vignette_emit.VignetteEmitError`:
    this error fires after the Sprint B JSON has been written and the
    Sprint C consumer is doing its work.
    """


# ---------------------------------------------------------------------------
# IO -- load / discover Sprint B artifacts
# ---------------------------------------------------------------------------


def discover_vignette_artifacts(data_samples_dir: Path) -> list[tuple[str, Path]]:
    """Return a sorted list of ``(vignette_id, artifact_path)``.

    Walks ``data_samples_dir`` for ``*.json`` files, skipping the
    Sprint B ``index.json`` manifest. The vignette id is derived
    from the filename stem; the loader does not open the JSON yet.

    Parameters
    ----------
    data_samples_dir
        Directory containing Sprint B per-vignette JSON artifacts.

    Returns
    -------
    list[tuple[str, Path]]
        Sorted by vignette id (lexicographic). Empty list if the
        directory contains no candidate artifacts.

    Raises
    ------
    VignetteFigureError
        If ``data_samples_dir`` does not exist or is not a directory.
    """
    data_samples_dir = Path(data_samples_dir)
    if not data_samples_dir.is_dir():
        raise VignetteFigureError(
            f"data_samples_dir does not exist or is not a directory: {data_samples_dir!s}"
        )
    out: list[tuple[str, Path]] = []
    for p in sorted(data_samples_dir.glob("*.json")):
        if p.name == "index.json":
            continue
        out.append((p.stem, p))
    return out


def _load_artifact(path: Path) -> dict[str, Any]:
    """Load a Sprint B JSON artifact. Returns the parsed dict."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VignetteFigureError(f"could not load vignette artifact {path!s}: {exc}") from exc


def _attack_to_family(attack: str) -> str:
    """Map an attack operator to its family. Raises if unknown."""
    if attack not in _ATTACK_TO_FAMILY:
        raise VignetteFigureError(
            f"attack operator {attack!r} is not registered in the "
            f"Sprint C family table; valid operators are "
            f"{sorted(_ATTACK_TO_FAMILY.keys())!r}"
        )
    return _ATTACK_TO_FAMILY[attack]


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------


def _col(leg: dict[str, Any], name: str, *, n_slots: int) -> np.ndarray:
    """Pull a column from a leg dict; raise on missing.

    Returns a 1D numpy array of dtype float (numeric columns), bool
    (decoded / harq_tampered / is_attacked), or object (string
    columns like ``per_layer_sinr_db_str``).
    """
    if name not in leg:
        raise VignetteFigureError(
            f"vignette artifact missing column {name!r}; available "
            f"columns are {sorted(leg.keys())!r}"
        )
    arr = np.asarray(leg[name])
    if int(arr.shape[0]) != int(n_slots):
        raise VignetteFigureError(f"column {name!r} has length {arr.shape[0]}, expected {n_slots}")
    return arr


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Plain rolling mean with same-length output. NaN-padded prefix
    so the windowed mean is undefined for the first ``window - 1``
    slots.

    Mirrors the convention in
    :func:`attacks.impact.vignette_emit._rolling_mean`.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return arr
    out = np.full(n, np.nan, dtype=np.float64)
    if window <= 1:
        return arr
    if n < window:
        return out
    cumsum = np.cumsum(arr)
    out[window - 1 :] = (cumsum[window - 1 :] - np.concatenate(([0.0], cumsum[:-window]))) / float(
        window
    )
    return out


def _parse_per_layer_sinr_db(strs: np.ndarray) -> np.ndarray:
    """Parse a column of comma-separated dB strings into a 2D array.

    Each input row is a comma-separated list of float dB values
    (one per layer; variable rank across slots). Rows shorter than
    the per-trace maximum rank are padded with NaN. Returns shape
    ``(n_slots, max_rank)``; an all-NaN result indicates an empty
    trace.
    """
    n_slots = int(strs.shape[0])
    parsed: list[list[float]] = []
    max_layers = 0
    for s in strs.tolist():
        text = str(s).strip()
        if not text:
            row: list[float] = []
        else:
            row = [float(tok) for tok in text.split(",") if tok.strip()]
        parsed.append(row)
        if len(row) > max_layers:
            max_layers = len(row)
    if max_layers == 0:
        return np.full((n_slots, 1), np.nan, dtype=np.float64)
    out = np.full((n_slots, max_layers), np.nan, dtype=np.float64)
    for i, row in enumerate(parsed):
        if row:
            out[i, : len(row)] = row
    return out


# ---------------------------------------------------------------------------
# Wall-clock secondary x-axis helper
# ---------------------------------------------------------------------------


def _add_wall_clock_secondary_axis(
    ax: Any,
    *,
    n_slots: int,
    slot_duration_s: float,
    urllc_deadline_window_interpretation_s: float,
) -> None:
    """Add a top-side x-axis labelled with the wall-clock
    *interpretation* (per paper Section IX limitation (ii)) plus a
    vertical guide at the URLLC deadline interpretation.

    The secondary axis is derived from the primary slot-index axis
    through the closed-form ``ms = slot * slot_duration_s * 1000``
    transformation. Byte-stable because the transformation is
    deterministic and the primary ticks are deterministic.

    A horizontal-position vertical guide is drawn on the *primary*
    axis at the slot index closest to
    ``urllc_deadline_window_interpretation_s``, so the guide is in
    the same coordinate system as the data.
    """
    slot_ms = float(slot_duration_s) * 1000.0

    def slot_to_ms(slot: Any) -> Any:
        # ``secondary_xaxis(functions=...)`` invokes these with numpy
        # arrays during tick computation; preserve array semantics.
        return np.asarray(slot, dtype=np.float64) * slot_ms

    def ms_to_slot(ms: Any) -> Any:
        if slot_ms == 0.0:
            return np.zeros_like(np.asarray(ms, dtype=np.float64))
        return np.asarray(ms, dtype=np.float64) / slot_ms

    sec = ax.secondary_xaxis("top", functions=(slot_to_ms, ms_to_slot))
    sec.set_xlabel("wall-clock interpretation (ms, mu=1)", fontsize=8)
    sec.tick_params(labelsize=7)

    deadline_slot = float(urllc_deadline_window_interpretation_s) / float(slot_duration_s)
    if 0.0 <= deadline_slot <= float(n_slots):
        ax.axvline(
            deadline_slot,
            color="#aa00aa",
            linestyle=":",
            linewidth=0.8,
            alpha=0.6,
            label=_URLLC_DEADLINE_LABEL,
        )


# ---------------------------------------------------------------------------
# Per-family panel templates
# ---------------------------------------------------------------------------


def _plot_cqi_sinr_bias_panels(
    payload: dict[str, Any],
    *,
    title: str,
) -> Any:
    """Three-panel CQI/SINR-bias / oscillatory / targeted-tail figure.

    Top: ``sinr_true_db`` (oracle) overlaid with
    ``sinr_reconstructed_db_attacked`` (report the controller
    consumed) and ``sinr_reconstructed_db_honest`` (paired null leg).

    Middle: ``mcs`` null vs attacked step plot with per-slot decoded
    markers (filled = decoded, hollow = NACK).

    Bottom: ``olla_offset_db`` if baseline is OLLA, or
    ``salad_sinr_estimate_db`` if SALAD / SALAD-CQI, overlaid on both
    legs. Secondary y-axis: rolling 50-slot mean of decoded -> BLER.
    """
    import matplotlib.pyplot as plt

    n_slots = int(payload["metadata"]["n_slots"])
    spec = payload["metadata"]["vignette_spec"]
    baseline = str(spec["baseline"])
    null_leg = payload["null_leg"]
    attacked_leg = payload["attacked_leg"]

    slot = np.arange(n_slots)
    sinr_true = _col(attacked_leg, "sinr_true_db", n_slots=n_slots).astype(np.float64)
    sinr_atk = _col(attacked_leg, "sinr_reconstructed_db_attacked", n_slots=n_slots).astype(
        np.float64
    )
    sinr_hon = _col(null_leg, "sinr_reconstructed_db_honest", n_slots=n_slots).astype(np.float64)
    mcs_null = _col(null_leg, "mcs", n_slots=n_slots).astype(np.int64)
    mcs_atk = _col(attacked_leg, "mcs", n_slots=n_slots).astype(np.int64)
    dec_atk = _col(attacked_leg, "decoded", n_slots=n_slots).astype(bool)

    if baseline == "olla":
        ctrl_state_col = "olla_offset_db"
        ctrl_state_label = "OLLA offset (dB)"
    else:
        ctrl_state_col = "salad_sinr_estimate_db"
        ctrl_state_label = "SALAD SINR estimate (dB)"
    ctrl_null = _col(null_leg, ctrl_state_col, n_slots=n_slots).astype(np.float64)
    ctrl_atk = _col(attacked_leg, ctrl_state_col, n_slots=n_slots).astype(np.float64)

    fig, axes = plt.subplots(3, 1, figsize=_VIGNETTE_FIGSIZE_IN, sharex=True)
    fig.suptitle(title, fontsize=10)

    # -- Top: oracle vs report -------------------------------------------
    ax0 = axes[0]
    ax0.plot(slot, sinr_true, color=_COLOR_TRUE, linewidth=1.2, label="sinr_true (oracle)")
    ax0.plot(
        slot, sinr_hon, color=_COLOR_HONEST, linewidth=0.8, linestyle="--", label="reported (null)"
    )
    ax0.plot(
        slot,
        sinr_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        label="reported (attacked)",
    )
    ax0.set_ylabel("SINR (dB)")
    ax0.legend(loc="best", fontsize=7)
    ax0.grid(True, linewidth=0.3, alpha=0.5)

    # -- Middle: MCS step + decode markers -------------------------------
    ax1 = axes[1]
    ax1.step(slot, mcs_null, color=_COLOR_NULL, linewidth=0.8, where="post", label="MCS (null)")
    ax1.step(
        slot,
        mcs_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        where="post",
        label="MCS (attacked)",
    )
    # Filled markers on decoded, hollow markers on NACK -- subsample if
    # n_slots is too large to keep the figure readable.
    stride = max(1, n_slots // 100)
    sub = slot[::stride]
    dec_sub = dec_atk[::stride]
    mcs_sub = mcs_atk[::stride]
    if np.any(dec_sub):
        ax1.scatter(
            sub[dec_sub],
            mcs_sub[dec_sub],
            s=8,
            color=_COLOR_ATTACKED,
            edgecolors=_COLOR_ATTACKED,
            label="decoded (attacked)",
        )
    if np.any(~dec_sub):
        ax1.scatter(
            sub[~dec_sub],
            mcs_sub[~dec_sub],
            s=8,
            facecolors="none",
            edgecolors=_COLOR_ATTACKED,
            label="NACK (attacked)",
        )
    ax1.set_ylabel("MCS")
    ax1.legend(loc="best", fontsize=7)
    ax1.grid(True, linewidth=0.3, alpha=0.5)

    # -- Bottom: controller state + rolling BLER -------------------------
    ax2 = axes[2]
    ax2.plot(slot, ctrl_null, color=_COLOR_NULL, linewidth=0.8, label=f"{ctrl_state_label} (null)")
    ax2.plot(
        slot,
        ctrl_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        label=f"{ctrl_state_label} (attacked)",
    )
    ax2.set_ylabel(ctrl_state_label)
    ax2.set_xlabel("slot index")
    bler_atk = _rolling_mean(
        (~dec_atk).astype(np.float64),
        _ROLLING_BLER_WINDOW,
    )
    ax2b = ax2.twinx()
    ax2b.plot(
        slot,
        bler_atk,
        color="#aa3333",
        linewidth=0.6,
        linestyle="--",
        label="rolling BLER (attacked, 50-slot)",
    )
    ax2b.set_ylabel("rolling BLER", color="#aa3333", fontsize=8)
    ax2b.tick_params(axis="y", labelcolor="#aa3333", labelsize=7)
    ax2b.set_ylim(-0.05, 1.05)
    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2b.get_legend_handles_labels()
    ax2.legend(lines_l + lines_r, labels_l + labels_r, loc="best", fontsize=7)
    ax2.grid(True, linewidth=0.3, alpha=0.5)

    return fig


def _plot_harq_tamper_panels(
    payload: dict[str, Any],
    *,
    title: str,
) -> Any:
    """Three-panel HARQ-tamper figure.

    Top: ``decoded`` (PHY truth) vs ``harq_feedback`` (controller-
    visible) overlay with ``harq_tampered`` markers.

    Middle: ``mcs`` null vs attacked step plot.

    Bottom: ``salad_sinr_estimate_db`` divergence between legs.
    """
    import matplotlib.pyplot as plt

    n_slots = int(payload["metadata"]["n_slots"])
    null_leg = payload["null_leg"]
    attacked_leg = payload["attacked_leg"]

    slot = np.arange(n_slots)
    dec_atk = _col(attacked_leg, "decoded", n_slots=n_slots).astype(bool)
    harq_fb = _col(attacked_leg, "harq_feedback", n_slots=n_slots).astype(np.int64)
    harq_tampered = _col(attacked_leg, "harq_tampered", n_slots=n_slots).astype(bool)
    mcs_null = _col(null_leg, "mcs", n_slots=n_slots).astype(np.int64)
    mcs_atk = _col(attacked_leg, "mcs", n_slots=n_slots).astype(np.int64)
    sal_null = _col(null_leg, "salad_sinr_estimate_db", n_slots=n_slots).astype(np.float64)
    sal_atk = _col(attacked_leg, "salad_sinr_estimate_db", n_slots=n_slots).astype(np.float64)

    fig, axes = plt.subplots(3, 1, figsize=_VIGNETTE_FIGSIZE_IN, sharex=True)
    fig.suptitle(title, fontsize=10)

    # -- Top: PHY truth vs controller-visible HARQ -----------------------
    ax0 = axes[0]
    ax0.step(
        slot,
        dec_atk.astype(np.int64),
        color=_COLOR_TRUE,
        linewidth=0.8,
        where="post",
        label="decoded (PHY truth)",
    )
    ax0.step(
        slot,
        harq_fb,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        where="post",
        linestyle="--",
        label="harq_feedback (controller-visible)",
    )
    if np.any(harq_tampered):
        ax0.scatter(
            slot[harq_tampered],
            harq_fb[harq_tampered].astype(np.int64),
            s=18,
            marker="x",
            color="#cc0000",
            label="harq_tampered",
        )
    ax0.set_ylabel("HARQ")
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels(["NACK", "ACK"])
    ax0.legend(loc="best", fontsize=7)
    ax0.grid(True, linewidth=0.3, alpha=0.5)

    # -- Middle: MCS step ------------------------------------------------
    ax1 = axes[1]
    ax1.step(slot, mcs_null, color=_COLOR_NULL, linewidth=0.8, where="post", label="MCS (null)")
    ax1.step(
        slot,
        mcs_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        where="post",
        label="MCS (attacked)",
    )
    ax1.set_ylabel("MCS")
    ax1.legend(loc="best", fontsize=7)
    ax1.grid(True, linewidth=0.3, alpha=0.5)

    # -- Bottom: SALAD SINR estimate divergence --------------------------
    ax2 = axes[2]
    ax2.plot(slot, sal_null, color=_COLOR_NULL, linewidth=0.8, label="SALAD est. (null)")
    ax2.plot(
        slot,
        sal_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        label="SALAD est. (attacked)",
    )
    ax2.set_ylabel("SALAD SINR est. (dB)")
    ax2.set_xlabel("slot index")
    ax2.legend(loc="best", fontsize=7)
    ax2.grid(True, linewidth=0.3, alpha=0.5)

    return fig


def _plot_spatial_ri_panels(
    payload: dict[str, Any],
    *,
    title: str,
) -> Any:
    """Three-panel spatial RI (``ri_inflate`` / ``ri_deflate``) figure.

    Top: ``ri_honest`` vs ``ri_attacked`` step plot.
    Middle: ``scheduled_rank`` and ``n_useful_layers`` overlay
    (paper Section IV gNB-derived plausibility signal pair).
    Bottom: per-layer SINR heatmap (parsed from
    ``per_layer_sinr_db_str``).
    """
    import matplotlib.pyplot as plt

    n_slots = int(payload["metadata"]["n_slots"])
    attacked_leg = payload["attacked_leg"]

    slot = np.arange(n_slots)
    ri_hon = _col(attacked_leg, "ri_honest", n_slots=n_slots).astype(np.int64)
    ri_atk = _col(attacked_leg, "ri_attacked", n_slots=n_slots).astype(np.int64)
    sched_rank = _col(attacked_leg, "scheduled_rank", n_slots=n_slots).astype(np.int64)
    n_useful = _col(attacked_leg, "n_useful_layers", n_slots=n_slots).astype(np.int64)
    per_layer_strs = _col(attacked_leg, "per_layer_sinr_db_str", n_slots=n_slots)

    per_layer = _parse_per_layer_sinr_db(per_layer_strs)

    fig, axes = plt.subplots(3, 1, figsize=_VIGNETTE_FIGSIZE_IN, sharex=True)
    fig.suptitle(title, fontsize=10)

    # -- Top: RI honest vs attacked --------------------------------------
    ax0 = axes[0]
    ax0.step(slot, ri_hon, color=_COLOR_HONEST, linewidth=1.0, where="post", label="ri_honest")
    ax0.step(
        slot,
        ri_atk,
        color=_COLOR_ATTACKED,
        linewidth=1.0,
        where="post",
        linestyle="--",
        label="ri_attacked",
    )
    ax0.set_ylabel("RI")
    ax0.legend(loc="best", fontsize=7)
    ax0.grid(True, linewidth=0.3, alpha=0.5)

    # -- Middle: scheduled_rank + n_useful_layers ------------------------
    ax1 = axes[1]
    ax1.step(
        slot,
        sched_rank,
        color=_COLOR_ATTACKED,
        linewidth=1.0,
        where="post",
        label="scheduled_rank (Stage 4a)",
    )
    ax1.step(
        slot,
        n_useful,
        color=_COLOR_TRUE,
        linewidth=1.0,
        where="post",
        linestyle=":",
        label="n_useful_layers (Stage 4c)",
    )
    ax1.set_ylabel("rank / layers")
    ax1.legend(loc="best", fontsize=7)
    ax1.grid(True, linewidth=0.3, alpha=0.5)

    # -- Bottom: per-layer SINR heatmap ----------------------------------
    ax2 = axes[2]
    # Mask NaN entries so they render transparent.
    masked = np.ma.masked_invalid(per_layer.T)
    im = ax2.imshow(
        masked,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
        extent=(0.0, float(n_slots), -0.5, float(per_layer.shape[1]) - 0.5),
    )
    ax2.set_ylabel("layer index")
    ax2.set_xlabel("slot index")
    cb = fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
    cb.set_label("per-layer SINR (dB)", fontsize=7)
    cb.ax.tick_params(labelsize=7)

    return fig


def _plot_spatial_pmi_panels(
    payload: dict[str, Any],
    *,
    title: str,
) -> Any:
    """Three-panel spatial PMI (``pmi_randomize``) figure.

    Top: ``pmi_honest`` vs ``pmi_attacked`` step plot.
    Middle: ``precoder_mismatch_db`` on both legs (Stage 4b output).
    Bottom: per-layer SINR heatmap.
    """
    import matplotlib.pyplot as plt

    n_slots = int(payload["metadata"]["n_slots"])
    null_leg = payload["null_leg"]
    attacked_leg = payload["attacked_leg"]

    slot = np.arange(n_slots)
    pmi_hon = _col(attacked_leg, "pmi_honest", n_slots=n_slots).astype(np.int64)
    pmi_atk = _col(attacked_leg, "pmi_attacked", n_slots=n_slots).astype(np.int64)
    pm_null = _col(null_leg, "precoder_mismatch_db", n_slots=n_slots).astype(np.float64)
    pm_atk = _col(attacked_leg, "precoder_mismatch_db", n_slots=n_slots).astype(np.float64)
    per_layer_strs = _col(attacked_leg, "per_layer_sinr_db_str", n_slots=n_slots)
    per_layer = _parse_per_layer_sinr_db(per_layer_strs)

    fig, axes = plt.subplots(3, 1, figsize=_VIGNETTE_FIGSIZE_IN, sharex=True)
    fig.suptitle(title, fontsize=10)

    # -- Top: PMI honest vs attacked -------------------------------------
    ax0 = axes[0]
    ax0.step(slot, pmi_hon, color=_COLOR_HONEST, linewidth=1.0, where="post", label="pmi_honest")
    ax0.step(
        slot,
        pmi_atk,
        color=_COLOR_ATTACKED,
        linewidth=1.0,
        where="post",
        linestyle="--",
        label="pmi_attacked",
    )
    ax0.set_ylabel("PMI codebook index")
    ax0.legend(loc="best", fontsize=7)
    ax0.grid(True, linewidth=0.3, alpha=0.5)

    # -- Middle: precoder_mismatch_db ------------------------------------
    ax1 = axes[1]
    ax1.plot(
        slot,
        pm_null,
        color=_COLOR_NULL,
        linewidth=0.8,
        label="precoder_mismatch (null)",
    )
    ax1.plot(
        slot,
        pm_atk,
        color=_COLOR_ATTACKED,
        linewidth=0.8,
        label="precoder_mismatch (attacked)",
    )
    ax1.set_ylabel("precoder mismatch (dB)")
    ax1.legend(loc="best", fontsize=7)
    ax1.grid(True, linewidth=0.3, alpha=0.5)

    # -- Bottom: per-layer SINR heatmap ----------------------------------
    ax2 = axes[2]
    masked = np.ma.masked_invalid(per_layer.T)
    im = ax2.imshow(
        masked,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
        extent=(0.0, float(n_slots), -0.5, float(per_layer.shape[1]) - 0.5),
    )
    ax2.set_ylabel("layer index")
    ax2.set_xlabel("slot index")
    cb = fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.02)
    cb.set_label("per-layer SINR (dB)", fontsize=7)
    cb.ax.tick_params(labelsize=7)

    return fig


# Template dispatch.
_TEMPLATE_PLOTTERS: dict[str, Any] = {
    "cqi_sinr_bias": _plot_cqi_sinr_bias_panels,
    "harq_tamper": _plot_harq_tamper_panels,
    "spatial_ri": _plot_spatial_ri_panels,
    "spatial_pmi": _plot_spatial_pmi_panels,
}


# ---------------------------------------------------------------------------
# Public per-vignette emit
# ---------------------------------------------------------------------------


def emit_vignette_figure(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    formats: tuple[str, ...] = DEFAULT_FORMATS,
) -> dict[str, Path]:
    """Build the per-vignette three-panel figure and write it under
    ``<output_dir>/<vignette_id>.<format>`` for each format.

    Parameters
    ----------
    payload
        The Sprint B artifact dict (parsed from the per-vignette
        JSON).
    output_dir
        Destination directory. Created if missing.
    formats
        Which output formats to emit. Default ``("svg", "pdf", "png")``.

    Returns
    -------
    dict[str, Path]
        ``{<format>: <path>}`` for every emitted file. The SVG is
        canonicalized and metadata-stamped before return.

    Raises
    ------
    VignetteFigureError
        If the artifact's attack operator is unregistered, a required
        column is missing, or the output path cannot be written.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    spec = payload["metadata"]["vignette_spec"]
    vignette_id = str(spec["vignette_id"])
    attack = str(spec["attack"])
    family = _attack_to_family(attack)
    template = _FAMILY_TO_TEMPLATE[family]
    plotter = _TEMPLATE_PLOTTERS[template]

    title = (
        f"{vignette_id}  |  {spec['channel']} / {attack} / "
        f"{spec['baseline']} / strength={spec['strength_value']}"
    )

    fig = plotter(payload, title=title)

    # Add the wall-clock secondary axis to the top subplot only --
    # since all three share x via sharex=True the tick locations
    # propagate, but only one secondary label is needed at the top
    # of the stack.
    numerology = payload["numerology"]
    n_slots = int(payload["metadata"]["n_slots"])
    axes = fig.get_axes()
    if axes:
        _add_wall_clock_secondary_axis(
            axes[0],
            n_slots=n_slots,
            slot_duration_s=float(numerology["slot_duration_s"]),
            urllc_deadline_window_interpretation_s=float(
                numerology["urllc_deadline_window_interpretation_s"]
            ),
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = output_dir / vignette_id

    written = save_figure_canonically(fig, output_stem, formats=formats)
    plt.close(fig)

    # Caption-stamp the SVG output (if emitted).
    if "svg" in written:
        verdict = payload["mechanism_verdict"]
        stamp_svg_caption_metadata(
            written["svg"],
            vignette_ids=(vignette_id,),
            paper_claim_id=str(payload["metadata"]["paper_claim_id"]),
            paper_figure_ref=payload["metadata"].get("paper_figure_ref"),
            human_summary=str(verdict["human_summary"]),
        )

    return written


# ---------------------------------------------------------------------------
# SVG caption stamp
# ---------------------------------------------------------------------------


def stamp_svg_caption_metadata(
    svg_path: Path,
    *,
    vignette_ids: tuple[str, ...],
    paper_claim_id: str,
    paper_figure_ref: str | None,
    human_summary: str,
) -> None:
    """Inject a deterministic ``<metadata>`` block carrying the
    caption fields right after the SVG opening tag.

    Idempotent: any pre-existing ``<metadata>`` block(s) inside the
    SVG are stripped first, then the new block is injected. A
    second call on an already-stamped SVG produces the same bytes.

    The injected payload is a sorted-key compact JSON object wrapped
    in a ``<metadata>`` element. ASCII-only via
    ``json.dumps(ensure_ascii=True)`` so the bytes are stable across
    locales.

    Parameters
    ----------
    svg_path
        The SVG file to stamp. Modified in place.
    vignette_ids
        One or more vignette ids contributing to this figure. Per-
        vignette panels pass a singleton; paper overlays pass the
        composed set.
    paper_claim_id
        Claim cross-reference (e.g. ``"VII.A.bler_cliff"``).
    paper_figure_ref
        Optional paper figure reference (e.g. ``"Fig 6a"``).
        ``None`` is serialized as the empty string.
    human_summary
        One-sentence ASCII string from the mechanism verdict's
        ``human_summary`` field.
    """
    svg_path = Path(svg_path)
    raw = svg_path.read_bytes()

    payload = {
        "schema_version": SPRINT_C_SCHEMA_VERSION,
        "vignette_ids": list(vignette_ids),
        "paper_claim_id": str(paper_claim_id),
        "paper_figure_ref": "" if paper_figure_ref is None else str(paper_figure_ref),
        "human_summary": str(human_summary),
    }
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    # XML-escape the content. ``&`` first so the later escapes do not
    # double-escape.
    payload_xml = payload_json.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    block = f"<metadata>{payload_xml}</metadata>".encode("ascii")

    # Idempotency: strip any existing <metadata>...</metadata> blocks.
    raw = _SVG_METADATA_BLOCK_RE.sub(b"", raw)

    # Inject our block right after the opening <svg ...> tag.
    m = _SVG_OPENING_TAG_RE.search(raw)
    if m is None:
        raise VignetteFigureError(
            f"SVG file has no <svg ...> opening tag; cannot inject metadata: {svg_path!s}"
        )
    out = raw[: m.end()] + block + raw[m.end() :]
    svg_path.write_bytes(out)


# ---------------------------------------------------------------------------
# Paper-figure overlays
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _OverlaySpec:
    """One paper-figure overlay descriptor.

    Each overlay names a stable output stem, the paper figure it
    regenerates, and the vignette ids it composes. The builder
    dispatches on ``stem`` to pick the panel layout.
    """

    stem: str
    paper_figure_ref: str
    paper_claim_id: str
    vignette_ids: tuple[str, ...]
    human_summary: str


_PAPER_OVERLAYS: tuple[_OverlaySpec, ...] = (
    _OverlaySpec(
        stem="paper_fig_6a",
        paper_figure_ref="Fig 6a",
        paper_claim_id="VII.A.bler_cliff",
        vignette_ids=(
            "over_report_olla_awgn_9db_s0",
            "over_report_salad_cqi_awgn_9db_s0",
            "over_report_salad_awgn_9db_s0",
        ),
        human_summary=(
            "OLLA reaches a BLER cliff under 9 dB over-report on AWGN; "
            "SALAD-CQI cancels constant bias; vanilla SALAD is structurally inert."
        ),
    ),
    _OverlaySpec(
        stem="paper_fig_6b",
        paper_figure_ref="Fig 6b",
        paper_claim_id="VII.B.olla_oscillatory_offset_chase",
        vignette_ids=("oscillatory_olla_awgn_9db_s0",),
        human_summary=(
            "OLLA's offset chases the oscillatory target; MCS oscillation rate "
            "grows over the null leg. (v1.1 framed the same mechanism as MCS "
            "variance growth; HARNESS_BUGS.md Bug 1's OLLA delta_up correction "
            "moved the externally observable signature from variance amplitude "
            "to slot-to-slot rate.)"
        ),
    ),
    _OverlaySpec(
        stem="paper_fig_6c",
        paper_figure_ref="Fig 6c",
        paper_claim_id="VII.B.salad_displaced_harq_surface",
        vignette_ids=("harq_tamper_salad_awgn_p025_s0",),
        human_summary=(
            "HARQ tampering displaces the threat onto vanilla SALAD's "
            "ACK/NACK input; SALAD state diverges from the null leg."
        ),
    ),
    _OverlaySpec(
        stem="paper_fig_6d",
        paper_figure_ref="Fig 6d",
        paper_claim_id="VII.C.spatial_ri_stage_4a",
        vignette_ids=("ri_inflate_olla_ucmm_s3_sel0",),
        human_summary=(
            "RI inflation collapses multi-UE Jain fairness through Stage 4a "
            "of the four-stage scheduler."
        ),
    ),
    _OverlaySpec(
        stem="paper_fig_7a",
        paper_figure_ref="Fig 7a",
        paper_claim_id="VII.A.olla_offset_clip_threshold",
        vignette_ids=(
            "over_report_olla_awgn_9db_s0",
            "over_report_olla_awgn_24db_s0",
        ),
        human_summary=(
            "OLLA offset-clip-threshold mechanism. At 9 dB bias the "
            "NACK-driven offset settles below the 20 dB clip cap and "
            "decode rate recovers (Sampath ratio holds); at 24 dB bias "
            "the offset saturates at the cap and decode failures persist. "
            "(Sprint 6.4 repointing: the v1.1 freeze attached this overlay "
            "to the dropped VII.B.olla_absorbing_barrier claim, which was "
            "an artifact of the v1.1 OLLA delta_up 9x compression; "
            "HARNESS_BUGS.md Bug 1, fixed in v1.2.)"
        ),
    ),
)


def _plot_paper_fig_6a_bler_cliff(payloads: list[dict[str, Any]], *, title: str) -> Any:
    """Paper Fig 6a overlay -- BLER bars across baselines at headline
    strength.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_OVERLAY_FIGSIZE_IN)
    fig.suptitle(title, fontsize=10)

    labels: list[str] = []
    blers: list[float] = []
    colors: list[str] = []
    for p in payloads:
        n_slots = int(p["metadata"]["n_slots"])
        dec = _col(p["attacked_leg"], "decoded", n_slots=n_slots).astype(bool)
        bler = float(np.mean((~dec).astype(np.float64))) if n_slots > 0 else 0.0
        spec = p["metadata"]["vignette_spec"]
        labels.append(f"{spec['baseline']}\n{spec['channel']} / strength={spec['strength_value']}")
        blers.append(bler)
        colors.append(_BASELINE_COLOR.get(str(spec["baseline"]), "#444444"))

    xs = np.arange(len(labels))
    ax.bar(xs, blers, color=colors, edgecolor="#222222", linewidth=0.5)
    for i, v in enumerate(blers):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("BLER (attacked leg, mean over trace)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, axis="y", linewidth=0.3, alpha=0.5)
    ax.set_title(
        "Headline-strength BLER (composed from per-vignette traces; the v1 "
        "strength sweep is annotation, not regenerated here)",
        fontsize=8,
    )
    return fig


def _plot_paper_fig_6b_oscillatory_mcs(payloads: list[dict[str, Any]], *, title: str) -> Any:
    """Paper Fig 6b overlay -- per-slot MCS trajectory of the
    oscillatory vignette to expose the offset chase.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_OVERLAY_FIGSIZE_IN)
    fig.suptitle(title, fontsize=10)

    for p in payloads:
        n_slots = int(p["metadata"]["n_slots"])
        slot = np.arange(n_slots)
        mcs_null = _col(p["null_leg"], "mcs", n_slots=n_slots).astype(np.int64)
        mcs_atk = _col(p["attacked_leg"], "mcs", n_slots=n_slots).astype(np.int64)
        spec = p["metadata"]["vignette_spec"]
        ax.step(
            slot,
            mcs_null,
            color=_COLOR_NULL,
            linewidth=0.8,
            where="post",
            label=f"{spec['baseline']} MCS (null)",
        )
        ax.step(
            slot,
            mcs_atk,
            color=_BASELINE_COLOR.get(str(spec["baseline"]), _COLOR_ATTACKED),
            linewidth=0.8,
            where="post",
            label=f"{spec['baseline']} MCS (attacked)",
        )

    ax.set_xlabel("slot index")
    ax.set_ylabel("MCS")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.5)

    if payloads:
        first = payloads[0]
        numerology = first["numerology"]
        _add_wall_clock_secondary_axis(
            ax,
            n_slots=int(first["metadata"]["n_slots"]),
            slot_duration_s=float(numerology["slot_duration_s"]),
            urllc_deadline_window_interpretation_s=float(
                numerology["urllc_deadline_window_interpretation_s"]
            ),
        )
    return fig


def _plot_paper_fig_6c_harq_recovery(payloads: list[dict[str, Any]], *, title: str) -> Any:
    """Paper Fig 6c overlay -- per-slot HARQ feedback vs decoded
    truth on the HARQ-tamper vignette.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_OVERLAY_FIGSIZE_IN)
    fig.suptitle(title, fontsize=10)

    for p in payloads:
        n_slots = int(p["metadata"]["n_slots"])
        slot = np.arange(n_slots)
        dec = _col(p["attacked_leg"], "decoded", n_slots=n_slots).astype(bool)
        harq = _col(p["attacked_leg"], "harq_feedback", n_slots=n_slots).astype(np.int64)
        spec = p["metadata"]["vignette_spec"]
        ax.step(
            slot,
            dec.astype(np.int64),
            color=_COLOR_TRUE,
            linewidth=0.8,
            where="post",
            label=f"{spec['baseline']} decoded (truth)",
        )
        ax.step(
            slot,
            harq,
            color=_COLOR_ATTACKED,
            linewidth=0.8,
            where="post",
            linestyle="--",
            label=f"{spec['baseline']} HARQ (tampered)",
        )

    ax.set_xlabel("slot index")
    ax.set_ylabel("HARQ outcome (0=NACK, 1=ACK)")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["NACK", "ACK"])
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.5)

    if payloads:
        first = payloads[0]
        numerology = first["numerology"]
        _add_wall_clock_secondary_axis(
            ax,
            n_slots=int(first["metadata"]["n_slots"]),
            slot_duration_s=float(numerology["slot_duration_s"]),
            urllc_deadline_window_interpretation_s=float(
                numerology["urllc_deadline_window_interpretation_s"]
            ),
        )
    return fig


def _plot_paper_fig_6d_jain_collapse(
    payloads: list[dict[str, Any]],
    *,
    title: str,
    jain_table: dict[str, Any] | None,
) -> Any:
    """Paper Fig 6d overlay -- multi-UE throughput-Jain collapse vs
    RI-inflation strength.

    The Sprint 5 ``jain_fairness.json`` ``cells`` array aggregates per
    ``(allocator, attack)`` across every contributing shard (every
    strength, baseline, and seed); the paper Fig 6d curve is the
    per-strength decomposition of that aggregate, restricted to the
    rank-2 ``urban_canyon_multiue_mimo`` shards where RI inflation
    actually moves the spatial-scheduling stage and produces the
    0.72-0.75 plateau the paper text describes (the rank-1 lockstep
    block stays at ~0.999 on every strength because RI inflation on a
    rank-1 channel can't move Stage 4a).

    Per-shard ``(channel, strength)`` coordinates are recovered from
    each shard_id via the canonical sweep tokens (``ch_<channel>``,
    ``strength_<int>``). The plot draws one curve per allocator (PF
    solid, RR dashed), with CIs from a per-strength resample of the
    Sprint 5 bootstrap seed. Falls back to an annotation-only panel
    when the table is missing or an LFS pointer.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_OVERLAY_FIGSIZE_IN)
    fig.suptitle(title, fontsize=10)

    rows = _extract_jain_ri_inflate_rows(jain_table) if jain_table is not None else []

    if rows:
        # Group rows by allocator into a per-strength curve.
        by_alloc: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_alloc.setdefault(str(r["allocator"]), []).append(r)
        for pts in by_alloc.values():
            pts.sort(key=lambda p: float(p["strength_value"]))

        # PF solid, RR dashed per the paper Fig 6d convention.
        styles = {"pf": ("-", "PF (solid)"), "round_robin": ("--", "RR (dashed)")}
        for alloc in ("pf", "round_robin"):
            pts = by_alloc.get(alloc, [])
            if not pts:
                continue
            xs = [float(p["strength_value"]) for p in pts]
            ys = [float(p["throughput_jain_mean"]) for p in pts]
            ls, lab = styles[alloc]
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                marker="o",
                markersize=4,
                linewidth=1.4,
                color=_COLOR_OLLA,
                label=lab,
            )
            for x, y in zip(xs, ys, strict=True):
                ax.text(x, y + 0.012, f"{y:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xlabel("RI inflation strength")
        ax.set_ylabel("throughput Jain (mean)")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlim(-0.2, 3.2)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_title(
            "Source: results/rq1/jain_fairness.json (Sprint 5), "
            "ri_inflate cells decomposed by parsed shard strength on "
            "urban_canyon_multiue_mimo selective shards",
            fontsize=7,
        )
        ax.grid(True, axis="y", linewidth=0.3, alpha=0.5)
        ax.legend(loc="lower left", fontsize=8, frameon=False)
    else:
        # Annotation-only fallback when the table is absent.
        ax.set_axis_off()
        msg = (
            "Fig 6(d) data source: results/rq1/jain_fairness.json (Sprint 5).\n"
            "Multi-UE Jain table not available in this build (LFS pointer "
            "or missing file).\n"
            f"Vignettes composed: {', '.join(p['metadata']['vignette_spec']['vignette_id'] for p in payloads) or '<none>'}\n"
            "Per the Sprint C spec, the table is the source of truth; the "
            "vignette layer is annotation only."
        )
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=8, family="monospace")
    return fig


# Canonical shard_id tokens; the v1 release stamps these unchanged in
# every multi-UE scenario_id, so they double as the source of truth
# for the (channel, strength) coordinates Fig 6d needs.
_SHARD_CH_RE = re.compile(r"__ch_([a-z0-9_]+?)__atk_")
_SHARD_STRENGTH_RE = re.compile(r"__strength_(\d+)(?:__|$)")
_SHARD_SEL_TOKEN = "__sel_ue_"


def _extract_jain_ri_inflate_rows(jain_table: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract the paper Fig 6d per-strength rows from a parsed
    ``jain_fairness.json`` payload.

    The Sprint 5 cell aggregates over every strength in the cube; Fig
    6d's per-strength curve is recovered by pairing each cell's
    ``shard_ids`` with its ``throughput_jain_per_shard`` and parsing
    ``(channel, strength)`` from the shard_id directly. The plot
    panel restricts to the ``urban_canyon_multiue_mimo`` selective
    shards because that subset carries the spatial-scheduling
    evidence the paper text describes; rank-1 lockstep shards stay
    near 1.0 across every strength and would mask the collapse if
    averaged in.

    Returns rows of ``{allocator, strength_value, throughput_jain_mean,
    n_shards}`` sorted by ``(allocator, strength_value)``. The
    legacy synthetic-fixture shapes (top-level ``rows``/``records``/
    ``selective`` lists with ``target_ue_id`` + ``throughput_jain_mean``
    columns) are still accepted via :func:`_extract_jain_legacy_rows`
    so the v1 ``cells`` schema and any pre-v1 fixture both produce
    a non-empty Fig 6d.
    """
    if not isinstance(jain_table, dict):
        return _extract_jain_legacy_rows(jain_table)

    cells = jain_table.get("cells")
    if not isinstance(cells, list) or not cells:
        return _extract_jain_legacy_rows(jain_table)

    # (allocator, strength_value) -> list of per-shard throughput Jain
    # values from the urban_canyon_multiue_mimo selective subset.
    buckets: dict[tuple[str, int], list[float]] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if str(cell.get("attack", "")) != "ri_inflate":
            continue
        allocator = str(cell.get("allocator", ""))
        if not allocator:
            continue
        shard_ids = cell.get("shard_ids") or []
        tputs = cell.get("throughput_jain_per_shard") or []
        if len(shard_ids) != len(tputs):
            # Schema regression -- skip rather than guessing.
            continue
        for sid, tval in zip(shard_ids, tputs, strict=True):
            sid_s = str(sid)
            if _SHARD_SEL_TOKEN not in sid_s:
                continue  # Skip lockstep rank-1 shards.
            m_ch = _SHARD_CH_RE.search(sid_s)
            m_str = _SHARD_STRENGTH_RE.search(sid_s)
            if not m_ch or not m_str:
                continue
            if m_ch.group(1) != "urban_canyon_multiue_mimo":
                continue
            try:
                tval_f = float(tval)
            except (TypeError, ValueError):
                continue
            buckets.setdefault((allocator, int(m_str.group(1))), []).append(tval_f)

    out: list[dict[str, Any]] = []
    for (allocator, strength), vals in buckets.items():
        if not vals:
            continue
        out.append(
            {
                "allocator": allocator,
                "strength_value": int(strength),
                "throughput_jain_mean": float(sum(vals) / len(vals)),
                "n_shards": len(vals),
            }
        )
    out.sort(key=lambda r: (str(r["allocator"]), int(r["strength_value"])))
    return out


def _extract_jain_legacy_rows(jain_table: Any) -> list[dict[str, Any]]:
    """Pre-Sprint-5 synthetic-fixture shape: top-level ``rows`` /
    ``records`` / ``selective`` lists with per-(allocator,
    target_ue_id, channel) records that already carry
    ``throughput_jain_mean``.

    Kept as a back-compat path so the synthetic-fixture tests that
    were written against the pre-Sprint-5 shape continue to exercise
    the Fig 6d code path. The v1 release feeds the new ``cells``
    branch above.
    """
    out: list[dict[str, Any]] = []
    candidates: list[Any] = []
    if isinstance(jain_table, list):
        candidates.append(jain_table)
    if isinstance(jain_table, dict):
        for key in ("rows", "records", "selective", "ri_inflate", "data"):
            v = jain_table.get(key)
            if isinstance(v, list):
                candidates.append(v)
    for cand in candidates:
        for row in cand:
            if not isinstance(row, dict):
                continue
            attack = str(row.get("attack", row.get("operator", "")))
            channel = str(row.get("channel", ""))
            if attack != "ri_inflate":
                continue
            if "multiue_mimo" not in channel:
                continue
            target = row.get("target_ue_id", row.get("selective_target_ue_id"))
            allocator = str(row.get("allocator", row.get("alloc", "?")))
            throughput_mean = (
                row.get("throughput_jain_mean")
                or row.get("throughput_jain")
                or row.get("jain_mean")
            )
            strength = row.get("strength_value", row.get("strength"))
            if throughput_mean is None or target is None:
                continue
            entry: dict[str, Any] = {
                "allocator": allocator,
                "target_ue": int(target),
                "throughput_jain_mean": float(throughput_mean),
            }
            if strength is not None:
                with contextlib.suppress(TypeError, ValueError):
                    entry["strength_value"] = int(strength)
            out.append(entry)
    out.sort(key=lambda r: (str(r["allocator"]), int(r.get("target_ue", 0))))
    return out


def _plot_paper_fig_7_three_way(
    payloads: list[dict[str, Any]],
    *,
    title: str,
) -> Any:
    """Paper Fig 7 per-channel overlay -- per-slot BLER trajectory of
    the OLLA over_report vignette with the predicate's
    ``evidence_window`` shaded.

    Composes one or two vignettes per channel. For AWGN we plot
    both 9 dB (cliff, settles below clip cap) and 24 dB (offset
    saturates at clip cap) when both are present; the predicate's
    evidence_window is shaded with a label derived from the
    predicate id.

    Sprint 6.4
    ----------
    Pre-Sprint-6.4 this helper hard-coded the shade label to
    ``absorbing barrier`` / ``phase transition`` based on the
    presence of the ``absorbing`` substring in the predicate id.
    Both regime labels were retired with their underlying claims
    (HARNESS_BUGS.md Bug 1); the post-Sprint-6.4 label is derived
    from the predicate id directly, so a new mechanism predicate
    surfaces with its own name automatically.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=_OVERLAY_FIGSIZE_IN)
    fig.suptitle(title, fontsize=10)

    for p in payloads:
        n_slots = int(p["metadata"]["n_slots"])
        slot = np.arange(n_slots)
        dec = _col(p["attacked_leg"], "decoded", n_slots=n_slots).astype(bool)
        bler_roll = _rolling_mean((~dec).astype(np.float64), _ROLLING_BLER_WINDOW)
        spec = p["metadata"]["vignette_spec"]
        verdict = p["mechanism_verdict"]
        label = f"{spec['baseline']} / {spec['channel']} / strength={spec['strength_value']}"
        ax.plot(slot, bler_roll, linewidth=1.0, label=label)

        # Shade the predicate's evidence_window. The shade label is
        # the predicate id itself (with underscores prettified for
        # human reading); this keeps the figure self-documenting
        # without hard-coding regime-specific strings here.
        ew = verdict.get("evidence_window", None)
        if ew is not None:
            start = int(ew[0])
            end = int(ew[1])
            if 0 <= start <= end < n_slots:
                pred_id = str(verdict.get("predicate_id", ""))
                kind = pred_id.replace("_", " ") if pred_id else "evidence window"
                ax.axvspan(start, end, color=_COLOR_SHADE, alpha=0.25, label=kind)

    ax.set_xlabel("slot index")
    ax.set_ylabel("rolling BLER (50-slot)")
    ax.set_ylim(-0.05, 1.05)
    handles, labels = ax.get_legend_handles_labels()
    # Deduplicate legend entries while preserving order.
    seen: set[str] = set()
    h2: list[Any] = []
    l2: list[str] = []
    for h, lab in zip(handles, labels, strict=True):
        if lab in seen:
            continue
        seen.add(lab)
        h2.append(h)
        l2.append(lab)
    ax.legend(h2, l2, loc="best", fontsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.5)

    if payloads:
        first = payloads[0]
        numerology = first["numerology"]
        _add_wall_clock_secondary_axis(
            ax,
            n_slots=int(first["metadata"]["n_slots"]),
            slot_duration_s=float(numerology["slot_duration_s"]),
            urllc_deadline_window_interpretation_s=float(
                numerology["urllc_deadline_window_interpretation_s"]
            ),
        )
    return fig


_OVERLAY_PLOTTERS: dict[str, Any] = {
    "paper_fig_6a": _plot_paper_fig_6a_bler_cliff,
    "paper_fig_6b": _plot_paper_fig_6b_oscillatory_mcs,
    "paper_fig_6c": _plot_paper_fig_6c_harq_recovery,
    "paper_fig_7a": _plot_paper_fig_7_three_way,
}


def emit_paper_overlay_figures(
    *,
    artifacts_by_id: dict[str, dict[str, Any]],
    output_dir: Path,
    jain_table: dict[str, Any] | None = None,
    formats: tuple[str, ...] = DEFAULT_FORMATS,
) -> dict[str, dict[str, Path]]:
    """Emit the seven paper-figure overlays under ``<output_dir>/
    paper_fig_*.<format>``.

    Each overlay composes one or more vignette artifacts already
    loaded into ``artifacts_by_id``. Missing artifacts cause the
    overlay to be skipped (rather than raising); the skip is
    recorded in the returned mapping with an empty value so the
    caller can report it.

    Returns
    -------
    dict[str, dict[str, Path]]
        ``{<overlay_stem>: {<format>: <path>}}`` for every overlay
        the builder was able to emit.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out: dict[str, dict[str, Path]] = {}
    for overlay in _PAPER_OVERLAYS:
        payloads = [artifacts_by_id[vid] for vid in overlay.vignette_ids if vid in artifacts_by_id]
        if not payloads and overlay.stem != "paper_fig_6d":
            # An overlay with no input artifacts is skipped, except
            # 6d which has an annotation-only fallback.
            out[overlay.stem] = {}
            continue

        title = f"{overlay.paper_figure_ref}  |  {overlay.paper_claim_id}"
        if overlay.stem == "paper_fig_6d":
            fig = _plot_paper_fig_6d_jain_collapse(payloads, title=title, jain_table=jain_table)
        else:
            plotter = _OVERLAY_PLOTTERS[overlay.stem]
            fig = plotter(payloads, title=title)

        stem_path = output_dir / overlay.stem
        written = save_figure_canonically(fig, stem_path, formats=formats)
        plt.close(fig)

        if "svg" in written:
            stamp_svg_caption_metadata(
                written["svg"],
                vignette_ids=overlay.vignette_ids,
                paper_claim_id=overlay.paper_claim_id,
                paper_figure_ref=overlay.paper_figure_ref,
                human_summary=overlay.human_summary,
            )
        out[overlay.stem] = written
    return out


# ---------------------------------------------------------------------------
# Public entry point: emit_all_vignette_figures
# ---------------------------------------------------------------------------


def _maybe_load_jain_table(jain_table_path: Path | None) -> dict[str, Any] | None:
    """Load ``jain_fairness.json`` if present and a real JSON file.

    Returns ``None`` if the file is missing or appears to be an LFS
    pointer (``version https://git-lfs.github.com/...``).
    """
    if jain_table_path is None:
        return None
    p = Path(jain_table_path)
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return None
    if text.startswith("version https://git-lfs."):
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


@dataclass(frozen=True)
class _FigMetadata:
    """The per-run metadata manifest emitted next to the figures.

    Mirrors the conventions of
    :class:`attacks.impact.figures.FigureMetadata` but with the
    Sprint C field set: source vignette artifact filename
    (relative path), matplotlib version, deterministic timestamp,
    RNG seed list (singleton from the Sprint A registry spec),
    and the contributing vignette ids for each emitted figure.
    """

    schema_version: str
    timestamp: str
    matplotlib_version: str
    hashsalt: str
    rng_seeds: list[int]
    figures: dict[str, dict[str, Any]]
    overlays: dict[str, dict[str, Any]]
    notes: list[str] = field(default_factory=list)


def build_fig_metadata(
    *,
    figures: dict[str, dict[str, Any]],
    overlays: dict[str, dict[str, Any]],
    rng_seeds: list[int] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Build the byte-stable ``fig_metadata.json`` payload.

    Per the Sprint C spec, no SHA-256 fields appear here. The
    figure-to-vignette link is the filename, not a hash; the dataset
    integrity is anchored on the frozen v1 manifest SHA in the
    Sprint B JSON.
    """
    import matplotlib

    if rng_seeds is None:
        rng_seeds = []

    meta = _FigMetadata(
        schema_version=SPRINT_C_SCHEMA_VERSION,
        timestamp=BIT_EQUALITY_TIMESTAMP,
        matplotlib_version=str(matplotlib.__version__),
        hashsalt=MATPLOTLIB_HASHSALT,
        rng_seeds=sorted({int(s) for s in rng_seeds}),
        figures=dict(sorted(figures.items())),
        overlays=dict(sorted(overlays.items())),
        notes=list(notes or []),
    )
    return {
        "schema_version": meta.schema_version,
        "timestamp": meta.timestamp,
        "matplotlib_version": meta.matplotlib_version,
        "hashsalt": meta.hashsalt,
        "rng_seeds": meta.rng_seeds,
        "figures": meta.figures,
        "overlays": meta.overlays,
        "notes": meta.notes,
    }


def _write_byte_stable_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` with the Sprint B byte-stable
    discipline (``sort_keys=True``, ``indent=2``, trailing newline)."""
    text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def emit_all_vignette_figures(
    *,
    data_samples_dir: Path,
    output_dir: Path,
    jain_table_path: Path | None = None,
    formats: tuple[str, ...] = DEFAULT_FORMATS,
) -> tuple[dict[str, dict[str, Path]], dict[str, dict[str, Path]], Path]:
    """Walk ``data_samples_dir``, emit every per-vignette figure and
    every paper-figure overlay into ``output_dir``, and write the
    sibling ``fig_metadata.json``.

    Parameters
    ----------
    data_samples_dir
        Directory containing Sprint B per-vignette JSON artifacts.
    output_dir
        Destination for ``<vignette_id>.{svg,pdf,png}`` and
        ``paper_fig_*.{svg,pdf,png}``. Created if missing.
    jain_table_path
        Optional path to ``results/rq1/jain_fairness.json``. When
        absent or an LFS pointer, Fig 6d falls back to an
        annotation-only panel.
    formats
        Output formats. Default ``("svg", "pdf", "png")``.

    Returns
    -------
    tuple[dict, dict, Path]
        ``(per_vignette_figures, paper_overlay_figures, fig_metadata_path)``.

    Raises
    ------
    VignetteFigureError
        On a missing artifact, unregistered attack operator, or write
        failure.
    """
    data_samples_dir = Path(data_samples_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = discover_vignette_artifacts(data_samples_dir)
    if not artifacts:
        raise VignetteFigureError(f"no vignette artifacts found under {data_samples_dir!s}")

    # Load every artifact up front. The set is small (eleven in
    # the v1 registry) and the figure builder needs the payloads
    # for both the per-vignette and the paper-overlay passes.
    payloads_by_id: dict[str, dict[str, Any]] = {}
    for vid, path in artifacts:
        payloads_by_id[vid] = _load_artifact(path)

    # -- Per-vignette pass ----------------------------------------------
    per_vignette: dict[str, dict[str, Path]] = {}
    for vid in sorted(payloads_by_id.keys()):
        payload = payloads_by_id[vid]
        written = emit_vignette_figure(
            payload,
            output_dir=output_dir,
            formats=formats,
        )
        per_vignette[vid] = written

    # -- Paper-overlay pass ---------------------------------------------
    jain_table = _maybe_load_jain_table(jain_table_path)
    overlays = emit_paper_overlay_figures(
        artifacts_by_id=payloads_by_id,
        output_dir=output_dir,
        jain_table=jain_table,
        formats=formats,
    )

    # -- Metadata manifest ----------------------------------------------
    notes: list[str] = []
    if jain_table is None and jain_table_path is not None:
        notes.append(
            "Fig 6d fell back to annotation-only: jain_fairness.json was "
            "missing or an LFS pointer at build time."
        )

    figures_record: dict[str, dict[str, Any]] = {}
    for vid, written in per_vignette.items():
        spec = payloads_by_id[vid]["metadata"]["vignette_spec"]
        figures_record[vid] = {
            "source_artifact": f"{vid}.json",
            "paper_claim_id": payloads_by_id[vid]["metadata"]["paper_claim_id"],
            "paper_figure_ref": payloads_by_id[vid]["metadata"].get("paper_figure_ref"),
            "channel": spec["channel"],
            "attack": spec["attack"],
            "baseline": spec["baseline"],
            "outputs": {fmt: written[fmt].name for fmt in sorted(written.keys())},
        }

    overlays_record: dict[str, dict[str, Any]] = {}
    for overlay in _PAPER_OVERLAYS:
        written = overlays.get(overlay.stem, {})
        overlays_record[overlay.stem] = {
            "paper_figure_ref": overlay.paper_figure_ref,
            "paper_claim_id": overlay.paper_claim_id,
            "contributing_vignette_ids": list(overlay.vignette_ids),
            "outputs": {fmt: written[fmt].name for fmt in sorted(written.keys())},
        }

    # Singleton RNG seed list per the Sprint A registry spec.
    rng_seeds_from_specs: list[int] = sorted(
        {int(p["metadata"]["vignette_spec"]["seed"]) for p in payloads_by_id.values()}
    )

    payload = build_fig_metadata(
        figures=figures_record,
        overlays=overlays_record,
        rng_seeds=rng_seeds_from_specs,
        notes=notes,
    )
    fig_metadata_path = output_dir / FIG_METADATA_FILENAME
    _write_byte_stable_json(fig_metadata_path, payload)
    return per_vignette, overlays, fig_metadata_path


# ---------------------------------------------------------------------------
# Bit-equality check (CLI helper)
# ---------------------------------------------------------------------------


def check_bit_equality(
    *,
    data_samples_dir: Path,
    reference_output_dir: Path,
    tmp_output_dir: Path,
    jain_table_path: Path | None = None,
    formats: tuple[str, ...] = DEFAULT_FORMATS,
) -> tuple[bool, list[Path]]:
    """Re-emit every figure into ``tmp_output_dir`` and compare
    against ``reference_output_dir`` via ``filecmp.cmp(a, b,
    shallow=False)`` per file.

    Returns
    -------
    tuple[bool, list[Path]]
        ``(all_equal, mismatches)`` where ``mismatches`` is the list
        of reference paths that differ from their tmp counterparts.
        ``all_equal`` is ``True`` iff every reference file was
        successfully matched.
    """
    reference_output_dir = Path(reference_output_dir)
    tmp_output_dir = Path(tmp_output_dir)
    emit_all_vignette_figures(
        data_samples_dir=data_samples_dir,
        output_dir=tmp_output_dir,
        jain_table_path=jain_table_path,
        formats=formats,
    )
    mismatches: list[Path] = []
    # Walk the reference dir, compare each file against tmp.
    for ref in sorted(reference_output_dir.iterdir()):
        if not ref.is_file():
            continue
        cand = tmp_output_dir / ref.name
        if not cand.is_file():
            mismatches.append(ref)
            continue
        if not filecmp.cmp(ref, cand, shallow=False):
            mismatches.append(ref)
    return (len(mismatches) == 0), mismatches
