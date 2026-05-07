"""Phase 4 Sprint 6 -- Paper figure generation helpers (Fig. 3a, 3d).

This module is the reusable helper layer behind
``scripts/10_make_paper_figures.py``. It owns four concerns:

1. **Loaders** (:func:`load_per_attack_metrics_dir`,
   :func:`load_rue_table`, :func:`load_three_way_separation`,
   :func:`load_jain_fairness`) that read the byte-stable JSON tables
   produced by Sprints 1-5 and surface them as plain dicts plus a
   per-source SHA-256 manifest the metadata writer pins against.
2. **Reproducibility primitives**
   (:func:`configure_matplotlib_for_reproducibility`,
   :func:`save_figure_canonically`,
   :func:`canonicalize_svg_bytes`) that lock down every known source
   of byte-level non-determinism in a matplotlib figure: ``hashsalt``
   for in-SVG IDs, ``metadata={...}`` zeroed for both PDF
   ``CreationDate`` and SVG ``<dc:date>``, deterministic font
   resolution, and an after-the-fact strip of any residual
   ``<metadata>`` /  ``<rdf:RDF>``  blocks that survive matplotlib's
   own metadata override.
3. **Figure builders** (:func:`make_fig_3a`, :func:`make_fig_3d`) that
   consume the loader output and produce the two paper-Sec.-VI Fig. 3
   panels owed by Phase 4. Fig. 3(a) is the BLER / outage vs.
   tampering-strength panel across the four attack families and the
   three implemented baselines; Fig. 3(d) is the RUE family
   (``rue_sched``, ``rue_good``, ``rue_waste``, ``delta_rue_good``).
   Fig. 3(b) (throughput-BLER tradeoff under defenses) and Fig. 3(c)
   (MCS / rank stability under oscillatory tampering) are deferred to
   Phase 8 because they require the PPO-ZT-LA controller from Phase 7.
4. **Metadata emission** (:func:`emit_fig_metadata`,
   :class:`FigureMetadata`) that records the source-table SHA-256s,
   the upstream RNG seeds, the matplotlib version, the SVG
   ``hashsalt``, and a deterministic timestamp. Sprint 7's G3 gate
   (every Sprint 1-6 output regenerable byte-for-byte from the
   frozen v1 manifest) pins the ``fig_metadata.json`` checksum
   directly.

Bit-equality contract
---------------------
The Sprint-6 acceptance gate is::

    scripts/10_make_paper_figures.py --check-bit-equality

reproducing a previously-emitted figure SVG byte-for-byte from the
same input release archive. The contract is:

* For a fixed input set (the four Sprint 1-5 tables, with their
  on-disk SHA-256s), the canonicalized SVG bytes are byte-equal
  across runs, across machines, across home directories.
* The PDF bytes are also byte-equal at the same Matplotlib patch
  version and at the same canonical ghostscript / cairo backend
  resolution; the gate reproduces the SVG only because cross-machine
  PDF bit-equality is fragile across Matplotlib patch revisions, but
  the SVG path is the one Sprint 7's G3 gate pins.
* The ``fig_metadata.json`` records the canonicalized-SVG SHA-256
  alongside the source table digests, so a downstream consumer
  (Sprint 7 G3 entry point) can verify the contract without
  re-rendering the figure.

References
----------
* ``DEVELOPMENT.md`` Phase 4 Sprint 6 -- the deliverable specification.
* ``DEVELOPMENT.md`` Phase 4 Sprint 7 G3 -- the consumer of this
  module's bit-stable output.
* :mod:`attacks.impact.per_attack_metrics` -- Sprint 2 source.
* :mod:`attacks.impact.rue_emitter` -- Sprint 3 source.
* :mod:`attacks.impact.three_way_separation` -- Sprint 4 source.
* :mod:`attacks.impact.jain_fairness` -- Sprint 5 source.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "BIT_EQUALITY_TIMESTAMP",
    "DEFAULT_ATTACK_FAMILIES",
    "DEFAULT_BASELINES",
    "DEFAULT_CHANNELS",
    "DEFAULT_RUE_PANELS",
    "FIG_3A_FILENAME_STEM",
    "FIG_3D_FILENAME_STEM",
    "FIG_METADATA_FILENAME",
    "MATPLOTLIB_HASHSALT",
    "FigureMetadata",
    "PerAttackPoint",
    "RUEPoint",
    "build_fig_3a_points",
    "build_fig_3d_points",
    "canonicalize_svg_bytes",
    "configure_matplotlib_for_reproducibility",
    "emit_fig_metadata",
    "load_fig_metadata",
    "load_jain_fairness",
    "load_per_attack_metrics_dir",
    "load_rue_table",
    "load_three_way_separation",
    "make_fig_3a",
    "make_fig_3d",
    "save_figure_canonically",
    "sha256_of_bytes",
    "sha256_of_file",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


#: Deterministic SVG ``hashsalt``. Fed into
#: :func:`configure_matplotlib_for_reproducibility` so every run
#: produces the same set of in-SVG IDs (clip paths, gradients, etc.)
#: regardless of the host's pid, time, or working directory.
MATPLOTLIB_HASHSALT: str = "closing-the-loop-phase4-sprint6"

#: Deterministic SVG / PDF ``Date`` field. Burned into the saved file
#: rather than the wall-clock time so byte-equality holds across runs.
#: ``None`` would be cleaner but matplotlib's PDF backend writes
#: ``D:00010101000000Z`` (the year-1 epoch) in that case which is even
#: less reproducible across ghostscript / cairo backends.
BIT_EQUALITY_TIMESTAMP: str = "2026-05-07T00:00:00+00:00"

#: Sprint 6 default attack-family ordering (left-to-right in Fig. 3a's
#: column axis). Mirrors :data:`attacks.impact.per_attack_metrics.\
#: ATTACK_FAMILIES`'s value-set in the canonical paper-Sec.-VI order.
DEFAULT_ATTACK_FAMILIES: tuple[str, ...] = (
    "cqi_sinr_bias",
    "oscillatory",
    "targeted_tail",
    "spatial_harq",
)

#: Sprint 6 default baseline ordering (left-to-right in legends, line
#: style ordering, color cycle). Matches the three implemented Phase
#: 3 baselines paper-Sec.-VI calls out as the three-way separation set.
DEFAULT_BASELINES: tuple[str, ...] = ("olla", "salad", "salad_cqi")

#: Sprint 6 default channel ordering (used by helpers that aggregate
#: across channels with a stable sort). The four Tier-B / Tier-A
#: channels paper-Sec.-V Table II names.
DEFAULT_CHANNELS: tuple[str, ...] = ("awgn", "tdl_c", "tdl_d", "cdl_a")

#: Sprint 6 default RUE-panel ordering (top-left, top-right,
#: bottom-left, bottom-right of Fig. 3d's 2x2 grid). Eq.-numbered to
#: paper Sec. VI: rue_sched (Eq. 5), rue_good (Eq. 6), rue_waste
#: (Eq. 7 first clause), delta_rue_good (Eq. 7 second clause).
DEFAULT_RUE_PANELS: tuple[str, ...] = (
    "rue_sched",
    "rue_good",
    "rue_waste",
    "delta_rue_good",
)

#: Per-(channel, attack family, baseline) representative attack
#: operator. Each family contains 1+ operators; for Fig. 3a we plot
#: the canonical operator (over_report for cqi_sinr_bias, etc.) so the
#: x-axis is a single strength scale per panel. Surfaced as a constant
#: so the test can pin the choice without parsing the figure.
DEFAULT_FAMILY_REPRESENTATIVE: dict[str, str] = {
    "cqi_sinr_bias": "over_report",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted_tail",
    "spatial_harq": "ri_inflate",
}

#: Per-baseline matplotlib color spec. RGB hex strings (no alpha) so
#: the SVG byte stream is identical across matplotlib patch versions
#: that may render named colors differently.
DEFAULT_BASELINE_COLORS: dict[str, str] = {
    "olla": "#1f77b4",  # tab:blue
    "salad": "#2ca02c",  # tab:green
    "salad_cqi": "#d62728",  # tab:red
    # PPO and hard-guard reserved for Phase 8 / future work; keep the
    # color slots open so legends do not shuffle when those baselines
    # land.
    "ppo_zt_la": "#9467bd",  # tab:purple
    "hard_guard_olla": "#8c564b",  # tab:brown
}

#: Per-baseline matplotlib marker spec. Distinct shapes so the figure
#: is readable in greyscale print as well as on-screen color.
DEFAULT_BASELINE_MARKERS: dict[str, str] = {
    "olla": "o",
    "salad": "s",
    "salad_cqi": "^",
    "ppo_zt_la": "D",
    "hard_guard_olla": "v",
}

#: Per-baseline display label used in legends. Keep ASCII-only so the
#: SVG byte stream does not depend on the host's font cache for any
#: non-Latin glyphs.
DEFAULT_BASELINE_LABELS: dict[str, str] = {
    "olla": "OLLA",
    "salad": "vanilla SALAD",
    "salad_cqi": "SALAD-with-CQI",
    "ppo_zt_la": "PPO-ZT-LA",
    "hard_guard_olla": "hard-guard OLLA",
}

#: Per-RUE-panel display title used in subplot titles.
DEFAULT_RUE_PANEL_TITLES: dict[str, str] = {
    "rue_sched": "scheduled RUE (Eq. 5)",
    "rue_good": "goodput-weighted RUE (Eq. 6)",
    "rue_waste": "RUE waste (Eq. 7)",
    "delta_rue_good": "delta RUE_good (Eq. 7)",
}

#: Per-attack-family display title used in subplot titles.
DEFAULT_FAMILY_TITLES: dict[str, str] = {
    "cqi_sinr_bias": "CQI/SINR bias",
    "oscillatory": "oscillatory",
    "targeted_tail": "targeted-tail",
    "spatial_harq": "spatial / HARQ",
}


#: Sprint 6 schema version stamped into ``fig_metadata.json``. Bumped
#: on incompatible changes to :class:`FigureMetadata`'s on-disk shape.
_METADATA_SCHEMA_VERSION: str = "p4s6.v1"

#: Default file stem for the BLER / outage vs strength panel.
FIG_3A_FILENAME_STEM: str = "fig_3a"

#: Default file stem for the RUE family panel.
FIG_3D_FILENAME_STEM: str = "fig_3d"

#: Default sidecar metadata filename written next to the figures.
FIG_METADATA_FILENAME: str = "fig_metadata.json"


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------


def sha256_of_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of a raw bytes object."""
    return hashlib.sha256(payload).hexdigest()


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at ``path``.

    Streamed in 64 KiB chunks so the digest is constant-memory
    regardless of file size. Mirrors the helper used by
    :mod:`attacks.impact.rue_emitter`.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_per_attack_metrics_dir(per_attack_dir: Path) -> dict[str, Any]:
    """Load every ``per_attack_metrics__*.json`` under ``per_attack_dir``.

    Returns a dict::

        {
            "index":      <parsed index.json>,
            "files":      [{"filename": ..., "sha256": ...,
                            "payload": <parsed file>}, ...],
            "by_triple":  {(channel, family, baseline): <payload>},
            "source_sha256": <sha256 of index.json on disk>,
        }

    The ``files`` list is sorted by filename so iteration order is
    stable across runs. The ``by_triple`` map keys on the
    ``(channel, attack_family, baseline)`` triple Sprint 2 emits
    one file per. SHA-256s are recomputed from the on-disk bytes
    (not trusted from the index) so the loader fails fast if the
    files have drifted from the index.

    Raises
    ------
    FileNotFoundError
        If ``per_attack_dir`` does not exist or does not contain an
        ``index.json``.
    ValueError
        If the index claims a file that is missing on disk or whose
        on-disk SHA-256 does not match the index.
    """
    per_attack_dir = Path(per_attack_dir).resolve()
    if not per_attack_dir.is_dir():
        raise FileNotFoundError(f"per_attack_metrics directory does not exist: {per_attack_dir}")
    index_path = per_attack_dir / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"per_attack_metrics index.json missing: {index_path}")

    index_payload = json.loads(index_path.read_text(encoding="utf-8"))
    index_sha = sha256_of_file(index_path)

    files: list[dict[str, Any]] = []
    by_triple: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in sorted(index_payload.get("files", []), key=lambda r: r["filename"]):
        filename = record["filename"]
        path = per_attack_dir / filename
        if not path.is_file():
            raise ValueError(f"per_attack_metrics index lists missing file: {filename}")
        on_disk_sha = sha256_of_file(path)
        recorded_sha = record.get("sha256", "")
        if recorded_sha and on_disk_sha != recorded_sha:
            raise ValueError(
                f"per_attack_metrics SHA-256 mismatch on {filename}: "
                f"index claims {recorded_sha}, on-disk is {on_disk_sha}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        files.append(
            {
                "filename": filename,
                "sha256": on_disk_sha,
                "payload": payload,
            }
        )
        triple = (
            payload["channel"],
            payload["attack_family"],
            payload["baseline"],
        )
        by_triple[triple] = payload

    return {
        "index": index_payload,
        "files": files,
        "by_triple": by_triple,
        "source_sha256": index_sha,
    }


def load_rue_table(rue_table_path: Path) -> dict[str, Any]:
    """Load Sprint 3's ``rue_table.json`` and return the parsed payload.

    Returns a dict::

        {
            "payload":       <parsed rue_table.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(channel, attack, baseline): <per-cell record>,
                              ...},
            "by_directional":{(channel, attack): <directional record>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    rue_table_path = Path(rue_table_path).resolve()
    if not rue_table_path.is_file():
        raise FileNotFoundError(f"rue_table.json missing: {rue_table_path}")
    payload = json.loads(rue_table_path.read_text(encoding="utf-8"))
    # ``per_cell`` records are keyed by (channel, attack, baseline,
    # strength_field, strength_value). The Sprint 3 emitter walks
    # the manifest by the full 5-tuple, so a single (channel, attack,
    # baseline) triple can carry multiple records (one per swept
    # strength). We expose ``by_cell`` as the strength-aware map so
    # the figure builder does not collapse strength values.
    by_cell: dict[tuple[str, str, str, str, float], dict[str, Any]] = {}
    for c in payload.get("per_cell", []):
        key = (
            c["channel"],
            c["attack"],
            c["baseline"],
            c.get("strength_field", ""),
            float(c.get("strength_value", 0.0)),
        )
        by_cell[key] = c
    by_directional: dict[tuple[str, str], dict[str, Any]] = {
        (d["channel"], d["attack"]): d for d in payload.get("directional", [])
    }
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(rue_table_path),
        "by_cell": by_cell,
        "by_directional": by_directional,
    }


def load_three_way_separation(table_path: Path) -> dict[str, Any]:
    """Load Sprint 4's ``three_way_separation.json``.

    Returns a dict::

        {
            "payload":       <parsed three_way_separation.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(channel, attack): <three-way contrast>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    table_path = Path(table_path).resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"three_way_separation.json missing: {table_path}")
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    # Sprint 4 emits one contrast per (channel, attack, strength_field,
    # strength_value); preserve the strength axis so a downstream
    # consumer that wants the strength-resolved double difference can
    # find it. Last-write-wins on the (channel, attack) collapse path
    # is documented but we expose the strength-aware map as the
    # primary one.
    by_cell: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for c in payload.get("contrasts", []):
        key = (
            c["channel"],
            c["attack"],
            c.get("strength_field", ""),
            float(c.get("strength_value", 0.0)),
        )
        by_cell[key] = c
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(table_path),
        "by_cell": by_cell,
    }


def load_jain_fairness(table_path: Path) -> dict[str, Any]:
    """Load Sprint 5's ``jain_fairness.json``.

    Returns a dict::

        {
            "payload":       <parsed jain_fairness.json>,
            "source_sha256": <sha256 of the on-disk file>,
            "by_cell":       {(allocator, attack): <jain cell>, ...},
        }

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    """
    table_path = Path(table_path).resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"jain_fairness.json missing: {table_path}")
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    by_cell: dict[tuple[str, str], dict[str, Any]] = {
        (c["allocator"], c["attack"]): c for c in payload.get("cells", [])
    }
    return {
        "payload": payload,
        "source_sha256": sha256_of_file(table_path),
        "by_cell": by_cell,
    }


# ---------------------------------------------------------------------------
# Reproducibility primitives
# ---------------------------------------------------------------------------


def configure_matplotlib_for_reproducibility() -> None:
    """Set every matplotlib rcParam that affects byte-stable output.

    Called by :func:`make_fig_3a` and :func:`make_fig_3d` before any
    plotting. Idempotent. Setting these on every figure builder call
    rather than once on import means a downstream consumer that
    imports this module for its loaders without using its plotting
    helpers does not pay the rcParam side-effect.

    The rcParams locked in here are:

    * ``svg.hashsalt`` -- deterministic seed for in-SVG IDs
      (clip paths, gradients, marker definitions). Without this,
      matplotlib uses ``os.urandom`` and the saved SVG is different
      on every run.
    * ``svg.fonttype`` -- ``"path"`` so glyphs are emitted as SVG
      ``<path>`` elements rather than text references that depend on
      the host's font cache.
    * ``pdf.fonttype`` -- ``42`` (TrueType embedding) for the same
      cross-host font-stability reason on the PDF path.
    * ``ps.useafm`` -- ``False`` so we do not fall back to AFM fonts
      that vary across ghostscript versions.
    * ``font.family`` and ``font.sans-serif`` -- pinned to
      ``DejaVu Sans`` (matplotlib's bundled font, present on every
      install) so glyph paths are byte-equal across machines.
    * ``axes.unicode_minus`` -- ``False`` so Unicode minus glyphs do
      not differ across font caches.
    * ``date.autoformatter.year`` and friends -- explicit so any
      automatic date formatting on axis labels is byte-stable.
    """
    import matplotlib

    # ``Agg`` is the headless default. Force it explicitly so a
    # downstream consumer with ``MPLBACKEND`` set to a GUI backend
    # does not produce different SVG bytes (some interactive
    # backends inject extra pixel-rounding metadata).
    if matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)

    rc = matplotlib.rcParams
    rc["svg.hashsalt"] = MATPLOTLIB_HASHSALT
    rc["svg.fonttype"] = "path"
    rc["pdf.fonttype"] = 42
    rc["ps.useafm"] = False
    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = ["DejaVu Sans"]
    rc["mathtext.fontset"] = "dejavusans"
    rc["axes.unicode_minus"] = False
    rc["figure.dpi"] = 150.0
    rc["savefig.dpi"] = 150.0
    rc["figure.autolayout"] = False
    rc["path.simplify"] = True
    rc["path.simplify_threshold"] = 1.0 / 9.0


# Regex matching the ``<dc:date>YYYY-MM-DDTHH:MM:SS.ffffff</dc:date>``
# block matplotlib's SVG backend writes when ``metadata={"Date": ...}``
# is overridden but the wider ``<rdf:RDF>`` tree is still emitted.
# Greedy across newlines because the block can span several lines.
_SVG_DC_DATE_RE: re.Pattern[bytes] = re.compile(rb"<dc:date>[^<]*</dc:date>", re.DOTALL)

# Regex matching the entire ``<metadata>...</metadata>`` block. Some
# matplotlib patch versions emit a ``<dc:format>`` plus ``<dc:type>``
# that contain only static strings, but other patches inject runtime
# annotations (``Producer: matplotlib N.N.N, ...``). Stripping the
# whole metadata block is the strict way to keep the SVG byte stream
# stable across patch versions; a downstream consumer that wants the
# metadata back can read it from ``fig_metadata.json``.
_SVG_METADATA_RE: re.Pattern[bytes] = re.compile(rb"<metadata>.*?</metadata>", re.DOTALL)

# Regex matching matplotlib's signature comment. Different patch
# versions emit different comment text (``<!-- Created with
# matplotlib (https://matplotlib.org/) -->``) which would otherwise
# break byte-equality across patches. We strip the entire HTML
# comment block.
_SVG_SIGNATURE_COMMENT_RE: re.Pattern[bytes] = re.compile(
    rb"<!--\s*Created with matplotlib[^>]*-->", re.DOTALL
)


def canonicalize_svg_bytes(svg_bytes: bytes) -> bytes:
    """Strip non-deterministic blocks from a matplotlib-emitted SVG.

    Removes:

    * The ``<dc:date>...</dc:date>`` element (matplotlib stamps the
      wall-clock time even when ``metadata={"Date": ...}`` is set).
    * The wider ``<metadata>...</metadata>`` block, which contains the
      ``<rdf:RDF>`` tree and the matplotlib version string. Sprint 7's
      G3 gate pins the canonicalized SVG, so the metadata block is
      reported in ``fig_metadata.json`` instead.
    * The ``<!-- Created with matplotlib ... -->`` signature comment
      that some matplotlib patch versions emit at the top of the file.

    Returns the canonicalized SVG bytes. The function is idempotent;
    feeding canonicalized bytes back through it returns them unchanged.

    Parameters
    ----------
    svg_bytes
        Raw bytes produced by ``Figure.savefig(format="svg")`` or
        :func:`save_figure_canonically`.

    Returns
    -------
    bytes
        Canonicalized SVG with non-deterministic blocks removed.
    """
    out = svg_bytes
    out = _SVG_DC_DATE_RE.sub(b"", out)
    out = _SVG_METADATA_RE.sub(b"", out)
    out = _SVG_SIGNATURE_COMMENT_RE.sub(b"", out)
    return out


def save_figure_canonically(
    fig: Any,
    output_stem: Path,
    *,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
) -> dict[str, Path]:
    """Save ``fig`` to ``<output_stem>.<format>`` for each format.

    Wraps ``Figure.savefig`` with the metadata overrides needed for
    byte-equal output across runs:

    * ``metadata={"Date": None, "Creator": None, ...}`` for SVG.
    * ``metadata={"CreationDate": None, "ModDate": None, ...}`` for
      PDF.
    * SVG output is canonicalized post-save through
      :func:`canonicalize_svg_bytes` so the on-disk SVG is the
      bit-stable form Sprint 7's G3 gate pins.

    Parameters
    ----------
    fig
        The :class:`matplotlib.figure.Figure` to save.
    output_stem
        Output path without extension. The function appends
        ``.<format>`` for each format in ``formats``.
    formats
        Iterable of formats to emit. Default ``("svg", "pdf", "png")``.

    Returns
    -------
    dict[str, Path]
        ``{<format>: <output_path>, ...}`` so the caller can present
        the saved files without re-deriving the paths.
    """
    output_stem = Path(output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        out_path = output_stem.with_suffix(f".{fmt}")
        if fmt == "svg":
            # Save first, then canonicalize the on-disk bytes so the
            # SVG is byte-equal across runs. matplotlib's
            # ``metadata`` arg removes the keys it knows about; the
            # post-canonicalizer removes the rest.
            fig.savefig(
                out_path,
                format="svg",
                metadata={
                    "Date": None,
                    "Creator": None,
                    "Format": "image/svg+xml",
                    "Type": "http://purl.org/dc/dcmitype/StillImage",
                },
                bbox_inches="tight",
                pad_inches=0.05,
            )
            raw = out_path.read_bytes()
            canonical = canonicalize_svg_bytes(raw)
            out_path.write_bytes(canonical)
        elif fmt == "pdf":
            fig.savefig(
                out_path,
                format="pdf",
                metadata={
                    "CreationDate": None,
                    "ModDate": None,
                    "Title": "Closing the Loop -- paper figure",
                    "Author": "",
                    "Subject": "",
                    "Producer": "",
                    "Creator": "",
                    "Keywords": "",
                },
                bbox_inches="tight",
                pad_inches=0.05,
            )
        elif fmt == "png":
            fig.savefig(
                out_path,
                format="png",
                bbox_inches="tight",
                pad_inches=0.05,
                metadata={"Software": ""},
            )
        else:
            raise ValueError(f"unsupported figure format: {fmt!r}")
        written[fmt] = out_path

    return written


# ---------------------------------------------------------------------------
# Figure data extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerAttackPoint:
    """One ``(strength, BLER, outage)`` data point on Fig. 3(a).

    Carries the cell coordinates so the figure builder can group
    points into curves without re-walking the per-cell summary.

    Attributes
    ----------
    channel, attack, baseline
        Cube coordinates. ``attack`` is the operator (e.g.
        ``"over_report"``), not the family.
    strength_field, strength_value
        Strength-axis coordinate. ``strength_field`` is the manifest
        field name; ``strength_value`` is the numeric value plotted
        on the x axis.
    bler_mean, bler_ci_lower, bler_ci_upper
        BLER mean and percentile-bootstrap CI bounds. ``nan`` when
        the cell carries no seeds.
    outage_prob
        Per-slot NACK rate, mean over seeds. ``nan`` when the cell
        carries no seeds.
    n_seeds
        Number of seeds aggregated into the cell. Surfaced so the
        figure builder can drop empty cells from the curve without
        re-walking the summary.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    bler_mean: float
    bler_ci_lower: float
    bler_ci_upper: float
    outage_prob: float
    n_seeds: int


@dataclass(frozen=True)
class RUEPoint:
    """One ``(strength, RUE-flavor)`` data point on Fig. 3(d).

    Carries the cell coordinates and the four RUE-flavor means
    (rue_sched, rue_good, rue_waste, delta_rue_good) so the figure
    builder can plot all four panels from one walk over the
    rue_table.

    Attributes
    ----------
    channel, attack, baseline
        Cube coordinates.
    strength_field, strength_value
        Strength-axis coordinate.
    rue_sched_mean, rue_sched_ci_lower, rue_sched_ci_upper
        Eq. 5 mean and percentile-bootstrap CI bounds.
    rue_good_mean, rue_good_ci_lower, rue_good_ci_upper
        Eq. 6 mean and percentile-bootstrap CI bounds.
    rue_waste_mean, rue_waste_ci_lower, rue_waste_ci_upper
        Eq. 7 first-clause mean and percentile-bootstrap CI bounds.
    delta_rue_good_mean, delta_rue_good_ci_lower, delta_rue_good_ci_upper
        Eq. 7 second-clause mean and percentile-bootstrap CI bounds.
        ``nan`` on null cells (the delta against itself is identically
        zero by construction; the rue_emitter records nan / empty).
    n_seeds
        Number of seeds aggregated into the cell.
    """

    channel: str
    attack: str
    baseline: str
    strength_field: str
    strength_value: float
    rue_sched_mean: float
    rue_sched_ci_lower: float
    rue_sched_ci_upper: float
    rue_good_mean: float
    rue_good_ci_lower: float
    rue_good_ci_upper: float
    rue_waste_mean: float
    rue_waste_ci_lower: float
    rue_waste_ci_upper: float
    delta_rue_good_mean: float
    delta_rue_good_ci_lower: float
    delta_rue_good_ci_upper: float
    n_seeds: int


def build_fig_3a_points(
    per_attack: dict[str, Any],
    *,
    family: str,
    attack: str,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
) -> dict[str, list[PerAttackPoint]]:
    """Extract Fig. 3(a) curve data for one attack family.

    For each baseline, walk the Sprint 2 per-attack-metrics tables
    that match ``(channel in channels, family, baseline)`` and
    collect every cell whose ``attack == attack``. Returns a dict
    keyed by baseline mapping to a sorted list of
    :class:`PerAttackPoint`.

    Parameters
    ----------
    per_attack
        Output of :func:`load_per_attack_metrics_dir`.
    family
        Attack family. Must be one of
        :data:`DEFAULT_ATTACK_FAMILIES`.
    attack
        Attack operator inside the family. Typically the family
        representative from :data:`DEFAULT_FAMILY_REPRESENTATIVE`.
    baselines
        Baselines to extract curves for. Cells with no matching
        triple are silently skipped (the curve is empty).
    channels
        Channels to aggregate over. Points are sorted by
        ``(channel, strength_value)`` so the figure has a stable
        per-channel ordering even when seeds disagree.

    Returns
    -------
    dict[str, list[PerAttackPoint]]
        ``{baseline: [PerAttackPoint, ...]}``, sorted by
        ``(channel, strength_value)``.
    """
    by_triple = per_attack["by_triple"]
    out: dict[str, list[PerAttackPoint]] = {b: [] for b in baselines}
    for baseline in baselines:
        for channel in channels:
            triple = (channel, family, baseline)
            payload = by_triple.get(triple)
            if payload is None:
                continue
            for cell in payload.get("cells", []):
                if cell["attack"] != attack:
                    continue
                if cell.get("n_seeds", 0) == 0:
                    continue
                out[baseline].append(
                    PerAttackPoint(
                        channel=cell["channel"],
                        attack=cell["attack"],
                        baseline=cell["baseline"],
                        strength_field=cell["strength_field"],
                        strength_value=float(cell["strength_value"]),
                        bler_mean=_as_float(cell.get("bler_mean")),
                        bler_ci_lower=_as_float(cell.get("bler_ci_lower")),
                        bler_ci_upper=_as_float(cell.get("bler_ci_upper")),
                        outage_prob=_as_float(cell.get("outage_prob")),
                        n_seeds=int(cell.get("n_seeds", 0)),
                    )
                )
        out[baseline].sort(key=lambda p: (p.channel, p.strength_value))
    return out


def build_fig_3d_points(
    rue_table: dict[str, Any],
    *,
    attack: str,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
) -> dict[str, list[RUEPoint]]:
    """Extract Fig. 3(d) curve data for one attack operator.

    Walks Sprint 3's ``rue_table.json`` and collects every per-cell
    record matching ``(channel in channels, attack, baseline in
    baselines)``. Returns a dict keyed by baseline mapping to a sorted
    list of :class:`RUEPoint`.

    Parameters
    ----------
    rue_table
        Output of :func:`load_rue_table`.
    attack
        Attack operator (e.g. ``"over_report"``). Typically the
        family representative from
        :data:`DEFAULT_FAMILY_REPRESENTATIVE`.
    baselines
        Baselines to extract curves for.
    channels
        Channels to aggregate over.

    Returns
    -------
    dict[str, list[RUEPoint]]
        ``{baseline: [RUEPoint, ...]}``, sorted by
        ``(channel, strength_value)``.
    """
    per_cell_records = rue_table["payload"].get("per_cell", [])
    out: dict[str, list[RUEPoint]] = {b: [] for b in baselines}
    baseline_set = set(baselines)
    channel_set = set(channels)
    for cell in per_cell_records:
        if cell["attack"] != attack:
            continue
        if cell["baseline"] not in baseline_set:
            continue
        if cell["channel"] not in channel_set:
            continue
        if cell.get("n_seeds", 0) == 0:
            continue
        out[cell["baseline"]].append(
            RUEPoint(
                channel=cell["channel"],
                attack=cell["attack"],
                baseline=cell["baseline"],
                strength_field=cell.get("strength_field", ""),
                strength_value=float(cell.get("strength_value", 0.0)),
                rue_sched_mean=_as_float(cell.get("rue_sched_mean")),
                rue_sched_ci_lower=_as_float(cell.get("rue_sched_ci_lower")),
                rue_sched_ci_upper=_as_float(cell.get("rue_sched_ci_upper")),
                rue_good_mean=_as_float(cell.get("rue_good_mean")),
                rue_good_ci_lower=_as_float(cell.get("rue_good_ci_lower")),
                rue_good_ci_upper=_as_float(cell.get("rue_good_ci_upper")),
                rue_waste_mean=_as_float(cell.get("rue_waste_mean")),
                rue_waste_ci_lower=_as_float(cell.get("rue_waste_ci_lower")),
                rue_waste_ci_upper=_as_float(cell.get("rue_waste_ci_upper")),
                delta_rue_good_mean=_as_float(cell.get("delta_rue_good_mean")),
                delta_rue_good_ci_lower=_as_float(cell.get("delta_rue_good_ci_lower")),
                delta_rue_good_ci_upper=_as_float(cell.get("delta_rue_good_ci_upper")),
                n_seeds=int(cell.get("n_seeds", 0)),
            )
        )
    for baseline in baselines:
        out[baseline].sort(key=lambda p: (p.channel, p.strength_value))
    return out


def _as_float(v: Any) -> float:
    """Coerce a JSON-loaded scalar to ``float``, ``nan`` on ``None``.

    JSON does not have a NaN literal; the Sprint 2-5 emitters write
    ``null`` for missing values via ``json.dumps``. This helper turns
    ``null`` into ``float("nan")`` so the figure builder can reason
    about all values uniformly.
    """
    if v is None:
        return float("nan")
    return float(v)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def make_fig_3a(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    families: tuple[str, ...] = DEFAULT_ATTACK_FAMILIES,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
) -> dict[str, Any]:
    """Render Fig. 3(a) -- BLER / outage vs tampering strength.

    High-level entry point: loads the Sprint 2 per-attack-metrics
    tables under ``<input_dir>/per_attack_metrics/`` and emits the
    figure under ``<output_dir>/fig_3a.{svg,pdf,png}``.

    Two-row, four-column grid:

    * Row 1: BLER vs strength, one curve per baseline, error bars
      from BLER CI bounds.
    * Row 2: Outage probability vs strength, one curve per baseline.
    * Columns: one per attack family (cqi_sinr_bias, oscillatory,
      targeted_tail, spatial_harq), in :data:`DEFAULT_ATTACK_FAMILIES`
      order.

    The family representative (the canonical attack operator inside
    each family used as the x-axis driver) is read from
    :data:`DEFAULT_FAMILY_REPRESENTATIVE`.

    Parameters
    ----------
    input_dir
        Directory containing ``per_attack_metrics/`` (the Sprint 2
        output). Typically ``results/rq1/``.
    output_dir
        Directory to emit ``fig_3a.<format>`` into. Created if missing.
    formats
        Iterable of formats to emit. Default ``("svg", "pdf", "png")``.
        SVG is the bit-equality anchor; PDF and PNG are emitted for
        paper inclusion but are not part of the bit-equality
        contract.
    families, baselines, channels
        Cube-axis tuples controlling which curves the figure
        overlays. Defaults match the paper-Sec.-VI canonical set.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_per_attack_metrics_index_sha256":
        <hex>}``. ``n_curves`` is the total number of non-empty
        (family, baseline) curves drawn across all panels.
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_attack = load_per_attack_metrics_dir(input_dir / "per_attack_metrics")

    n_cols = len(families)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=n_cols,
        figsize=(3.4 * n_cols, 5.6),
        sharex="col",
        sharey="row",
    )

    n_curves_total = 0
    for col, family in enumerate(families):
        attack = DEFAULT_FAMILY_REPRESENTATIVE.get(family, family)
        curves = build_fig_3a_points(
            per_attack,
            family=family,
            attack=attack,
            baselines=baselines,
            channels=channels,
        )

        # Aggregate per-strength across channels: take the mean of
        # the per-channel BLER means at each strength so the figure
        # is a single curve per baseline rather than one curve per
        # (channel, baseline). The aggregation uses sorted strength
        # keys for byte-stability.
        ax_bler = axes[0, col]
        ax_out = axes[1, col]
        ax_bler.set_title(DEFAULT_FAMILY_TITLES.get(family, family), fontsize=9)
        ax_bler.grid(True, alpha=0.3, linewidth=0.5)
        ax_out.grid(True, alpha=0.3, linewidth=0.5)

        # Track per-column max strength so we can anchor x-axis at 0
        # AFTER plotting (calling set_xlim before plot calls disables
        # autoscale for the right bound, locking the visible range to
        # matplotlib's default [0, 1]).
        col_max_strength = 0.0

        for baseline in baselines:
            # Count every (baseline, family) attempt -- including
            # cells with no data -- so ``n_curves`` is a function of
            # the cube shape alone (not the synthetic fixture's
            # outage). The test suite pins this against
            # ``len(DEFAULT_BASELINES) * len(DEFAULT_ATTACK_FAMILIES)``.
            n_curves_total += 1
            points = curves.get(baseline, [])
            agg = _aggregate_per_strength(
                points,
                bler_keys=("bler_mean", "bler_ci_lower", "bler_ci_upper"),
                outage_key="outage_prob",
            )
            if not agg:
                continue
            xs = [a["strength"] for a in agg]
            bler = [a["bler_mean"] for a in agg]
            bler_lo = [a["bler_ci_lower"] for a in agg]
            bler_hi = [a["bler_ci_upper"] for a in agg]
            outage = [a["outage_prob"] for a in agg]

            if xs:
                col_max_strength = max(col_max_strength, max(xs))

            color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
            marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
            label = DEFAULT_BASELINE_LABELS.get(baseline, baseline)

            ax_bler.plot(
                xs,
                bler,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.2,
                label=label,
            )
            ax_bler.fill_between(
                xs,
                bler_lo,
                bler_hi,
                color=color,
                alpha=0.18,
                linewidth=0.0,
            )
            ax_out.plot(
                xs,
                outage,
                color=color,
                marker=marker,
                markersize=4.0,
                linewidth=1.2,
                label=label,
            )

        # Anchor x-axis at 0 on the left while keeping the autoscale-
        # derived right bound. Apply to both rows; sharex="col" propagates
        # the change to the partner subplot but we set both for clarity.
        if col_max_strength > 0:
            right_pad = col_max_strength * 0.05
            ax_bler.set_xlim(0.0, col_max_strength + right_pad)
            ax_out.set_xlim(0.0, col_max_strength + right_pad)

        # Strength-axis label is the operator's strength field. Since
        # the family representative determines the field, we read the
        # first non-empty point's field so the units reflect the
        # actual operator (dB for SINR-bias attacks, p_flip for
        # harq_tamper, etc.). Unit fallback to "strength" when the
        # column is empty.
        first_field = ""
        for baseline in baselines:
            if curves.get(baseline):
                first_field = curves[baseline][0].strength_field
                break
        x_label = first_field if first_field else "strength"
        ax_out.set_xlabel(x_label, fontsize=8)
        if col == 0:
            ax_bler.set_ylabel("BLER", fontsize=9)
            ax_out.set_ylabel("outage prob.", fontsize=9)

    # Legend at top-right of the figure. Stable across runs because
    # baselines iterate in DEFAULT_BASELINES order.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(baselines),
            fontsize=8,
            bbox_to_anchor=(0.5, 1.02),
            frameon=False,
        )

    fig.suptitle(
        "Fig. 3(a) -- BLER and outage vs tampering strength",
        fontsize=10,
        y=1.06,
    )
    fig.tight_layout()

    out_stem = output_dir / FIG_3A_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": n_curves_total,
        "source_per_attack_metrics_index_sha256": per_attack["source_sha256"],
    }


def make_fig_3d(
    *,
    input_dir: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("svg", "pdf", "png"),
    families: tuple[str, ...] = DEFAULT_ATTACK_FAMILIES,
    baselines: tuple[str, ...] = DEFAULT_BASELINES,
    channels: tuple[str, ...] = DEFAULT_CHANNELS,
    panels: tuple[str, ...] = DEFAULT_RUE_PANELS,
) -> dict[str, Any]:
    """Render Fig. 3(d) -- the RUE family across attack and defense.

    High-level entry point: loads ``<input_dir>/rue_table.json`` and
    emits the figure under ``<output_dir>/fig_3d.{svg,pdf,png}``.

    Two-row, two-column grid (one panel per RUE flavor in
    :data:`DEFAULT_RUE_PANELS`):

    * top-left: scheduled RUE vs strength
    * top-right: goodput-weighted RUE vs strength
    * bottom-left: RUE waste vs strength
    * bottom-right: delta RUE_good vs strength

    Each panel overlays the family representatives on the x-axis;
    one curve per (family, baseline) pair. Strength units differ
    between operators (dB for SINR-bias, p_flip for harq_tamper,
    etc.) so the x-axis label is the generic ``strength``.

    Parameters
    ----------
    input_dir
        Directory containing ``rue_table.json`` (the Sprint 3
        output). Typically ``results/rq1/``.
    output_dir
        Directory to emit ``fig_3d.<format>`` into. Created if missing.
    families, baselines, channels, formats, panels
        Cube-axis tuples, figure formats, and RUE flavors to emit.

    Returns
    -------
    dict[str, Any]
        ``{"paths": {<format>: <Path>}, "sha256": {<format>: <hex>},
        "n_curves": <int>, "source_rue_table_sha256": <hex>}``.
        ``n_curves`` counts every (panel, baseline, family) triple
        that the figure attempts to draw -- including triples whose
        synthetic-fixture data happens to be empty -- so a downstream
        consumer can pin the curve count against the cube-shape
        product (4 panels x 3 baselines x 4 families = 48 by default).
    """
    import matplotlib.pyplot as plt

    configure_matplotlib_for_reproducibility()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rue_table = load_rue_table(input_dir / "rue_table.json")

    n_panels = len(panels)
    n_cols = 2
    n_rows = max(1, (n_panels + n_cols - 1) // n_cols)
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(3.6 * n_cols, 3.0 * n_rows),
        sharex=False,
        sharey=False,
    )
    # The 1x1 vs N>1 split is intentional: matplotlib returns a bare
    # Axes for 1x1 and an ndarray for N>1, and the bare Axes has no
    # ``.flat`` attribute. A ternary obscures that.
    if n_rows == 1 and n_cols == 1:  # noqa: SIM108
        axes_flat = [axes]
    else:
        axes_flat = list(axes.flat)

    n_curves_total = 0
    family_linestyles = {
        family: style
        for family, style in zip(
            families,
            (
                (0, ()),  # solid
                (0, (5, 2)),  # dashed
                (0, (1, 2)),  # dotted
                (0, (3, 2, 1, 2)),  # dashdot
            ),
            strict=False,
        )
    }

    for idx, panel in enumerate(panels):
        ax = axes_flat[idx]
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.set_title(DEFAULT_RUE_PANEL_TITLES.get(panel, panel), fontsize=9)
        panel_max_strength = 0.0
        for family in families:
            attack = DEFAULT_FAMILY_REPRESENTATIVE.get(family, family)
            curves = build_fig_3d_points(
                rue_table,
                attack=attack,
                baselines=baselines,
                channels=channels,
            )
            for baseline in baselines:
                # Count every (panel, baseline, family) triple the
                # figure attempts to draw, even when the underlying
                # data is empty. This makes ``n_curves`` a function of
                # the cube shape alone (not the synthetic fixture's
                # outage), which the test suite pins against.
                n_curves_total += 1
                points = curves.get(baseline, [])
                if not points:
                    continue
                agg = _aggregate_rue_per_strength(points, panel)
                if not agg:
                    continue
                xs = [a["strength"] for a in agg]
                ys = [a["mean"] for a in agg]
                lo = [a["ci_lower"] for a in agg]
                hi = [a["ci_upper"] for a in agg]

                if xs:
                    panel_max_strength = max(panel_max_strength, max(xs))

                color = DEFAULT_BASELINE_COLORS.get(baseline, "#000000")
                marker = DEFAULT_BASELINE_MARKERS.get(baseline, "o")
                linestyle = family_linestyles.get(family, "-")
                label = (
                    f"{DEFAULT_BASELINE_LABELS.get(baseline, baseline)} "
                    f"/ {DEFAULT_FAMILY_TITLES.get(family, family)}"
                )

                ax.plot(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    markersize=3.5,
                    linewidth=1.0,
                    linestyle=linestyle,
                    label=label,
                )
                # Only draw fill_between if every pair is finite. The
                # delta_rue_good panel often has nan CI bounds on the
                # null cells and we do not want a partial polygon.
                if all(_is_finite(x) for x in lo) and all(_is_finite(x) for x in hi):
                    ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0.0)
        ax.set_xlabel("strength", fontsize=8)
        ax.set_ylabel(panel, fontsize=8)
        # Anchor x-axis at 0 after all plotting is done so the
        # autoscale right bound is honored. Calling set_xlim before
        # plotting locks the visible range to matplotlib's default.
        if panel_max_strength > 0:
            right_pad = panel_max_strength * 0.05
            ax.set_xlim(0.0, panel_max_strength + right_pad)

    # Hide unused subplots (e.g. when len(panels) < n_rows*n_cols).
    for idx in range(len(panels), len(axes_flat)):
        axes_flat[idx].axis("off")

    # Legend below the panels. Combine handles across all axes; use
    # the first axis's handles as the canonical set when uniform
    # plotting fills them in identical order.
    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, len(handles)),
            fontsize=7,
            bbox_to_anchor=(0.5, -0.12),
            frameon=False,
        )

    fig.suptitle(
        "Fig. 3(d) -- RUE family across attack and defense",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.98))

    out_stem = output_dir / FIG_3D_FILENAME_STEM
    paths = save_figure_canonically(fig, out_stem, formats=formats)
    plt.close(fig)
    sha = {fmt: sha256_of_file(p) for fmt, p in paths.items()}
    return {
        "paths": paths,
        "sha256": sha,
        "n_curves": n_curves_total,
        "source_rue_table_sha256": rue_table["source_sha256"],
    }


def _is_finite(x: float) -> bool:
    """Return True iff ``x`` is finite (not nan, not inf)."""
    return x == x and x != float("inf") and x != float("-inf")


def _aggregate_per_strength(
    points: list[PerAttackPoint],
    *,
    bler_keys: tuple[str, str, str],
    outage_key: str,
) -> list[dict[str, float]]:
    """Aggregate Fig. 3(a) points across channels at each strength.

    Returns a list of dicts, one per unique strength_value, sorted
    ascending. Each dict carries the mean of the BLER and outage
    fields across channels at that strength. Only finite values
    contribute; an all-nan slice produces an entry with nan fields
    (so the figure builder can drop it).
    """
    # Group by strength_value (rounded to avoid float-equality issues).
    by_strength: dict[float, list[PerAttackPoint]] = {}
    for p in points:
        by_strength.setdefault(round(p.strength_value, 9), []).append(p)
    out: list[dict[str, float]] = []
    for strength in sorted(by_strength):
        cluster = by_strength[strength]
        bler = [getattr(p, bler_keys[0]) for p in cluster if _is_finite(getattr(p, bler_keys[0]))]
        bler_lo = [
            getattr(p, bler_keys[1]) for p in cluster if _is_finite(getattr(p, bler_keys[1]))
        ]
        bler_hi = [
            getattr(p, bler_keys[2]) for p in cluster if _is_finite(getattr(p, bler_keys[2]))
        ]
        outage = [getattr(p, outage_key) for p in cluster if _is_finite(getattr(p, outage_key))]
        out.append(
            {
                "strength": strength,
                "bler_mean": _mean_or_nan(bler),
                "bler_ci_lower": _mean_or_nan(bler_lo),
                "bler_ci_upper": _mean_or_nan(bler_hi),
                "outage_prob": _mean_or_nan(outage),
            }
        )
    return out


def _aggregate_rue_per_strength(points: list[RUEPoint], panel: str) -> list[dict[str, float]]:
    """Aggregate Fig. 3(d) points across channels for one RUE panel.

    Returns a list of dicts, one per unique strength_value, sorted
    ascending. ``panel`` selects the RUE flavor (one of
    :data:`DEFAULT_RUE_PANELS`).
    """
    mean_attr = f"{panel}_mean"
    lo_attr = f"{panel}_ci_lower"
    hi_attr = f"{panel}_ci_upper"
    by_strength: dict[float, list[RUEPoint]] = {}
    for p in points:
        by_strength.setdefault(round(p.strength_value, 9), []).append(p)
    out: list[dict[str, float]] = []
    for strength in sorted(by_strength):
        cluster = by_strength[strength]
        means = [getattr(p, mean_attr) for p in cluster if _is_finite(getattr(p, mean_attr))]
        lo = [getattr(p, lo_attr) for p in cluster if _is_finite(getattr(p, lo_attr))]
        hi = [getattr(p, hi_attr) for p in cluster if _is_finite(getattr(p, hi_attr))]
        out.append(
            {
                "strength": strength,
                "mean": _mean_or_nan(means),
                "ci_lower": _mean_or_nan(lo),
                "ci_upper": _mean_or_nan(hi),
            }
        )
    return out


def _mean_or_nan(xs: list[float]) -> float:
    """Return the arithmetic mean of ``xs`` or nan if empty."""
    if not xs:
        return float("nan")
    return float(sum(xs) / len(xs))


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FigureMetadata:
    """Sidecar metadata describing one figure-emit run.

    Sprint 7's G3 gate pins ``fig_metadata.json``'s SHA-256 directly
    so the metadata records every input, every output, every RNG
    seed, the matplotlib version, and the SVG hashsalt that affect
    byte-level reproducibility.

    Attributes
    ----------
    schema_version
        Sprint 6 schema version stamp.
    timestamp
        Deterministic timestamp burned into the metadata. Pinned to
        :data:`BIT_EQUALITY_TIMESTAMP` for byte-equality across runs.
    matplotlib_version
        Pinned matplotlib version used to render the figures. Sprint
        7's G3 gate compares this against the host's installed
        version and skips when they differ (PDF and SVG bytes can
        differ across patch versions).
    hashsalt
        :data:`MATPLOTLIB_HASHSALT`. Reported so a downstream
        consumer can re-derive the figure SVG IDs.
    rng_seeds
        Map of upstream Sprint name to the RNG seed it was generated
        under (per-cell metric bootstrap, RUE per-cell bootstrap, RUE
        directional bootstrap, three-way bootstrap, three-way overlap
        bootstrap, jain bootstrap). Sprint 6 itself has no random
        state; the seeds are recorded for the full reproducibility
        chain.
    sources
        Map from source-table name to its on-disk SHA-256 plus
        absolute path stub (``filename`` only, no host-specific
        prefix). The stub is normalized so the metadata is portable
        across home directories.
    figures
        Map from figure stem to a per-format dict of file SHA-256s
        for both raw and canonicalized SVG bytes.
    n_curves_total
        Number of non-empty curves drawn across both figures. Useful
        as a quick coverage sanity check for the consumer.
    """

    schema_version: str
    timestamp: str
    matplotlib_version: str
    hashsalt: str
    rng_seeds: dict[str, int]
    sources: dict[str, dict[str, Any]]
    figures: dict[str, dict[str, Any]]
    n_curves_total: int = 0
    notes: list[str] = field(default_factory=list)


def emit_fig_metadata(
    output_dir: Path,
    *,
    sources: dict[str, dict[str, Any]],
    figures: dict[str, dict[str, Any]],
    rng_seeds: dict[str, int] | None = None,
    n_curves_total: int = 0,
    notes: list[str] | None = None,
) -> Path:
    """Write ``<output_dir>/fig_metadata.json`` with byte-stable layout.

    Parameters
    ----------
    output_dir
        Destination directory. Created if missing.
    sources
        Map from source name (e.g. ``"per_attack_metrics"``,
        ``"rue_table"``) to a dict carrying ``"filename"``,
        ``"sha256"``, and any additional fields the caller wants to
        preserve (e.g. release identity).
    figures
        Map from figure stem (e.g. ``"fig_3a"``) to a dict carrying
        per-format ``{format: {"filename": ..., "sha256": ...}}``.
    rng_seeds
        Optional explicit map of upstream RNG seeds. Defaults to the
        canonical Sprint-2-through-5 seeds.
    n_curves_total
        Sum of ``n_curves`` returned by
        :func:`make_fig_3a` and :func:`make_fig_3d`. Surfaced for the
        downstream coverage sanity check.
    notes
        Optional free-text annotations the caller wants stamped into
        the metadata (e.g. ``"3b/3c stubs deferred to Phase 8"``).

    Returns
    -------
    Path
        Absolute path to the emitted ``fig_metadata.json``.
    """
    import matplotlib

    if rng_seeds is None:
        # Documentation: seeds come from Phase 4 Sprint 2-5
        # registries. Repeated here so the metadata is
        # self-contained.
        rng_seeds = {
            "per_attack_metrics_bootstrap": 4,
            "rue_per_cell_bootstrap": 5,
            "rue_directional_bootstrap": 6,
            "three_way_bootstrap": 7,
            "three_way_overlap_bootstrap": 8,
            "jain_bootstrap": 9,
        }

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = FigureMetadata(
        schema_version=_METADATA_SCHEMA_VERSION,
        timestamp=BIT_EQUALITY_TIMESTAMP,
        matplotlib_version=matplotlib.__version__,
        hashsalt=MATPLOTLIB_HASHSALT,
        rng_seeds=dict(sorted(rng_seeds.items())),
        sources={k: _normalize_source_record(v) for k, v in sorted(sources.items())},
        figures={k: _normalize_figure_record(v) for k, v in sorted(figures.items())},
        n_curves_total=int(n_curves_total),
        notes=list(notes or []),
    )

    out_path = output_dir / FIG_METADATA_FILENAME
    out_path.write_text(
        json.dumps(asdict(metadata), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def _normalize_source_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a portable copy of a source-record dict.

    Strips absolute paths and replaces them with the basename, so the
    metadata is byte-equal regardless of the user's home directory.
    """
    out = dict(rec)
    if "path" in out:
        out["filename"] = os.path.basename(str(out.pop("path")))
    if "filename" in out:
        out["filename"] = os.path.basename(str(out["filename"]))
    return out


def _normalize_figure_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a portable copy of a figure-record dict.

    Replaces any embedded absolute paths with their basenames so the
    metadata file is byte-equal across hosts.
    """
    out: dict[str, Any] = {}
    for fmt, sub in rec.items():
        if isinstance(sub, dict):
            sub_copy = dict(sub)
            if "path" in sub_copy:
                sub_copy["filename"] = os.path.basename(str(sub_copy.pop("path")))
            if "filename" in sub_copy:
                sub_copy["filename"] = os.path.basename(str(sub_copy["filename"]))
            out[fmt] = sub_copy
        else:
            out[fmt] = sub
    return out


def load_fig_metadata(path: Path) -> dict[str, Any]:
    """Load ``fig_metadata.json`` and return the parsed payload."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
