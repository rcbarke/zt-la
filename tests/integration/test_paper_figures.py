"""Tests for ``scripts/10_make_paper_figures.py``.

Sprint 11 cleanup: pre-Sprint-11 byte-equality, v95 archive, fig_3a,
and fig_3d coverage has been removed. Crypto stamping was stripped
from the paper-artifact tree; the dataset itself is the only
crypto-signed surface in the repository.

Phase ASR Analysis RUE sprint: Fig. 3 (the Section VI Radio-
Resource Waste subsection figure) is added. The four
``test_fig_3_*`` cases below cover the smoke, the paper-prose
binding (headline-strength dict), the Boccuzzi acceptance-band
anchor, and the byte-equality regression that pins the SVG
across re-runs from the frozen v1 archive.

What's left here: smoke tests that the script's argparse surface
and figure-builder dispatch table are intact, and the Fig. 3
test family.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "10_make_paper_figures.py"
_FROZEN_RQ1 = _REPO_ROOT / "results" / "rq1"


def test_script_exists() -> None:
    assert _SCRIPT.is_file()


def test_help_lists_known_figures() -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    out = result.stdout
    assert "--skip-fig-1" in out
    assert "--skip-fig-2" in out
    assert "--skip-fig-3" in out
    assert "--skip-fig-4" in out
    # Sprint 6.1 deleted --skip-fig-2-sup along with the Fig. 2
    # supplementary itself. Pin the absence so a future re-add
    # surfaces here.
    assert "--skip-fig-2-sup" not in out


@pytest.mark.parametrize(
    "deleted_flag",
    [
        "--skip-3a",
        "--skip-3d",
        "--skip-3d-v95",
        "--skip-v95",
        "--check-bit-equality",
        # Sprint 6.1 deletion: the Fig. 2 supplementary was removed
        # along with its CLI flag.
        "--skip-fig-2-sup",
    ],
)
def test_deleted_flags_rejected(deleted_flag: str) -> None:
    """Sprint 11 and Sprint 6.1 cleanups deleted these CLI flags.
    Argparse should reject them as unknown.
    """
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), deleted_flag],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "unrecognized arguments" in result.stderr


def test_no_emit_does_not_touch_output_dir(tmp_path: Path) -> None:
    """--no-emit walks inputs but does not write."""
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    # Minimal input: an empty per_attack_metrics directory so the
    # source-record builder records the directory's presence without
    # erroring on JSON parsing.
    (in_dir / "per_attack_metrics").mkdir()
    out_dir = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--no-emit",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    # We pin the rc to 0; --no-emit is the safe path.
    assert result.returncode == 0, result.stderr
    # out_dir should not exist (no writes performed).
    assert not out_dir.exists() or not any(out_dir.iterdir())


def test_module_exposes_known_figure_builders() -> None:
    """The script's figure-builder dispatch table should expose
    ``make_fig_1``, ``make_fig_2`` (Sprint 6.1 redesign),
    ``make_fig_3`` (the Phase ASR Analysis RUE-sprint deliverable),
    ``make_fig_4``, and the Phase 8 stubs ``make_fig_3b`` /
    ``make_fig_3c``. It should NOT expose the deleted pre-Sprint-11
    ``make_fig_3a*`` / ``make_fig_3d*`` builders, or the pre-Sprint-6.1
    ``make_fig_2_supplementary`` shim.
    """
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("driver_10", _SCRIPT)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "make_fig_1")
        assert hasattr(mod, "make_fig_2")
        assert hasattr(mod, "make_fig_3")
        assert hasattr(mod, "make_fig_4")
        assert hasattr(mod, "make_fig_3b")
        assert hasattr(mod, "make_fig_3c")
        for deleted in (
            # Sprint 11 deletions.
            "make_fig_3a_v95",
            "make_fig_3d_v95",
            "make_fig_3d",
            # Sprint 6.1 deletion.
            "make_fig_2_supplementary",
        ):
            assert not hasattr(mod, deleted), f"script still exposes deleted symbol {deleted}"
    finally:
        import contextlib

        with contextlib.suppress(ValueError):
            sys.path.remove(str(_REPO_ROOT / "scripts"))


# ---------------------------------------------------------------------------
# Sprint 6.1 -- Fig. 2 redesign test family
# ---------------------------------------------------------------------------


def _per_attack_metrics_dir_populated() -> bool:
    """Whether the frozen v1 archive has a per_attack_metrics tree the
    Fig. 2 builder can read. Used as a skipif gate so the smoke test
    is robust to git-lfs-pointer-only clones.
    """
    pa = _FROZEN_RQ1 / "per_attack_metrics"
    if not pa.is_dir():
        return False
    # Sniff one JSON to confirm it is real content (not an LFS pointer).
    for path in pa.glob("*.json"):
        try:
            head = path.read_text(encoding="utf-8")[:64]
        except OSError:
            return False
        return not head.startswith("version https://git-lfs")
    return False


@pytest.mark.skipif(
    not _per_attack_metrics_dir_populated(),
    reason="frozen v1 per_attack_metrics directory missing or LFS-pointer-only",
)
def test_make_fig_2_smoke(tmp_path: Path) -> None:
    """Sprint 6.1 redesign smoke. Run ``make_fig_2`` against the frozen
    v1 archive and assert the three output formats land. ``n_curves``
    is pinned to the cube shape (rows x cols x channels) the builder
    attempts: 3 controllers (OLLA, SALAD, SALAD-CQI) x 4 CSI-only
    attacks (over_report, under_report, oscillatory, targeted_tail) x
    5 channels (AWGN, TDL-C, TDL-D, CDL-A, urban_canyon_multiue) = 60.
    Data holes (e.g. targeted_tail on urban_canyon_multiue) are
    counted as attempts but produce empty curves; the accumulator is
    invariant to data density per the build_fig_2_signature_points
    contract.
    """
    figures = _import_figures_module()
    result = figures.make_fig_2(input_dir=_FROZEN_RQ1, output_dir=tmp_path)
    for fmt in ("svg", "pdf", "png"):
        assert fmt in result["paths"]
        assert result["paths"][fmt].is_file()
        assert result["paths"][fmt].stat().st_size > 0
    assert int(result["n_curves"]) == 60, (
        f"Fig. 2 cube shape drifted: n_curves={result['n_curves']} "
        "(expected 60: 3 controllers x 4 CSI attacks x 5 channels). "
        "If the Fig. 2 axis constants changed, update the expected "
        "count and the paper Section IV.A prose in lockstep."
    )
    # Source SHA is the per_attack_metrics bundle SHA the renderer
    # consumed; it lives in the returned dict for downstream provenance.
    assert isinstance(result["source_per_attack_metrics_index_sha256"], str)
    assert len(result["source_per_attack_metrics_index_sha256"]) == 64
    # Sprint 6.1 deletion: the pre-Sprint-6.1 return dict carried a
    # "knees" field populated by compute_saturation_knee_window. The
    # redesigned builder drops that field entirely; pin the absence so
    # a regression re-add surfaces here.
    assert "knees" not in result, (
        "Sprint 6.1 redesign removed the per-channel 'knees' field "
        "from make_fig_2's return dict (the absorbing_barrier / "
        "phase_transition regime split was a v1.1 OLLA delta_up bug "
        "artifact, fixed in v1.2)."
    )


@pytest.mark.skipif(
    not _per_attack_metrics_dir_populated(),
    reason="frozen v1 per_attack_metrics directory missing or LFS-pointer-only",
)
def test_bit_equality_fig_2(tmp_path: Path) -> None:
    """Two back-to-back ``make_fig_2`` calls against the frozen v1
    archive must produce byte-equal SVGs. The redesigned renderer
    inherits the ``BIT_EQUALITY_TIMESTAMP`` / ``MATPLOTLIB_HASHSALT``
    discipline from the Phase 4 figure pipeline; this test pins that
    the new figure honors it. A re-run that flips a non-deterministic
    field (e.g. a wall-clock metadata key) surfaces here rather than
    as a downstream LaTeX-rebuild churn.
    """
    figures = _import_figures_module()
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    r_a = figures.make_fig_2(input_dir=_FROZEN_RQ1, output_dir=out_a)
    r_b = figures.make_fig_2(input_dir=_FROZEN_RQ1, output_dir=out_b)
    svg_a = r_a["paths"]["svg"].read_bytes()
    svg_b = r_b["paths"]["svg"].read_bytes()
    assert svg_a == svg_b, (
        "Fig. 2 SVG is not byte-equal across two back-to-back runs "
        "from the same frozen archive. Check that the renderer "
        "honors configure_matplotlib_for_reproducibility() and that "
        "no wall-clock timestamps slipped into the output."
    )
    # The SHA-256 in the in-memory dict must agree with the on-disk
    # bytes; if it does not, the renderer's accounting is out of sync
    # with what it wrote.
    import hashlib

    assert hashlib.sha256(svg_a).hexdigest() == r_a["sha256"]["svg"]


@pytest.mark.skipif(
    not _per_attack_metrics_dir_populated(),
    reason="frozen v1 per_attack_metrics directory missing or LFS-pointer-only",
)
def test_fig_2_urban_canyon_filter_is_selective_pf_only(tmp_path: Path) -> None:
    """Per the Sprint 6.1 spec, multi-UE channel cells must be filtered
    to ``selective_aggregation='mean_over_target_ue_id'`` and the PF
    allocator. Verify by extracting the signature points directly and
    asserting every emitted urban_canyon_multiue point carries the
    expected allocator string; the lockstep
    (``allocator=None, selective_aggregation=None``) rows must not
    leak in.
    """
    figures = _import_figures_module()
    per_attack = figures.load_per_attack_metrics_dir(_FROZEN_RQ1 / "per_attack_metrics")
    by_key = figures.build_fig_2_signature_points(per_attack)
    # Walk every (baseline, attack, urban_canyon_multiue) cell that
    # the builder emitted and assert it carries allocator='pf'. If
    # the lockstep rows leaked in, their allocator field would be
    # the empty string (see SignaturePoint construction).
    n_seen = 0
    for (baseline, attack, channel), pts in by_key.items():
        if channel != "urban_canyon_multiue":
            continue
        for p in pts:
            assert p.allocator == "pf", (
                f"urban_canyon_multiue cell leaked non-PF allocator: "
                f"baseline={baseline} attack={attack} allocator={p.allocator!r}"
            )
            n_seen += 1
    # Sanity-check we actually exercised the filter (the v1.2 archive
    # carries selective cells for over_report / under_report /
    # oscillatory; targeted_tail is a data hole).
    assert n_seen > 0, (
        "test_fig_2_urban_canyon_filter exercised zero cells -- "
        "either the v1.2 archive lost its selective urban_canyon "
        "shards or the filter is over-aggressive."
    )


# ---------------------------------------------------------------------------
# Phase ASR Analysis RUE sprint -- Fig. 3 test family
# ---------------------------------------------------------------------------


def _import_figures_module() -> object:
    """Add ``src/`` to ``sys.path`` and import the figures module."""
    src_path = str(_REPO_ROOT / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from attacks.impact import figures

    return figures


def test_fig_3_headline_strengths_match_paper() -> None:
    """The ``FIG_3_HEADLINE_STRENGTHS`` dict is the binding between
    the paper Section VI prose and the figure render. The paper
    cites the same canonical strengths in Tables V/VII and in the
    Radio-Resource Waste subsection (over_report / under_report /
    oscillatory / targeted_tail at 9 dB, ri_inflate at strength 3,
    harq_tamper at p_flip=0.25). This test pins the dict so a
    paper-prose drift surfaces here.
    """
    figures = _import_figures_module()
    expected = {
        "over_report": 9.0,
        "under_report": 9.0,
        "oscillatory": 9.0,
        "targeted_tail": 9.0,
        "ri_inflate": 3.0,
        "harq_tamper": 0.25,
    }
    assert dict(figures.FIG_3_HEADLINE_STRENGTHS) == expected, (
        "FIG_3_HEADLINE_STRENGTHS drifted from the paper Section VI "
        "headline strengths. Update the paper prose or the constant "
        "in lockstep."
    )


def test_fig_3_panel_a_anchor_band_matches_gate_a() -> None:
    """The Boccuzzi band rendered behind Panel (a)'s null bars must
    equal the dataset acceptance gate (a) band [0.38, 0.50]. The
    constant lives in ``FIG_3_BOCCUZZI_GATE_BAND``; this test
    asserts it equals the same band the rest of the pipeline uses
    (the Sprint 7 / G1 gate band). Without this check a future
    cosmetic tweak could move the rendered band without moving the
    gate it claims to anchor.
    """
    figures = _import_figures_module()
    lo, hi = figures.FIG_3_BOCCUZZI_GATE_BAND
    assert abs(lo - 0.38) < 1e-12
    assert abs(hi - 0.50) < 1e-12
    assert lo < hi


@pytest.mark.skipif(
    not (_FROZEN_RQ1 / "rue_table.json").is_file(),
    reason="frozen v1 rue_table.json missing from results/rq1/",
)
def test_make_fig_3_smoke(tmp_path: Path) -> None:
    """Run ``make_fig_3`` against the frozen v1 archive and assert
    the three output formats land. ``n_curves`` is pinned to the
    panel-complexity sum: panel (a) has 4 channels x 4 bars = 16
    (null-good, null-waste, attacked-good, attacked-waste per
    channel); panel (b) has 4 channels x 3 baselines = 12; panel
    (c) has 3 baselines x 3 columns (SISO + MIMO-PF + MIMO-RR) = 9;
    panel (d) is 5 families x 3 baselines = 15. Total: 52.
    """
    figures = _import_figures_module()
    result = figures.make_fig_3(input_dir=_FROZEN_RQ1, output_dir=tmp_path)
    for fmt in ("svg", "pdf", "png"):
        assert fmt in result["paths"]
        assert result["paths"][fmt].is_file()
        assert result["paths"][fmt].stat().st_size > 0
    assert int(result["n_curves"]) == 52, (
        f"Fig. 3 panel-complexity drifted: n_curves={result['n_curves']} "
        "(expected 52: 16+12+9+15 across panels a/b/c/d)."
    )
    # Source SHA is the rue_table.json SHA the renderer consumed;
    # it lives in the returned dict for downstream provenance.
    assert isinstance(result["source_rue_table_sha256"], str)
    assert len(result["source_rue_table_sha256"]) == 64


@pytest.mark.skipif(
    not (_FROZEN_RQ1 / "rue_table.json").is_file(),
    reason="frozen v1 rue_table.json missing from results/rq1/",
)
def test_bit_equality_fig_3(tmp_path: Path) -> None:
    """Two back-to-back ``make_fig_3`` calls against the frozen v1
    archive must produce byte-equal SVGs. The figure renderer
    inherits the ``BIT_EQUALITY_TIMESTAMP`` /
    ``MATPLOTLIB_HASHSALT`` discipline from the Phase 4 figure
    pipeline; this test pins that the new figure honors it. A
    re-run that flips a non-deterministic field (e.g. a wall-clock
    metadata key) surfaces here rather than as a downstream
    LaTeX-rebuild churn.
    """
    figures = _import_figures_module()
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    r_a = figures.make_fig_3(input_dir=_FROZEN_RQ1, output_dir=out_a)
    r_b = figures.make_fig_3(input_dir=_FROZEN_RQ1, output_dir=out_b)
    svg_a = r_a["paths"]["svg"].read_bytes()
    svg_b = r_b["paths"]["svg"].read_bytes()
    assert svg_a == svg_b, (
        "Fig. 3 SVG is not byte-equal across two back-to-back runs "
        "from the same frozen archive. Check that the renderer "
        "honors configure_matplotlib_for_reproducibility() and that "
        "no wall-clock timestamps slipped into the output."
    )
    # The SHA-256 in the in-memory dict must agree with the on-disk
    # bytes; if it does not, the renderer's accounting is out of
    # sync with what it wrote.
    import hashlib

    assert hashlib.sha256(svg_a).hexdigest() == r_a["sha256"]["svg"]


# ---------------------------------------------------------------------------
# Phase ASR Analysis Multi-UE Fairness sprint -- Fig. 4 test family
# ---------------------------------------------------------------------------


def test_fig_4_lockstep_attacks_match_paper() -> None:
    """``FIG_4_LOCKSTEP_ATTACKS`` is the binding between the paper
    Section VI Multi-UE Fairness prose and the figure render. The
    paper cites the four attacks in this order (null baseline,
    HARQ tamper, over_report, ri_inflate) as the lockstep
    hierarchy; this test pins the constant so a paper-prose drift
    surfaces here rather than as a silent figure/text desync.
    """
    figures = _import_figures_module()
    expected = ("null", "harq_tamper", "over_report", "ri_inflate")
    assert tuple(figures.FIG_4_LOCKSTEP_ATTACKS) == expected, (
        "FIG_4_LOCKSTEP_ATTACKS drifted from the paper Section VI "
        "lockstep ordering. Update the paper prose or the constant "
        "in lockstep."
    )


def test_fig_4_gate_e_band_matches_gate_e() -> None:
    """The gate (e) band rendered behind Panel (a)'s bars must equal
    the dataset acceptance gate (e) band ``[0.85, 1.0]`` (per-UE Jain
    on PF/null multi-UE shards). Without this check a future
    cosmetic tweak could move the rendered band without moving the
    gate it claims to anchor.
    """
    figures = _import_figures_module()
    lo, hi = figures.FIG_4_GATE_E_BAND
    assert abs(lo - 0.85) < 1e-12
    assert abs(hi - 1.0) < 1e-12
    assert lo < hi


@pytest.mark.skipif(
    not (_FROZEN_RQ1 / "jain_fairness.json").is_file()
    or not (_FROZEN_RQ1 / "jain_fairness_selective.json").is_file(),
    reason="frozen v1 jain_fairness*.json missing from results/rq1/",
)
def test_make_fig_4_smoke(tmp_path: Path) -> None:
    """Run ``make_fig_4`` against the frozen v1 archive and assert
    the three output formats land. ``n_curves`` is pinned to the
    panel-complexity sum: panel (a) has 4 attacks x 2 allocators = 8
    bars; panel (b) has 4 attacks x 2 allocators = 8 bars; panel
    (c) has 4 attacks (one bar per attack of PF_drop - RR_drop) = 4
    bars; panel (d) is 4 target UEs x 4 sub-bars (PF cell-wide, PF
    spared-only, RR cell-wide, RR spared-only) = 16 bars. Total: 36.
    """
    figures = _import_figures_module()
    result = figures.make_fig_4(input_dir=_FROZEN_RQ1, output_dir=tmp_path)
    for fmt in ("svg", "pdf", "png"):
        assert fmt in result["paths"]
        assert result["paths"][fmt].is_file()
        assert result["paths"][fmt].stat().st_size > 0
    assert int(result["n_curves"]) == 36, (
        f"Fig. 4 panel-complexity drifted: n_curves={result['n_curves']} "
        "(expected 36: 8+8+4+16 across panels a/b/c/d)."
    )
    # Source SHAs are the lockstep + selective Jain JSON SHAs the
    # renderer consumed; both live in the returned dict for downstream
    # provenance.
    assert isinstance(result["source_jain_lockstep_sha256"], str)
    assert len(result["source_jain_lockstep_sha256"]) == 64
    assert isinstance(result["source_jain_selective_sha256"], str)
    assert len(result["source_jain_selective_sha256"]) == 64


@pytest.mark.skipif(
    not (_FROZEN_RQ1 / "jain_fairness.json").is_file()
    or not (_FROZEN_RQ1 / "jain_fairness_selective.json").is_file(),
    reason="frozen v1 jain_fairness*.json missing from results/rq1/",
)
def test_bit_equality_fig_4(tmp_path: Path) -> None:
    """Two back-to-back ``make_fig_4`` calls against the frozen v1
    archive must produce byte-equal SVGs. Mirrors the Fig. 3 byte-
    equality pin so any non-deterministic field that slips into the
    new figure's metadata path surfaces here.
    """
    figures = _import_figures_module()
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    r_a = figures.make_fig_4(input_dir=_FROZEN_RQ1, output_dir=out_a)
    r_b = figures.make_fig_4(input_dir=_FROZEN_RQ1, output_dir=out_b)
    svg_a = r_a["paths"]["svg"].read_bytes()
    svg_b = r_b["paths"]["svg"].read_bytes()
    assert svg_a == svg_b, (
        "Fig. 4 SVG is not byte-equal across two back-to-back runs "
        "from the same frozen archive. Check that the renderer "
        "honors configure_matplotlib_for_reproducibility() and that "
        "no wall-clock timestamps slipped into the output."
    )
    import hashlib

    assert hashlib.sha256(svg_a).hexdigest() == r_a["sha256"]["svg"]
