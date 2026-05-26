"""Unit tests for the Phase 4 figure-builder public surface.

Sprint 6.1 / 6.3 redesign: Fig. 2 is now a 3 controllers x 4 CSI-only
attack families grid (one colored line per channel per panel). The
pre-Sprint-6.1 ``make_fig_2_supplementary`` RUE 2x2 grid and the
``compute_saturation_knee_window`` regime-detection helpers are
deleted from the Fig. 2 surface. Sprint 6.1 kept ``KneeWindow`` and
``compute_saturation_knee_window`` importable as deprecated stubs
because ``discussion.py`` and ``tables.py`` still imported them;
Sprint 6.3 retired those last callers and deleted the stubs (their
``absorbing_barrier`` / ``phase_transition`` regime labels were
artifacts of the v1.1 OLLA ``delta_up`` 9x compression,
HARNESS_BUGS.md Bug 1, fixed in v1.2).

What's left here: smoke tests that the public API exposes the
post-Sprint-6.3 symbols and not the deleted ones, plus identity
pins on the load-bearing axis constants.
"""

from __future__ import annotations


def test_figures_module_exposes_phase_b_public_api() -> None:
    """The Phase B public API should expose Fig. 1, Fig. 2 (Sprint 6.1
    redesign), and the Fig. 3 / Fig. 4 builders; it should NOT expose
    the deleted pre-Sprint-11 fig_3a / fig_3d / v95 builders or the
    pre-Sprint-6.1 Fig. 2 supplementary surface.
    """
    from attacks.impact import figures

    for sym in (
        # Builders.
        "make_fig_1",
        "make_fig_2",
        "make_fig_3",
        "make_fig_4",
        "build_fig_1_signature_points",
        "build_fig_2_signature_points",
        # Sprint 6.1 Fig. 2 constants.
        "DEFAULT_CHANNEL_COLORS",
        "DEFAULT_CHANNEL_LABELS",
        "FIG_2_CHANNELS",
        "FIG_2_CSI_ATTACK_FAMILIES",
        "FIG_2_CSI_FAMILY_LABELS",
        "FIG_2_CSI_FAMILY_REPRESENTATIVE",
        "FIG_2_TARGET_BLER",
        "FIG_2_URBAN_CANYON_ALLOCATOR",
        "FIG_2_X_AXIS_LABELS",
    ):
        assert hasattr(figures, sym), f"figures.{sym} missing"

    for deleted in (
        # Sprint 11 deletions (pre-Sprint-11 fig_3a / fig_3d / v95).
        "make_fig_3a_v95",
        "make_fig_3d",
        "make_fig_3d_v95",
        "build_fig_3a_points",
        "build_fig_3d_points",
        "FIG_3A_FILENAME_STEM",
        "FIG_3D_FILENAME_STEM",
        "DEFAULT_CHANNELS_V95",
        # Sprint 6.1 deletions (pre-Sprint-6.1 Fig. 2 supplementary
        # surface and the bug-artifact regime annotations).
        "make_fig_2_supplementary",
        "_make_rue_panels_figure",
        "RUEPoint",
        "build_rue_points_for_panels",
        "DEFAULT_RUE_PANELS",
        "DEFAULT_RUE_PANEL_TITLES",
        "FIG_2_SUPPLEMENTARY_FILENAME_STEM",
        "FIG_PANEL_2_CHANNEL_TITLES",
        # Sprint 6.3 deletions (KneeWindow / compute_saturation_knee_window
        # were kept as deprecated stubs by Sprint 6.1 so discussion.py /
        # tables.py could import them; Sprint 6.3 retired the callers
        # and the stubs went with them).
        "KneeWindow",
        "compute_saturation_knee_window",
    ):
        assert not hasattr(figures, deleted), f"figures still exposes deleted symbol {deleted}"


def test_package_init_exposes_post_sprint_6_1_api() -> None:
    """The attacks.impact package re-exports the post-Sprint-6.1 figure
    surface and not the deleted symbols.
    """
    import attacks.impact as ai

    for sym in (
        "make_fig_1",
        "make_fig_2",
        "make_fig_3",
        "make_fig_4",
        "DEFAULT_CHANNEL_COLORS",
        "FIG_2_CSI_ATTACK_FAMILIES",
        "FIG_2_CHANNELS",
    ):
        assert hasattr(ai, sym), f"attacks.impact.{sym} missing"

    for deleted in (
        # Sprint 11 deletions.
        "make_fig_3a_v95",
        "make_fig_3d",
        "build_fig_3a_points",
        "build_fig_3d_points",
        "FIG_3A_FILENAME_STEM",
        "FIG_3D_FILENAME_STEM",
        "DEFAULT_CHANNELS_V95",
        # Sprint 6.1 deletions.
        "make_fig_2_supplementary",
        "RUEPoint",
        "build_rue_points_for_panels",
        "DEFAULT_RUE_PANELS",
        "FIG_2_SUPPLEMENTARY_FILENAME_STEM",
        # Sprint 6.3 deletions.
        "KneeWindow",
        "compute_saturation_knee_window",
    ):
        assert not hasattr(ai, deleted), f"attacks.impact still re-exports deleted symbol {deleted}"


def test_default_baselines_unchanged_post_sprint_11() -> None:
    """The Phase B baselines tuple is the load-bearing row-axis
    constant for Fig. 2 (Sprint 6.1 redesign); pin its identity so a
    future drive-by rename surfaces here.
    """
    from attacks.impact.figures import DEFAULT_BASELINES

    assert DEFAULT_BASELINES == ("olla", "salad", "salad_cqi")


def test_fig_2_csi_attack_families_unchanged_post_sprint_6_1() -> None:
    """The Sprint 6.1 Fig. 2 column axis is the four CSI-only attack
    families in paper Section III threat-model order: positive bias,
    negative bias, dynamic, deadline-aligned. Pin the tuple so a
    paper-prose drift surfaces here rather than as a silent
    figure/text desync.
    """
    from attacks.impact.figures import FIG_2_CSI_ATTACK_FAMILIES

    assert tuple(FIG_2_CSI_ATTACK_FAMILIES) == (
        "over_report",
        "under_report",
        "oscillatory",
        "targeted_tail",
    )


def test_fig_2_channels_unchanged_post_sprint_6_1() -> None:
    """The Sprint 6.1 Fig. 2 per-panel channel ordering is the
    load-bearing line-color axis. Pin the tuple so a future channel
    addition or reordering surfaces here. ``urban_canyon_multiue_mimo``
    is intentionally absent because the rank-2 channel does not carry
    any CSI-only attack families in v1.2.
    """
    from attacks.impact.figures import FIG_2_CHANNELS

    assert tuple(FIG_2_CHANNELS) == (
        "awgn",
        "tdl_c",
        "tdl_d",
        "cdl_a",
        "urban_canyon_multiue",
    )


def test_fig_2_urban_canyon_allocator_is_pf() -> None:
    """Per the Sprint 6.1 spec, multi-UE channel cells are filtered to
    ``selective_aggregation='mean_over_target_ue_id'`` and the PF
    allocator (the canonical paper-Sec.-V.A default). Pin the
    allocator string so a future allocator change requires an
    explicit Sprint update rather than silently changing the figure.
    """
    from attacks.impact.figures import FIG_2_URBAN_CANYON_ALLOCATOR

    assert FIG_2_URBAN_CANYON_ALLOCATOR == "pf"


def test_fig_2_target_bler_is_0_1() -> None:
    """The Sprint 6.1 Fig. 2 horizontal reference line annotates the
    tau = 0.1 URLLC operating point (paper Sec. II Sampath ratio).
    Pin the value so the figure reference does not drift from the
    paper-prose target.
    """
    from attacks.impact.figures import FIG_2_TARGET_BLER

    assert FIG_2_TARGET_BLER == 0.1


def test_default_channel_colors_cover_fig_2_channels() -> None:
    """Every channel plotted in Fig. 2 must have an entry in the
    channel-color map; a missing entry would cause the renderer to
    fall back to black and collapse two lines into one color.
    """
    from attacks.impact.figures import DEFAULT_CHANNEL_COLORS, FIG_2_CHANNELS

    for ch in FIG_2_CHANNELS:
        assert ch in DEFAULT_CHANNEL_COLORS, f"channel {ch} missing color"
    # Colors must be distinct so two channels do not collapse.
    used = [DEFAULT_CHANNEL_COLORS[ch] for ch in FIG_2_CHANNELS]
    assert len(set(used)) == len(used), f"duplicate colors in Fig. 2 channels: {used}"


def test_default_channel_labels_cover_fig_2_channels() -> None:
    """Every Fig. 2 channel needs an ASCII display label so the legend
    is byte-stable across host font caches.
    """
    from attacks.impact.figures import DEFAULT_CHANNEL_LABELS, FIG_2_CHANNELS

    for ch in FIG_2_CHANNELS:
        assert ch in DEFAULT_CHANNEL_LABELS, f"channel {ch} missing label"
        label = DEFAULT_CHANNEL_LABELS[ch]
        assert label.isascii(), f"non-ASCII label for channel {ch}: {label!r}"


def test_fig_2_csi_family_representative_covers_all_attacks() -> None:
    """Every Fig. 2 attack column must map to a per_attack_metrics
    attack_family file (the loader keys by family, not by attack).
    A missing entry would crash the builder when it tries to walk the
    by_triple map.
    """
    from attacks.impact.figures import FIG_2_CSI_ATTACK_FAMILIES, FIG_2_CSI_FAMILY_REPRESENTATIVE

    for atk in FIG_2_CSI_ATTACK_FAMILIES:
        assert atk in FIG_2_CSI_FAMILY_REPRESENTATIVE, f"attack {atk} missing family map"
