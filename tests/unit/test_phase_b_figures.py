"""Unit tests for the Sprint 10 Phase B figure helpers.

Sprint 11 cleanup: pre-Sprint-11 byte-equality, v95 archive, and
fig_3d coverage has been removed. Crypto stamping was stripped
from the paper-artifact tree. The pre-Sprint-11 ``make_fig_3d``
/ ``make_fig_3d_v95`` were deleted; ``make_fig_2_supplementary``
remains and continues to use the shared
``_make_rue_panels_figure`` renderer (previously called by
``make_fig_3d``).

What's left here: smoke tests that the Phase B public API exposes
the post-Sprint-11 symbols and not the deleted ones.
"""

from __future__ import annotations


def test_figures_module_exposes_phase_b_public_api() -> None:
    """The Phase B public API should expose Fig. 1, Fig. 2, and the
    Fig. 2 supplementary; it should NOT expose the deleted
    pre-Sprint-11 fig_3a / fig_3d / v95 builders.
    """
    from attacks.impact import figures

    for sym in (
        "make_fig_1",
        "make_fig_2",
        "make_fig_2_supplementary",
        "build_fig_1_signature_points",
        "build_fig_2_signature_points",
        "build_rue_points_for_panels",
        "compute_saturation_knee_window",
    ):
        assert hasattr(figures, sym), f"figures.{sym} missing"

    for deleted in (
        "make_fig_3a_v95",
        "make_fig_3d",
        "make_fig_3d_v95",
        "build_fig_3a_points",
        "build_fig_3d_points",
        "FIG_3A_FILENAME_STEM",
        "FIG_3D_FILENAME_STEM",
        "DEFAULT_CHANNELS_V95",
    ):
        assert not hasattr(figures, deleted), f"figures still exposes deleted symbol {deleted}"


def test_package_init_exposes_post_sprint_11_api() -> None:
    """The attacks.impact package re-exports the post-Sprint-11 figure
    surface and not the deleted symbols.
    """
    import attacks.impact as ai

    for sym in (
        "make_fig_1",
        "make_fig_2",
        "make_fig_2_supplementary",
        "build_rue_points_for_panels",
    ):
        assert hasattr(ai, sym), f"attacks.impact.{sym} missing"

    for deleted in (
        "make_fig_3a_v95",
        "make_fig_3d",
        "build_fig_3a_points",
        "build_fig_3d_points",
        "FIG_3A_FILENAME_STEM",
        "FIG_3D_FILENAME_STEM",
        "DEFAULT_CHANNELS_V95",
    ):
        assert not hasattr(ai, deleted), f"attacks.impact still re-exports deleted symbol {deleted}"


def test_default_baselines_unchanged_post_sprint_11() -> None:
    """The Phase B baselines tuple is the load-bearing channel-axis
    constant for Fig. 2; pin its identity so a future drive-by
    rename surfaces here.
    """
    from attacks.impact.figures import DEFAULT_BASELINES

    assert DEFAULT_BASELINES == ("olla", "salad", "salad_cqi")


def test_default_rue_panels_unchanged_post_sprint_11() -> None:
    """The Phase B RUE-panel ordering is the load-bearing axis of
    the Fig. 2 supplementary 2x2 grid; pin it.
    """
    from attacks.impact.figures import DEFAULT_RUE_PANELS

    assert DEFAULT_RUE_PANELS == (
        "rue_sched",
        "rue_good",
        "rue_waste",
        "delta_rue_good",
    )
