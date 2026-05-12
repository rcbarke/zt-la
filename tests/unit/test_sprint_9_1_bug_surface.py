"""Diagnostic regression test pinning the Sprint 9.1 bug surface.

Purpose
-------
Sprint 9.1's flat-cell attestation classified 24 cells as
``controller_rank_invariant``: (ri_inflate, ri_deflate) on cdl_a
across every strength, every seed, and all three baselines. The
attestation diagnosed the symptom; this test pins the cause.

This module asserts the present-day (pre-Sprint-9.2) behavior of
the four-gap bug surface so that any change to that surface is
deliberate, reviewed, and accompanied by an explicit choice
about which baseline (or all three) should now consume reported
RI. Concretely, it asserts that the controllers explicitly drop
``rank``, that the runner passes the channel-side rank rather
than ``attacked.ri``, that the BLER abstraction is rank-agnostic,
and that no precoder-mismatch model exists.

This test is expected to PASS on the v1.1 codebase. After
Sprint 9.2 lands, this test is expected to FAIL on its
load-bearing assertions (with the Sprint 9.2 refactor providing
new positive-direction tests at
``tests/integration/test_harness_rank_propagation.py``).

The test is therefore a Sprint 9.2 gate signal: pre-fix it
passes (confirming the bug surface as diagnosed); post-fix it
fails (confirming the fix landed); the regression contract is
that after Sprint 9.2 lands, the test is moved to
``tests/integration/test_v11_byte_equality_under_ignore_report.py``
and the ``rank_selection_policy="ignore_report"`` policy is
asserted to reproduce these exact byte-equalities. See
DEVELOPMENT.md Sprint 9.2 Phase G7 for the full contract.

Usage
-----
From the repo root with the wheatley-csi conda env active::

    pytest tests/unit/test_sprint_9_1_bug_surface.py -v

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

# These imports follow the conftest.py path discipline used elsewhere
# in tests/integration/.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))


# ---------------------------------------------------------------------------
# Gap A: controllers explicitly del rank
# ---------------------------------------------------------------------------


class TestGapAControllersIgnoreRank:
    """Gap A: every baseline controller's select_mcs explicitly del's rank.

    The bug is documented in the source code itself: each controller's
    select_mcs() opens with a ``del`` statement that drops the rank
    argument. The tests below assert that the source bytes contain the
    del statement (the most stable signal that the bug is present;
    behavioral tests would also work but are heavier).

    The three baselines exposed by ``src/link_adaptation/salad.py`` are:

    * ``SALADLinkAdapter`` -- vanilla CQI-agnostic SALAD
    * ``SALADCQILinkAdapter`` -- the CQI-augmented variant
      (subclasses SALADLinkAdapter, overrides select_mcs)
    * ``SALADOLLAAdapter`` -- the optional OLLA composition variant
      used by the directional-RUE integration test

    Note the class name is ``SALADCQILinkAdapter`` (no "With"); the
    earlier prerelease draft of this test referenced a
    ``SALADWithCQILinkAdapter`` symbol that does not exist in the
    codebase.
    """

    def test_olla_select_mcs_dels_rank(self) -> None:
        from link_adaptation.olla import OLLALinkAdapter

        src = inspect.getsource(OLLALinkAdapter.select_mcs)
        assert "del rank" in src, (
            "OLLA.select_mcs should currently contain 'del rank' "
            "(Gap A); if this assertion fails, either the fix landed "
            "or the source pattern changed. Both cases require this "
            "test to be moved to test_v11_byte_equality_under_"
            "ignore_report.py per Sprint 9.2 G7."
        )

    def test_salad_select_mcs_dels_rank(self) -> None:
        from link_adaptation.salad import SALADLinkAdapter

        src = inspect.getsource(SALADLinkAdapter.select_mcs)
        assert "del " in src and "rank" in src, (
            "SALAD.select_mcs should currently 'del' rank (Gap A); "
            "see test_olla_select_mcs_dels_rank for the contract."
        )

    def test_salad_cqi_select_mcs_dels_rank(self) -> None:
        # Note: class is SALADCQILinkAdapter, not SALADWithCQILinkAdapter.
        # SALAD-CQI subclasses SALADLinkAdapter and overrides select_mcs
        # to add the gamma_rep offset on top of the inherited
        # gamma_tilde update path; the rank-discarding pattern is
        # preserved.
        from link_adaptation.salad import SALADCQILinkAdapter

        src = inspect.getsource(SALADCQILinkAdapter.select_mcs)
        assert (
            "del " in src and "rank" in src
        ), "SALAD-CQI.select_mcs should currently 'del' rank (Gap A)."

    def test_salad_olla_adapter_select_mcs_dels_rank(self) -> None:
        # SALADOLLAAdapter is the third variant exported by salad.py
        # (the OLLA composition used by the directional-RUE integration
        # test). It also dels rank.
        from link_adaptation.salad import SALADOLLAAdapter

        src = inspect.getsource(SALADOLLAAdapter.select_mcs)
        assert "del " in src and "rank" in src, (
            "SALADOLLAAdapter.select_mcs should currently 'del' rank "
            "(Gap A); this catches the third variant in salad.py "
            "alongside SALADLinkAdapter and SALADCQILinkAdapter."
        )


# ---------------------------------------------------------------------------
# Gap B: runner passes channel-ground-truth rank, not attacked.ri
# ---------------------------------------------------------------------------


class TestGapBRunnerPlumbing:
    """Gap B: offline_runner.step() passes UEContext.rank, not attacked.ri.

    The runner's select_mcs call uses rank=int(rank) where rank is the
    function-level parameter (sourced from UEContext.rank, which in
    turn comes from the channel YAML's ue_rank). The attacked.ri
    field on the CSIReport is correctly populated by the RI inflation
    operator but is never read for any control decision; it is only
    recorded into the trace's ri_attacked column.
    """

    def test_runner_step_uses_function_rank_not_attacked_ri(self) -> None:
        from harness.offline_runner import step

        src = inspect.getsource(step)
        # The bug signature: rank=int(rank) in the controller call.
        # If the fix lands, this should be replaced with a call that
        # references attacked.ri or per_layer_sinr_db.
        assert "rank=int(rank)" in src, (
            "offline_runner.step should currently call "
            "controller.select_mcs(..., rank=int(rank)) where 'rank' "
            "is the function-level parameter from UEContext (Gap B); "
            "if this assertion fails, the Sprint 9.2 fix has landed "
            "and this test should be migrated to "
            "test_v11_byte_equality_under_ignore_report.py."
        )
        # The bug signature is also visible in the ABSENCE of any
        # reference to attacked.ri in any control-decision context.
        # The only attacked.ri reference today is in the record-
        # construction block (line 1037).
        attacked_ri_references = src.count("attacked.ri")
        # Tolerate up to 2 occurrences (record construction may stamp
        # ri_attacked=int(attacked.ri) once or twice across schema
        # extensions). The contract is that none of those references
        # feeds a control decision.
        assert attacked_ri_references <= 2, (
            f"offline_runner.step references attacked.ri "
            f"{attacked_ri_references} times; the bug-surface "
            "contract is at most 2 (record-construction only). If "
            "this count is higher, a partial fix may be in flight."
        )


# ---------------------------------------------------------------------------
# Gap C: BLER model is rank-agnostic
# ---------------------------------------------------------------------------


class TestGapCBlerModelRankAgnostic:
    """Gap C: salad_bler_db takes only (sinr_db, sigmoid_params, mcs).

    The BLER abstraction has no per-layer SINR scaling. The MILCOM
    "overlapping beams" / "rank/precoder mismatch" mechanism cannot
    manifest because the harness has no notion of per-layer effective
    SINR.
    """

    def test_salad_bler_db_signature_excludes_rank(self) -> None:
        from link_adaptation.bler_curves import salad_bler_db

        sig = inspect.signature(salad_bler_db)
        rank_params = [p for p in sig.parameters if "rank" in p.lower()]
        assert not rank_params, (
            f"salad_bler_db should currently have no rank-related "
            f"parameter (Gap C); got {rank_params}. If this "
            "assertion fails, Sprint 9.2 Stage 4c "
            "(compute_per_layer_sinr_db) has landed and the "
            "regression contract should be moved per G7."
        )

    @pytest.mark.xfail(
        reason=(
            "Sprint 9.2 closed Gap C: compute_per_layer_sinr_db now "
            "exists in link_adaptation.bler_curves. This assertion is "
            "preserved as a historical record of the v1.1 bug surface; "
            "the post-fix archive lives in "
            "tests/integration/test_v11_byte_equality_under_ignore_report.py"
            "::TestSprint91BugSurfacePostFix."
        ),
        strict=True,
    )
    def test_no_per_layer_sinr_helper_exists(self) -> None:
        import link_adaptation.bler_curves as bler_curves

        # Sprint 9.2 introduces compute_per_layer_sinr_db; pre-fix
        # this symbol should not exist.
        assert not hasattr(bler_curves, "compute_per_layer_sinr_db"), (
            "bler_curves.compute_per_layer_sinr_db should not exist "
            "pre-Sprint-9.2 (Gap C); if this assertion fails, the "
            "Stage 4c helper has landed."
        )


# ---------------------------------------------------------------------------
# Gap D: PMI has no precoder-mismatch model
# ---------------------------------------------------------------------------


class TestGapDNoPrecoderModel:
    """Gap D: no precoder module exists in src/link_adaptation/.

    PMI is recorded by the runner but has no downstream consumer. The
    paper Sec. III claim of "per-layer SINR deficits and BLER spikes
    even when the rank and SINR report appear plausible" under PMI
    randomization is unobservable in v1.1.

    Sprint 9.2 introduces the 3GPP-faithful precoder model -- a
    full type-I single-panel codebook (TS 38.214 Sec. 5.2.2.2) with
    per-channel preferred precoders computed from the channel
    covariance matrix. Pre-Sprint-9.2 neither the codebook module
    nor the precoder helper exists.
    """

    @pytest.mark.xfail(
        reason=(
            "Sprint 9.2 closed Gap D: link_adaptation.precoder is now "
            "importable. This assertion is preserved as a historical "
            "record of the v1.1 bug surface; the post-fix archive "
            "lives in tests/integration/"
            "test_v11_byte_equality_under_ignore_report.py"
            "::TestSprint91BugSurfacePostFix."
        ),
        strict=True,
    )
    def test_no_precoder_module_exists(self) -> None:
        with pytest.raises(ImportError):
            import link_adaptation.precoder  # noqa: F401

    @pytest.mark.xfail(
        reason=(
            "Sprint 9.2 closed Gap D: link_adaptation.codebook is now "
            "importable. This assertion is preserved as a historical "
            "record of the v1.1 bug surface; the post-fix archive "
            "lives in tests/integration/"
            "test_v11_byte_equality_under_ignore_report.py"
            "::TestSprint91BugSurfacePostFix."
        ),
        strict=True,
    )
    def test_no_codebook_module_exists(self) -> None:
        # Sprint 9.2's 3GPP-faithful scope introduces a separate
        # codebook module (W matrix construction from TS 38.214).
        # Pre-fix this should not exist.
        with pytest.raises(ImportError):
            import link_adaptation.codebook  # noqa: F401

    def test_no_precoder_mismatch_helper_exists(self) -> None:
        import link_adaptation.bler_curves as bler_curves

        assert not hasattr(bler_curves, "compute_precoder_mismatch_db"), (
            "bler_curves.compute_precoder_mismatch_db should not "
            "exist pre-Sprint-9.2 (Gap D); if this assertion fails, "
            "the Stage 4b helper has landed."
        )


# ---------------------------------------------------------------------------
# Cross-validation: control case (HARQ tampering does work)
# ---------------------------------------------------------------------------


class TestControlCaseHarqTamperingWorks:
    """Cross-validation: HARQ tampering is correctly plumbed.

    This is the control case for the diagnosis. If this test fails,
    the diagnosis is wrong and the bug surface is broader than
    Sprint 9.2 anticipates.
    """

    def test_runner_step_consumes_apply_harq_result(self) -> None:
        from harness.offline_runner import step

        src = inspect.getsource(step)
        # HARQ tampering correctly feeds back into state.last_harq_feedback
        # via apply_harq. The next slot's controller sees the perturbed
        # value through state.last_harq_feedback.
        assert "injector.attack.apply_harq" in src, (
            "offline_runner.step should call injector.attack.apply_harq "
            "(HARQ tampering control case); if this assertion fails, "
            "the HARQ plumbing has regressed and the four-gap "
            "diagnosis is no longer scoped correctly."
        )
        assert "state.last_harq_tampered" in src or "next_harq_tampered" in src, (
            "offline_runner.step should record the harq-tampered "
            "outcome into state for the next slot's controller call."
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
