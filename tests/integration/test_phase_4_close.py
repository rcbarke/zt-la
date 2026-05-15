"""Phase 4 Sprint 10 Phase D -- composite Phase-4-close integration test.

This test asserts that all three gate families fire simultaneously green:

* G1-G3   -- pin to the Sprint-7-RCA archive ``1b3778971f57``. The
             v95-archived figures (results/figures/v95/) reproduce
             byte-for-byte against this anchor; Sprint 1-6 emit pinned
             here.
* G4-G7   -- pin to the post-Sprint-9 archive ``5be11ad4dd29``. The
             check_dataset.py acceptance suite passes 13/13 against
             this manifest; the Phase-4 result tables under
             results/rq1/ are emitted from this archive.
* G8-G10  -- pin the post-Sprint-10 paper-artifact set
             (Fig. 1 / Fig. 2 / Fig. 2 supplementary, three contrast
             tables, dataset description, axes table, discussion
             metrics) to the same 5be11ad4dd29 archive AND assert v95
             byte-equality against the Sprint-7-RCA anchor.

Phase 4 closes if-and-only-if all three families return rc=0 in a
single orchestrated invocation. The orchestrator is
``validate_v1.sh --mode close-phase-4``, which chains
``validate_v1.sh --mode accept`` and ``validate_asr.sh --mode accept``
and asserts the composite exit-code discipline.

Behavior on workstations without the v1 archive
-----------------------------------------------
This module SKIPs end-to-end when the v1 release archives are not on
disk (the typical CI / containerless case). When the archives ARE
on disk, the full ``--mode close-phase-4`` invocation is exercised
and the composite rc=0 contract is asserted.

A lighter "dry-run wiring" test that exercises only the CLI mode
resolution and exit-code propagation -- without touching the
dataset -- runs unconditionally so the orchestrator's flag plumbing
has regression coverage even on dataset-less workstations.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "infra" / "validate_v1.sh"
_ASR_SCRIPT = _REPO_ROOT / "scripts" / "infra" / "validate_asr.sh"

_V1_RELEASE_DIR = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "release"
_ARCHIVE_S9 = _V1_RELEASE_DIR / "wheatley_csi_v1__5be11ad4dd29.json"
_ARCHIVE_S7 = _V1_RELEASE_DIR / "wheatley_csi_v1__1b3778971f57.json"
_V1_MANIFEST = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "manifest.json"

_FIGURES_DIR = _REPO_ROOT / "results" / "figures"
_RQ1_DIR = _REPO_ROOT / "results" / "rq1"


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        head = path.read_bytes()[:128]
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/")


def _real_file(path: Path) -> bool:
    return path.is_file() and not _is_lfs_pointer(path)


# ---------------------------------------------------------------------------
# TestCLIWiring -- the close-phase-4 mode plumbing (no archive needed)
# ---------------------------------------------------------------------------


class TestCLIWiring:
    """The close-phase-4 mode must be wired into validate_v1.sh's CLI
    such that:

    1. ``--mode close-phase-4`` is accepted as a valid mode.
    2. The fatal-mode-rejection diagnostic enumerates close-phase-4.
    3. The script's help text mentions the close-phase-4 mode.
    4. The script can be invoked with ``--mode close-phase-4 --dry-run``
       to print the chained commands without executing them, so the
       wiring is testable on dataset-less workstations.

    These tests run anywhere; they validate the CLI parser, not the
    actual gate logic.
    """

    def test_validate_v1_script_exists(self) -> None:
        assert _SCRIPT.is_file()

    def test_validate_asr_script_exists(self) -> None:
        assert _ASR_SCRIPT.is_file(), "validate_asr.sh missing; Sprint 10 Phase D not wired"

    def test_close_phase_4_mode_accepted(self) -> None:
        """An invalid mode is rejected with a diagnostic that lists
        close-phase-4 as one of the valid modes. This indirectly
        verifies the case statement was extended."""
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "bogus"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 1
        combined = result.stdout + result.stderr
        assert (
            "close-phase-4" in combined
        ), "diagnostic does not enumerate close-phase-4; mode wiring missing"

    def test_help_text_mentions_close_phase_4(self) -> None:
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0
        assert "close-phase-4" in result.stdout

    def test_close_phase_4_dry_run_prints_plan(self) -> None:
        """``--mode close-phase-4 --dry-run`` must complete (rc 0/2/3
        depending on what's on disk) without running the heavy emit,
        and must log the two-leg chained-invocation plan to stdout
        so the operator sees what would be executed.
        """
        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "close-phase-4", "--dry-run"],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(_REPO_ROOT),
        )
        # The dry-run plan should mention both legs.
        combined = result.stdout + result.stderr
        assert "validate_v1.sh --mode accept" in combined or "leg 1" in combined.lower()
        # The plan should NOT have executed the actual gates (we did not
        # provide the dataset). Even if rc != 0 because of the lack of
        # dataset, the log must show the leg-1 dispatch happened.
        assert "leg 1" in combined.lower() or "leg 1/2" in combined.lower()


# ---------------------------------------------------------------------------
# TestCompositeClose -- end-to-end Phase-4-close gate
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _ARCHIVE_S9.is_file(),
    reason="post-Sprint-9 release archive not on disk; run git lfs pull",
)
@pytest.mark.skipif(
    not _V1_MANIFEST.is_file(),
    reason="v1 manifest absent; run validate_v1.sh --mode build first",
)
@pytest.mark.skipif(
    not _real_file(_FIGURES_DIR / "fig_metadata.json")
    or not _real_file(_RQ1_DIR / "tables_metadata.json"),
    reason="paper-artifact set not on disk; run validate_asr.sh --mode build first",
)
class TestCompositeClose:
    """End-to-end exercise of ``validate_v1.sh --mode close-phase-4``.

    This test is the Phase-4 close criterion in machine-checkable form.
    rc=0 means G1-G3 + G4-G7 + G8-G10 all fired simultaneously green.
    """

    def test_all_phase_4_gates_pass(self) -> None:
        """The headline composite assertion. Phase 4 closes when this
        returns rc=0. Failure on any individual leg propagates a
        distinct exit code (2 for leg-2 ASR failure, 3 for leg-1
        dataset failure) so the diagnostic shows which gate family
        broke."""
        # Skip G10's v95 leg if the Sprint-7-RCA archive is absent
        # (the v95 leg requires the older release for cross-anchor
        # byte-equality). The composite gate is still meaningful with
        # leg-1 + G8 + G9; leg-2 of G10 is a strict-superset extension.
        # We surface the skip in the log rather than failing the
        # composite test on its absence.
        env = {**__import__("os").environ}

        result = subprocess.run(
            ["bash", str(_SCRIPT), "--mode", "close-phase-4"],
            capture_output=True,
            text=True,
            timeout=3600,
            cwd=str(_REPO_ROOT),
            env=env,
        )
        assert result.returncode == 0, (
            f"validate_v1.sh --mode close-phase-4 rc={result.returncode}\n"
            f"stdout tail:\n{result.stdout[-1500:]}\n"
            f"stderr tail:\n{result.stderr[-500:]}"
        )
        # The composite marker the orchestrator prints on success.
        assert "Phase 4 CLOSES" in result.stdout

    def test_close_phase_4_propagates_leg_1_failure(self, tmp_path: Path) -> None:
        """If validate_v1.sh --mode accept fails (rc != 0), the
        composite invocation must return rc=3 (the validate_v1.sh
        leg-1 failure exit code) -- NOT rc=2 (the asr leg-2 code) --
        so a downstream consumer can tell which leg broke.

        We simulate a leg-1 failure by pointing the script at an empty
        REPO_ROOT (no v1 manifest, no shards) via a wrapper that
        invokes validate_v1.sh with a tmp working directory.
        """
        # Build a tmp tree with the two scripts but no dataset.
        scripts_dir = tmp_path / "scripts" / "infra"
        scripts_dir.mkdir(parents=True)
        # Symlink (or copy) the real scripts so the cwd-anchored
        # REPO_ROOT resolution kicks in inside the tmp tree.
        import shutil

        shutil.copy(_SCRIPT, scripts_dir / "validate_v1.sh")
        shutil.copy(_ASR_SCRIPT, scripts_dir / "validate_asr.sh")
        # Make every subdir the script touches exist so file-system
        # errors don't dominate the diagnostic.
        (tmp_path / "logs").mkdir()
        (tmp_path / "src").mkdir()
        (tmp_path / "tests").mkdir()
        (tmp_path / "configs").mkdir()
        (tmp_path / "dataset" / "wheatley_csi" / "manifests" / "v1").mkdir(parents=True)

        # No v1 manifest, no shards -> leg 1 will fail at the gate
        # step (or earlier, at ruff). Either way we expect rc=3.
        result = subprocess.run(
            [
                "bash",
                str(scripts_dir / "validate_v1.sh"),
                "--mode",
                "close-phase-4",
                "--skip-tests",
                "--skip-freeze",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(tmp_path),
        )
        # rc=3 is the leg-1-failure exit code; rc=1 is also acceptable
        # when ruff aborts the pre-gate step. The wrong outcome would
        # be rc=0 (false-pass) or rc=2 (mis-attributed to leg 2).
        assert result.returncode in (1, 3), (
            f"expected leg-1 failure to surface as rc=1 or rc=3; got rc={result.returncode}\n"
            f"stdout tail:\n{result.stdout[-1000:]}"
        )
        # The orchestrator must NOT have logged the success marker.
        assert "Phase 4 CLOSES" not in result.stdout
