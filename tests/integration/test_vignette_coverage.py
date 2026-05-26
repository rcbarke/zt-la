"""Phase ASR Analysis Sprint D -- vignette coverage acceptance gates.

This file tests :mod:`validation.vignette_coverage` (Sprint D's
inverse-coverage check) at three layers:

1. **Synthetic fixtures.** Forward and inverse checks on
   hand-rolled YAMLs covering the four corner cases (resolved,
   orphan, non-supp-covered, supp-only-covered).

2. **Byte-stable JSON.** A two-emit comparison via :mod:`filecmp`
   to confirm the file round-trips byte-equally (the Sprint D
   contract that aligns with ASR-G5).

3. **Live registry.** ``TestLiveRegistry`` runs against the actual
   ``configs/paper/vignettes.yaml`` and
   ``configs/paper/claim_anchor_map.yaml`` shipped in the repo.
   This is the Sprint D top-level acceptance gate: no orphan
   vignettes, no dead claims, both directions clean.

4. **Close orchestration.** ``TestCloseOrchestration`` smoke-tests
   :code:`bash scripts/infra/validate_v1.sh --mode close-phase-asr`
   to confirm the case-branch and leg-chaining wiring are intact.
   The test skips gracefully on minimal environments where the
   inner accept-mode legs cannot run (e.g. no h5py).
"""

from __future__ import annotations

import filecmp
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from validation.vignette_coverage import (  # noqa: E402
    SCHEMA_VERSION,
    ClaimCoverageVerdict,
    VignetteCoverageResult,
    VignetteCoverageVerdict,
    check_vignette_coverage,
    main,
    write_coverage_payload,
)

# ---------------------------------------------------------------------------
# Synthetic fixture helpers
# ---------------------------------------------------------------------------


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _registry_yaml(*entries: str) -> str:
    """Wrap entries in the minimal vignette-registry YAML envelope.

    Each entry is a top-level YAML block keyed under ``vignettes:``.
    The orchestrator does not enforce a particular schema_version
    here; Sprint D's coverage check only consumes ``vignette_id``,
    ``paper_claim_id``, and ``supplementary``.
    """
    body = "\n".join(entries)
    return f"schema_version: asr_vig.v1\nvignettes:\n{body}\n"


def _claim_map_yaml(*entries: str) -> str:
    body = "\n".join(entries)
    return f"claims:\n{body}\n"


def _vignette_entry(
    vignette_id: str,
    paper_claim_id: str,
    *,
    supplementary: bool = False,
) -> str:
    return (
        f"  - vignette_id: {vignette_id}\n"
        f"    paper_claim_id: {paper_claim_id}\n"
        f"    supplementary: {'true' if supplementary else 'false'}\n"
    )


def _claim_entry(
    claim_id: str,
    *,
    section: str = "VII.A",
    anchor_key_path: str = "vignette_coverage.placeholder",
    mechanism_required: bool | None = None,
) -> str:
    parts = [
        f"  - claim_id: {claim_id}",
        f"    section: {section}",
        f"    anchor_key_path: {anchor_key_path}",
    ]
    if mechanism_required is not None:
        parts.append(f"    mechanism_required: {'true' if mechanism_required else 'false'}")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Forward check
# ---------------------------------------------------------------------------


class TestForwardCheck:
    """Every vignette's paper_claim_id must resolve in the claim map."""

    def test_all_vignettes_resolve(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(
                _vignette_entry("v1", "VII.A.alpha"),
                _vignette_entry("v2", "VII.B.beta"),
            ),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A"),
                _claim_entry("VII.B.beta", section="VII.B"),
            ),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.forward_passed is True
        assert all(v.claim_resolved for v in result.vignette_verdicts)
        # vignette_verdicts sorted by vignette_id for stable diff.
        assert [v.vignette_id for v in result.vignette_verdicts] == ["v1", "v2"]

    def test_orphan_vignette_fails_forward(self, tmp_path: Path) -> None:
        """An orphan paper_claim_id flips forward_passed to False."""
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(
                _vignette_entry("v1", "VII.A.alpha"),
                _vignette_entry("v2", "VII.X.does_not_exist"),
            ),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(_claim_entry("VII.A.alpha", section="VII.A")),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.forward_passed is False
        assert result.passed is False
        orphan = next(v for v in result.vignette_verdicts if v.vignette_id == "v2")
        assert orphan.claim_resolved is False
        assert orphan.paper_claim_id == "VII.X.does_not_exist"


# ---------------------------------------------------------------------------
# Inverse check
# ---------------------------------------------------------------------------


class TestInverseCheck:
    """Every mechanism_required claim must have a non-supp vignette."""

    def test_claim_with_one_non_supp_vignette_passes(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(_vignette_entry("v1", "VII.A.alpha", supplementary=False)),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.inverse_passed is True
        assert result.passed is True
        assert len(result.claim_verdicts) == 1
        cv = result.claim_verdicts[0]
        assert cv.passed is True
        assert cv.n_non_supplementary_vignettes == 1
        assert cv.referencing_vignettes == (("v1", False),)

    def test_claim_with_only_supp_vignettes_fails(self, tmp_path: Path) -> None:
        """A mechanism_required claim covered only by supplementary
        vignettes is a dead inverse-coverage entry and must fail."""
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(_vignette_entry("v1", "VII.A.alpha", supplementary=True)),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.inverse_passed is False
        assert result.passed is False
        cv = result.claim_verdicts[0]
        assert cv.passed is False
        assert cv.n_non_supplementary_vignettes == 0
        # The supp vignette is still recorded in referencing_vignettes;
        # the count, not the membership, is what gates the verdict.
        assert cv.referencing_vignettes == (("v1", True),)

    def test_claim_without_mechanism_required_not_evaluated(self, tmp_path: Path) -> None:
        """Claims that omit ``mechanism_required`` (or set it false) are
        excluded from the inverse check; they may have zero vignettes
        without failing Sprint D."""
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(_vignette_entry("v1", "VII.A.alpha")),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                # Required and covered.
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
                # No mechanism_required flag: excluded from inverse check.
                _claim_entry("III.A.background", section="III.A"),
                # Explicit false: also excluded.
                _claim_entry(
                    "III.B.optional",
                    section="III.B",
                    mechanism_required=False,
                ),
            ),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.passed is True
        # Only the one mechanism_required claim is in claim_verdicts.
        assert len(result.claim_verdicts) == 1
        assert result.claim_verdicts[0].claim_id == "VII.A.alpha"

    def test_non_supp_plus_supp_passes(self, tmp_path: Path) -> None:
        """The live olla_phase_transition case: a non-supp vignette plus
        a supplementary vignette together satisfy the inverse check."""
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(
                _vignette_entry("v_main", "VII.B.X", supplementary=False),
                _vignette_entry("v_supp", "VII.B.X", supplementary=True),
            ),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.B.X", section="VII.B", mechanism_required=True),
            ),
        )

        result = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )

        assert result.passed is True
        cv = result.claim_verdicts[0]
        assert cv.n_non_supplementary_vignettes == 1
        # Both vignettes are listed; sorted by vignette_id.
        assert cv.referencing_vignettes == (("v_main", False), ("v_supp", True))


# ---------------------------------------------------------------------------
# Byte-stable JSON
# ---------------------------------------------------------------------------


class TestByteStableJson:
    """The emitted JSON round-trips byte-equally on a second emit."""

    def test_output_is_byte_stable_across_two_emits(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(
            registry,
            _registry_yaml(
                _vignette_entry("v1", "VII.A.alpha"),
                _vignette_entry("v2", "VII.B.beta", supplementary=True),
                _vignette_entry("v3", "VII.B.beta"),
            ),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
                _claim_entry("VII.B.beta", section="VII.B", mechanism_required=True),
            ),
        )

        out1 = tmp_path / "vignette_coverage_1.json"
        out2 = tmp_path / "vignette_coverage_2.json"

        r1 = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )
        write_coverage_payload(r1.payload, out1)
        r2 = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )
        write_coverage_payload(r2.payload, out2)

        assert filecmp.cmp(
            out1, out2, shallow=False
        ), "vignette_coverage.json must be byte-stable across two emits"

        # Sanity: the JSON parses and the schema_version is the Sprint D pin.
        with open(out1, encoding="utf-8") as f:
            doc = json.load(f)
        assert doc["schema_version"] == SCHEMA_VERSION
        assert doc["passed"] is True

    def test_trailing_newline_present(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        _write_text(registry, _registry_yaml(_vignette_entry("v1", "VII.A.alpha")))
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )
        out = tmp_path / "coverage.json"
        r = check_vignette_coverage(
            vignette_registry_path=registry,
            claim_anchor_map_path=claim_map,
        )
        write_coverage_payload(r.payload, out)
        text = out.read_text(encoding="utf-8")
        assert text.endswith("\n"), "byte-stable JSON contract requires trailing newline"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    """The :func:`main` entry point returns 0 on pass, 1 on fail."""

    def test_cli_returns_0_on_pass(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        out = tmp_path / "coverage.json"
        _write_text(registry, _registry_yaml(_vignette_entry("v1", "VII.A.alpha")))
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )

        rc = main(
            [
                "--vignette-registry",
                str(registry),
                "--claim-anchor-map",
                str(claim_map),
                "--output",
                str(out),
                "--quiet",
            ]
        )
        assert rc == 0
        assert out.is_file(), "CLI must emit the JSON in default mode"

    def test_cli_returns_1_on_inverse_fail(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        out = tmp_path / "coverage.json"
        # Only a supplementary vignette: inverse check fails.
        _write_text(
            registry,
            _registry_yaml(_vignette_entry("v1", "VII.A.alpha", supplementary=True)),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )

        rc = main(
            [
                "--vignette-registry",
                str(registry),
                "--claim-anchor-map",
                str(claim_map),
                "--output",
                str(out),
                "--quiet",
            ]
        )
        assert rc == 1
        # Even on failure, the JSON is still written; the orchestrator
        # uses it for diagnostics.
        assert out.is_file()

    def test_cli_returns_1_on_forward_fail(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        out = tmp_path / "coverage.json"
        _write_text(
            registry,
            _registry_yaml(_vignette_entry("v1", "VII.X.missing_claim")),
        )
        _write_text(
            claim_map,
            _claim_map_yaml(_claim_entry("VII.A.alpha", section="VII.A")),
        )

        rc = main(
            [
                "--vignette-registry",
                str(registry),
                "--claim-anchor-map",
                str(claim_map),
                "--output",
                str(out),
                "--quiet",
            ]
        )
        assert rc == 1

    def test_cli_check_only_does_not_write(self, tmp_path: Path) -> None:
        registry = tmp_path / "vignettes.yaml"
        claim_map = tmp_path / "claim_anchor_map.yaml"
        out = tmp_path / "coverage.json"
        _write_text(registry, _registry_yaml(_vignette_entry("v1", "VII.A.alpha")))
        _write_text(
            claim_map,
            _claim_map_yaml(
                _claim_entry("VII.A.alpha", section="VII.A", mechanism_required=True),
            ),
        )

        rc = main(
            [
                "--vignette-registry",
                str(registry),
                "--claim-anchor-map",
                str(claim_map),
                "--output",
                str(out),
                "--check-only",
                "--quiet",
            ]
        )
        assert rc == 0
        assert not out.exists(), "--check-only must not write the output JSON"


# ---------------------------------------------------------------------------
# Live registry (the Sprint D acceptance gate)
# ---------------------------------------------------------------------------


class TestLiveRegistry:
    """Run the coverage check against the shipped repository YAMLs.

    This is the Sprint D top-level acceptance gate: the workstation
    must keep ``configs/paper/vignettes.yaml`` and
    ``configs/paper/claim_anchor_map.yaml`` mutually consistent.
    """

    _REGISTRY = _REPO_ROOT / "configs" / "paper" / "vignettes.yaml"
    _CLAIM_MAP = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"

    def test_files_present(self) -> None:
        """Both YAMLs must be on disk for any of the Sprint D gates."""
        assert self._REGISTRY.is_file(), f"missing {self._REGISTRY}"
        assert self._CLAIM_MAP.is_file(), f"missing {self._CLAIM_MAP}"

    def test_no_orphans_no_dead_claims(self) -> None:
        """Forward and inverse checks both pass on the live registry."""
        result = check_vignette_coverage(
            vignette_registry_path=self._REGISTRY,
            claim_anchor_map_path=self._CLAIM_MAP,
        )
        if not result.passed:
            orphans = [v for v in result.vignette_verdicts if not v.claim_resolved]
            dead = [c for c in result.claim_verdicts if not c.passed]
            pytest.fail(
                "Sprint D vignette coverage failed against the live registry: "
                f"{len(orphans)} orphan vignette(s), {len(dead)} dead claim(s). "
                f"Orphans: "
                f"{[(v.vignette_id, v.paper_claim_id) for v in orphans]}; "
                f"dead claims: {[c.claim_id for c in dead]}"
            )

    def test_section_vii_headline_claims_are_mechanism_required(self) -> None:
        """Sprint D contract: every Section VII headline claim in
        claim_anchor_map.yaml carries ``mechanism_required: true``.
        The Sprint D inverse check then guarantees each has a
        non-supplementary vignette.
        """
        import yaml  # type: ignore[import-untyped]

        with open(self._CLAIM_MAP, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        vii_claims = [c for c in doc["claims"] if c["claim_id"].startswith("VII.")]
        assert len(vii_claims) >= 1, "expected at least one Section VII claim"
        for claim in vii_claims:
            assert claim.get("mechanism_required") is True, (
                f"Section VII claim {claim['claim_id']!r} must carry "
                "mechanism_required: true after Sprint D"
            )

    def test_g11_skips_vignette_coverage_anchors(self) -> None:
        """G11's Sprint D delegation: claims whose anchor_key_path
        starts with ``vignette_coverage.`` are SKIPPED, not evaluated.
        """
        from validation.claim_coverage import _verify_claim

        verdict = _verify_claim(
            {
                "claim_id": "VII.A.test",
                "section": "VII.A",
                "anchor_key_path": "vignette_coverage.VII.A.test",
                "mechanism_required": True,
            },
            {},  # empty discussion_metrics; would normally fail to resolve
        )
        assert verdict.skipped is True
        assert verdict.passed is True
        assert "delegated to Sprint D" in verdict.failure_reason


# ---------------------------------------------------------------------------
# Close orchestration smoke test
# ---------------------------------------------------------------------------


class TestCloseOrchestration:
    """Smoke test for ``validate_v1.sh --mode close-phase-asr``.

    On Ryan's host (h5py + sionna + the v1 archive on disk), the
    composite returns rc=0 and ``Phase ASR Analysis CLOSES`` lands
    in the log. On minimal CI environments (no h5py), the inner
    accept-mode legs cannot fully execute even under --dry-run
    (validate_v1.sh has inline h5py heredocs in Step 4 that are
    not wrapped in the ``run`` helper, a pre-Sprint-D limitation).
    On those environments we still assert the case-branch fires
    and leg 1 is invoked; the full close is exercised on the host.
    """

    _SCRIPT = _REPO_ROOT / "scripts" / "infra" / "validate_v1.sh"

    def test_script_exists(self) -> None:
        assert self._SCRIPT.is_file()

    def test_help_text_lists_close_phase_asr(self) -> None:
        result = subprocess.run(
            ["bash", str(self._SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0
        assert "close-phase-asr" in result.stdout

    def test_invalid_mode_rejected(self) -> None:
        result = subprocess.run(
            ["bash", str(self._SCRIPT), "--mode", "close-phase-typo"],
            capture_output=True,
            text=True,
            timeout=15,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 1
        combined = result.stdout + result.stderr
        # Error message must enumerate the four valid modes.
        assert "close-phase-asr" in combined
        assert "close-phase-typo" in combined

    def test_close_phase_asr_orchestration(self) -> None:
        """Run the composite under --dry-run.

        On the live host, rc=0 and the closing banner appears. On
        minimal envs, we still expect the case-branch to fire and
        leg 1 to be invoked; the full close is only exercised when
        h5py + the v1 archive are present, so we skip the rc=0
        assertion in that case.
        """
        result = subprocess.run(
            [
                "bash",
                str(self._SCRIPT),
                "--mode",
                "close-phase-asr",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(_REPO_ROOT),
        )
        combined = result.stdout + result.stderr
        # Case-branch fired: the composite logged its chaining intent.
        assert "Phase ASR Analysis close: chaining" in combined, (
            "close-phase-asr branch did not fire:\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
        )
        assert "leg 1/3" in combined

        # On the live host (h5py installed AND v1 manifest on disk
        # AND the leg-2 / leg-3 downstream artifacts already emitted),
        # rc=0 and the closing banner appears. Otherwise the inner
        # legs may fail at a pre-Sprint-D step; we don't gate the
        # smoke test on that.
        #
        # Leg 2 (validate_asr.sh --mode accept) Step 3/3 (G11) reads
        # ``results/rq1/discussion_metrics.json`` and exits 2 if the
        # artifact is absent (it is produced by --mode build, not
        # --mode accept). Leg 3 (validate_asr_vignettes.sh) reads
        # ``results/rq1/`` artifacts in the same way. If those
        # artifacts are missing -- as on a fresh clone where only
        # the manifest + LFS shards have been pulled but
        # ``--mode build`` has not yet run -- the composite cannot
        # close, and asserting rc=0 would be spurious. The test
        # branch-fire assertions above (Phase ASR Analysis close:
        # chaining + leg 1/3) already confirmed the composite
        # dispatched correctly; the rc=0 assertion only fires when
        # the full pre-state is present.
        h5py_available = importlib.util.find_spec("h5py") is not None
        v1_manifest = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "manifest.json"
        discussion_metrics = _REPO_ROOT / "results" / "rq1" / "discussion_metrics.json"
        figures_discussion_metrics = _REPO_ROOT / "results" / "figures" / "discussion_metrics.json"
        discussion_metrics_available = (
            discussion_metrics.is_file() or figures_discussion_metrics.is_file()
        )
        if h5py_available and v1_manifest.is_file() and discussion_metrics_available:
            assert result.returncode == 0, (
                "live host: composite must return rc=0\n"
                f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
            )
            assert "Phase ASR Analysis CLOSES" in combined
        else:
            pytest.skip(
                "live archive prerequisites missing "
                f"(h5py_available={h5py_available}, "
                f"v1_manifest_exists={v1_manifest.is_file()}, "
                f"discussion_metrics_exists={discussion_metrics_available}); "
                "composite branch verified but full close not exercised"
            )


# ---------------------------------------------------------------------------
# Re-export sanity (catches accidental signature drift)
# ---------------------------------------------------------------------------


def test_public_surface_dataclasses_are_frozen() -> None:
    """Sprint D contract: every verdict dataclass is frozen so
    test-comparisons against tuple-of-verdicts patterns stay stable
    and a downstream caller cannot mutate a verdict in place.
    """
    for cls in (
        VignetteCoverageVerdict,
        ClaimCoverageVerdict,
        VignetteCoverageResult,
    ):
        params = cls.__dataclass_params__  # type: ignore[attr-defined]
        assert params.frozen is True, f"{cls.__name__} must be a frozen dataclass"
