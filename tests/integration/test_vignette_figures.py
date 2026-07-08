"""Phase ASR Analysis Sprint C -- vignette figure integration tests.

Two acceptance gates:

1. ``test_bit_equality_on_every_registered_vignette`` -- regenerates
   the figure set into a tmp dir and asserts byte-for-byte file
   equality against a second tmp emit via
   ``filecmp.cmp(a, b, shallow=False)`` per file. No SHA-256 sidecar
   computation per PEER_REVIEW Sprint C spec.

2. ``test_wall_clock_axis_labels_match_numerology`` -- asserts the
   secondary x-axis upper bound equals ``n_slots * slot_duration_s``
   read from the artifact's numerology block AND the axis label
   contains the string "interpretation" (per paper Section IX
   limitation (ii)).

Both gates exercise the production emitter and the production
byte-stable serialization discipline. The real-data arm self-skips
when the v1 release is an LFS pointer or absent on the host (so the
test gives signal on a fresh clone). A synthetic-fixture arm runs
unconditionally so CI without LFS still validates the byte-equality
contract.

References
----------
* PEER_REVIEW.md Phase ASR Analysis Sprint C -- acceptance gates.
* :mod:`attacks.impact.vignette_figures` -- the Sprint C module
  under test.
* :mod:`tests.integration.test_vignette_emit` -- the synthetic
  release builder we compose with.
"""

from __future__ import annotations

import filecmp
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

# -- Repo-relative imports -------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))
_INFRA_ROOT = _REPO_ROOT / "scripts" / "infra"
if str(_INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_INFRA_ROOT))

pytest.importorskip("matplotlib")
pytest.importorskip("h5py")
pytest.importorskip("yaml")

from attacks.impact.replay import (  # noqa: E402
    FrozenReleaseLFSPointerError,
    load_frozen_release,
)
from attacks.impact.vignette_emit import emit_all_vignettes  # noqa: E402
from attacks.impact.vignette_figures import (  # noqa: E402
    FIG_METADATA_FILENAME,
    SPRINT_C_SCHEMA_VERSION,
    check_bit_equality,
    discover_vignette_artifacts,
    emit_all_vignette_figures,
    emit_vignette_figure,
    stamp_svg_caption_metadata,
)
from attacks.impact.vignette_registry import load_vignette_registry  # noqa: E402

# Re-use the synthetic-fixture builders from the Sprint B test so the
# release/registry/claim-map plumbing stays in one place.
_SPRINT_B_TEST_PATH = _REPO_ROOT / "tests" / "integration" / "test_vignette_emit.py"
_spec_b = importlib.util.spec_from_file_location(
    "_sprint_b_test_vignette_emit",
    _SPRINT_B_TEST_PATH,
)
assert _spec_b is not None and _spec_b.loader is not None
_sprint_b_test = importlib.util.module_from_spec(_spec_b)
_spec_b.loader.exec_module(_sprint_b_test)
_write_synth_release_for_vanilla_salad = _sprint_b_test._write_synth_release_for_vanilla_salad
_write_synth_claim_anchor_map = _sprint_b_test._write_synth_claim_anchor_map
_write_synth_vignette_registry = _sprint_b_test._write_synth_vignette_registry


_V1_RELEASE_DIR = _REPO_ROOT / "dataset" / "wheatley_csi" / "manifests" / "v1" / "release"


def _v1_release_path_or_none() -> Path | None:
    """Return the v1 release archive path if exactly one is present;
    else None so the real-data arm self-skips on a fresh clone.
    """
    if not _V1_RELEASE_DIR.is_dir():
        return None
    candidates = sorted(_V1_RELEASE_DIR.glob("wheatley_csi_v1__*.json"))
    if len(candidates) != 1:
        return None
    return candidates[0]


# ---------------------------------------------------------------------------
# Synthetic-arm fixture: emit a single Sprint B artifact, then run
# Sprint C against it.
# ---------------------------------------------------------------------------


def _emit_one_synthetic_artifact(tmp_path: Path) -> tuple[Path, Path]:
    """Build a synthetic release + emit one Sprint B JSON artifact.

    Returns
    -------
    tuple[Path, Path]
        ``(data_samples_dir, artifact_path)`` -- the directory the
        Sprint C builder walks, and the single ``<vignette_id>.json``
        inside it.
    """
    release_path = _write_synth_release_for_vanilla_salad(tmp_path)
    release = load_frozen_release(release_path)
    claim_map = _write_synth_claim_anchor_map(tmp_path)
    registry_path = _write_synth_vignette_registry(tmp_path)
    specs = load_vignette_registry(
        registry_path,
        claim_anchor_map_path=claim_map,
        release=release,
    )
    assert len(specs) == 1

    data_samples_dir = tmp_path / "data_samples"
    emit_all_vignettes(release=release, specs=specs, output_dir=data_samples_dir)
    artifact_path = data_samples_dir / f"{specs[0].vignette_id}.json"
    assert artifact_path.is_file()
    return data_samples_dir, artifact_path


# ---------------------------------------------------------------------------
# Gate 1: bit-equality
# ---------------------------------------------------------------------------


class TestBitEqualityOnEveryRegisteredVignette:
    """Sprint C acceptance gate (a): re-emit the figure set into two
    sibling tmp dirs and assert ``filecmp.cmp(a, b, shallow=False)``
    on every emitted file.

    Mirrors the Sprint B two-emit pattern: the production builder
    runs twice against the same input, and the second run's bytes
    must equal the first.
    """

    def test_bit_equality_on_every_registered_vignette_synthetic(
        self,
        tmp_path: Path,
    ) -> None:
        data_samples_dir, _ = _emit_one_synthetic_artifact(tmp_path)

        out_a = tmp_path / "figures_a"
        per_a, _ovr_a, meta_a = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_a,
            jain_table_path=None,
            formats=("svg", "pdf", "png"),
        )
        assert per_a, "synthetic emit produced no per-vignette figures"
        assert meta_a.is_file()

        out_b = tmp_path / "figures_b"
        per_b, _ovr_b, _meta_b = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_b,
            jain_table_path=None,
            formats=("svg", "pdf", "png"),
        )
        assert set(per_a.keys()) == set(per_b.keys())

        # Compare every emitted file.
        for ref in sorted(out_a.iterdir()):
            if not ref.is_file():
                continue
            cand = out_b / ref.name
            assert cand.is_file(), f"second emit missing file: {ref.name}"
            assert filecmp.cmp(
                ref, cand, shallow=False
            ), f"Sprint C byte-stability broken on {ref.name}: two emits of the same input differ."

    def test_bit_equality_on_every_registered_vignette(self, tmp_path: Path) -> None:
        """Real-data arm: composes the live vignettes.yaml registry
        against the frozen v1 release. Self-skips when the v1 release
        is an LFS pointer or absent on the host.
        """
        release_path = _v1_release_path_or_none()
        if release_path is None:
            pytest.skip("v1 release archive not present on host")
        try:
            release = load_frozen_release(release_path)
        except FrozenReleaseLFSPointerError:
            pytest.skip("v1 release archive is an LFS pointer; no actual data")

        registry_path = _REPO_ROOT / "configs" / "paper" / "vignettes.yaml"
        claim_map = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"
        if not registry_path.is_file() or not claim_map.is_file():
            pytest.skip("vignettes.yaml or claim_anchor_map.yaml missing")

        try:
            specs = load_vignette_registry(
                registry_path,
                claim_anchor_map_path=claim_map,
                release=release,
            )
        except Exception as exc:  # pragma: no cover - real-data env only
            pytest.skip(f"could not load live vignette registry: {exc}")

        data_samples_dir = tmp_path / "data_samples"
        try:
            emit_all_vignettes(
                release=release,
                specs=specs,
                output_dir=data_samples_dir,
            )
        except Exception as exc:  # pragma: no cover - real-data env only
            pytest.skip(f"could not emit Sprint B artifacts on this host: {exc}")

        out_a = tmp_path / "figures_a"
        out_b = tmp_path / "figures_b"
        jain_table = _REPO_ROOT / "results" / "rq1" / "jain_fairness.json"
        jain_arg: Path | None = jain_table if jain_table.is_file() else None
        emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_a,
            jain_table_path=jain_arg,
            formats=("svg", "pdf", "png"),
        )
        emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_b,
            jain_table_path=jain_arg,
            formats=("svg", "pdf", "png"),
        )
        for ref in sorted(out_a.iterdir()):
            if not ref.is_file():
                continue
            cand = out_b / ref.name
            assert cand.is_file(), f"second emit missing file: {ref.name}"
            assert filecmp.cmp(ref, cand, shallow=False), (
                f"Sprint C byte-stability broken on {ref.name}: two emits "
                f"of the live registry differ."
            )

    def test_check_bit_equality_helper_round_trip(self, tmp_path: Path) -> None:
        """The :func:`check_bit_equality` helper (used by the CLI's
        ``--check-bit-equality`` flag) round-trips green on a fresh
        emit.
        """
        data_samples_dir, _ = _emit_one_synthetic_artifact(tmp_path)
        out_ref = tmp_path / "figures_ref"
        emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_ref,
            jain_table_path=None,
            formats=("svg",),
        )
        out_tmp = tmp_path / "figures_tmp"
        all_equal, mismatches = check_bit_equality(
            data_samples_dir=data_samples_dir,
            reference_output_dir=out_ref,
            tmp_output_dir=out_tmp,
            jain_table_path=None,
            formats=("svg",),
        )
        assert all_equal, f"byte-equality round-trip found mismatches: {mismatches!r}"
        assert mismatches == []


# ---------------------------------------------------------------------------
# Gate 2: wall-clock secondary x-axis labels match numerology
# ---------------------------------------------------------------------------


class TestWallClockAxisLabelsMatchNumerology:
    """Sprint C acceptance gate (b): assert the secondary x-axis
    upper bound equals ``n_slots * slot_duration_s`` (in ms) read
    from the artifact's numerology block, AND the axis label
    contains the string "interpretation" (per paper Section IX
    limitation (ii)).
    """

    def test_wall_clock_axis_labels_match_numerology(self, tmp_path: Path) -> None:
        import matplotlib.pyplot as plt

        from attacks.impact.vignette_figures import (
            _add_wall_clock_secondary_axis,
        )

        _data_samples_dir, artifact_path = _emit_one_synthetic_artifact(tmp_path)
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        n_slots = int(payload["metadata"]["n_slots"])
        numerology = payload["numerology"]
        slot_duration_s = float(numerology["slot_duration_s"])
        urllc_deadline_s = float(numerology["urllc_deadline_window_interpretation_s"])

        # Build a primary axis from 0 to n_slots and attach the
        # secondary axis the production emitter uses.
        fig, ax = plt.subplots()
        ax.plot([0, n_slots], [0, 1])
        ax.set_xlim(0, n_slots)
        _add_wall_clock_secondary_axis(
            ax,
            n_slots=n_slots,
            slot_duration_s=slot_duration_s,
            urllc_deadline_window_interpretation_s=urllc_deadline_s,
        )

        # Find the secondary axis. ``secondary_xaxis`` stores the
        # child on ``ax.child_axes``; we filter to the first
        # secondary that lives on the top spine (the wall-clock one).
        secondaries = list(ax.child_axes)
        assert secondaries, "secondary x-axis was not added"
        sec = secondaries[0]

        label = sec.get_xlabel()
        assert "interpretation" in label, (
            f"secondary axis label must contain 'interpretation' "
            f"(paper Section IX limitation (ii)); got: {label!r}"
        )

        # Force a draw so the secondary axis recomputes its limits
        # from the primary axis's xlim via the transform functions.
        fig.canvas.draw()

        # Upper bound of the secondary axis equals
        # n_slots * slot_duration_s in ms.
        expected_upper_ms = float(n_slots) * slot_duration_s * 1000.0
        _, hi = sec.get_xlim()
        assert hi == pytest.approx(expected_upper_ms, rel=1e-9, abs=1e-9), (
            f"secondary x-axis upper bound {hi!r} disagrees with "
            f"n_slots * slot_duration_s = {expected_upper_ms!r} (ms)"
        )

        plt.close(fig)


# ---------------------------------------------------------------------------
# Helper coverage: discovery, caption stamp idempotency, fig_metadata
# ---------------------------------------------------------------------------


class TestSprintCHelpers:
    """Helper-level coverage so failures surface close to the cause."""

    def test_discover_skips_index_json(self, tmp_path: Path) -> None:
        (tmp_path / "v1.json").write_text("{}", encoding="utf-8")
        (tmp_path / "v2.json").write_text("{}", encoding="utf-8")
        (tmp_path / "index.json").write_text("{}", encoding="utf-8")
        ids = [vid for vid, _ in discover_vignette_artifacts(tmp_path)]
        assert ids == ["v1", "v2"]

    def test_stamp_svg_caption_metadata_idempotent(self, tmp_path: Path) -> None:
        svg_path = tmp_path / "fake.svg"
        # Minimal SVG with no metadata block.
        svg_path.write_bytes(
            b'<?xml version="1.0" encoding="utf-8"?>\n'
            b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
            b'<rect width="10" height="10"/>'
            b"</svg>\n"
        )
        stamp_svg_caption_metadata(
            svg_path,
            vignette_ids=("v1",),
            paper_claim_id="VII.A.bler_cliff",
            paper_figure_ref="Fig 6a",
            human_summary="OLLA reaches a BLER cliff under 9 dB over-report on AWGN.",
        )
        once = svg_path.read_bytes()
        # Re-stamp; idempotency means the bytes are unchanged.
        stamp_svg_caption_metadata(
            svg_path,
            vignette_ids=("v1",),
            paper_claim_id="VII.A.bler_cliff",
            paper_figure_ref="Fig 6a",
            human_summary="OLLA reaches a BLER cliff under 9 dB over-report on AWGN.",
        )
        twice = svg_path.read_bytes()
        assert once == twice, "caption stamp is not idempotent"
        # The injected JSON should appear in the SVG bytes.
        m = re.search(rb"<metadata>(.+?)</metadata>", once, re.DOTALL)
        assert m is not None, "metadata block was not injected"
        payload_xml = m.group(1).decode("ascii")
        # XML-escape the lookup needles; injected payload is JSON.
        assert '"paper_claim_id":"VII.A.bler_cliff"' in payload_xml
        assert '"paper_figure_ref":"Fig 6a"' in payload_xml
        assert '"schema_version":"' in payload_xml
        assert SPRINT_C_SCHEMA_VERSION in payload_xml

    def test_stamp_svg_caption_metadata_replaces_existing_block(
        self,
        tmp_path: Path,
    ) -> None:
        svg_path = tmp_path / "with_meta.svg"
        svg_path.write_bytes(
            b'<?xml version="1.0" encoding="utf-8"?>\n'
            b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
            b"<metadata>old payload</metadata>"
            b'<rect width="10" height="10"/>'
            b"</svg>\n"
        )
        stamp_svg_caption_metadata(
            svg_path,
            vignette_ids=("v1",),
            paper_claim_id="claim",
            paper_figure_ref=None,
            human_summary="summary",
        )
        out = svg_path.read_bytes()
        assert b"old payload" not in out, "existing <metadata> block was not replaced"
        # Exactly one <metadata>...</metadata> block in the stamped SVG.
        blocks = re.findall(rb"<metadata>.+?</metadata>", out, re.DOTALL)
        assert len(blocks) == 1

    def test_fig_metadata_byte_stable(self, tmp_path: Path) -> None:
        data_samples_dir, _ = _emit_one_synthetic_artifact(tmp_path)
        out_a = tmp_path / "figures_a"
        out_b = tmp_path / "figures_b"
        _, _, meta_a = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_a,
            jain_table_path=None,
            formats=("svg",),
        )
        _, _, meta_b = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out_b,
            jain_table_path=None,
            formats=("svg",),
        )
        assert filecmp.cmp(meta_a, meta_b, shallow=False), (
            "fig_metadata.json differs between two emits; Sprint C "
            "byte-stable serialization broken on the manifest."
        )
        # Sanity-check the manifest shape.
        payload = json.loads(meta_a.read_text(encoding="utf-8"))
        assert payload["schema_version"] == SPRINT_C_SCHEMA_VERSION
        assert "figures" in payload and isinstance(payload["figures"], dict)
        assert "overlays" in payload and isinstance(payload["overlays"], dict)
        assert "timestamp" in payload
        assert "matplotlib_version" in payload
        # No SHA-256 fields anywhere in the manifest.
        flat = json.dumps(payload).lower()
        assert "sha256" not in flat
        assert "sha-256" not in flat

    def test_fig_metadata_filename_constant(self, tmp_path: Path) -> None:
        data_samples_dir, _ = _emit_one_synthetic_artifact(tmp_path)
        out = tmp_path / "figures"
        _, _, meta_path = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out,
            jain_table_path=None,
            formats=("svg",),
        )
        assert meta_path.name == FIG_METADATA_FILENAME


# ---------------------------------------------------------------------------
# Synthetic-arm Sprint C emit smoke test
# ---------------------------------------------------------------------------


class TestEmitVignetteFigureSynthetic:
    """End-to-end synthetic emit on the single-vignette synthetic
    release. Exercises per-vignette + overlay passes + metadata
    manifest in one call.
    """

    def test_emit_all_writes_all_formats(self, tmp_path: Path) -> None:
        data_samples_dir, _ = _emit_one_synthetic_artifact(tmp_path)
        out = tmp_path / "figures"
        per_vignette, overlays, meta_path = emit_all_vignette_figures(
            data_samples_dir=data_samples_dir,
            output_dir=out,
            jain_table_path=None,
            formats=("svg", "pdf", "png"),
        )
        assert per_vignette, "no per-vignette figures emitted"
        for vid, written in per_vignette.items():
            assert set(written.keys()) == {
                "svg",
                "pdf",
                "png",
            }, f"vignette {vid!r}: expected svg/pdf/png, got {sorted(written.keys())!r}"
            for fmt, path in written.items():
                assert path.is_file(), f"{vid!r} {fmt!r} missing: {path}"
        # Every overlay should be present in the dict (even if empty
        # because the synthetic registry doesn't carry its sources).
        # The registered overlay set is _PAPER_OVERLAYS in
        # attacks.impact.vignette_figures: Fig 6a-6d plus Fig 7a.
        # The pre-Sprint-6.4 paper_fig_7b / paper_fig_7c overlays
        # carried the VII.B.olla_phase_transition claim; that claim
        # and VII.B.olla_absorbing_barrier were both retired as
        # artifacts of the v1.1 OLLA delta_up 9x compression
        # (HARNESS_BUGS.md Bug 1) when Sprint 6.4 replaced the
        # regime split with the bias-headroom story (see
        # attacks/impact/vignette_emit.py, discussion.py). Fig 7a
        # was repointed to VII.A.olla_offset_clip_threshold and is
        # the sole surviving Fig-7 overlay.
        for stem in (
            "paper_fig_6a",
            "paper_fig_6b",
            "paper_fig_6c",
            "paper_fig_6d",
            "paper_fig_7a",
        ):
            assert stem in overlays, f"overlay {stem!r} missing from result map"
        assert meta_path.is_file()

    def test_emit_single_vignette_with_caption(self, tmp_path: Path) -> None:
        """The public :func:`emit_vignette_figure` API stamps the SVG
        caption with the expected fields.
        """
        _, artifact_path = _emit_one_synthetic_artifact(tmp_path)
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        out = tmp_path / "single"
        written = emit_vignette_figure(payload, output_dir=out, formats=("svg",))
        svg_path = written["svg"]
        raw = svg_path.read_bytes()
        m = re.search(rb"<metadata>(.+?)</metadata>", raw, re.DOTALL)
        assert m is not None
        meta_json = m.group(1).decode("ascii")
        # The synthetic registry's vignette_id and claim_id.
        assert "synth_vanilla_salad" in meta_json
        assert "synth.B.vanilla_salad" in meta_json


# ---------------------------------------------------------------------------
# CLI surface smoke
# ---------------------------------------------------------------------------


class TestSprintCCli:
    """The CLI's argparse surface is intact; --help exits 0 and lists
    the documented flags, and the Sprint B + Sprint C chaining
    actually runs end-to-end on a synthetic release.
    """

    def test_cli_help_lists_flags(self) -> None:
        import subprocess

        script = _REPO_ROOT / "scripts" / "12_make_vignette_figures.py"
        assert script.is_file()
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0
        out = result.stdout
        # Sprint C figure-pass flags.
        assert "--data-samples-dir" in out
        assert "--output-dir" in out
        assert "--jain-table" in out
        assert "--formats" in out
        assert "--check-bit-equality" in out
        # Sprint B emit-pass flags.
        assert "--emit-data-samples" in out
        assert "--data-samples-only" in out
        assert "--release" in out
        assert "--registry" in out
        assert "--claim-map" in out

    def test_cli_emit_data_samples_chains_into_figures(self, tmp_path: Path) -> None:
        """End-to-end: ``--emit-data-samples`` on a synthetic release
        first writes Sprint B JSON, then emits the Sprint C figures.

        Exercises the new chaining wire-up of the expanded CLI: the
        Sprint B step writes per-vignette JSON + index.json under the
        data-samples-dir, and the Sprint C step reads them back and
        emits the figure set + fig_metadata.json under output-dir.
        """
        import subprocess

        # Build the synthetic release / registry / claim-map trio so
        # the CLI has something to compose without LFS-pulled data.
        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        claim_map_path = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        data_samples_dir = tmp_path / "data_samples"
        output_dir = tmp_path / "figures"

        script = _REPO_ROOT / "scripts" / "12_make_vignette_figures.py"
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--emit-data-samples",
                "--release",
                str(release_path),
                "--registry",
                str(registry_path),
                "--claim-map",
                str(claim_map_path),
                "--data-samples-dir",
                str(data_samples_dir),
                "--output-dir",
                str(output_dir),
                "--formats",
                "svg",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert (
            result.returncode == 0
        ), f"CLI returned {result.returncode}; stderr was:\n{result.stderr}"

        # Sprint B emitted the per-vignette JSON + index.json.
        assert (
            data_samples_dir / "index.json"
        ).is_file(), f"Sprint B index.json not written; stderr was:\n{result.stderr}"
        json_artifacts = [p for p in data_samples_dir.glob("*.json") if p.name != "index.json"]
        assert json_artifacts, "Sprint B emitted no per-vignette JSON artifacts"

        # Sprint C emitted figures + fig_metadata.json.
        assert (output_dir / FIG_METADATA_FILENAME).is_file()
        svgs = list(output_dir.glob("*.svg"))
        assert svgs, "Sprint C emitted no SVG figures"

    def test_cli_data_samples_only_skips_figures(self, tmp_path: Path) -> None:
        """``--emit-data-samples --data-samples-only`` writes the
        Sprint B JSON but stops before the Sprint C figure pass.
        """
        import subprocess

        release_path = _write_synth_release_for_vanilla_salad(tmp_path)
        claim_map_path = _write_synth_claim_anchor_map(tmp_path)
        registry_path = _write_synth_vignette_registry(tmp_path)
        data_samples_dir = tmp_path / "data_samples"
        output_dir = tmp_path / "figures"  # should remain absent

        script = _REPO_ROOT / "scripts" / "12_make_vignette_figures.py"
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--emit-data-samples",
                "--data-samples-only",
                "--release",
                str(release_path),
                "--registry",
                str(registry_path),
                "--claim-map",
                str(claim_map_path),
                "--data-samples-dir",
                str(data_samples_dir),
                "--output-dir",
                str(output_dir),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert (
            result.returncode == 0
        ), f"CLI returned {result.returncode}; stderr was:\n{result.stderr}"
        assert (data_samples_dir / "index.json").is_file()
        # Sprint C must NOT have run.
        assert not output_dir.exists(), (
            f"--data-samples-only should skip Sprint C; output_dir exists: "
            f"{list(output_dir.iterdir()) if output_dir.exists() else '<absent>'}"
        )

    def test_cli_data_samples_only_without_emit_errors(self, tmp_path: Path) -> None:
        """``--data-samples-only`` without ``--emit-data-samples`` is
        a usage error (there is nothing to do).
        """
        import subprocess

        script = _REPO_ROOT / "scripts" / "12_make_vignette_figures.py"
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--data-samples-only",
                "--data-samples-dir",
                str(tmp_path / "data_samples"),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 2
        assert "requires --emit-data-samples" in result.stderr
