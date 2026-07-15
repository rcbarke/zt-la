"""Unit tests for the Sprint R2.3 K8 URLLC deadline-slack CDF builder.

Exercises the torch-free K8 surface of
:mod:`attacks.impact.defense_artifacts`:

* :func:`compute_urllc_deadline_slack` -- the per-packet signed-slack
  model and its met/slack sign-consistency fail-loud contract.
* :func:`build_urllc_packet_surface` / :func:`write_urllc_packet_surface`
  / :func:`load_urllc_packet_surface` -- the per-packet surface the
  06_eval emit produces, including the byte-stability and LFS-pointer
  guards.
* :func:`load_urllc_regime_membership` -- the pinned regime set read
  back from ``configs/paper/claim_anchor_map.yaml`` (overlap and
  missing-block fail-loud paths).
* :func:`empirical_cdf` / :func:`make_fig_urllc_cdf` -- CDF validity,
  strict within-regime pooling, deterministic SVG emit, the metrics
  sidecar, and the fail-loud paths (unpooled channel, missing
  controller, empty surface).
* The ``--fig-urllc-cdf`` opt-in path of scripts/10 (driver shim).

Everything runs on synthetic column bundles shaped to the frozen
``_SLOT_OUTCOME_KEYS`` URLLC subset -- no release, checkpoint, or LFS
artifact is touched (the sandbox only carries LFS pointers; the
loader's pointer guard is itself under test). Drivers are loaded via
``importlib`` because the numbered scripts are CLI entry points, not
package modules (mirrors the Sprint 8.4 test convention).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from attacks.impact import defense_artifacts as da  # noqa: E402

_CLAIM_MAP = _REPO_ROOT / "configs" / "paper" / "claim_anchor_map.yaml"

_FLAT = "flat"
_FS = "frequency_selective"


def _load_script(name: str, alias: str) -> ModuleType:
    path = _REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic column bundles (frozen v1 single-attempt URLLC semantics)
# ---------------------------------------------------------------------------


def _bundle(
    *,
    present: list[int],
    decoded: list[int],
) -> dict[str, np.ndarray]:
    """A minimal defended-leg column bundle for the slack computation.

    ``urllc_deadline_met`` is derived from the v1 single-attempt rule
    (met iff present and decoded on the same slot) so the sign-
    consistency assertion holds by construction.
    """
    p = np.asarray(present, dtype=np.bool_)
    d = np.asarray(decoded, dtype=np.bool_)
    return {
        "urllc_packet_present": p,
        "urllc_deadline_met": p & d,
        "decoded": d,
    }


def _anchor_map(
    tmp_path: Path,
    *,
    flat: list[str] | None = None,
    freq_sel: list[str] | None = None,
    omit_block: bool = False,
) -> Path:
    """A minimal claim-anchor map carrying only the R2.3 regime block."""
    lines = ["claims: []", "defense_claims: []"]
    if not omit_block:
        lines.append("urllc_cdf_regimes:")
        lines.append("  flat:")
        lines.extend(f"    - {c}" for c in (flat if flat is not None else ["awgn"]))
        lines.append("  frequency_selective:")
        lines.extend(f"    - {c}" for c in (freq_sel if freq_sel is not None else ["tdl_c"]))
    p = tmp_path / "claim_anchor_map.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def _default_surface() -> dict[str, Any]:
    """Flat channel = all packets met; freq-sel channel = all missed.

    The all-met / all-missed split makes cross-regime contamination
    directly observable in the pooled summaries (any leak moves a
    miss rate off its exact 0.0 / 1.0 value).
    """
    flat_leg = _bundle(present=[1, 0, 1, 0], decoded=[1, 1, 1, 1])
    fs_leg = _bundle(present=[0, 1, 0, 1], decoded=[0, 0, 1, 0])
    legs = {
        "awgn": {
            "nominal_no_defense": [flat_leg],
            "hard_guard": [flat_leg],
            "full_ppo_zt_la_fch": [flat_leg],
        },
        "tdl_c": {
            "nominal_no_defense": [fs_leg],
            "hard_guard": [fs_leg],
            "full_ppo_zt_la_fch": [fs_leg],
        },
    }
    return da.build_urllc_packet_surface(legs, meta={"dataset_short_sha": "57942482e4f4"})


def _write_surface(tmp_path: Path, surface: dict[str, Any]) -> Path:
    return da.write_urllc_packet_surface(surface, output_dir=tmp_path)


# ---------------------------------------------------------------------------
# Per-packet slack model
# ---------------------------------------------------------------------------


def test_slack_met_is_zero_and_miss_is_negative_lateness() -> None:
    # Packet at slot 0 decodes on-slot (met, slack 0); packet at slot 2
    # misses and the next decode lands at slot 4 (slack -2).
    cols = _bundle(present=[1, 0, 1, 0, 0], decoded=[1, 0, 0, 0, 1])
    out = da.compute_urllc_deadline_slack(cols)
    assert out["packet_slots"] == [0, 2]
    assert out["slack_slots"] == [0, -2]
    assert out["censored"] == [False, False]
    assert (out["n_packets"], out["n_met"], out["n_missed"], out["n_censored"]) == (2, 1, 1, 0)


def test_slack_censors_miss_with_no_later_decode() -> None:
    # Packet at slot 1 misses and no decode ever lands: slack is the
    # trace-end bound 1 - n_slots = -3, flagged censored.
    cols = _bundle(present=[0, 1, 0, 0], decoded=[1, 0, 0, 0])
    out = da.compute_urllc_deadline_slack(cols)
    assert out["slack_slots"] == [-3]
    assert out["censored"] == [True]
    assert out["n_censored"] == 1


def test_slack_sign_consistency_fails_loud_on_disagreement() -> None:
    # met=True but decoded=False at the packet slot: the recorded
    # outcome and the delivery proxy disagree -> hard error.
    cols = {
        "urllc_packet_present": np.asarray([True], dtype=np.bool_),
        "urllc_deadline_met": np.asarray([True], dtype=np.bool_),
        "decoded": np.asarray([False], dtype=np.bool_),
    }
    with pytest.raises(da.DefenseArtifactError, match="disagree"):
        da.compute_urllc_deadline_slack(cols)


def test_slack_window_gt_one_rejected_on_v1_accounting() -> None:
    # W=2 makes a next-slot decode land inside the window while the v1
    # met flag says missed -> the builder must refuse, not reinterpret.
    cols = _bundle(present=[1, 0], decoded=[0, 1])
    with pytest.raises(da.DefenseArtifactError, match="deadline_window_slots"):
        da.compute_urllc_deadline_slack(cols, deadline_window_slots=2)
    with pytest.raises(da.DefenseArtifactError, match=">= 1"):
        da.compute_urllc_deadline_slack(cols, deadline_window_slots=0)


def test_slack_missing_column_fails_loud() -> None:
    with pytest.raises(da.DefenseArtifactError, match="missing"):
        da.compute_urllc_deadline_slack({"urllc_packet_present": np.zeros(2, dtype=np.bool_)})


# ---------------------------------------------------------------------------
# Surface build / write / load
# ---------------------------------------------------------------------------


def test_surface_pools_legs_in_order_and_counts() -> None:
    surface = _default_surface()
    blk = surface["packets"]["awgn"]["nominal_no_defense"]
    assert blk["slack_slots"] == [0, 0]
    assert (blk["n_packets"], blk["n_met"], blk["n_missed"]) == (2, 2, 0)
    fs = surface["packets"]["tdl_c"]["nominal_no_defense"]
    # slot-1 miss re-delivers at slot 2 (slack -1); slot-3 miss has no
    # later decode and censors at the trace-end bound 3 - 4 = -1.
    assert fs["slack_slots"] == [-1, -1]
    assert (fs["n_packets"], fs["n_met"], fs["n_missed"], fs["n_censored"]) == (2, 0, 2, 1)
    assert surface["meta"]["schema_version"] == da.URLLC_SURFACE_SCHEMA_VERSION
    assert surface["meta"]["deadline_window_slots"] == 1


def test_surface_write_is_byte_stable(tmp_path: Path) -> None:
    surface = _default_surface()
    a = da.write_urllc_packet_surface(surface, output_dir=tmp_path / "a")
    b = da.write_urllc_packet_surface(surface, output_dir=tmp_path / "b")
    assert a.read_bytes() == b.read_bytes()
    assert a.name == da.URLLC_SURFACE_FILENAME


def test_lfs_pointer_guard(tmp_path: Path) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 12345\n"
    p = tmp_path / da.URLLC_SURFACE_FILENAME
    p.write_text(pointer, encoding="ascii")
    with pytest.raises(da.DefenseArtifactError, match="Git-LFS pointer"):
        da.load_urllc_packet_surface(p)


def test_loader_rejects_missing_blocks_and_names_producer(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"unrelated": 1}), encoding="ascii")
    with pytest.raises(da.DefenseArtifactError, match="missing top-level"):
        da.load_urllc_packet_surface(p)
    with pytest.raises(da.DefenseArtifactError, match="06_eval_resilient_la"):
        da.load_urllc_packet_surface(tmp_path / "absent.json")


# ---------------------------------------------------------------------------
# Regime membership (pinned in the claim-anchor map)
# ---------------------------------------------------------------------------


def test_regime_membership_loads_from_repo_anchor_map() -> None:
    regimes = da.load_urllc_regime_membership(_CLAIM_MAP)
    assert set(regimes) == {_FLAT, _FS}
    assert "awgn" in regimes[_FLAT]
    assert "urban_canyon_multiue" in regimes[_FLAT]
    assert regimes[_FS] == ["tdl_c", "tdl_d", "cdl_a"]
    assert not set(regimes[_FLAT]) & set(regimes[_FS])


def test_regime_membership_missing_block_fails_loud(tmp_path: Path) -> None:
    p = _anchor_map(tmp_path, omit_block=True)
    with pytest.raises(da.DefenseArtifactError, match="urllc_cdf_regimes"):
        da.load_urllc_regime_membership(p)


def test_regime_membership_overlap_fails_loud(tmp_path: Path) -> None:
    p = _anchor_map(tmp_path, flat=["awgn", "tdl_c"], freq_sel=["tdl_c"])
    with pytest.raises(da.DefenseArtifactError, match="overlap"):
        da.load_urllc_regime_membership(p)


# ---------------------------------------------------------------------------
# Empirical CDF validity
# ---------------------------------------------------------------------------


def test_empirical_cdf_monotone_and_terminates_at_one() -> None:
    xs, ys = da.empirical_cdf([-3, -1, -1, 0, 0, 0])
    assert xs == [-3.0, -1.0, 0.0]
    assert ys == [pytest.approx(1 / 6), pytest.approx(3 / 6), 1.0]
    assert all(b >= a for a, b in itertools.pairwise(ys))
    assert da.empirical_cdf([]) == ([], [])


# ---------------------------------------------------------------------------
# Figure builder
# ---------------------------------------------------------------------------


def test_regime_split_pools_only_within_regime(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, _default_surface())
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    r = da.make_fig_urllc_cdf(
        urllc_source=src, output_dir=tmp_path / "figs", anchor_map=anchor, formats=("svg",)
    )
    # Panel membership: no frequency-selective channel in the flat panel
    # and vice versa.
    assert r["regimes"][_FLAT] == ["awgn"]
    assert r["regimes"][_FS] == ["tdl_c"]
    assert not set(r["regimes"][_FLAT]) & set(r["regime_membership_pinned"][_FS])
    assert not set(r["regimes"][_FS]) & set(r["regime_membership_pinned"][_FLAT])
    # The all-met / all-missed construction makes any cross-regime leak
    # move these exact rates: flat pooled miss rate must be 0.0 and the
    # frequency-selective pooled miss rate must be 1.0.
    for ctrl in r["controllers"]:
        assert r["summary"][_FLAT][ctrl]["miss_rate"] == 0.0
        assert r["summary"][_FS][ctrl]["miss_rate"] == 1.0
        assert r["summary"][_FLAT][ctrl]["n_packets"] == 2
        assert r["summary"][_FS][ctrl]["n_packets"] == 2


def test_cdf_monotone_nondecreasing_and_valid(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, _default_surface())
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    r = da.make_fig_urllc_cdf(
        urllc_source=src, output_dir=tmp_path / "figs", anchor_map=anchor, formats=("svg",)
    )
    n_checked = 0
    for regime in (_FLAT, _FS):
        for ctrl in r["controllers"]:
            curve = r["curves"][regime][ctrl]
            xs, ys = curve["x"], curve["y"]
            assert xs, f"empty curve for {regime}/{ctrl}"
            assert xs == sorted(xs)
            assert all(b >= a for a, b in itertools.pairwise(ys))
            assert 0.0 < ys[0] <= 1.0
            assert ys[-1] == 1.0
            n_checked += 1
    assert n_checked == 6
    assert r["n_curves"] == 6
    assert r["n_panels"] == 2


def test_unpooled_channel_fails_loud(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, _default_surface())
    # cdl_a in neither regime list while tdl_c is present in the surface
    # under neither set -> refuse to pool silently.
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["cdl_a"])
    with pytest.raises(da.DefenseArtifactError, match="neither pinned regime"):
        da.make_fig_urllc_cdf(
            urllc_source=src, output_dir=tmp_path / "figs", anchor_map=anchor, formats=("svg",)
        )


def test_missing_controller_fails_loud_listing_present(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, _default_surface())
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    with pytest.raises(da.DefenseArtifactError, match="full_ppo_zt_la"):
        da.make_fig_urllc_cdf(
            urllc_source=src,
            output_dir=tmp_path / "figs",
            anchor_map=anchor,
            formats=("svg",),
            controllers=("nominal_no_defense", "full_ppo_zt_la"),
        )


def test_empty_regime_annotated_not_fatal(tmp_path: Path) -> None:
    # Only a flat-regime channel present: the frequency-selective panel
    # is annotated empty; the emit still succeeds with 3 curves.
    leg = _bundle(present=[1, 1], decoded=[1, 0])
    legs = {
        "awgn": {
            "nominal_no_defense": [leg],
            "hard_guard": [leg],
            "full_ppo_zt_la_fch": [leg],
        }
    }
    src = _write_surface(tmp_path, da.build_urllc_packet_surface(legs))
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    r = da.make_fig_urllc_cdf(
        urllc_source=src, output_dir=tmp_path / "figs", anchor_map=anchor, formats=("svg",)
    )
    assert r["n_curves"] == 3
    assert r["regimes"][_FS] == []
    for ctrl in r["controllers"]:
        assert r["curves"][_FS][ctrl] == {"x": [], "y": []}
        assert r["summary"][_FS][ctrl]["n_packets"] == 0


def test_make_fig_urllc_cdf_emits_deterministic_svg_and_sidecar(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, _default_surface())
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    ra = da.make_fig_urllc_cdf(
        urllc_source=src, output_dir=tmp_path / "figs_a", anchor_map=anchor, formats=("svg",)
    )
    rb = da.make_fig_urllc_cdf(
        urllc_source=src, output_dir=tmp_path / "figs_b", anchor_map=anchor, formats=("svg",)
    )
    assert ra["paths"]["svg"].read_bytes() == rb["paths"]["svg"].read_bytes()
    assert (tmp_path / "figs_a" / f"{da.FIG_URLLC_CDF_FILENAME_STEM}.svg").is_file()
    assert ra["sidecar_path"].read_bytes() == rb["sidecar_path"].read_bytes()
    sidecar = json.loads(ra["sidecar_path"].read_text(encoding="utf-8"))
    assert sidecar["kpi"] == "K8"
    assert sidecar["dataset_short_sha"] == "57942482e4f4"
    assert sidecar["regime_membership_pinned"][_FLAT] == ["awgn"]
    assert sidecar["curves_summary"][_FS]["hard_guard"]["miss_rate"] == 1.0


def test_empty_surface_fails_loud(tmp_path: Path) -> None:
    src = _write_surface(tmp_path, {"meta": {}, "packets": {}})
    anchor = _anchor_map(tmp_path)
    with pytest.raises(da.DefenseArtifactError, match="empty"):
        da.make_fig_urllc_cdf(
            urllc_source=src, output_dir=tmp_path / "figs", anchor_map=anchor, formats=("svg",)
        )


# ---------------------------------------------------------------------------
# Driver shim (scripts/10 --fig-urllc-cdf opt-in)
# ---------------------------------------------------------------------------


def test_script_10_fig_urllc_cdf_only(tmp_path: Path) -> None:
    src = _write_surface(tmp_path / "rq3", _default_surface())
    anchor = _anchor_map(tmp_path, flat=["awgn"], freq_sel=["tdl_c"])
    out = tmp_path / "figures"
    driver = _load_script("10_make_paper_figures.py", "paper_figures_driver_for_r23")
    rc = driver.main(
        [
            "--fig-urllc-cdf",
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
            "--urllc-source",
            str(src),
            "--urllc-anchor-map",
            str(anchor),
            "--input-dir",
            str(tmp_path / "does_not_exist_rq1"),
            "--output-dir",
            str(out),
            "--formats",
            "svg",
            "--quiet",
        ]
    )
    assert rc == 0
    assert (out / f"{da.FIG_URLLC_CDF_FILENAME_STEM}.svg").is_file()
    assert (out / da.URLLC_CDF_METRICS_FILENAME).is_file()
    meta = json.loads((out / "fig_metadata.json").read_text(encoding="utf-8"))
    assert "fig_urllc_cdf" in meta["figures"]
    assert any("Sprint R2.3" in note for note in meta["notes"])
    assert meta["sources"]["urllc_packet_surface"]["filename"] == da.URLLC_SURFACE_FILENAME


def test_script_10_fig_urllc_cdf_fails_loud_on_lfs_pointer(tmp_path: Path) -> None:
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 12345\n"
    src = tmp_path / "rq3" / da.URLLC_SURFACE_FILENAME
    src.parent.mkdir(parents=True)
    src.write_text(pointer, encoding="ascii")
    anchor = _anchor_map(tmp_path)
    driver = _load_script("10_make_paper_figures.py", "paper_figures_driver_for_r23_lfs")
    rc = driver.main(
        [
            "--fig-urllc-cdf",
            "--skip-fig-1",
            "--skip-fig-2",
            "--skip-fig-3",
            "--skip-fig-4",
            "--urllc-source",
            str(src),
            "--urllc-anchor-map",
            str(anchor),
            "--input-dir",
            str(tmp_path / "does_not_exist_rq1"),
            "--output-dir",
            str(tmp_path / "figures"),
            "--formats",
            "svg",
            "--quiet",
        ]
    )
    assert rc == 2
    assert not (tmp_path / "figures" / f"{da.FIG_URLLC_CDF_FILENAME_STEM}.svg").exists()


# ---------------------------------------------------------------------------
# Constants stay aligned with the Part II contract
# ---------------------------------------------------------------------------


def test_default_controller_set_matches_part_ii_k8() -> None:
    assert da.URLLC_CDF_DEFAULT_CONTROLLERS == (
        da.NOMINAL_CONTROLLER,
        da.HARD_GUARD_CONTROLLER,
        da.PPO_FCH_CONTROLLER,
    )
    assert da.PPO_FCH_CONTROLLER == "full_ppo_zt_la_fch"
