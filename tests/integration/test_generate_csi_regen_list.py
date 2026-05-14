"""Phase 4 Sprint 9.3 Phase B -- ``--regen-list`` CLI integration tests.

Asserts the Phase B contract on
``scripts/01_generate_wheatley_csi.py::main``:

(1) ``--regen-list`` requires ``--resume`` -- a fresh-run flag is
    rejected with exit code 1 because the regen-list semantics are
    "force re-materialize a subset that resume would have skipped"
    and a fresh run already redispatches every scenario.

(2) ``--regen-list`` deletes the on-disk shard + provenance pairs
    for every listed id BEFORE the resume scan runs, so the
    affected scenarios fall through to ``to_dispatch``.

(3) A regen list whose ids do NOT match the current sweep is
    logged as a warning, but does not crash the run (a stale list
    is a soft failure mode, not a hard error).

(4) ``--regen-list`` only deletes the canonical
    ``<scenario_id>.h5`` + ``<scenario_id>.provenance.json`` files;
    unrelated files in the output root are untouched.

These tests do not run the harness body (which would require
Sionna PHY); they exercise the CLI dispatch glue by mocking
``materialize_sweep`` and ``_dispatch`` so the regen logic runs in
isolation.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))


# ---------------------------------------------------------------------------
# Loader: import the generator script as a module so we can monkey-patch
# ---------------------------------------------------------------------------


def _import_generator() -> types.ModuleType:
    """Import ``scripts/01_generate_wheatley_csi.py`` as a module.

    The leading digit in the filename prevents a normal ``import``
    statement, so we go through ``importlib.util.spec_from_file_location``.
    The module is registered in ``sys.modules`` *before* the loader
    runs so dataclass machinery inside the script can resolve
    ``cls.__module__`` lookups; otherwise the decorator fails with
    ``AttributeError: 'NoneType' object has no attribute '__dict__'``
    when CPython's ``dataclasses.py`` tries to evaluate forward refs
    against the not-yet-installed module.

    Cached in the module-level ``_GENERATOR`` so repeated lookups
    do not re-execute the import side effects.
    """
    import importlib.util

    cached = globals().get("_GENERATOR")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(
        "wheatley_generator", _REPO_ROOT / "scripts" / "01_generate_wheatley_csi.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    globals()["_GENERATOR"] = mod
    return mod


# ---------------------------------------------------------------------------
# Synthetic ScenarioSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StubSpec:
    """Minimum ScenarioSpec surface the regen path reads.

    Only ``scenario_id`` is actually consumed by ``_force_regen_clear``
    and the regen-id filter; the rest are present so the spec
    duck-types as a real :class:`harness.sweep.ScenarioSpec` for the
    mock _dispatch path, which reads ``tier``, ``channel_name``, etc.
    No dataclass dict-typed fields here because the host Python's
    dataclass machinery resolves the annotations at class-define
    time and `dict[str, Any]` defaults invite resolution edge cases
    we do not need to defend against.
    """

    scenario_id: str
    tier: str = "A"
    channel_name: str = "cdl_a"
    attack_name: str = "ri_inflate"
    baseline_name: str = "olla"
    traffic_name: str = "urllc_low_rate_udp"
    mobility_name: str = "stationary"
    seed: int = 0
    strength_value: int = 1
    strength_field: str = "strength"
    num_ues: int = 1
    allocator: str | None = None
    n_slots: int = 50
    online_eligible: bool = False
    # Sprint 9.4 + 9.5 axes. Default ``None`` is the v1.1-byte-
    # equality sentinel the runner stamps verbatim onto the
    # scenario_tuple; the regen-path tests do not exercise these
    # axes, so default-None is sufficient for stub duck-typing.
    oscillatory_period_slots: int | None = None
    targeted_tail_predicate_k: int | None = None
    selective_target_ue_id: int | None = None


def _write_artifact_pair(output_root: Path, scenario_id: str) -> tuple[Path, Path]:
    """Write a placeholder shard + provenance pair so the regen
    logic has something to delete."""
    output_root.mkdir(parents=True, exist_ok=True)
    shard = output_root / f"{scenario_id}.h5"
    prov = output_root / f"{scenario_id}.provenance.json"
    shard.write_bytes(b"placeholder shard bytes")
    prov.write_text(json.dumps({"n_records": 50}, sort_keys=True) + "\n", encoding="utf-8")
    return shard, prov


# ---------------------------------------------------------------------------
# _load_regen_list_ids
# ---------------------------------------------------------------------------


class TestLoadRegenListIds:
    """The loader must accept the helper-emitted JSON shape and
    reject everything else."""

    def test_accepts_helper_emitted_format(self, tmp_path: Path) -> None:
        gen = _import_generator()
        path = tmp_path / "list.json"
        path.write_text(
            json.dumps(
                {
                    "name": "sprint_9_3_phase_b",
                    "scenario_ids": ["a__b__c", "d__e__f"],
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        ids = gen._load_regen_list_ids(path)
        assert ids == {"a__b__c", "d__e__f"}

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        gen = _import_generator()
        with pytest.raises(FileNotFoundError):
            gen._load_regen_list_ids(tmp_path / "nope.json")

    def test_malformed_json_raises_value_error(self, tmp_path: Path) -> None:
        gen = _import_generator()
        path = tmp_path / "bad.json"
        path.write_text("{ this is not valid json", encoding="utf-8")
        with pytest.raises(ValueError, match="malformed"):
            gen._load_regen_list_ids(path)

    def test_missing_scenario_ids_field_raises(self, tmp_path: Path) -> None:
        gen = _import_generator()
        path = tmp_path / "no_ids.json"
        path.write_text(json.dumps({"name": "no-ids"}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="scenario_ids"):
            gen._load_regen_list_ids(path)

    def test_non_string_id_entry_raises(self, tmp_path: Path) -> None:
        gen = _import_generator()
        path = tmp_path / "bad_entry.json"
        path.write_text(
            json.dumps({"scenario_ids": ["a__b__c", 42]}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non-string"):
            gen._load_regen_list_ids(path)

    def test_empty_string_id_entry_raises(self, tmp_path: Path) -> None:
        gen = _import_generator()
        path = tmp_path / "bad_empty.json"
        path.write_text(
            json.dumps({"scenario_ids": ["a__b__c", ""]}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"non-string|empty"):
            gen._load_regen_list_ids(path)

    def test_duplicate_ids_collapse_to_set(self, tmp_path: Path) -> None:
        """JSON lists allow duplicates; the loader collapses them
        to a set so the same id is not deleted twice."""
        gen = _import_generator()
        path = tmp_path / "dupes.json"
        path.write_text(
            json.dumps({"scenario_ids": ["x__y__z", "x__y__z"]}) + "\n",
            encoding="utf-8",
        )
        ids = gen._load_regen_list_ids(path)
        assert ids == {"x__y__z"}


# ---------------------------------------------------------------------------
# _force_regen_clear
# ---------------------------------------------------------------------------


class TestForceRegenClear:
    """Per-scenario deletion of shard + provenance."""

    def test_deletes_both_files_when_present(self, tmp_path: Path) -> None:
        gen = _import_generator()
        spec = _StubSpec(scenario_id="tierA__ch_cdl_a__atk_ri_inflate__strength_2__bl_olla__seed_0")
        shard, prov = _write_artifact_pair(tmp_path, spec.scenario_id)
        assert shard.is_file() and prov.is_file()
        deleted = gen._force_regen_clear(spec, output_root=tmp_path)
        assert deleted is True
        assert not shard.is_file()
        assert not prov.is_file()

    def test_returns_false_when_no_files_present(self, tmp_path: Path) -> None:
        gen = _import_generator()
        spec = _StubSpec(
            scenario_id="tierA__ch_cdl_a__atk_ri_inflate__strength_2__bl_olla__seed_99"
        )
        deleted = gen._force_regen_clear(spec, output_root=tmp_path)
        assert deleted is False

    def test_deletes_only_target_scenario(self, tmp_path: Path) -> None:
        gen = _import_generator()
        target = _StubSpec(scenario_id="target_id")
        unrelated_shard, unrelated_prov = _write_artifact_pair(tmp_path, "other_id")
        _write_artifact_pair(tmp_path, target.scenario_id)
        gen._force_regen_clear(target, output_root=tmp_path)
        assert unrelated_shard.is_file(), "regen clear must not touch unrelated scenario shards"
        assert unrelated_prov.is_file(), "regen clear must not touch unrelated scenario provenance"

    def test_deletes_only_canonical_filenames(self, tmp_path: Path) -> None:
        """Files in output_root that don't follow the
        ``<scenario_id>.h5`` / ``<scenario_id>.provenance.json``
        naming convention must not be touched."""
        gen = _import_generator()
        spec = _StubSpec(scenario_id="some_id")
        _write_artifact_pair(tmp_path, spec.scenario_id)
        (tmp_path / "some_id.bak").write_bytes(b"backup")
        (tmp_path / "some_id.txt").write_bytes(b"unrelated")
        gen._force_regen_clear(spec, output_root=tmp_path)
        assert (tmp_path / "some_id.bak").is_file()
        assert (tmp_path / "some_id.txt").is_file()


# ---------------------------------------------------------------------------
# main() dispatch -- end-to-end CLI integration with mocks
# ---------------------------------------------------------------------------


def _mock_dispatch(
    scenarios: Any,
    **_: Any,
) -> list[dict[str, Any]]:
    """Stub for _dispatch: produces a minimal summary per scenario
    spec without running the harness."""
    return [
        {
            "scenario_id": spec.scenario_id,
            "tier": spec.tier,
            "online_eligible": spec.online_eligible,
            "shard_path": f"{spec.scenario_id}.h5",
            "provenance_path": f"{spec.scenario_id}.provenance.json",
            "n_records": 50,
            "slot_count": 50,
            "wall_clock_seconds": 0.01,
            "shard_sha256": "dispatched_sha",
            "scenario_tuple": {
                "channel": spec.channel_name,
                "attack": spec.attack_name,
                "strength_field": spec.strength_field,
                "strength_value": spec.strength_value,
                "baseline": spec.baseline_name,
                "traffic": spec.traffic_name,
                "mobility": spec.mobility_name,
                "seed": spec.seed,
                "num_ues": spec.num_ues,
                "allocator": spec.allocator,
            },
            "error": None,
        }
        for spec in scenarios
    ]


def _mock_materialize_sweep(specs: list[_StubSpec]):
    """Build a materialize_sweep replacement that returns ``specs``."""

    def _inner(_cfg: dict[str, Any], *, configs_root: Path) -> list[_StubSpec]:
        del _cfg, configs_root
        return specs

    return _inner


class TestRegenListMain:
    """End-to-end main() invocations of the generator script,
    with the harness body mocked. Only the dispatch glue is
    under test here."""

    def _patch_runtime(
        self,
        gen: types.ModuleType,
        specs: list[_StubSpec],
        output_root: Path,
    ) -> mock._patch_multiple:
        """Patch ``materialize_sweep`` and ``_dispatch`` so the
        runner does not need a real sweep YAML or harness; also
        patch the file writers that depend on git/Sionna."""
        patcher = mock.patch.multiple(
            gen,
            materialize_sweep=_mock_materialize_sweep(specs),
            _dispatch=_mock_dispatch,
            _git_commit_hash=lambda: "deadbeef",
            _module_version=lambda _name: "test",
            _salad_version=lambda: "test",
            load_sweep_yaml=lambda _path: {
                "name": "stub",
                "output_root": str(output_root),
            },
            _write_manifest=lambda *_a, **_kw: output_root / "manifest.json",
        )
        return patcher

    def test_regen_list_without_resume_returns_exit_code_1(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gen = _import_generator()
        list_path = tmp_path / "regen.json"
        list_path.write_text(json.dumps({"scenario_ids": ["some_id"]}) + "\n", encoding="utf-8")
        with self._patch_runtime(gen, [], tmp_path):
            rc = gen.main(
                [
                    "--sweep-config",
                    str(tmp_path / "stub.yaml"),  # ignored by mock
                    "--output-root",
                    str(tmp_path),
                    "--regen-list",
                    str(list_path),
                ]
            )
        assert rc == 1
        captured = capsys.readouterr()
        # The error message must direct the operator to add --resume.
        assert "--regen-list requires --resume" in captured.err

    def test_regen_list_with_missing_file_returns_exit_code_1(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gen = _import_generator()
        with self._patch_runtime(gen, [], tmp_path):
            rc = gen.main(
                [
                    "--sweep-config",
                    str(tmp_path / "stub.yaml"),
                    "--output-root",
                    str(tmp_path),
                    "--resume",
                    "--regen-list",
                    str(tmp_path / "nope.json"),
                ]
            )
        assert rc == 1
        captured = capsys.readouterr()
        assert "does not exist" in captured.err

    def test_regen_list_deletes_on_disk_artifacts_for_matched_ids(self, tmp_path: Path) -> None:
        gen = _import_generator()
        # Build three specs; only the middle one is in the regen list.
        specs = [
            _StubSpec(scenario_id="id_a"),
            _StubSpec(scenario_id="id_b"),
            _StubSpec(scenario_id="id_c"),
        ]
        # Pre-materialize all three artifact pairs.
        for spec in specs:
            _write_artifact_pair(tmp_path, spec.scenario_id)
        # Put just id_b in the regen list.
        list_path = tmp_path / "regen.json"
        list_path.write_text(json.dumps({"scenario_ids": ["id_b"]}) + "\n", encoding="utf-8")
        with self._patch_runtime(gen, specs, tmp_path):
            rc = gen.main(
                [
                    "--sweep-config",
                    str(tmp_path / "stub.yaml"),
                    "--output-root",
                    str(tmp_path),
                    "--resume",
                    "--regen-list",
                    str(list_path),
                ]
            )
        assert rc == 0
        # id_b's artifacts were deleted and then re-dispatched
        # (the _mock_dispatch does not write to disk, so they
        # stay absent after the run -- the test asserts the
        # *deletion* signal).
        assert not (tmp_path / "id_b.h5").is_file()
        assert not (tmp_path / "id_b.provenance.json").is_file()
        # id_a and id_c artifacts are untouched.
        assert (tmp_path / "id_a.h5").is_file()
        assert (tmp_path / "id_a.provenance.json").is_file()
        assert (tmp_path / "id_c.h5").is_file()
        assert (tmp_path / "id_c.provenance.json").is_file()

    def test_regen_list_unknown_id_is_warned_not_fatal(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        gen = _import_generator()
        specs = [_StubSpec(scenario_id="real_id")]
        _write_artifact_pair(tmp_path, "real_id")
        list_path = tmp_path / "regen.json"
        list_path.write_text(
            json.dumps({"scenario_ids": ["real_id", "phantom_id"]}) + "\n",
            encoding="utf-8",
        )
        with self._patch_runtime(gen, specs, tmp_path):
            rc = gen.main(
                [
                    "--sweep-config",
                    str(tmp_path / "stub.yaml"),
                    "--output-root",
                    str(tmp_path),
                    "--resume",
                    "--regen-list",
                    str(list_path),
                ]
            )
        assert rc == 0
        captured = capsys.readouterr()
        # The matched id was deleted...
        assert not (tmp_path / "real_id.h5").is_file()
        # ...and the unmatched id surfaced a WARNING (not a crash).
        assert "WARNING" in captured.out
        assert "phantom_id" in captured.out

    def test_resume_without_regen_list_preserves_existing_behavior(self, tmp_path: Path) -> None:
        """Sanity: --resume alone (no --regen-list) does NOT delete
        any artifacts; existing shards remain on disk."""
        gen = _import_generator()
        specs = [_StubSpec(scenario_id="resumed_id")]
        _write_artifact_pair(tmp_path, "resumed_id")
        with self._patch_runtime(gen, specs, tmp_path):
            rc = gen.main(
                [
                    "--sweep-config",
                    str(tmp_path / "stub.yaml"),
                    "--output-root",
                    str(tmp_path),
                    "--resume",
                ]
            )
        assert rc == 0
        # Resume preserves the existing artifacts.
        assert (tmp_path / "resumed_id.h5").is_file()
        assert (tmp_path / "resumed_id.provenance.json").is_file()
