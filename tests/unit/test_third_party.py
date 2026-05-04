"""Phase 2 Sprint 0 — third-party vendor path injection helper.

These tests are deliberately separate from ``test_bler_curves.py`` so a
breakage in ``ctl._third_party`` shows up as its own failure cluster
rather than masquerading as a SALAD-table problem.

What we check:

* The ``salad_root()`` anchor points at ``third_party/salad/`` relative
  to the repo root, regardless of where pytest is invoked from.
* ``import_salad()`` is idempotent — calling it twice does not double-
  insert into ``sys.path`` and returns the same module objects.
* ``import_salad()`` raises a *helpful* ImportError when the vendor
  directory is missing (we simulate this by temporarily renaming the
  directory in a tmp_path-aware fixture — see comments below).
* The bare names ``algos`` and ``utils`` exposed by SALAD's source
  resolve to the vendored copy, not to anything else on ``sys.path``.

We intentionally do **not** test what happens if a project on
``sys.path`` already provides a different module called ``algos``;
that's a documented design choice (use the helper, not direct imports)
and not something Phase 2 needs to handle.
"""

from __future__ import annotations

import importlib
import sys

import pytest


def test_salad_root_is_under_repo_third_party() -> None:
    from ctl._third_party import REPO_ROOT, salad_root

    root = salad_root()
    assert root.parent.name == "third_party"
    assert root.parent.parent == REPO_ROOT


def test_salad_root_exists_after_vendoring() -> None:
    """If this fails, the third_party/salad submodule is not initialized.

    Run ``git submodule update --init --recursive``, or use the wrapper
    ``bash scripts/infra/sync_third_party.sh``.
    """
    from ctl._third_party import salad_root

    root = salad_root()
    assert root.is_dir(), f"Vendored SALAD missing at {root}"
    # Spot-check the artifacts that downstream code actually opens.
    assert (root / "algos" / "salad.py").is_file()
    assert (root / "utils" / "interpolators.py").is_file()
    assert (root / "data" / "bler_table_sigmoid_fit.csv").is_file()


def test_import_salad_returns_modules_with_expected_attrs() -> None:
    from ctl._third_party import import_salad

    algos, utils = import_salad()

    # algos must expose the four classes the Sprint 2 SALAD adapter
    # will use.
    for name in ("ILLA", "OLLA", "SALAD", "LinkAdaptation"):
        assert hasattr(algos, name), f"algos.{name} missing — partial vendor copy?"

    # utils must expose the Sigmoid evaluator + the SINR estimators
    # SALAD chains through.
    for name in (
        "Sigmoid",
        "OLLASINREstimator",
        "StudentSINREstimator",
        "TeacherSINREstimator",
        "get_bler_sigmoid_params",
    ):
        assert hasattr(utils, name), f"utils.{name} missing — partial vendor copy?"


def test_import_salad_is_idempotent() -> None:
    from ctl._third_party import import_salad, salad_root

    algos1, utils1 = import_salad()
    algos2, utils2 = import_salad()

    # Same module objects, not just same names — reimporting must not
    # produce a second copy that would silently de-sync class
    # identities. (`isinstance(salad_inst, OLLA)` would break across
    # two distinct ``algos.olla`` modules.)
    assert algos1 is algos2
    assert utils1 is utils2

    # And the path entry must appear at most once.
    n_inserts = sum(1 for p in sys.path if p == str(salad_root()))
    assert n_inserts == 1


def test_import_salad_raises_when_vendor_dir_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """If a fresh clone forgets to init submodules, the error must be loud
    and must mention the actionable command (`git submodule update`)."""
    # Point the helper at an empty tmp directory by patching THIRD_PARTY_ROOT.
    import ctl._third_party as helper

    fake_root = tmp_path / "third_party"
    fake_root.mkdir()
    monkeypatch.setattr(helper, "THIRD_PARTY_ROOT", fake_root)

    # Drop any cached SALAD modules so the path probe runs fresh.
    for mod_name in list(sys.modules):
        if (
            mod_name == "algos"
            or mod_name.startswith("algos.")
            or mod_name == "utils"
            or mod_name.startswith("utils.")
        ):
            sys.modules.pop(mod_name, None)

    with pytest.raises(ImportError, match="submodule"):
        helper.import_salad()


def test_csv_path_constant_matches_helper() -> None:
    """The bler_curves SALAD_BLER_TABLE_PATH must be derived from the
    same anchor as ctl._third_party.salad_root, otherwise rebasing
    third_party/ would silently leave one path stale."""
    from ctl._third_party import salad_root
    from link_adaptation.bler_curves import SALAD_BLER_TABLE_PATH

    assert SALAD_BLER_TABLE_PATH.parent.parent == salad_root()
    assert SALAD_BLER_TABLE_PATH.name == "bler_table_sigmoid_fit.csv"


def test_link_adaptation_module_exposes_bler_curves() -> None:
    """``link_adaptation.bler_curves`` must be importable from the
    package's namespace (catches an empty __init__.py regression)."""
    importlib.import_module("link_adaptation.bler_curves")
