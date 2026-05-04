"""Controlled imports for vendored third-party source trees.

Closing the Loop vendors a few research repositories (currently SALAD) that
are not distributed as pip packages and whose internal layout uses bare
top-level imports like ``from algos import SALAD`` and ``from utils import
Sigmoid``. Naively adding ``third_party/salad/`` to ``sys.path`` would
expose those bare names globally and risk shadowing other packages on the
path.

This module provides a single, controlled entry point per vendored tree.
Callers do::

    from ctl._third_party import import_salad
    salad_algos, salad_utils = import_salad()
    SALAD = salad_algos.SALAD

We perform the ``sys.path`` insertion lazily and idempotently. Once a
vendored tree has been imported, subsequent calls are no-ops. The helpers
are also the right place to surface a clear error when the vendor
directory is missing — for example, when a fresh clone has not yet run
``scripts/infra/sync_third_party.sh``.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

__all__ = [
    "REPO_ROOT",
    "THIRD_PARTY_ROOT",
    "salad_root",
    "import_salad",
]

# ---------------------------------------------------------------------------
# Repository layout anchors
# ---------------------------------------------------------------------------
# ``ctl`` is installed at ``src/ctl/_third_party.py`` via the src-layout.
# The repo root is therefore three parents up. We resolve once at import
# time; the anchor never moves at runtime.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
THIRD_PARTY_ROOT: Path = REPO_ROOT / "third_party"


def salad_root() -> Path:
    """Absolute path to the vendored SALAD source tree.

    Does not check that the directory exists; use :func:`import_salad`
    when you actually need the modules. Useful when you only need the
    BLER CSV file (``salad_root() / "data" / "bler_table_sigmoid_fit.csv"``)
    and want to skip the ``sys.path`` injection.
    """
    return THIRD_PARTY_ROOT / "salad"


def _ensure_on_path(directory: Path, label: str) -> None:
    """Insert ``directory`` at the head of ``sys.path`` if not already present.

    Raises ImportError with an actionable message if the directory does
    not exist on disk.
    """
    if not directory.is_dir():
        raise ImportError(
            f"Vendored '{label}' submodule not initialized at {directory}.\n"
            f"Run `git submodule update --init --recursive` (or "
            f"`bash scripts/infra/sync_third_party.sh`) to populate "
            f"third_party/."
        )
    path_str = str(directory)
    if path_str not in sys.path:
        # Insert at index 0 so the vendored copy wins over any global
        # package of the same bare name.
        sys.path.insert(0, path_str)


def import_salad() -> tuple[ModuleType, ModuleType]:
    """Import SALAD's ``algos`` and ``utils`` packages.

    Returns
    -------
    (salad_algos, salad_utils)
        The two top-level packages exposed by the SALAD source tree.
        ``salad_algos`` exposes ``ILLA``, ``OLLA``, ``SALAD``,
        ``LinkAdaptation``. ``salad_utils`` exposes ``Sigmoid``,
        ``OLLASINREstimator``, ``StudentSINREstimator``,
        ``TeacherSINREstimator``, ``get_bler_sigmoid_params``, etc.

    Raises
    ------
    ImportError
        If ``third_party/salad/`` is missing on disk, or if SALAD's own
        imports fail (typically a missing numpy/pandas in the venv).

    Notes
    -----
    This is the only sanctioned way to load SALAD. Do not import ``algos``
    or ``utils`` directly anywhere else in the project — those bare names
    are too generic and may collide with other modules in the future.
    """
    _ensure_on_path(salad_root(), "salad")
    # Use ``importlib`` rather than the ``import`` statement so the helper
    # itself never gains a static dependency on the vendored modules.
    salad_algos = importlib.import_module("algos")
    salad_utils = importlib.import_module("utils")
    return salad_algos, salad_utils
