"""Wheatley-CSI verifier feature loaders (Phase 5 Sprint 5.3).

Turns frozen-release HDF5 shards *and* the ``data_samples/*.json`` vignette
previews into stacked verifier feature matrices the Sprint 5.3 trainer
consumes. Two input paths, one output contract:

* **HDF5 shard** (real training data): read schema-1.4 columns off disk and
  run them through :func:`verifier.features.build_verifier_features`.
  ``is_attacked`` / ``attack_label_id`` come from the shard columns.
* **Vignette preview** (LFS-free CI / smoke): read the schema-1.4
  ``verifier_features`` block (paper Eq. 4) that
  :mod:`attacks.impact.vignette_emit` writes into each ``data_samples/*.json``
  and run the *same* feature front end. The preview carries no label
  columns, so the caller supplies a scalar ``is_attacked`` (0 for a null
  vignette, 1 for an attacked one) which is broadcast per slot. This is the
  path that lets the unit tests train the MoE without the LFS archive
  (``OFFLINE_DEFENSE.md`` Sprint 5.1 / Phase 5 DoD).

Both paths converge on :class:`ScenarioSample` (one shard's features +
labels + provenance), and a set of samples is concatenated into a
torch-free :class:`FeatureBundle` (stacked ``X``/``y`` plus per-slot
scenario indices for group-aware bootstrap). The trainer materializes a
torch ``Dataset`` from the bundle via a lazy import, so
``import dataset.wheatley_csi.loaders`` stays torch-free
(``OFFLINE_DEFENSE.md`` Sec. 0.5).

Purity
------
numpy + stdlib at module load. ``h5py`` is imported lazily inside the HDF5
reader (a CPU-only host without h5py can still build bundles from
vignettes), and ``torch`` is imported lazily inside
:meth:`FeatureBundle.torch_dataset`. Reuses
:func:`verifier.features.build_verifier_features` rather than duplicating
the feature contract ("do not create parallel infrastructure").
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from verifier.features import (
    DEFAULT_WINDOW,
    FeatureVector,
    build_verifier_features,
    feature_names_for,
)

__all__ = [
    "FeatureBundle",
    "LoaderError",
    "ScenarioSample",
    "build_bundle",
    "features_for_columns",
    "load_columns_from_hdf5",
    "load_columns_from_vignette",
    "load_sample_from_hdf5",
    "load_sample_from_vignette",
]

_LFS_MARKER = "version https://git-lfs.github.com/spec/v1"


class LoaderError(ValueError):
    """A shard / vignette could not be loaded into a feature matrix."""


# ---------------------------------------------------------------------------
# Column readers
# ---------------------------------------------------------------------------


def _is_lfs_pointer(path: Path) -> bool:
    """True if ``path`` is a git-LFS pointer stand-in, not the real file."""
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        return fh.readline().startswith(_LFS_MARKER)


def load_columns_from_hdf5(shard_path: Path | str) -> dict[str, np.ndarray]:
    """Read an HDF5 shard into a ``name -> 1-D array`` mapping.

    Mirrors :func:`attacks.impact.replay._load_shard_columns`; h5py is
    imported lazily so a host without it can still use the vignette path.

    Raises
    ------
    LoaderError
        If the path is missing or an unmaterialized LFS pointer.
    """
    path = Path(shard_path)
    if not path.is_file():
        raise LoaderError(f"HDF5 shard not found: {path}")
    if path.suffix == ".json" and _is_lfs_pointer(path):
        raise LoaderError(f"shard is an LFS pointer stub (run 'git lfs pull'): {path}")
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise LoaderError(
            "h5py is required to read HDF5 shards; install it or use the vignette path"
        ) from exc

    columns: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        for name in f:
            dset = f[name]
            if hasattr(dset, "shape"):
                columns[name] = np.array(dset[:], copy=True)
    return columns


def load_columns_from_vignette(source: Path | str | Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Read a vignette preview's per-slot columns as ``name -> 1-D array``.

    ``source`` is a path to a ``data_samples/*.json`` file or an
    already-parsed mapping. Prefers the schema-1.4 ``verifier_features``
    block (paper Eq. 4) and falls back to the record root, matching
    :func:`scripts/infra/smoke_verifier_moe._load_columns`. Only
    list-valued fields (the per-slot columns) are materialized.

    Raises
    ------
    LoaderError
        On an unmaterialized LFS pointer or a record with no per-slot
        columns.
    """
    if isinstance(source, Mapping):
        record: Mapping[str, Any] = source
    else:
        path = Path(source)
        if not path.is_file():
            raise LoaderError(f"vignette not found: {path}")
        if _is_lfs_pointer(path):
            raise LoaderError(f"vignette is an LFS pointer stub (run 'git lfs pull'): {path}")
        with path.open("r", encoding="utf-8") as fh:
            record = json.load(fh)

    block: Mapping[str, Any] = record.get("verifier_features", record)
    columns = {k: np.asarray(v) for k, v in block.items() if isinstance(v, list)}
    if not columns:
        raise LoaderError("vignette carries no per-slot columns (no list-valued fields)")
    return columns


# ---------------------------------------------------------------------------
# ScenarioSample
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioSample:
    """One scenario's verifier features + labels + provenance.

    Attributes
    ----------
    scenario_id
        Manifest scenario id (or vignette stem).
    attack
        Attack operator (``"null"`` for the honest leg).
    seed
        Run seed, when known (``-1`` for a vignette with no seed metadata).
    features
        The :class:`verifier.features.FeatureVector` for this scenario.
    oracle_mediated
        Whether the features consumed oracle-mediated evidence.
    source
        ``"hdf5"`` or ``"vignette"`` (evidence-provenance for eval JSON).
    """

    scenario_id: str
    attack: str
    seed: int
    features: FeatureVector
    oracle_mediated: bool
    source: str

    @property
    def n_slots(self) -> int:
        return self.features.n_slots


def features_for_columns(
    columns: Mapping[str, Any],
    *,
    window: int = DEFAULT_WINDOW,
    harq_history: int | None = None,
    is_attacked: int | Sequence[int] | np.ndarray | None = None,
    attack_label_id: int | Sequence[int] | np.ndarray | None = None,
) -> FeatureVector:
    """Build a :class:`FeatureVector` from a raw column mapping.

    Optionally inject per-slot labels the source lacks: the vignette
    preview carries no ``is_attacked`` / ``attack_label_id`` column, so the
    caller passes a scalar (broadcast per slot) or an array. HDF5 shards
    already carry these columns, so callers on that path pass ``None`` and
    let :func:`build_verifier_features` read them from the record.

    ``harq_history`` is the Sprint R1.4 item-5b flag, forwarded verbatim
    to :func:`verifier.features.build_verifier_features` (``None`` keeps
    the frozen v1 feature set).
    """
    record: dict[str, Any] = dict(columns)
    n = _infer_n_slots(record)
    if is_attacked is not None:
        record["is_attacked"] = _broadcast_label(is_attacked, n, "is_attacked")
    if attack_label_id is not None:
        record["attack_label_id"] = _broadcast_label(attack_label_id, n, "attack_label_id")
    return build_verifier_features(record, window=window, harq_history=harq_history)


def _infer_n_slots(record: Mapping[str, Any]) -> int:
    for name in ("sinr_reconstructed_db_attacked", "cqi_attacked", "harq_feedback"):
        if name in record:
            return int(np.asarray(record[name]).shape[0])
    # Fall back to the first array-like column.
    for value in record.values():
        arr = np.asarray(value)
        if arr.ndim == 1:
            return int(arr.shape[0])
    raise LoaderError("cannot infer slot count: record has no 1-D columns")


def _broadcast_label(label: int | Sequence[int] | np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(label)
    if arr.ndim == 0:
        return np.full(n, int(arr), dtype=np.int64)
    if int(arr.shape[0]) != n:
        raise LoaderError(f"{name} has length {arr.shape[0]}, expected {n}")
    return arr.astype(np.int64)


def load_sample_from_hdf5(
    shard_path: Path | str,
    *,
    scenario_id: str,
    attack: str,
    seed: int = -1,
    window: int = DEFAULT_WINDOW,
    harq_history: int | None = None,
) -> ScenarioSample:
    """Load one scenario's :class:`ScenarioSample` from an HDF5 shard."""
    columns = load_columns_from_hdf5(shard_path)
    fv = features_for_columns(columns, window=window, harq_history=harq_history)
    return ScenarioSample(
        scenario_id=scenario_id,
        attack=attack,
        seed=int(seed),
        features=fv,
        oracle_mediated=fv.oracle_mediated,
        source="hdf5",
    )


def load_sample_from_vignette(
    source: Path | str | Mapping[str, Any],
    *,
    scenario_id: str,
    attack: str,
    is_attacked: int,
    attack_label_id: int = 0,
    seed: int = -1,
    window: int = DEFAULT_WINDOW,
    harq_history: int | None = None,
) -> ScenarioSample:
    """Load one :class:`ScenarioSample` from a vignette preview.

    ``is_attacked`` (0/1) and ``attack_label_id`` are injected per slot
    because the preview block carries no label column.
    """
    columns = load_columns_from_vignette(source)
    fv = features_for_columns(
        columns,
        window=window,
        harq_history=harq_history,
        is_attacked=is_attacked,
        attack_label_id=attack_label_id,
    )
    return ScenarioSample(
        scenario_id=scenario_id,
        attack=attack,
        seed=int(seed),
        features=fv,
        oracle_mediated=fv.oracle_mediated,
        source="vignette",
    )


# ---------------------------------------------------------------------------
# FeatureBundle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureBundle:
    """Stacked per-slot features + labels for a set of scenarios.

    Torch-free by construction. The trainer materializes a torch
    ``TensorDataset`` from it lazily via :meth:`torch_dataset`.

    Attributes
    ----------
    x
        ``(N, F)`` float32 feature matrix in :attr:`feature_names` order.
    y
        ``(N,)`` int64 ``is_attacked`` labels.
    attack_label_id
        ``(N,)`` int64 attack-label ids (for stratified eval; the verifier
        is not trained as an attack classifier).
    scenario_index
        ``(N,)`` int64 index into :attr:`scenario_ids` -- the owning
        scenario of each row, for group-aware bootstrap.
    scenario_ids, scenario_attacks, scenario_seeds
        Per-scenario metadata (length ``n_scenarios``), in the order the
        bundle was assembled.
    feature_names
        Column order (the contract the samples were built under; the
        frozen v1 :data:`FEATURE_NAMES` when ``harq_history`` is None).
    window
        Causal window used to build the features.
    any_oracle_mediated
        Whether any constituent sample consumed oracle-mediated evidence.
    harq_history
        Sprint R1.4 item-5b flag the samples were built with (``None``
        for the frozen v1 feature set).
    """

    x: np.ndarray
    y: np.ndarray
    attack_label_id: np.ndarray
    scenario_index: np.ndarray
    scenario_ids: tuple[str, ...]
    scenario_attacks: tuple[str, ...]
    scenario_seeds: tuple[int, ...]
    feature_names: tuple[str, ...]
    window: int
    any_oracle_mediated: bool
    harq_history: int | None = None

    @property
    def n_slots(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_scenarios(self) -> int:
        return len(self.scenario_ids)

    @property
    def positive_rate(self) -> float:
        """Fraction of slots labeled attacked (class balance for pos_weight)."""
        return float(self.y.mean()) if self.y.size else 0.0

    def provenance(self) -> dict[str, Any]:
        """JSON- and sort-friendly provenance block."""
        return {
            "n_slots": self.n_slots,
            "n_features": self.n_features,
            "n_scenarios": self.n_scenarios,
            "feature_names": list(self.feature_names),
            "window": int(self.window),
            "harq_history": None if self.harq_history is None else int(self.harq_history),
            "positive_rate": self.positive_rate,
            "any_oracle_mediated": bool(self.any_oracle_mediated),
        }

    def torch_dataset(self) -> Any:
        """Materialize a torch ``TensorDataset`` of ``(x_row, y_row)``.

        Lazy torch import so the bundle stays usable on a torch-free host.
        """
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise LoaderError("torch is required for torch_dataset()") from exc
        from torch.utils.data import TensorDataset

        return TensorDataset(
            torch.as_tensor(self.x, dtype=torch.float32),
            torch.as_tensor(self.y, dtype=torch.float32),
        )


def build_bundle(
    samples: Sequence[ScenarioSample],
    *,
    window: int | None = None,
    harq_history: int | None = None,
) -> FeatureBundle:
    """Concatenate scenario samples into a single :class:`FeatureBundle`.

    Parameters
    ----------
    samples
        Non-empty sequence of :class:`ScenarioSample`. All must share the
        feature contract selected by ``harq_history`` and the same causal
        window.
    window
        Optional expected window; if given, every sample must match it.
    harq_history
        Expected Sprint R1.4 feature contract. ``None`` (default) demands
        the frozen v1 :data:`FEATURE_NAMES`; 5/10/20 demands the matching
        history-variant contract. Every sample must have been built with
        the same setting -- a mismatch fails loud here rather than as a
        shape error inside the detector.

    Raises
    ------
    LoaderError
        On an empty sequence or a window/contract disagreement.
    """
    if not samples:
        raise LoaderError("build_bundle: no samples provided")

    windows = {int(s.features.window) for s in samples}
    if len(windows) != 1:
        raise LoaderError(f"samples disagree on causal window: {sorted(windows)!r}")
    bundle_window = windows.pop()
    if window is not None and window != bundle_window:
        raise LoaderError(f"expected window {window}, samples carry {bundle_window}")

    expected_names = feature_names_for(harq_history)
    for s in samples:
        if s.features.harq_history != harq_history:
            raise LoaderError(
                f"sample {s.scenario_id!r} was built with harq_history="
                f"{s.features.harq_history!r}, expected {harq_history!r}"
            )
        if tuple(s.features.names) != expected_names:
            raise LoaderError(
                f"sample {s.scenario_id!r} has non-canonical feature order for "
                f"harq_history={harq_history!r}"
            )

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    aid_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    ids: list[str] = []
    attacks: list[str] = []
    seeds: list[int] = []
    any_oracle = False

    for i, s in enumerate(samples):
        fv = s.features
        x_parts.append(fv.matrix.astype(np.float32, copy=False))
        y_parts.append(fv.labels.astype(np.int64, copy=False))
        aid_parts.append(fv.attack_label_id.astype(np.int64, copy=False))
        idx_parts.append(np.full(fv.n_slots, i, dtype=np.int64))
        ids.append(s.scenario_id)
        attacks.append(s.attack)
        seeds.append(int(s.seed))
        any_oracle = any_oracle or bool(s.oracle_mediated)

    return FeatureBundle(
        x=np.concatenate(x_parts, axis=0),
        y=np.concatenate(y_parts, axis=0),
        attack_label_id=np.concatenate(aid_parts, axis=0),
        scenario_index=np.concatenate(idx_parts, axis=0),
        scenario_ids=tuple(ids),
        scenario_attacks=tuple(attacks),
        scenario_seeds=tuple(seeds),
        feature_names=expected_names,
        window=bundle_window,
        any_oracle_mediated=any_oracle,
        harq_history=harq_history,
    )
