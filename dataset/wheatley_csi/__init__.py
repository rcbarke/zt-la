"""Wheatley-CSI loaders + splits (Phase 5 Sprint 5.3).

Re-exports the two data-side building blocks the verifier training driver
consumes:

* :mod:`dataset.wheatley_csi.loaders` -- turns frozen-release HDF5 shards
  and ``data_samples/*.json`` vignette previews into torch-free
  :class:`~dataset.wheatley_csi.loaders.FeatureBundle` matrices through the
  single :func:`verifier.features.build_verifier_features` front end.
* :mod:`dataset.wheatley_csi.splits` -- deterministic **blocked** K-fold
  and OOD-by-attack-family partitions that block on scenario (never slot)
  and co-locate paired honest/attacked legs, so the detector cannot
  memorize a scenario or exploit a shared-RNG sibling.

Both stay numpy + stdlib at import time; ``h5py`` and ``torch`` are
imported lazily inside the readers / bundle materializer so this package
loads on a torch-free, h5py-free host (unit tests run on the vignette
previews without the LFS archive).
"""

from __future__ import annotations

from dataset.wheatley_csi.loaders import (
    FeatureBundle,
    LoaderError,
    ScenarioSample,
    build_bundle,
    features_for_columns,
    load_columns_from_hdf5,
    load_columns_from_vignette,
    load_sample_from_hdf5,
    load_sample_from_vignette,
)
from dataset.wheatley_csi.splits import (
    ATTACK_FAMILIES,
    BLOCK_POLICY_FIELDS,
    DEFAULT_BLOCK_POLICY,
    OODAttackSplit,
    ReleaseLike,
    SplitError,
    SplitPlan,
    attack_family,
    block_key,
    make_ood_attack_split,
    make_splits,
)

__all__ = [
    "ATTACK_FAMILIES",
    "BLOCK_POLICY_FIELDS",
    "DEFAULT_BLOCK_POLICY",
    "FeatureBundle",
    "LoaderError",
    "OODAttackSplit",
    "ReleaseLike",
    "ScenarioSample",
    "SplitError",
    "SplitPlan",
    "attack_family",
    "block_key",
    "build_bundle",
    "features_for_columns",
    "load_columns_from_hdf5",
    "load_columns_from_vignette",
    "load_sample_from_hdf5",
    "load_sample_from_vignette",
    "make_ood_attack_split",
    "make_splits",
]
