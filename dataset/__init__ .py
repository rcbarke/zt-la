"""Wheatley-CSI dataset package (Phase 5 Sprint 5.3).

Holds the dataset-side loaders and split constructors the Zero-Trust CSI
Verifier trains against. Kept a thin, torch-free package so
``import dataset.wheatley_csi.loaders`` resolves on a CPU-only host
without pulling the heavy Sionna / torch stack at import time
(``OFFLINE_DEFENSE.md`` Sec. 0.5). The frozen manifests and shard
archives live under ``dataset/wheatley_csi/manifests/`` and are indexed
by :class:`attacks.impact.replay.FrozenRelease`, not imported here.
"""

from __future__ import annotations
