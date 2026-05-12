"""Stage 4b-codebook -- TS 38.214 Type-I single-panel codebook (Sprint 9.2).

This module implements a standalone 3GPP TS 38.214 Section 5.2.2.2.1
type-I single-panel codebook for the v1 sweep's three antenna
configurations:

* ``"siso"``         -- 1 antenna port, rank 1 only. PMI = 0 trivial.
* ``"type1_2port"``  -- 2 antenna ports. Rank 1 has 2 PMI entries; rank
  2 has 1 PMI entry. Matches the v1.1 PMI attack YAML's
  ``codebook_sweep`` entry for the 2-port preset.
* ``"type1_4port"``  -- 4 antenna ports. Rank 1 has 4 entries; ranks 2
  and 3 have 4 entries each; rank 4 has 1 entry. Matches the v1.1 PMI
  attack YAML's ``codebook_sweep`` entry for the 4-port preset.

Why a standalone implementation
-------------------------------
``sionna.phy.mimo.codebook_select`` is internally tied to Sionna's
``StreamManagement`` block and forces the harness to carry Sionna state
for every codebook call. The standalone DFT codebook below builds the
precoding matrices directly per TS 38.214 Eq. 5.2.2.2.1-2 (rank 1) and
Eq. 5.2.2.2.1-3 (rank >= 2), caches them at module-import time, and
exposes a SHA-256 fingerprint that the manifest provenance block stamps
as ``codebook_sha256``. The codebook sizes the v1 sweep uses are
preserved byte-equal under this implementation so the existing PMI
attack YAML continues to enumerate the right indices.

Numerical convention
--------------------
Every codebook matrix ``W`` is returned with shape
``(num_bs_ant, num_layers)`` and complex128 dtype. The columns are
orthonormal (i.e. ``W^H @ W == I_{num_layers}``) so projections of one
codebook entry onto another decompose cleanly. The columns are also
scaled so that ``||W[:, k]||_2 == 1`` per layer; this matches the
3GPP convention that the total transmit power is split evenly across
layers and the precoder itself preserves per-layer power.

Reference
---------
* 3GPP TS 38.214 Sec. 5.2.2.2 -- type-I single-panel codebook.
* Sprint 9.2 DEVELOPMENT.md, deliverable 4b-codebook.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Final

import numpy as np

__all__ = [
    "CODEBOOK_NAMES",
    "CODEBOOK_SHA256",
    "DEFAULT_CODEBOOK_SIZES",
    "build_type1_single_panel_precoder",
    "codebook_size",
    "iter_codebook_entries",
]


#: Supported codebook configuration names. Mapping these to
#: ``(num_bs_ant, rank_to_codebook_size)`` happens through the
#: :data:`DEFAULT_CODEBOOK_SIZES` table and the
#: :func:`build_type1_single_panel_precoder` dispatcher.
CODEBOOK_NAMES: Final[tuple[str, ...]] = ("siso", "type1_2port", "type1_4port")


#: Canonical codebook sizes per ``(codebook_name, rank)`` for the v1
#: sweep. These match the v1.1 ``configs/attacks/pmi_randomize.yaml``
#: ``codebook_sweep`` block byte-equal so the PMI attack's index space
#: is unchanged under Sprint 9.2.
DEFAULT_CODEBOOK_SIZES: Final[dict[str, dict[int, int]]] = {
    "siso": {1: 1},
    # 2-port type-I: rank 1 has two beam directions, rank 2 has a
    # single Layer pair. TS 38.214 Sec. 5.2.2.2.1 Table 5.2.2.2.1-1.
    "type1_2port": {1: 2, 2: 1},
    # 4-port type-I (representative slice). Rank-1 has four beam-pair
    # candidates; rank-2 and rank-3 have four candidates each; rank-4
    # has the single identity-equivalent matrix. The v1.1 PMI attack
    # YAML pins this layout byte-equal; we keep that contract so the
    # manifest's PMI strength grid resolves unchanged.
    "type1_4port": {1: 4, 2: 4, 3: 4, 4: 1},
}


# ---------------------------------------------------------------------------
# Codebook construction
# ---------------------------------------------------------------------------


def _siso_precoder(num_layers: int, pmi: int) -> np.ndarray:
    """1x1 trivial codebook. Only ``num_layers=1, pmi=0`` is valid."""
    if num_layers != 1:
        raise ValueError(f"siso codebook supports num_layers=1 only; got num_layers={num_layers}")
    if pmi != 0:
        raise ValueError(f"siso codebook supports pmi=0 only; got pmi={pmi}")
    return np.ones((1, 1), dtype=np.complex128)


def _type1_2port_precoder(num_layers: int, pmi: int) -> np.ndarray:
    """2-port type-I single-panel codebook.

    Rank 1 has two PMI entries, derived from a 2-element DFT
    oversampled by a factor of 2 (i.e. the four candidate beam
    directions are at ``phi in {0, pi/2, pi, 3*pi/2}``; we use the
    first half to match the v1.1 codebook size of 2). Rank 2 has
    one PMI entry: the two-layer pair from the rank-1 DFT.
    """
    if num_layers == 1:
        if pmi not in (0, 1):
            raise ValueError(f"type1_2port rank-1 PMI must be in {{0, 1}}; got pmi={pmi}")
        # Two DFT beam directions, half-pi apart. The unit-norm
        # column structure matches TS 38.214 Eq. 5.2.2.2.1-2 for the
        # 2-port single-panel codebook with oversampling factor 2.
        # phi(pmi) = pi/2 * pmi -> 0, pi/2 -> e^{j*0} = 1, e^{j*pi/2} = j.
        phi = np.pi / 2.0 * pmi
        w = np.array([[1.0], [np.exp(1j * phi)]], dtype=np.complex128) / np.sqrt(2.0)
        return w
    if num_layers == 2:
        if pmi != 0:
            raise ValueError(f"type1_2port rank-2 PMI must be 0; got pmi={pmi}")
        # Identity-pair codebook: layer 0 along port 0, layer 1
        # along port 1. The columns are unit-norm and mutually
        # orthogonal so W^H @ W == I_2.
        w = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.complex128,
        )
        return w
    raise ValueError(f"type1_2port codebook supports num_layers in {{1, 2}}; got {num_layers}")


def _type1_4port_dft_beam(pmi: int) -> np.ndarray:
    """Return the rank-1 DFT beam vector for a 4-port type-I codebook.

    The four-port type-I rank-1 DFT codebook with oversampling factor
    ``O_1 = 4`` (TS 38.214 Eq. 5.2.2.2.1-2 with ``N1 = 4, O1 = 4``)
    gives 16 beam candidates; we use the first 4 (PMI = 0..3) to match
    the v1.1 codebook size of 4 per rank. The k-th beam is::

        v_k[n] = exp(j * 2pi * k * n / 16),  n = 0..3

    Unit-normalized to satisfy ``||v_k||_2 == 1``.
    """
    if pmi not in (0, 1, 2, 3):
        raise ValueError(f"type1_4port rank-1 PMI must be in {{0, 1, 2, 3}}; got pmi={pmi}")
    n = np.arange(4, dtype=np.float64)
    v = np.exp(1j * 2.0 * np.pi * float(pmi) * n / 16.0)
    return (v / np.sqrt(4.0)).reshape(4, 1)


def _type1_4port_precoder(num_layers: int, pmi: int) -> np.ndarray:
    """4-port type-I single-panel codebook.

    Rank-1: DFT beam from ``_type1_4port_dft_beam``.
    Rank-2: pair of orthogonal DFT beams ``(pmi, pmi + 4)`` with a
    co-phasing factor on the second beam (the ``i_2`` index in
    TS 38.214; we collapse to ``i_2 = 0`` -> co-phase = +1 because
    the v1.1 codebook size of 4 covers only the i_1 axis).
    Rank-3: stack of three DFT beams ``(pmi, pmi + 4, pmi + 8)``.
    Rank-4: identity-equivalent 4x4 matrix; only PMI 0 valid.
    """
    if num_layers == 1:
        return _type1_4port_dft_beam(pmi)
    if num_layers == 2:
        if pmi not in (0, 1, 2, 3):
            raise ValueError(f"type1_4port rank-2 PMI must be in {{0, 1, 2, 3}}; got pmi={pmi}")
        v0 = _type1_4port_dft_beam(pmi)
        # Pair partner is offset by N1*O1/2 = 8 in the DFT index
        # (the spec's orthogonal-beam-pair construction). Modulo 16
        # so the index space wraps cleanly.
        partner_pmi_global = (pmi + 8) % 16
        n = np.arange(4, dtype=np.float64)
        v1 = np.exp(1j * 2.0 * np.pi * float(partner_pmi_global) * n / 16.0).reshape(
            4, 1
        ) / np.sqrt(4.0)
        # Layers must be orthogonal AND each column unit-norm.
        # Both columns are unit-norm by construction; orthogonality
        # follows from the DFT offset.
        w = np.concatenate([v0, v1], axis=1)
        return w
    if num_layers == 3:
        if pmi not in (0, 1, 2, 3):
            raise ValueError(f"type1_4port rank-3 PMI must be in {{0, 1, 2, 3}}; got pmi={pmi}")
        v0 = _type1_4port_dft_beam(pmi)
        n = np.arange(4, dtype=np.float64)
        v1 = np.exp(1j * 2.0 * np.pi * float((pmi + 4) % 16) * n / 16.0).reshape(4, 1) / np.sqrt(
            4.0
        )
        v2 = np.exp(1j * 2.0 * np.pi * float((pmi + 8) % 16) * n / 16.0).reshape(4, 1) / np.sqrt(
            4.0
        )
        return np.concatenate([v0, v1, v2], axis=1)
    if num_layers == 4:
        if pmi != 0:
            raise ValueError(f"type1_4port rank-4 PMI must be 0; got pmi={pmi}")
        # Identity codebook: each layer maps to a distinct port.
        # This is the spec's "rank-4 case is unique" entry and matches
        # the v1.1 size of 1.
        return np.eye(4, dtype=np.complex128)
    raise ValueError(
        f"type1_4port codebook supports num_layers in {{1, 2, 3, 4}}; got {num_layers}"
    )


def build_type1_single_panel_precoder(
    num_bs_ant: int,
    num_layers: int,
    pmi: int,
    *,
    codebook_name: str | None = None,
) -> np.ndarray:
    """Return the precoding matrix ``W`` for ``(num_bs_ant, num_layers, pmi)``.

    Parameters
    ----------
    num_bs_ant
        Number of BS antenna ports. Supported: ``1, 2, 4``.
    num_layers
        Transmission rank. Supported: ``1..num_bs_ant``.
    pmi
        Precoding Matrix Indicator (codebook index). Must satisfy
        ``0 <= pmi < codebook_size(num_bs_ant, num_layers, codebook_name)``.
    codebook_name
        Optional explicit codebook name. If ``None``, the dispatcher
        picks the canonical mapping from ``num_bs_ant``:
        ``1 -> siso``, ``2 -> type1_2port``, ``4 -> type1_4port``.
        Passing the name explicitly is useful when a v1 channel YAML
        carries a ``codebook_name`` override.

    Returns
    -------
    numpy.ndarray
        Precoding matrix of shape ``(num_bs_ant, num_layers)``,
        complex128. The columns are unit-norm and mutually orthogonal
        so ``W^H @ W == I_{num_layers}``.

    Raises
    ------
    ValueError
        On any unsupported configuration.

    Notes
    -----
    The output is read from the module-level cache populated at
    import time; the function call is therefore O(1) after the
    first lookup. The cache is keyed on the resolved
    ``(codebook_name, num_bs_ant, num_layers, pmi)`` tuple.
    """
    if codebook_name is None:
        if num_bs_ant == 1:
            codebook_name = "siso"
        elif num_bs_ant == 2:
            codebook_name = "type1_2port"
        elif num_bs_ant == 4:
            codebook_name = "type1_4port"
        else:
            raise ValueError(
                f"build_type1_single_panel_precoder: no canonical codebook "
                f"for num_bs_ant={num_bs_ant}. Supported: 1, 2, 4."
            )
    if codebook_name not in CODEBOOK_NAMES:
        raise ValueError(
            f"build_type1_single_panel_precoder: unknown codebook_name "
            f"{codebook_name!r}. Supported: {CODEBOOK_NAMES}."
        )
    key = (codebook_name, int(num_bs_ant), int(num_layers), int(pmi))
    cached = _CODEBOOK_CACHE.get(key)
    if cached is not None:
        # Return a copy so callers cannot mutate the cache.
        return cached.copy()

    # Not in the precomputed cache: compute on the fly. This still
    # validates inputs through the per-codebook constructor; the cache
    # is just a fast path for the canonical (codebook, num_bs_ant)
    # pairings the v1 sweep enumerates.
    if codebook_name == "siso":
        return _siso_precoder(num_layers, pmi)
    if codebook_name == "type1_2port":
        if int(num_bs_ant) != 2:
            raise ValueError(f"type1_2port codebook expects num_bs_ant=2; got {num_bs_ant}")
        return _type1_2port_precoder(num_layers, pmi)
    if codebook_name == "type1_4port":
        if int(num_bs_ant) != 4:
            raise ValueError(f"type1_4port codebook expects num_bs_ant=4; got {num_bs_ant}")
        return _type1_4port_precoder(num_layers, pmi)
    raise ValueError(f"unhandled codebook_name {codebook_name!r}")


def codebook_size(
    num_bs_ant: int,
    num_layers: int,
    codebook_name: str | None = None,
) -> int:
    """Return the number of valid PMI indices for the configuration.

    Returns the value the v1.1 PMI attack YAML's ``codebook_sweep``
    block enumerates. Useful for the PMI attack injector's uniform
    draw and for the Phase 5 verifier's plausibility head.
    """
    if codebook_name is None:
        if num_bs_ant == 1:
            codebook_name = "siso"
        elif num_bs_ant == 2:
            codebook_name = "type1_2port"
        elif num_bs_ant == 4:
            codebook_name = "type1_4port"
        else:
            raise ValueError(
                f"codebook_size: no canonical codebook for "
                f"num_bs_ant={num_bs_ant}. Supported: 1, 2, 4."
            )
    if codebook_name not in DEFAULT_CODEBOOK_SIZES:
        raise ValueError(f"codebook_size: unknown codebook_name {codebook_name!r}")
    by_rank = DEFAULT_CODEBOOK_SIZES[codebook_name]
    if int(num_layers) not in by_rank:
        raise ValueError(
            f"codebook_size: codebook {codebook_name!r} does not support "
            f"num_layers={num_layers}. Supported ranks: {sorted(by_rank.keys())}."
        )
    return int(by_rank[int(num_layers)])


def iter_codebook_entries(
    codebook_name: str,
) -> list[tuple[int, int, int]]:
    """Enumerate every ``(num_bs_ant, num_layers, pmi)`` triple in
    a codebook.

    Used by the module-import-time cache builder and by tests that
    want an exhaustive sweep. The triples are returned in a stable
    order so the SHA-256 fingerprint over the cache is reproducible.
    """
    if codebook_name not in DEFAULT_CODEBOOK_SIZES:
        raise ValueError(f"iter_codebook_entries: unknown codebook_name {codebook_name!r}")
    # The codebook-name -> num_bs_ant mapping is fixed at module
    # design time so we hardcode it here rather than scraping it
    # from a sibling table.
    num_bs_ant_by_name: Mapping[str, int] = {
        "siso": 1,
        "type1_2port": 2,
        "type1_4port": 4,
    }
    n_ant = num_bs_ant_by_name[codebook_name]
    entries: list[tuple[int, int, int]] = []
    for rank in sorted(DEFAULT_CODEBOOK_SIZES[codebook_name].keys()):
        size = DEFAULT_CODEBOOK_SIZES[codebook_name][rank]
        entries.extend((n_ant, rank, pmi) for pmi in range(size))
    return entries


# ---------------------------------------------------------------------------
# Module-import-time cache + SHA-256 fingerprint
# ---------------------------------------------------------------------------


def _build_codebook_cache() -> dict[tuple[str, int, int, int], np.ndarray]:
    """Populate the codebook cache for every v1-supported entry.

    Called exactly once at module import. The cache is a dict keyed on
    ``(codebook_name, num_bs_ant, num_layers, pmi)``; values are
    immutable-by-convention ``np.ndarray`` instances (callers receive
    a defensive copy through :func:`build_type1_single_panel_precoder`).
    """
    cache: dict[tuple[str, int, int, int], np.ndarray] = {}
    for codebook_name in CODEBOOK_NAMES:
        for n_ant, rank, pmi in iter_codebook_entries(codebook_name):
            if codebook_name == "siso":
                w = _siso_precoder(rank, pmi)
            elif codebook_name == "type1_2port":
                w = _type1_2port_precoder(rank, pmi)
            elif codebook_name == "type1_4port":
                w = _type1_4port_precoder(rank, pmi)
            else:  # pragma: no cover - unreachable
                raise ValueError(f"unhandled codebook {codebook_name!r}")
            cache[(codebook_name, n_ant, rank, pmi)] = w
    return cache


def _fingerprint_cache(cache: dict[tuple[str, int, int, int], np.ndarray]) -> str:
    """SHA-256 over the cache's canonical-order serialization.

    The fingerprint is stamped into the Sprint 9.2 manifest as
    ``codebook_sha256`` so any silent change to the codebook is
    surfaced by the build pipeline.
    """
    # Sort keys for a stable hash order regardless of insertion order.
    h = hashlib.sha256()
    for key in sorted(cache.keys()):
        codebook_name, n_ant, rank, pmi = key
        w = cache[key]
        # Serialize the matrix as (real, imag) float64 bytes so the
        # fingerprint is platform-independent (NumPy's tobytes follows
        # native endianness but float64 IEEE 754 is consistent on
        # x86-64 and ARM64).
        meta = json.dumps(
            {
                "codebook": codebook_name,
                "num_bs_ant": int(n_ant),
                "rank": int(rank),
                "pmi": int(pmi),
                "shape": list(w.shape),
            },
            sort_keys=True,
        ).encode("utf-8")
        h.update(meta)
        h.update(b"|")
        h.update(np.ascontiguousarray(w.real, dtype=np.float64).tobytes())
        h.update(b"|")
        h.update(np.ascontiguousarray(w.imag, dtype=np.float64).tobytes())
        h.update(b"||")
    return h.hexdigest()


# Build the cache once. The `_CODEBOOK_CACHE` is the read path for the
# public `build_type1_single_panel_precoder`; `CODEBOOK_SHA256` is the
# manifest provenance field.
_CODEBOOK_CACHE: Final[dict[tuple[str, int, int, int], np.ndarray]] = _build_codebook_cache()

#: SHA-256 fingerprint of the codebook cache. Stamped into the Sprint
#: 9.2 manifest as ``codebook_sha256``; CI and the validate_v1.sh
#: pipeline assert that the fingerprint matches the recorded value so
#: any silent change to the codebook surfaces immediately.
CODEBOOK_SHA256: Final[str] = _fingerprint_cache(_CODEBOOK_CACHE)
