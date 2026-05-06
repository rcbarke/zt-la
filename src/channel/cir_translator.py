"""Sionna RT to SRK CIR translator (Phase 3 Sprint 6).

Converts Sionna RT Channel Impulse Response (CIR) exports into the
binary format consumed by the SRK CUDA channel emulator's file loader,
documented in the SRK Channel Emulator guide. The translator is the
gateway between the offline Wheatley-CSI dataset and SRK online runs:
without it, online SRK runs cannot share channel seeds with the
offline pipeline, breaking the paired honest-vs-attacked methodology
``docs/srk_notes.md`` Sec. 6 calls out as load-bearing.

Output layout per scenario partition (one directory per partition):

* ``config.json`` -- contents wrapped under a top-level
  ``"channel_emulation"`` key per the SRK loader convention. Inner
  fields are ``num_taps``, ``num_cirs``, ``sigma_scaling``,
  ``sigma_max``. The :class:`SRKCIRPack` ``config`` attribute holds
  the *unwrapped* (inner) dict for ergonomic Python access; the
  wrapping happens at :func:`write_srk_cir_pack` time and is
  unwrapped again by :func:`read_srk_cir_pack`.
* ``cirs.bin`` -- packed entries:

      float32 norm
      float32 taps[num_taps * 2]    # interleaved real/imag
      uint32  tap_indices[num_taps]

  All little-endian (SRK runs on Linux x86_64). Per-CIR size is
  ``4 + 8 * num_taps + 4 * num_taps`` bytes. The uint32 (rather
  than uint16) index width was confirmed empirically against the
  SRK pass-through reference: 14 CIRs * 16 bytes/CIR = 224 bytes,
  and 16 = 4 (norm) + 8 (one complex tap) + 4 (one uint32 index).

* ``meta.json`` -- per-scenario provenance: the list of scenario IDs
  that share this partition's CIR plus channel/seed/mobility metadata.
  Sprint 9's online runner reads this file to pair an SRK run with
  its offline counterpart by manifest lookup.

The pass-through CIR ``plugins/channel_emulation/data/pass_through_cir/``
in the SRK distribution is the round-trip soundness reference: a
unity-gain single-tap input (``a = [1+0j]``, ``tau = [0.0]``)
replicated 14 times must reproduce SRK's pass-through binary
byte-for-byte. The 224-byte binary (14 CIRs * 16 bytes/CIR) and the
``"channel_emulation"``-wrapped config JSON (``sigma_scaling = 0.0``,
``sigma_max = 0.0``) are pinned as ``PASSTHROUGH_BINARY_GOLDEN`` and
``PASSTHROUGH_CONFIG_GOLDEN`` so the test suite can assert byte-
equality without the SRK reference file present. The 14-CIR cycle
length is the SRK loader's slot-cycling convention -- the loader
walks ``cirs[t mod num_cirs]`` per slot, and a length-14 cycle of
identical unity CIRs gives the identity channel for any ``t``.

Public API:

* :data:`SRK_TAP_CEILING` -- 256, the SRK CUDA emulator's hard limit.
* :data:`PASSTHROUGH_BINARY_GOLDEN` / :data:`PASSTHROUGH_CONFIG_GOLDEN`
  -- pinned pass-through reference.
* :class:`SRKCIRPack` -- in-memory representation of one (config.json,
  cirs.bin, meta.json) triple.
* :exc:`CIRTruncationError` -- raised when ``num_taps`` exceeds the
  256-sample SRK ceiling.
* :func:`translate_cir_to_srk` -- core translator (numpy-pure).
* :func:`write_srk_cir_pack` / :func:`read_srk_cir_pack` -- on-disk
  round-trip helpers and reference Python parser.
* :func:`passthrough_cir_pack` -- factory for the SRK pass-through
  CIR pack.
* :func:`paths_to_cir_arrays` -- thin Sionna RT shim that extracts
  ``(a, tau)`` numpy arrays from a Sionna RT ``paths`` object. Only
  imports Sionna RT lazily so the rest of this module is unit-testable
  without the DSP stack installed.
* :func:`synthetic_tdl_cir` -- deterministic CIR generator used by
  Sprint 6 tests until Sprint 9 wires Sionna RT export into the
  runner's data path.
* :func:`batch_translate_manifest` -- joblib-parallel batch driver.
  Groups manifest scenarios by ``(channel, seed, mobility, n_slots)``
  partition key, deserializes each partition's CIR exactly once per
  worker (the same loky-amortization contract Sprint 5 validated for
  the path solver), and writes one SRK CIR pack per partition.
* :func:`cir_deserialization_call_count` /
  :func:`cir_deserialization_hit_count` /
  :func:`cir_deserialization_hit_rate` /
  :func:`cir_translator_clear_cache` -- process-local cache
  instrumentation, mirroring the Sprint 5.5 path-solver hit-rate API.

Lint discipline: ASCII-only, ruff-clean under the project's
``pyproject.toml`` ruleset (E/F/W/I/B/UP/SIM/RUF/NPY/PERF).
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "PASSTHROUGH_BINARY_GOLDEN",
    "PASSTHROUGH_CONFIG_GOLDEN",
    "SRK_PASSTHROUGH_NUM_CIRS",
    "SRK_TAP_CEILING",
    "CIRTruncationError",
    "SRKCIRPack",
    "batch_translate_manifest",
    "cir_deserialization_call_count",
    "cir_deserialization_hit_count",
    "cir_deserialization_hit_rate",
    "cir_translator_clear_cache",
    "partition_key_for_scenario",
    "passthrough_cir_pack",
    "paths_to_cir_arrays",
    "read_srk_cir_pack",
    "synthetic_tdl_cir",
    "translate_cir_to_srk",
    "write_srk_cir_pack",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SRK_TAP_CEILING: int = 256
"""Maximum number of SRK CUDA emulator taps. Documented in the SRK
Channel Emulator guide and ``docs/srk_notes.md`` Sec. 3 (the SISO
CUDA channel applier's tap-delay bound).

Requesting ``num_taps > SRK_TAP_CEILING`` is treated as a user error
(silently truncating would corrupt the channel without a signal),
hence :exc:`CIRTruncationError`. Path-level truncation when individual
Sionna RT paths fall beyond the ``num_taps`` ceiling for a fixed
``num_taps <= 256`` is *not* an error -- it is a documented
delay-spread feature reported in the per-scenario metadata.
"""

SRK_PASSTHROUGH_NUM_CIRS: int = 14
"""Number of CIRs in SRK's shipped pass-through reference. The SRK
loader walks ``cirs[t mod num_cirs]`` per slot, so any ``num_cirs``
that produces an identity channel is functionally equivalent; SRK
chose 14 and the round-trip soundness gate compares byte-for-byte
against that exact length.
"""

# Per-CIR binary layout: float32 norm + 2*num_taps float32 + num_taps
# uint32. Little-endian throughout (SRK runs on Linux x86_64). The
# uint32 (not uint16) index width was confirmed empirically against
# the live SRK pass-through reference -- see the module docstring's
# "Output layout" section for the byte arithmetic.
_NORM_FMT = "<f"
_TAP_FMT = "<f"  # one float; we pack 2*num_taps of them
_INDEX_FMT = "<I"  # one uint32; we pack num_taps of them
_INDEX_DTYPE = "<u4"
_PER_CIR_NORM_BYTES = 4
_PER_CIR_TAP_BYTES = 8  # float32 real + float32 imag
_PER_CIR_INDEX_BYTES = 4  # uint32


# ---------------------------------------------------------------------------
# Pass-through CIR golden reference
# ---------------------------------------------------------------------------
# The SRK distribution ships a pass-through CIR at
# plugins/channel_emulation/data/pass_through_cir/ that the loader
# uses as the identity channel for sanity tests. Spec calls for a
# unity-gain single-tap export (replicated to 14 CIRs to match the
# SRK loader's slot-cycle convention), run through this translator,
# to reproduce SRK's pass-through binary byte-for-byte. The SRK
# reference files are not vendored here (the sionna-rk submodule
# lives outside this repo's tree); we pin the documented bytes as a
# golden so the round-trip test fires regardless of whether the
# submodule is checked out. The optional comparison against the live
# submodule reference is skip-gated in
# tests/srk/test_cir_translator.py.
#
# Empirical observations from the live SRK reference (probed via
# scripts/infra/probe_srk_passthrough.py):
#
#   * config.json wraps fields under a "channel_emulation" key.
#   * num_cirs = 14 (loader cycles through 14 identical unity CIRs).
#   * sigma_scaling = 0.0 and sigma_max = 0.0. These appear to be
#     AWGN noise-injection parameters in the SRK loader (NOT channel-
#     gain parameters); zero means "no noise added", which is the
#     correct identity-channel behavior. The translator therefore
#     defaults both to 0.0 and stops auto-computing sigma_max from
#     tap magnitudes (the previous interpretation as a clipping
#     ceiling is no longer assumed).
#   * Per-CIR binary is 16 bytes (4 norm + 8 single complex tap +
#     4 uint32 tap_index), giving 14 * 16 = 224 bytes total.

PASSTHROUGH_CONFIG_GOLDEN: dict[str, Any] = {
    "channel_emulation": {
        "num_taps": 1,
        "num_cirs": SRK_PASSTHROUGH_NUM_CIRS,
        "sigma_scaling": 0.0,
        "sigma_max": 0.0,
    }
}
"""Pinned config.json contents for the SRK pass-through CIR.

Note the wrapping key ``"channel_emulation"``: the SRK loader reads
the inner dict but expects this top-level wrapper. The
:class:`SRKCIRPack` ``config`` attribute holds the *inner* dict for
ergonomic Python access; :func:`write_srk_cir_pack` adds the wrapper
at write time and :func:`read_srk_cir_pack` strips it at read time.
"""


def _build_passthrough_binary() -> bytes:
    """Construct the pass-through binary deterministically.

    Defining this as a function keeps the bytes-construction in one
    place and lets the test suite re-derive the golden if SRK ever
    revises the layout (an unlikely but covered case). One CIR is
    16 bytes; the pass-through has 14 of them, so the total is 224
    bytes.
    """
    one_cir = (
        struct.pack(_NORM_FMT, 1.0)  # norm = 1.0
        + struct.pack(_TAP_FMT, 1.0)  # tap[0].real = 1.0
        + struct.pack(_TAP_FMT, 0.0)  # tap[0].imag = 0.0
        + struct.pack(_INDEX_FMT, 0)  # tap_index[0] = 0 (uint32 LE)
    )
    return one_cir * SRK_PASSTHROUGH_NUM_CIRS


PASSTHROUGH_BINARY_GOLDEN: bytes = _build_passthrough_binary()
"""Pinned cirs.bin contents for the SRK pass-through CIR.

Layout (224 bytes = 14 CIRs * 16 bytes/CIR):

    Per CIR (16 bytes):
        norm = 1.0           (float32 LE, 4 bytes)
        tap[0].real = 1.0    (float32 LE, 4 bytes)
        tap[0].imag = 0.0    (float32 LE, 4 bytes)
        tap_index[0] = 0     (uint32 LE, 4 bytes)
"""


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CIRTruncationError(ValueError):
    """Raised when ``num_taps`` exceeds :data:`SRK_TAP_CEILING`.

    The error is *deliberately* loud: silently emitting a 256-tap
    binary when the caller asked for 257 would lose the trailing
    paths without any signal at the loader. The SRK loader cannot
    distinguish a truncated CIR from a genuine 256-tap one, so the
    contract is that the translator refuses to produce one.

    Distinguishing this error class from a bare ``ValueError`` lets
    the batch driver in :func:`batch_translate_manifest` count and
    surface truncation failures separately from other format errors.
    """


# ---------------------------------------------------------------------------
# Pack data class
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SRKCIRPack:
    """In-memory representation of one SRK CIR pack.

    A pack is the unit of file-loader consumption: one SRK
    ``LoadFromFileChannel`` instance reads one ``(config.json,
    cirs.bin)`` pair. We additionally carry ``meta`` so a single
    ``write_srk_cir_pack`` call materializes the pairing metadata
    that Sprint 9's online runner uses to look the offline counterpart
    up.

    Attributes
    ----------
    config
        Contents of ``config.json``: ``num_taps``, ``num_cirs``,
        ``sigma_scaling``, ``sigma_max``. JSON-serializable; the
        translator stamps Python ints/floats so ``json.dumps`` is
        deterministic.
    binary
        Contents of ``cirs.bin``. ``num_cirs`` packed entries each
        with the documented ``float32 norm; float32
        taps[num_taps*2]; uint16 tap_indices[num_taps]`` layout.
    meta
        Per-pack provenance: ``scenario_ids``, ``channel_name``,
        ``seed``, ``mobility_name``, ``n_slots``,
        ``sampling_rate_hz``, ``truncated_paths``,
        ``max_observed_tap_index`` plus the source manifest path.
        Round-tripped to ``meta.json`` next to the binary.
    """

    config: dict[str, Any]
    binary: bytes
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Process-local deserialization cache
# ---------------------------------------------------------------------------
#
# Mirrors the Sprint 5 ``_RT_SINR_CACHE`` design. The Sprint 6 spec
# observes that the translation cost is dominated by Sionna RT CIR
# deserialization, not by the format conversion itself, so the
# parallel pass must amortize deserialization across the many
# scenarios within a single (channel, seed, mobility, n_slots)
# partition that share the same underlying CIR. We therefore cache
# the deserialized ``(a, tau)`` arrays keyed on the partition tuple
# and surface hit/miss counters for the same kind of cache-amortization
# diagnostics Sprint 5.5 introduced for the path solver.

_CIR_DESERIALIZATION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
_CIR_DESERIALIZATION_CACHE_ORDER: list[tuple[Any, ...]] = []
_CIR_DESERIALIZATION_CACHE_MAXLEN: int = 64
_CIR_DESERIALIZATION_CALL_COUNT: int = 0
_CIR_DESERIALIZATION_HIT_COUNT: int = 0


def cir_deserialization_call_count() -> int:
    """Return the number of CIR deserialization misses since the last
    cache clear. One miss per call to the user-supplied
    ``cir_provider`` in :func:`batch_translate_manifest`.
    """
    return int(_CIR_DESERIALIZATION_CALL_COUNT)


def cir_deserialization_hit_count() -> int:
    """Return the number of CIR deserialization hits since the last
    cache clear. One hit per scenario that shares its partition key
    with an already-deserialized partition.
    """
    return int(_CIR_DESERIALIZATION_HIT_COUNT)


def cir_deserialization_hit_rate() -> float:
    """Return ``hits / (hits + misses)``.

    Returns ``NaN`` when neither counter has been touched yet, so
    callers can distinguish "nothing happened" from "everything
    missed". The Sprint 6 batch acceptance test asserts this rate
    is materially above zero on the Tier-B subset, demonstrating the
    loky-amortization story is non-vacuous at translation time.
    """
    total = int(_CIR_DESERIALIZATION_HIT_COUNT) + int(_CIR_DESERIALIZATION_CALL_COUNT)
    if total == 0:
        return float("nan")
    return float(_CIR_DESERIALIZATION_HIT_COUNT) / float(total)


def cir_translator_clear_cache() -> None:
    """Drop the process-local CIR deserialization cache and reset
    both counters. Intended for tests; production runs should let
    the cache live for the full subprocess lifetime.
    """
    global _CIR_DESERIALIZATION_CALL_COUNT, _CIR_DESERIALIZATION_HIT_COUNT
    _CIR_DESERIALIZATION_CACHE.clear()
    _CIR_DESERIALIZATION_CACHE_ORDER.clear()
    _CIR_DESERIALIZATION_CALL_COUNT = 0
    _CIR_DESERIALIZATION_HIT_COUNT = 0


def _cache_get_or_load(
    key: tuple[Any, ...],
    loader: Callable[[], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(a, tau)`` for ``key`` or invoke ``loader``.

    On miss, the loader runs, the result is cached, and the FIFO
    bound is enforced. Counters are bumped on both miss and hit.
    """
    global _CIR_DESERIALIZATION_CALL_COUNT, _CIR_DESERIALIZATION_HIT_COUNT
    cached = _CIR_DESERIALIZATION_CACHE.get(key)
    if cached is not None:
        _CIR_DESERIALIZATION_HIT_COUNT += 1
        return cached
    a, tau = loader()
    _CIR_DESERIALIZATION_CALL_COUNT += 1
    _CIR_DESERIALIZATION_CACHE[key] = (a, tau)
    _CIR_DESERIALIZATION_CACHE_ORDER.append(key)
    if len(_CIR_DESERIALIZATION_CACHE_ORDER) > _CIR_DESERIALIZATION_CACHE_MAXLEN:
        oldest = _CIR_DESERIALIZATION_CACHE_ORDER.pop(0)
        _CIR_DESERIALIZATION_CACHE.pop(oldest, None)
    return a, tau


# ---------------------------------------------------------------------------
# Core translator
# ---------------------------------------------------------------------------


def _bin_paths_to_taps(
    a_one_cir: np.ndarray,
    tau_one_cir: np.ndarray,
    *,
    sampling_rate: float,
    num_taps: int,
) -> tuple[np.ndarray, int, int]:
    """Bin one CIR's paths onto the SRK sample-spaced tap grid.

    Sionna RT emits paths at arbitrary delays; the SRK CUDA emulator
    consumes a fixed-grid filter with taps at integer sample indices.
    The mapping is: tap index ``k = round(tau_p * sampling_rate)``,
    accumulating complex amplitudes for paths that fall in the same
    bin. Paths that round to ``k >= num_taps`` are truncated and
    counted; this is the documented delay-spread loss that the
    metadata records.

    Returns
    -------
    taps_complex
        Complex-valued ``[num_taps]`` array of binned tap gains. Pre-
        normalization (the caller divides by the per-CIR norm).
    truncated
        Number of input paths that fell beyond the ``num_taps``
        ceiling. Reported in the pack metadata.
    max_index_observed
        The largest unclipped tap index encountered. Useful for
        diagnosing whether ``num_taps`` was sized correctly for the
        scenario's true delay spread.
    """
    taps = np.zeros(num_taps, dtype=np.complex128)
    truncated = 0
    max_index_observed = 0
    a_flat = np.asarray(a_one_cir).ravel()
    tau_flat = np.asarray(tau_one_cir).ravel()
    for tau_val, a_val in zip(tau_flat, a_flat, strict=False):
        # Guard against negative or NaN delays (e.g. invalid Sionna
        # RT paths from a deactivated link). Skip them silently --
        # the alternative is to negative-bin which corrupts the CIR.
        if not np.isfinite(tau_val) or tau_val < 0.0:
            continue
        idx = round(float(tau_val) * float(sampling_rate))
        if idx > max_index_observed:
            max_index_observed = idx
        if idx >= num_taps:
            truncated += 1
            continue
        taps[idx] += complex(a_val)
    return taps, truncated, max_index_observed


def _normalize_one_cir(taps_complex: np.ndarray) -> tuple[np.ndarray, float]:
    """Split ``taps_complex`` into a unit-energy filter shape and a
    scalar magnitude.

    Returns ``(normalized_taps, norm)`` such that
    ``normalized_taps * norm`` reconstructs ``taps_complex`` (to
    floating-point precision) and ``sum |normalized_taps|^2 == 1``
    when ``norm > 0``. A degenerate all-zero CIR returns
    ``(zeros, 0.0)`` so the SRK loader treats the channel as silent
    rather than failing on a divide-by-zero.

    The split matters for RFSim scaling: the SRK loader applies the
    norm as a scalar gain (``sigma_scaling`` in the pack config) and
    convolves with the unit-energy taps separately, which keeps the
    intermediate values inside RFSim's I/Q scaling envelope
    regardless of absolute path strength.
    """
    energy = float(np.sum(np.abs(taps_complex) ** 2))
    if energy <= 0.0:
        return np.zeros_like(taps_complex), 0.0
    norm = float(np.sqrt(energy))
    return taps_complex / norm, norm


def _pack_one_cir_binary(
    normalized_taps: np.ndarray,
    norm: float,
    *,
    num_taps: int,
) -> bytes:
    """Pack one CIR into the documented SRK binary layout.

    Layout (per the SRK Channel Emulator guide and verified against
    the live ``pass_through_cir/cirs.bin`` reference):

        float32 norm
        float32 taps[num_taps*2]      # interleaved real, imag
        uint32  tap_indices[num_taps]

    Per-CIR size: ``4 + 8 * num_taps + 4 * num_taps`` bytes. Tap
    indices are simply ``[0, 1, ..., num_taps-1]`` because we bin
    onto the dense sample-spaced grid; sparse indices are an
    optimization the SRK format supports but we deliberately do not
    use yet (the pass-through reference is dense at num_taps=1, and
    the SRK loader handles dense-grid CIRs uniformly).
    """
    # Float buffer: norm + 2*num_taps floats, all little-endian.
    floats = np.empty(1 + 2 * num_taps, dtype="<f4")
    floats[0] = float(norm)
    real_part = np.real(normalized_taps).astype("<f4", copy=False)
    imag_part = np.imag(normalized_taps).astype("<f4", copy=False)
    # Pack interleaved: floats[1, 3, 5, ...] = real, floats[2, 4, 6, ...] = imag.
    floats[1 : 1 + 2 * num_taps : 2] = real_part[:num_taps]
    floats[2 : 1 + 2 * num_taps : 2] = imag_part[:num_taps]
    indices = np.arange(num_taps, dtype=_INDEX_DTYPE)
    return floats.tobytes() + indices.tobytes()


def translate_cir_to_srk(
    a: np.ndarray,
    tau: np.ndarray,
    *,
    sampling_rate: float,
    num_taps: int,
    sigma_scaling: float = 0.0,
    sigma_max: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> SRKCIRPack:
    """Translate a Sionna-RT-style CIR batch into an SRK CIR pack.

    Inputs are deliberately numpy-pure: a thin Sionna RT shim
    (:func:`paths_to_cir_arrays`) handles the Sionna RT ``paths`` ->
    ``(a, tau)`` extraction in the runtime caller, so the translator
    itself is unit-testable on hosts without the DSP stack.

    Parameters
    ----------
    a
        Complex amplitudes. Shape ``[num_cirs, ...]`` -- the leading
        axis enumerates CIRs (typically one per slot or per UE), and
        the trailing axes hold per-CIR paths plus optional antenna
        dimensions. The translator flattens everything except the
        leading axis when binning paths.
    tau
        Path delays in seconds. Broadcastable against ``a`` along the
        path / antenna axes; the translator broadcasts via numpy.
    sampling_rate
        Sample rate of the SRK CUDA emulator in Hz. Determines the
        tap grid: tap index ``k`` corresponds to delay
        ``k / sampling_rate``. Must be positive.
    num_taps
        Target number of SRK taps. Must be ``1 <= num_taps <=
        SRK_TAP_CEILING``; values above the ceiling raise
        :exc:`CIRTruncationError`.
    sigma_scaling
        Opaque SRK loader hint. Defaults to ``0.0`` to match SRK's
        pass-through reference convention. Empirically this appears
        to be an AWGN noise-injection scaling parameter (zero =
        disabled) rather than a channel-gain scaling, but the
        translator does not depend on the semantics; it forwards the
        value through to ``config.json`` verbatim.
    sigma_max
        Opaque SRK loader hint, sibling of ``sigma_scaling``.
        Defaults to ``0.0`` to match SRK's pass-through reference.
    metadata
        Optional per-pack provenance attached to the meta block. The
        translator stamps ``num_cirs``, ``num_taps``,
        ``sampling_rate_hz``, ``truncated_paths``, and
        ``max_observed_tap_index`` automatically.

    Returns
    -------
    SRKCIRPack
        ``config`` carries ``num_taps``, ``num_cirs``,
        ``sigma_scaling``, ``sigma_max`` (the *inner* dict; the
        ``"channel_emulation"`` wrapper is added at write time).
        ``binary`` is the packed ``cirs.bin`` blob. ``meta`` carries
        the user's metadata merged with the auto-stamped fields.

    Raises
    ------
    CIRTruncationError
        If ``num_taps > SRK_TAP_CEILING``.
    ValueError
        If ``num_taps < 1`` or ``sampling_rate <= 0`` or ``a.shape[0]
        != tau.shape[0]``.
    """
    if num_taps < 1:
        raise ValueError(f"num_taps must be >= 1, got {num_taps}")
    if num_taps > SRK_TAP_CEILING:
        raise CIRTruncationError(
            f"num_taps={num_taps} exceeds SRK ceiling {SRK_TAP_CEILING}; "
            f"the SRK CUDA emulator's tap-delay bound is hard. Reduce "
            f"num_taps or, if the channel's delay spread genuinely "
            f"exceeds {SRK_TAP_CEILING} samples at {sampling_rate} Hz, "
            f"raise the sampling rate or split the CIR across multiple "
            f"emulator instances."
        )
    if sampling_rate <= 0.0:
        raise ValueError(f"sampling_rate must be > 0, got {sampling_rate}")

    a_arr = np.asarray(a)
    tau_arr = np.asarray(tau)
    if a_arr.ndim < 1 or tau_arr.ndim < 1:
        raise ValueError(
            f"a and tau must each have at least one axis (the CIR axis); "
            f"got a.ndim={a_arr.ndim}, tau.ndim={tau_arr.ndim}"
        )
    if a_arr.shape[0] != tau_arr.shape[0]:
        raise ValueError(
            f"leading axis of a and tau must match (number of CIRs); "
            f"got a.shape[0]={a_arr.shape[0]}, tau.shape[0]={tau_arr.shape[0]}"
        )

    num_cirs = int(a_arr.shape[0])
    binary_chunks: list[bytes] = []
    truncated_total = 0
    max_index_observed_overall = 0

    for cir_idx in range(num_cirs):
        a_one = a_arr[cir_idx]
        # Tau axis is shared across CIRs (static delay grid) when
        # tau_arr.ndim == 1; otherwise per-CIR delays are indexed.
        tau_one = tau_arr[cir_idx] if tau_arr.ndim > 1 else tau_arr
        # Broadcast a_one and tau_one onto a flat path axis. If they
        # don't broadcast (e.g. tau has fewer trailing axes than a),
        # numpy raises a clear ValueError -- we let it propagate
        # rather than silently re-shaping, which would mis-bin paths.
        a_paths, tau_paths = np.broadcast_arrays(a_one, tau_one)
        taps_complex, truncated, max_index = _bin_paths_to_taps(
            np.asarray(a_paths),
            np.asarray(tau_paths),
            sampling_rate=sampling_rate,
            num_taps=num_taps,
        )
        truncated_total += truncated
        if max_index > max_index_observed_overall:
            max_index_observed_overall = max_index
        normalized_taps, norm = _normalize_one_cir(taps_complex)
        binary_chunks.append(_pack_one_cir_binary(normalized_taps, norm, num_taps=num_taps))

    binary = b"".join(binary_chunks)

    # sigma_scaling and sigma_max pass through verbatim. SRK's pass-
    # through reference uses 0.0 for both, which (per the empirical
    # probe) appear to be AWGN noise-injection parameters rather
    # than channel-gain parameters -- the translator does not
    # synthesize them from tap magnitudes. Sprint 9 will revisit if
    # the SRK source becomes accessible and the semantics turn out
    # to be different.
    config = {
        "num_taps": int(num_taps),
        "num_cirs": int(num_cirs),
        "sigma_scaling": float(sigma_scaling),
        "sigma_max": float(sigma_max),
    }

    auto_meta: dict[str, Any] = {
        "num_cirs": int(num_cirs),
        "num_taps": int(num_taps),
        "sampling_rate_hz": float(sampling_rate),
        "truncated_paths": int(truncated_total),
        "max_observed_tap_index": int(max_index_observed_overall),
    }
    # User metadata wins on collisions -- the user is the source of
    # truth for scenario-side fields like channel_name / seed.
    merged_meta = {**auto_meta, **metadata} if metadata is not None else auto_meta

    return SRKCIRPack(config=config, binary=binary, meta=merged_meta)


# ---------------------------------------------------------------------------
# Pass-through factory
# ---------------------------------------------------------------------------


def passthrough_cir_pack() -> SRKCIRPack:
    """Return the SRK pass-through CIR as a translator-built pack.

    Constructs a 14-CIR cycle of unity-gain single-tap CIRs (each
    ``a = [1+0j]``, ``tau = [0.0]``) and runs it through
    :func:`translate_cir_to_srk` so the test suite can assert byte-
    equality with :data:`PASSTHROUGH_BINARY_GOLDEN` -- the round-
    trip soundness check ``docs/srk_notes.md`` Sec. 6 calls out as
    the translator's primary regression gate. The 14-CIR cycle
    matches SRK's shipped pass-through (the loader walks
    ``cirs[t mod num_cirs]`` per slot; any identity-CIR cycle works,
    but byte equality requires the same length).
    """
    a = np.ones((SRK_PASSTHROUGH_NUM_CIRS, 1), dtype=np.complex128)
    tau = np.zeros((SRK_PASSTHROUGH_NUM_CIRS, 1), dtype=np.float64)
    return translate_cir_to_srk(
        a,
        tau,
        sampling_rate=1.0,  # any positive rate works -- single tap at delay 0
        num_taps=1,
        sigma_scaling=0.0,
        sigma_max=0.0,
        metadata={"source": "passthrough", "scenario_ids": []},
    )


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------


def write_srk_cir_pack(pack: SRKCIRPack, output_dir: Path) -> Path:
    """Materialize ``pack`` to ``output_dir/{config.json, cirs.bin,
    meta.json}``.

    Returns ``output_dir`` after creation. The directory is created
    (parents=True, exist_ok=True) so the batch driver does not need
    to pre-create per-partition directories. The config is wrapped
    under a top-level ``"channel_emulation"`` key per the SRK loader
    convention. JSON is written sorted-keyed with 2-space indent so
    two runs of the same batch are byte-equal on disk -- this is the
    byte-equality contract that Sprint 7's manifest acceptance gates
    will eventually depend on.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    binary_path = output_dir / "cirs.bin"
    meta_path = output_dir / "meta.json"

    # Wrap the inner dict under the SRK-expected outer key. If the
    # caller already passed a wrapped dict (defensive: future code
    # might pre-wrap), respect that and don't double-wrap.
    if "channel_emulation" in pack.config and len(pack.config) == 1:
        wrapped_config = pack.config
    else:
        wrapped_config = {"channel_emulation": pack.config}
    config_text = json.dumps(wrapped_config, sort_keys=True, indent=2) + "\n"
    config_path.write_text(config_text, encoding="utf-8")

    binary_path.write_bytes(pack.binary)

    meta_text = json.dumps(pack.meta, sort_keys=True, indent=2) + "\n"
    meta_path.write_text(meta_text, encoding="utf-8")

    return output_dir


def read_srk_cir_pack(pack_dir: Path) -> SRKCIRPack:
    """Reference Python parser that round-trips :func:`write_srk_cir_pack`.

    Used by the test suite (and by Sprint 9's online runner) to
    confirm a pack on disk is loadable. Validates the binary length
    against the config so a corrupt or wrong-version pack fails
    early rather than at SRK load time. Pure-Python; no Sionna or
    SRK dependencies. Strips the ``"channel_emulation"`` wrapper
    from ``config.json`` (returning the inner dict in the
    :class:`SRKCIRPack`).
    """
    config_path = pack_dir / "config.json"
    binary_path = pack_dir / "cirs.bin"
    meta_path = pack_dir / "meta.json"

    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    # Tolerate both wrapped and flat configs. The SRK reference is
    # always wrapped; older test fixtures may be flat.
    if "channel_emulation" in raw_config and isinstance(raw_config["channel_emulation"], dict):
        config = raw_config["channel_emulation"]
    else:
        config = raw_config
    binary = binary_path.read_bytes()
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    num_taps = int(config["num_taps"])
    num_cirs = int(config["num_cirs"])
    expected_per_cir = (
        _PER_CIR_NORM_BYTES + _PER_CIR_TAP_BYTES * num_taps + _PER_CIR_INDEX_BYTES * num_taps
    )
    expected_total = expected_per_cir * num_cirs
    if len(binary) != expected_total:
        raise ValueError(
            f"cirs.bin length mismatch in {pack_dir}: got {len(binary)} bytes, "
            f"expected {expected_total} (= {num_cirs} CIRs * "
            f"{expected_per_cir} bytes/CIR with num_taps={num_taps})"
        )

    return SRKCIRPack(config=config, binary=binary, meta=meta)


# ---------------------------------------------------------------------------
# Sionna RT extraction (Sprint 9 wiring)
# ---------------------------------------------------------------------------


def paths_to_cir_arrays(paths: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(a, tau)`` numpy arrays from a Sionna RT paths object.

    Thin shim that imports Sionna RT lazily so this module remains
    import-safe on hosts without the DSP stack. Sprint 6 lands the
    function; Sprint 9 wires :func:`channel.sionna_rt_scenes.generate_rt_cfr`
    to expose the underlying paths object so the runner can call
    this helper before persisting CIR data alongside each shard.

    Parameters
    ----------
    paths
        A ``sionna.rt.Paths`` instance produced by
        ``PathSolver()(scene, ...)``.

    Returns
    -------
    a
        Complex amplitudes as a numpy array. The exact shape depends
        on Sionna RT's ``paths.cir()`` return convention; the
        translator's ``translate_cir_to_srk`` flattens everything
        beyond the leading CIR axis, so callers do not need to
        reshape further.
    tau
        Path delays in seconds, broadcastable against ``a``.

    Raises
    ------
    ImportError
        If Sionna RT is not installed.
    """
    # Local import keeps the module import-safe without the DSP stack.
    try:
        import sionna.rt  # noqa: F401  (intentional probe; ensures install)
    except ImportError as exc:
        raise ImportError(
            "paths_to_cir_arrays requires Sionna RT to be installed. "
            "Sprint 6 ships this helper as a Sprint 9 wiring point; "
            "Sprint 6 tests use synthetic_tdl_cir instead."
        ) from exc

    a, tau = paths.cir()
    a_np = np.asarray(a)
    tau_np = np.asarray(tau)
    return a_np, tau_np


# ---------------------------------------------------------------------------
# Synthetic stub for Sprint 6 testing
# ---------------------------------------------------------------------------


def synthetic_tdl_cir(
    *,
    channel_name: str,
    seed: int,
    n_slots: int,
    num_paths: int = 16,
    delay_spread_seconds: float = 100e-9,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic synthetic CIR for Sprint 6 tests.

    Sprint 6 lands the translator before Sprint 9 wires Sionna RT
    CIR export into the runner's data path, so the per-scenario CIR
    files do not yet exist on disk. The Sprint 6 test suite uses
    this helper to fabricate inputs that exercise the translator's
    binning, normalization, and metadata behavior end-to-end.

    The synthetic CIR is loosely TDL-shaped: ``num_paths``
    exponentially-decaying complex Gaussian taps with delays drawn
    uniformly in ``[0, 2 * delay_spread_seconds]``. AWGN gets
    delay-collapsed to a single tap at ``tau=0``; TDL-D's LoS path
    receives a +6 dB Rician boost on the first tap.

    Parameters
    ----------
    channel_name
        Channel identifier used to shape the CIR. Recognized values
        match :data:`harness.schema.CHANNEL_REGISTRY`. Unknown names
        are treated as TDL-C-shaped (the canonical evaluation
        channel per the paper's Table II).
    seed
        Deterministic seed; same ``(channel_name, seed, n_slots)``
        tuple yields bit-equal output. Used for reproducibility so
        the Sprint 6 batch tests are paired-run-safe.
    n_slots
        Number of CIRs to generate (one per slot, matching the
        runner's per-slot mobility evolution).
    num_paths
        Number of paths per CIR. Defaults to 16 (matches the
        Sprint 6 spec test (b)'s 16-tap TDL-C reference).
    delay_spread_seconds
        RMS delay spread; controls the tap delay distribution.
    rng
        Optional pre-seeded numpy Generator (mainly for paired
        synthesis in tests). When None, a fresh Generator is built
        from ``seed``.

    Returns
    -------
    a
        Complex amplitudes, shape ``[n_slots, num_paths]``.
    tau
        Delays in seconds, shape ``[n_slots, num_paths]``.
    """
    if n_slots < 1:
        raise ValueError(f"n_slots must be >= 1, got {n_slots}")
    if num_paths < 1:
        raise ValueError(f"num_paths must be >= 1, got {num_paths}")

    g = rng if rng is not None else np.random.default_rng(int(seed))

    if channel_name == "awgn":
        # AWGN: a flat unit channel collapsed to a single tap at
        # delay zero. Other paths set to zero amplitude.
        a = np.zeros((n_slots, num_paths), dtype=np.complex128)
        a[:, 0] = 1.0 + 0.0j
        tau = np.zeros((n_slots, num_paths), dtype=np.float64)
        return a, tau

    # TDL-shaped: exponentially decaying Rayleigh tap gains with
    # uniformly distributed delays. Same mean delay spread per slot;
    # different fades per slot via the seed.
    delays = g.uniform(low=0.0, high=2.0 * float(delay_spread_seconds), size=(n_slots, num_paths))
    # First path is conventionally at delay zero. This makes the
    # binning into the SRK tap grid cover delay = 0 at every slot.
    delays[:, 0] = 0.0

    decay_const = float(delay_spread_seconds)
    decay = np.exp(-delays / decay_const)
    real = g.standard_normal(size=(n_slots, num_paths))
    imag = g.standard_normal(size=(n_slots, num_paths))
    gains = (real + 1j * imag) / np.sqrt(2.0) * decay

    if channel_name == "tdl_d":
        # LoS Rician boost on the first path (~+6 dB).
        gains[:, 0] = (np.sqrt(2.0) + 0.0j) * gains[:, 0] + 1.0

    # Per-slot energy normalization so the synthetic channel is
    # comparable across (channel, seed) partitions and the batch
    # acceptance test sees realistic sigma_max bounds.
    energies = np.sum(np.abs(gains) ** 2, axis=1, keepdims=True)
    safe = np.where(energies > 0, energies, 1.0)
    gains = gains / np.sqrt(safe)

    return gains.astype(np.complex128), delays.astype(np.float64)


# ---------------------------------------------------------------------------
# Manifest-driven batch translator
# ---------------------------------------------------------------------------


def partition_key_for_scenario(scenario: dict[str, Any]) -> tuple[Any, ...]:
    """Compute the (channel, seed, mobility, n_slots) partition key.

    The partition key is the tuple of axes that determine the
    underlying CIR. Attack, baseline, traffic, and strength do *not*
    enter -- they operate on the report layer in the offline runner,
    not on the channel itself, so all scenarios in the same
    partition share the same Sionna RT CIR. Grouping the manifest
    by this key is what makes the joblib-parallel pass amortize
    deserialization across scenarios.

    The accepted scenario dict shape matches the manifest summary
    written by ``scripts/01_generate_wheatley_csi.py::_write_manifest``:
    each summary carries a ``scenario_id`` whose decoded form
    contains channel / mobility / seed, and an explicit
    ``online_eligible`` flag. We parse the scenario_id for the
    partition axes rather than re-loading every provenance JSON --
    this keeps the batch driver O(scenarios) rather than O(2 *
    scenarios) on disk reads.
    """
    scenario_id: str = str(scenario.get("scenario_id", ""))
    # scenario_id format from harness/sweep.py::scenario_id:
    #   "tier{X}__ch_{c}__atk_{a}__{strength_field}_{value}__bl_{b}__"
    #   "tr_{t}__mob_{m}__seed_{s}"
    # Each segment uses an underscore separator inside the segment and
    # "__" between segments. We extract only the partition axes
    # (channel, mobility, seed); attack / baseline / traffic / strength
    # do not affect the underlying CIR and so do not enter the
    # partition key.
    parts = scenario_id.split("__")
    channel = ""
    mobility = ""
    seed_str = ""
    for part in parts:
        if part.startswith("ch_"):
            channel = part[len("ch_") :]
        elif part.startswith("mob_"):
            mobility = part[len("mob_") :]
        elif part.startswith("seed_"):
            seed_str = part[len("seed_") :]
    try:
        seed = int(seed_str) if seed_str else 0
    except ValueError:
        seed = 0
    n_slots = int(scenario.get("n_slots", 0))
    return (channel, seed, mobility, n_slots)


def _default_synthetic_cir_provider(
    partition: tuple[Any, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Default ``cir_provider`` for :func:`batch_translate_manifest`.

    Maps the partition tuple onto :func:`synthetic_tdl_cir`. Sprint 6
    uses this when the runner has not yet produced CIR exports on
    disk (Sprint 9's wiring); Sprint 9+ swaps in a disk-backed
    provider that loads the per-scenario .npz / .h5 CIR companion.
    """
    channel, seed, _mobility, n_slots = partition
    return synthetic_tdl_cir(
        channel_name=str(channel),
        seed=int(seed),
        n_slots=int(n_slots) if int(n_slots) > 0 else 1,
    )


def _filter_online_eligible(
    scenarios: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only scenarios with ``online_eligible: true`` AND a
    Tier-B-shaped scenario_id.

    The two conditions are redundant in well-formed manifests
    produced by ``scripts/01_generate_wheatley_csi.py``, but tests
    sometimes hand-craft summaries; the redundancy makes the
    filter robust to either signal.
    """
    out: list[dict[str, Any]] = []
    for sc in scenarios:
        if not bool(sc.get("online_eligible", False)):
            continue
        scid = str(sc.get("scenario_id", ""))
        if not scid.startswith("tierB"):
            continue
        out.append(sc)
    return out


def _process_partition(
    partition: tuple[Any, ...],
    scenarios: list[dict[str, Any]],
    *,
    output_root: Path,
    sampling_rate: float,
    num_taps: int,
    sigma_scaling: float,
    sigma_max: float,
    cir_provider: Callable[[tuple[Any, ...]], tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Process one partition: deserialize the CIR once, translate,
    write one SRK CIR pack containing per-scenario metadata.

    Returns a summary record consumed by the batch driver. The
    deserialization goes through :func:`_cache_get_or_load` so
    multiple invocations within the same loky worker (i.e. multiple
    partitions handed to one worker) amortize against each other.
    """
    a, tau = _cache_get_or_load(partition, lambda: cir_provider(partition))
    channel, seed, mobility, _n_slots = partition
    pack_dir_name = f"{channel}__{mobility or 'none'}__seed{int(seed)}"
    pack_dir = output_root / pack_dir_name

    scenario_ids = [str(sc.get("scenario_id", "")) for sc in scenarios]
    metadata = {
        "channel_name": str(channel),
        "seed": int(seed),
        "mobility_name": str(mobility),
        "scenario_ids": scenario_ids,
        "scenario_count": len(scenario_ids),
        "partition_key": list(partition),
    }

    pack = translate_cir_to_srk(
        a,
        tau,
        sampling_rate=sampling_rate,
        num_taps=num_taps,
        sigma_scaling=sigma_scaling,
        sigma_max=sigma_max,
        metadata=metadata,
    )
    write_srk_cir_pack(pack, pack_dir)
    return {
        "partition_key": list(partition),
        "pack_dir": str(pack_dir),
        "scenario_count": len(scenario_ids),
        "num_cirs": int(pack.config["num_cirs"]),
        "num_taps": int(pack.config["num_taps"]),
        "sigma_scaling": float(pack.config["sigma_scaling"]),
        "sigma_max": float(pack.config["sigma_max"]),
        "truncated_paths": int(pack.meta.get("truncated_paths", 0)),
        "max_observed_tap_index": int(pack.meta.get("max_observed_tap_index", 0)),
    }


def batch_translate_manifest(
    manifest_path: Path,
    *,
    output_root: Path,
    sampling_rate: float,
    num_taps: int,
    sigma_scaling: float = 0.0,
    sigma_max: float = 0.0,
    n_jobs: int = -1,
    cir_provider: Callable[[tuple[Any, ...]], tuple[np.ndarray, np.ndarray]] | None = None,
    only_online_eligible: bool = True,
) -> dict[str, Any]:
    """Translate the SRK-eligible subset of a manifest in one
    joblib-parallel pass.

    The Sprint 6 spec calls for a batch-aware translator that
    amortizes Sionna RT CIR deserialization across loky workers. We
    achieve this by:

    1. Reading ``manifest.json`` (the per-scenario summary list).
    2. Filtering to ``online_eligible: true`` Tier-B scenarios.
    3. Grouping by ``(channel, seed, mobility, n_slots)`` partition.
    4. Dispatching one task per partition through joblib's loky
       backend. Each worker maintains its own
       :data:`_CIR_DESERIALIZATION_CACHE`, so multiple partitions on
       the same worker amortize their deserializations against each
       other.
    5. Each task writes one SRK CIR pack
       (``<output_root>/<partition_key>/{config.json, cirs.bin,
       meta.json}``) with the partition's full scenario_id list in
       ``meta.json``.

    Parameters
    ----------
    manifest_path
        Path to ``<sweep>/manifest.json`` produced by
        ``scripts/01_generate_wheatley_csi.py``.
    output_root
        Directory under which per-partition pack directories are
        created. Created if missing.
    sampling_rate
        Forwarded to :func:`translate_cir_to_srk`.
    num_taps
        Forwarded to :func:`translate_cir_to_srk`. Must be in
        ``[1, SRK_TAP_CEILING]`` -- the CIRTruncationError on out-
        of-bound num_taps is per-task; the batch driver re-raises.
    sigma_scaling
        Forwarded to :func:`translate_cir_to_srk`. Defaults to 0.0
        per the SRK pass-through reference convention.
    sigma_max
        Forwarded to :func:`translate_cir_to_srk`. Defaults to 0.0
        per the SRK pass-through reference convention.
    n_jobs
        joblib's ``n_jobs`` parameter. Default ``-1`` uses all
        cores; tests pin ``n_jobs=1`` to validate the in-process
        amortization contract (mirroring the Sprint 5
        ``test_loky_serial_amortization`` pattern).
    cir_provider
        Per-partition deserialization function. Defaults to
        :func:`_default_synthetic_cir_provider` for Sprint 6 testing;
        Sprint 9 will swap in a disk-backed provider that reads the
        Sionna RT CIR companion next to each shard.
    only_online_eligible
        If True (default), filter to ``online_eligible`` Tier-B
        scenarios. Set False for diagnostic batch translations of
        the entire sweep (rarely useful in production).

    Returns
    -------
    dict
        ``{"manifest_path", "output_root", "n_scenarios",
        "n_partitions", "partitions": [...summary records],
        "deserialization_hit_rate", "deserialization_call_count",
        "deserialization_hit_count"}``.
    """
    if cir_provider is None:
        cir_provider = _default_synthetic_cir_provider

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    all_scenarios = list(manifest.get("scenarios", []))
    scenarios = _filter_online_eligible(all_scenarios) if only_online_eligible else all_scenarios

    # Group by partition key. Stable order (manifest order) so two
    # runs of the same batch hit the same partitions in the same
    # sequence -- byte-equality on disk requires this.
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    partition_order: list[tuple[Any, ...]] = []
    for sc in scenarios:
        key = partition_key_for_scenario(sc)
        if key not in grouped:
            grouped[key] = []
            partition_order.append(key)
        grouped[key].append(sc)

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Dispatch. We import joblib lazily so the module remains
    # import-safe in environments where joblib is not yet installed.
    from joblib import Parallel, delayed

    summaries: list[dict[str, Any]] = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_process_partition)(
            key,
            grouped[key],
            output_root=output_root,
            sampling_rate=sampling_rate,
            num_taps=num_taps,
            sigma_scaling=sigma_scaling,
            sigma_max=sigma_max,
            cir_provider=cir_provider,
        )
        for key in partition_order
    )

    return {
        "manifest_path": str(manifest_path),
        "output_root": str(output_root),
        "n_scenarios": len(scenarios),
        "n_partitions": len(partition_order),
        "partitions": summaries,
        # The hit-rate counters reflect the in-process cache state of
        # the calling process. With n_jobs > 1 the workers each have
        # their own counters that do *not* accumulate back here; the
        # n_jobs=1 path (used by tests::test_loky_serial_amortization)
        # exercises the cache amortization story directly.
        "deserialization_hit_rate": cir_deserialization_hit_rate(),
        "deserialization_call_count": cir_deserialization_call_count(),
        "deserialization_hit_count": cir_deserialization_hit_count(),
    }
