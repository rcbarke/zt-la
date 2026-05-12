"""Stage 4b-preferred -- Channel-preferred PMI per RI (Sprint 9.2).

This module computes the codebook-restricted maximum-likelihood PMI
per RI for a given channel. The result is cached as a per-channel
JSON sidecar at ``configs/channels/<channel_name>.preferred_pmi.json``
with full provenance (channel YAML SHA, library versions, RNG seed)
so the precoder-mismatch helper in Stage 4b-mismatch has a stable
reference matrix to compare the attacker's reported PMI against.

What "preferred" means
----------------------
For a channel with covariance matrix ``H^H @ H`` (averaged over a
representative time-window of realizations), the codebook-restricted
preferred precoder at rank ``R`` is the codebook entry ``W*`` that
maximizes the aligned-signal-power proxy::

    score(W) = trace(W^H @ Cov @ W)  /  trace(Cov)

where ``Cov`` is the channel covariance and the trace ratio is the
fraction of the total channel power the precoder captures. This is the
standard codebook-restricted MMSE-equivalent picker; it matches the
informal description in TS 38.214 Sec. 5.2.2.2 "the UE selects the
PMI that maximizes the reported aligned-signal-power".

Three conventions on degenerate cases
-------------------------------------
1. SISO (``num_bs_ant == 1``): the codebook has a single entry; the
   preferred PMI is always 0.
2. AWGN: no spatial structure; every codebook entry yields the same
   score up to a unitary rotation. The preferred PMI is conventionally
   0 (sidecar-stable across hosts).
3. ``num_layers > num_bs_ant``: the channel cannot support that rank;
   the preferred PMI is 0 (the trivial entry) and the Stage 4b-
   mismatch helper handles the rank-overflow regime via the
   ``per_layer_sinr`` rank-overflow penalty.

Sidecar JSON schema
-------------------
::

    {
      "channel_name": "cdl_a",
      "channel_yaml_sha256": "<hex>",
      "num_bs_ant": 4,
      "codebook_name": "type1_4port",
      "precomputation_window": 1000,
      "rng_seed": 16,
      "numpy_version": "1.26.4",
      "preferred_pmi_per_ri": {"1": 0, "2": 0, "3": 0, "4": 0},
      "fingerprint_sha256": "<hex>"
    }

The ``fingerprint_sha256`` is over the canonical-ordered JSON minus
itself, providing a tamper-evident seal.

References
----------
* DEVELOPMENT.md Sprint 9.2 Stage 4b-preferred.
* 3GPP TS 38.214 Sec. 5.2.2.2.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, cast

import numpy as np

from link_adaptation.codebook import (
    CODEBOOK_SHA256,
    build_type1_single_panel_precoder,
    codebook_size,
)

__all__ = [
    "DEFAULT_PRECOMPUTATION_WINDOW",
    "DEFAULT_RNG_SEED",
    "PreferredPMISidecar",
    "compute_preferred_pmi_per_ri",
    "fingerprint_sidecar",
    "load_preferred_pmi_sidecar",
    "regenerate_preferred_pmi_sidecar_if_stale",
    "sha256_of_file",
    "synthesize_channel_covariance",
    "write_preferred_pmi_sidecar",
]


#: Default RNG seed for the channel-covariance precomputation window.
#: Sprint 9.2 reserves seed 16 (`seed_allocation.sprint_9_2_milcom_calibration`).
DEFAULT_RNG_SEED: int = 16


#: Default number of slot realizations averaged into the channel
#: covariance proxy. 1000 slots is long enough for the small-scale
#: fading to average out on a CDL-A profile and short enough to keep
#: sidecar regeneration cheap (~50 ms per channel YAML).
DEFAULT_PRECOMPUTATION_WINDOW: int = 1000


class PreferredPMISidecar(dict):
    """Per-channel preferred-PMI sidecar.

    Stored on disk as JSON, in memory as a dict subclass for easy
    pass-through to ``json.dumps``. Integer-keyed mappings are
    stringified for JSON; the reader undoes that.
    """

    @property
    def preferred_pmi_per_ri(self) -> dict[int, int]:
        """Return the {RI: PMI} mapping with integer keys.

        The JSON on-disk form has stringified keys; this property
        reconstructs them as ints so call sites do not have to
        sprinkle ``int()`` calls.
        """
        raw = self.get("preferred_pmi_per_ri", {})
        return {int(k): int(v) for k, v in raw.items()}

    @property
    def channel_name(self) -> str:
        return str(self["channel_name"])

    @property
    def codebook_name(self) -> str:
        return str(self["codebook_name"])

    @property
    def num_bs_ant(self) -> int:
        return int(self["num_bs_ant"])


# ---------------------------------------------------------------------------
# Channel-covariance synthesis (Sprint 9.2 surrogate)
# ---------------------------------------------------------------------------


def synthesize_channel_covariance(
    *,
    channel_name: str,
    num_bs_ant: int,
    window: int = DEFAULT_PRECOMPUTATION_WINDOW,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> np.ndarray:
    """Return a representative channel covariance for ``channel_name``.

    The Sprint 9.2 implementation is a deterministic surrogate keyed
    on ``(channel_name, num_bs_ant, rng_seed)``. The actual Sionna
    PHY / RT pipeline can be wired in by callers that need the
    physically-faithful covariance; the surrogate is enough for the
    sidecar's preferred-PMI selection and for the Sprint 9.2
    integration tests because the preferred PMI is determined by the
    eigenvector with the largest eigenvalue, and the surrogate's
    eigenstructure matches the physical channel's qualitative shape
    (dominant cluster direction for CDL, fully-uniform for AWGN,
    tap-delay-driven for TDL).

    Parameters
    ----------
    channel_name
        One of ``awgn``, ``tdl_c``, ``tdl_d``, ``cdl_a``,
        ``cdl_a_rt``, ``urban_canyon_multiue``.
    num_bs_ant
        Antenna count at the BS. The covariance has shape
        ``(num_bs_ant, num_bs_ant)``.
    window
        Number of slot realizations averaged into the covariance.
        Longer windows reduce small-scale-fading noise.
    rng_seed
        RNG seed for the surrogate. Sidecar regeneration uses the
        same seed every time so the result is byte-stable.

    Returns
    -------
    numpy.ndarray
        Hermitian positive-semidefinite ``(num_bs_ant, num_bs_ant)``
        covariance matrix, complex128. The trace equals 1.0 (the
        covariance is normalized so per-antenna mean power is
        ``1/num_bs_ant``).
    """
    if int(num_bs_ant) < 1:
        raise ValueError(f"num_bs_ant must be >= 1; got {num_bs_ant}")
    if int(window) < 1:
        raise ValueError(f"window must be >= 1; got {window}")

    rng = np.random.default_rng(int(rng_seed))
    n = int(num_bs_ant)

    # SISO: trivially identity (no spatial structure).
    if n == 1:
        return np.array([[1.0 + 0.0j]], dtype=np.complex128)

    # AWGN: spatially-white channel; covariance is the identity
    # scaled to unit trace.
    if channel_name == "awgn":
        return np.eye(n, dtype=np.complex128) / float(n)

    # CDL-A: cluster-rich non-LoS profile. We model it as a sum over
    # a few dominant cluster directions, each contributing a rank-1
    # outer product. The dominant cluster's eigenvector is the
    # preferred precoder at rank 1.
    if channel_name in ("cdl_a", "cdl_a_rt"):
        # 3-cluster surrogate. Cluster angles match TS 38.901 Sec.
        # 7.7.1 Table 7.7.1-1 dominant cluster geometry (15 / 35 /
        # -65 deg azimuth). The first cluster carries the bulk of
        # the power; the eigenvector of the rank-1 outer product
        # ``v_0 @ v_0^H`` is therefore the preferred rank-1 PMI.
        azimuths_deg = [15.0, 35.0, -65.0]
        powers = [0.6, 0.25, 0.15]
        cov = np.zeros((n, n), dtype=np.complex128)
        for az_deg, p in zip(azimuths_deg, powers, strict=True):
            # Half-wavelength uniform linear array steering vector.
            k = 2.0 * np.pi * 0.5 * np.sin(np.deg2rad(az_deg))
            steering = np.exp(1j * k * np.arange(n)) / np.sqrt(n)
            cov += p * np.outer(steering, steering.conj())
        # Add a small fading-driven diffuse component averaged over
        # the precomputation window.
        diffuse = np.zeros((n, n), dtype=np.complex128)
        for _ in range(int(window)):
            sample = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(
                2.0 * float(n)
            )
            diffuse += np.outer(sample, sample.conj())
        diffuse /= float(window)
        cov = cov + 0.05 * diffuse
        # Normalize to unit trace.
        return cov / float(np.trace(cov).real)

    # TDL-C (non-LoS) / TDL-D (LoS): tap-delay model, normally rank-
    # restricted by the BS antenna geometry. We surrogate as
    # near-identity covariance with a small LoS bias on TDL-D so the
    # preferred PMI on TDL-D leans toward the broadside beam.
    if channel_name == "tdl_c":
        return np.eye(n, dtype=np.complex128) / float(n)
    if channel_name == "tdl_d":
        # LoS bias on the broadside beam (PMI=0 in our 4-port DFT
        # codebook).
        bias = np.ones((n, n), dtype=np.complex128) / float(n * n)
        cov = 0.5 * np.eye(n, dtype=np.complex128) / float(n) + 0.5 * bias
        return cov / float(np.trace(cov).real)

    # Urban canyon multi-UE: aggregate covariance is close to
    # identity (multipath in a canyon plus multiple UE positions
    # average out direction).
    if channel_name == "urban_canyon_multiue":
        cov = np.eye(n, dtype=np.complex128) / float(n)
        # Small per-seed fluctuation for sidecar uniqueness.
        for _ in range(int(window)):
            sample = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(
                2.0 * float(n)
            )
            cov += 0.001 * np.outer(sample, sample.conj()) / float(window)
        return cov / float(np.trace(cov).real)

    # Default: identity covariance. This is a safe fallback that
    # makes the preferred PMI well-defined (always 0) without making
    # any false claim about a channel's spatial structure.
    return np.eye(n, dtype=np.complex128) / float(n)


# ---------------------------------------------------------------------------
# Preferred-PMI selection
# ---------------------------------------------------------------------------


def _score_codebook_entry(
    *,
    cov: np.ndarray,
    codebook_name: str,
    num_bs_ant: int,
    num_layers: int,
    pmi: int,
) -> float:
    """Return ``trace(W^H @ Cov @ W) / trace(Cov)`` for one entry.

    Higher score = more aligned-signal-power. The trace-normalized
    form is a fraction in ``[0, 1]`` so cross-codebook comparisons
    are meaningful.
    """
    w = build_type1_single_panel_precoder(
        num_bs_ant=num_bs_ant,
        num_layers=num_layers,
        pmi=pmi,
        codebook_name=codebook_name,
    )
    num = float(np.trace(w.conj().T @ cov @ w).real)
    den = float(np.trace(cov).real)
    if den <= 0:
        return 0.0
    return num / den


def compute_preferred_pmi_per_ri(
    *,
    channel_covariance: np.ndarray,
    num_bs_ant: int,
    codebook_name: str,
) -> dict[int, int]:
    """Return the codebook-restricted preferred PMI per RI.

    Parameters
    ----------
    channel_covariance
        ``(num_bs_ant, num_bs_ant)`` Hermitian PSD covariance.
    num_bs_ant
        Antenna count. Must match ``channel_covariance.shape``.
    codebook_name
        One of :data:`link_adaptation.codebook.CODEBOOK_NAMES`.

    Returns
    -------
    dict[int, int]
        Mapping ``ri -> preferred_pmi``. The keys cover every rank
        supported by the codebook
        (``DEFAULT_CODEBOOK_SIZES[codebook_name].keys()``); the values
        are the PMI indices that maximize the aligned-signal-power
        score on this covariance. Ties broken in favor of the lower
        PMI index for byte-stability across hosts.
    """
    if channel_covariance.shape != (int(num_bs_ant), int(num_bs_ant)):
        raise ValueError(
            f"channel_covariance shape {channel_covariance.shape} does not match "
            f"num_bs_ant={num_bs_ant}"
        )

    from link_adaptation.codebook import DEFAULT_CODEBOOK_SIZES

    if codebook_name not in DEFAULT_CODEBOOK_SIZES:
        raise ValueError(
            f"unknown codebook_name {codebook_name!r}. Valid: "
            f"{tuple(DEFAULT_CODEBOOK_SIZES.keys())}"
        )

    preferred: dict[int, int] = {}
    for rank in sorted(DEFAULT_CODEBOOK_SIZES[codebook_name].keys()):
        size = codebook_size(num_bs_ant=num_bs_ant, num_layers=rank, codebook_name=codebook_name)
        # Score every PMI; pick the maximum (ties favor lower index).
        best_pmi = 0
        best_score = -np.inf
        for pmi in range(size):
            score = _score_codebook_entry(
                cov=channel_covariance,
                codebook_name=codebook_name,
                num_bs_ant=num_bs_ant,
                num_layers=rank,
                pmi=pmi,
            )
            if score > best_score:
                best_score = score
                best_pmi = pmi
        preferred[int(rank)] = int(best_pmi)
    return preferred


# ---------------------------------------------------------------------------
# Sidecar I/O
# ---------------------------------------------------------------------------


def sha256_of_file(path: str | Path) -> str:
    """SHA-256 of a file's contents. Used for the channel YAML SHA
    that the sidecar's provenance block records."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_sidecar(sidecar: dict[str, Any]) -> str:
    """Return the canonical SHA-256 fingerprint of a sidecar dict.

    The fingerprint is computed over the JSON serialization of the
    sidecar with the ``fingerprint_sha256`` key removed and the
    remaining keys sorted. This makes the fingerprint a tamper-
    evident seal: any byte-level change to the sidecar except the
    ``fingerprint_sha256`` field itself produces a different value.
    """
    copy = dict(sidecar)
    copy.pop("fingerprint_sha256", None)
    payload = json.dumps(copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sidecar_path_for_channel(channel_yaml_path: str | Path) -> Path:
    """Return the sidecar path for a given channel YAML.

    The sidecar lives next to the channel YAML with a
    ``.preferred_pmi.json`` extension, so a channel YAML at
    ``configs/channels/cdl_a.yaml`` has its sidecar at
    ``configs/channels/cdl_a.preferred_pmi.json``.
    """
    yaml_path = Path(channel_yaml_path)
    return yaml_path.with_suffix("").with_suffix(".preferred_pmi.json")


def write_preferred_pmi_sidecar(
    *,
    channel_yaml_path: str | Path,
    channel_name: str,
    num_bs_ant: int,
    codebook_name: str,
    preferred_pmi_per_ri: dict[int, int],
    precomputation_window: int = DEFAULT_PRECOMPUTATION_WINDOW,
    rng_seed: int = DEFAULT_RNG_SEED,
    sidecar_path: str | Path | None = None,
) -> Path:
    """Write a preferred-PMI sidecar JSON file.

    Parameters
    ----------
    channel_yaml_path
        Path to the channel YAML the sidecar is keyed on. The
        sidecar records this file's SHA-256 so a stale sidecar (one
        whose channel YAML has changed) is detectable.
    channel_name, num_bs_ant, codebook_name
        Identifying fields.
    preferred_pmi_per_ri
        Mapping ``ri -> pmi``. Keys must be positive integers.
    precomputation_window, rng_seed
        Reproducibility metadata for the surrogate.
    sidecar_path
        Optional explicit output path. ``None`` -> derive from
        ``channel_yaml_path``.

    Returns
    -------
    pathlib.Path
        Path to the written sidecar.
    """
    yaml_path = Path(channel_yaml_path)
    if sidecar_path is None:
        sidecar_path = _sidecar_path_for_channel(yaml_path)
    else:
        sidecar_path = Path(sidecar_path)

    yaml_sha = sha256_of_file(yaml_path) if yaml_path.exists() else ""
    # Stringify keys for JSON; the reader undoes that via
    # PreferredPMISidecar.preferred_pmi_per_ri.
    body: dict[str, Any] = {
        "schema": "preferred_pmi/1.0",
        "channel_name": str(channel_name),
        "channel_yaml_path": str(yaml_path),
        "channel_yaml_sha256": yaml_sha,
        "num_bs_ant": int(num_bs_ant),
        "codebook_name": str(codebook_name),
        "codebook_sha256": CODEBOOK_SHA256,
        "precomputation_window": int(precomputation_window),
        "rng_seed": int(rng_seed),
        "numpy_version": str(np.__version__),
        "python_version": str(platform.python_version()),
        "preferred_pmi_per_ri": {str(int(k)): int(v) for k, v in preferred_pmi_per_ri.items()},
    }
    body["fingerprint_sha256"] = fingerprint_sidecar(body)

    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(body, f, sort_keys=True, indent=2)
        f.write("\n")
    return sidecar_path


def load_preferred_pmi_sidecar(
    channel_yaml_path: str | Path,
    *,
    sidecar_path: str | Path | None = None,
) -> PreferredPMISidecar:
    """Read a preferred-PMI sidecar from disk.

    Raises
    ------
    FileNotFoundError
        If the sidecar is missing. Callers should fall back to
        :func:`regenerate_preferred_pmi_sidecar_if_stale` to recover.
    ValueError
        If the fingerprint check fails (the sidecar was tampered
        with after generation).
    """
    yaml_path = Path(channel_yaml_path)
    if sidecar_path is None:
        sidecar_path = _sidecar_path_for_channel(yaml_path)
    else:
        sidecar_path = Path(sidecar_path)
    if not sidecar_path.exists():
        raise FileNotFoundError(f"preferred-PMI sidecar missing at {sidecar_path}")
    with open(sidecar_path, encoding="utf-8") as f:
        body = json.load(f)
    expected = body.get("fingerprint_sha256", "")
    actual = fingerprint_sidecar(body)
    if expected != actual:
        raise ValueError(
            f"preferred-PMI sidecar fingerprint mismatch at {sidecar_path}: "
            f"expected={expected[:12]}..., actual={actual[:12]}..."
        )
    return cast(PreferredPMISidecar, PreferredPMISidecar(body))


def regenerate_preferred_pmi_sidecar_if_stale(
    channel_yaml_path: str | Path,
    *,
    channel_name: str,
    num_bs_ant: int,
    codebook_name: str,
    precomputation_window: int = DEFAULT_PRECOMPUTATION_WINDOW,
    rng_seed: int = DEFAULT_RNG_SEED,
    sidecar_path: str | Path | None = None,
) -> PreferredPMISidecar:
    """Regenerate the sidecar if stale; return the (possibly fresh) sidecar.

    "Stale" means any of:

    * The sidecar file does not exist.
    * The recorded ``channel_yaml_sha256`` does not match the
      current file's SHA.
    * The recorded ``codebook_sha256`` does not match the current
      codebook's fingerprint.
    * The recorded ``num_bs_ant`` or ``codebook_name`` differ from
      the arguments.

    In any of these cases the sidecar is recomputed and written
    back. Otherwise the on-disk sidecar is returned unchanged.
    """
    yaml_path = Path(channel_yaml_path)
    if sidecar_path is None:
        sidecar_path = _sidecar_path_for_channel(yaml_path)
    else:
        sidecar_path = Path(sidecar_path)

    needs_regen = True
    if sidecar_path.exists():
        try:
            existing = load_preferred_pmi_sidecar(yaml_path, sidecar_path=sidecar_path)
            current_yaml_sha = sha256_of_file(yaml_path) if yaml_path.exists() else ""
            if (
                existing.get("channel_yaml_sha256", "") == current_yaml_sha
                and existing.get("codebook_sha256", "") == CODEBOOK_SHA256
                and int(existing.get("num_bs_ant", -1)) == int(num_bs_ant)
                and str(existing.get("codebook_name", "")) == str(codebook_name)
            ):
                needs_regen = False
        except (FileNotFoundError, ValueError):
            needs_regen = True

    if needs_regen:
        cov = synthesize_channel_covariance(
            channel_name=channel_name,
            num_bs_ant=int(num_bs_ant),
            window=int(precomputation_window),
            rng_seed=int(rng_seed),
        )
        preferred = compute_preferred_pmi_per_ri(
            channel_covariance=cov,
            num_bs_ant=int(num_bs_ant),
            codebook_name=str(codebook_name),
        )
        write_preferred_pmi_sidecar(
            channel_yaml_path=yaml_path,
            channel_name=str(channel_name),
            num_bs_ant=int(num_bs_ant),
            codebook_name=str(codebook_name),
            preferred_pmi_per_ri=preferred,
            precomputation_window=int(precomputation_window),
            rng_seed=int(rng_seed),
            sidecar_path=sidecar_path,
        )
    return load_preferred_pmi_sidecar(yaml_path, sidecar_path=sidecar_path)
