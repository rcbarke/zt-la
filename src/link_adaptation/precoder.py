"""Stage 4b-mismatch -- 3GPP-faithful precoder-mismatch model (Sprint 9.2).

This module computes the per-layer SINR penalty produced when the
attacker-reported PMI does not match the channel's preferred PMI. The
penalty is the 3GPP-faithful generalization of the constant -3 dB
default that earlier Sprint 9.2 drafts proposed; it captures the
rank-1 vs rank-2 mismatch-geometry distinction the MILCOM 2025 result
(Timilsina and Krunz, ref. [6]) makes explicit, and the inter-layer
leakage that decomposes naturally onto the codebook projection matrix.

Mathematical model
------------------
For a reported precoder ``W_reported`` and the channel-preferred
precoder ``W_preferred`` at the same scheduled rank, the projection
matrix is::

    P = W_reported^H @ W_preferred

with shape ``(scheduled_rank, scheduled_rank)``. The k-th diagonal
entry ``|P[k, k]|^2`` is the fraction of layer-k signal power that
the reported precoder captures from the preferred direction; the
off-diagonal entries ``|P[k, j]|^2 (k != j)`` are the inter-layer
leakage. The per-layer SINR penalty in dB is::

    penalty_db[k] = 10 * log10(|P[k, k]|^2)

clipped at a floor of -30 dB to avoid log(0) when the codebook
entries are exactly orthogonal. Matched PMI returns the zero vector
on every layer.

Rank-overflow regime
--------------------
When ``scheduled_rank > true_rank``, the channel cannot supply
eigenvectors to align the spurious ``scheduled_rank - true_rank``
layers. The mismatch helper returns a value for those layers as well
(they are reported to the caller as part of the
``(scheduled_rank,)`` output vector); the rank-overflow penalty is
applied by the Stage 4c per-layer SINR helper, not here. This
separation lets the Stage 4c helper use the singular-value structure
of the channel (which has only ``true_rank`` non-trivial directions)
to apply the correct penalty.

References
----------
* DEVELOPMENT.md Sprint 9.2 Stage 4b-mismatch.
* 3GPP TS 38.214 Sec. 5.2.2.2.
* MILCOM 2025 Fig. 7 / Fig. 8 (Timilsina and Krunz).
"""

from __future__ import annotations

import numpy as np

from link_adaptation.codebook import build_type1_single_panel_precoder

__all__ = [
    "DEFAULT_MISMATCH_FLOOR_DB",
    "MAX_RANK_OVERFLOW_PENALTY_DB",
    "compute_precoder_mismatch_db",
    "siso_zero_penalty",
]


#: Floor for the per-layer mismatch penalty. The codebook projection
#: ``|P[k, k]|^2`` can equal zero exactly when the reported and
#: preferred codebook entries are mutually orthogonal; dB conversion
#: then diverges. Clipping at -30 dB keeps the per-layer SINR finite
#: while staying well below any realistic effective-SINR range. The
#: MILCOM 2025 Fig. 8 worst-case mismatch reaches roughly -20 dB at
#: rank 2, so the -30 dB floor is conservative.
DEFAULT_MISMATCH_FLOOR_DB: float = -30.0


#: Default penalty applied to spurious layers when ``scheduled_rank
#: > true_rank``. The Stage 4c per-layer SINR helper consults this
#: constant; it is re-exported here for callers that build their own
#: per-layer mismatch vectors and need the same sentinel.
MAX_RANK_OVERFLOW_PENALTY_DB: float = -20.0


def siso_zero_penalty(scheduled_rank: int) -> np.ndarray:
    """Return the SISO bypass: zero penalty on every layer.

    The SISO codebook has a single entry (the 1x1 identity), so the
    reported and preferred PMIs are always equal. Returning a zero
    vector explicitly avoids a 1x1-identity projection trip through
    the general path and keeps the v1.1 byte-equality contract
    bit-stable for SISO scenarios under
    ``rank_selection_policy="ignore_report"``.
    """
    return np.zeros((int(scheduled_rank),), dtype=np.float64)


def compute_precoder_mismatch_db(
    *,
    reported_pmi: int,
    preferred_pmi_per_ri: dict[int, int],
    scheduled_rank: int,
    true_rank: int,
    num_bs_ant: int,
    codebook_name: str,
    singular_values_db: np.ndarray | None = None,
    mismatch_floor_db: float = DEFAULT_MISMATCH_FLOOR_DB,
) -> np.ndarray:
    """Return per-layer SINR penalty (dB) from precoder mismatch.

    Parameters
    ----------
    reported_pmi
        PMI as the scheduler received it (attacker-perturbed on an
        attacked leg, honest on a null leg).
    preferred_pmi_per_ri
        Mapping ``ri -> preferred_pmi`` from the channel's sidecar.
        Must contain an entry for ``scheduled_rank`` -- the runner
        is responsible for resolving the sidecar before this call.
    scheduled_rank
        Output of Stage 4a (the rank the scheduler actually applies).
    true_rank
        Channel-side ground-truth rank. Used only for the
        ``singular_values_db is None`` fallback path that weights
        the per-layer penalty by the channel's singular-value
        spread.
    num_bs_ant
        Antenna count. Resolves to the right codebook size.
    codebook_name
        One of :data:`link_adaptation.codebook.CODEBOOK_NAMES`.
    singular_values_db
        Optional channel-singular-value vector (dB), one per
        channel eigenmode. If supplied, the per-layer penalty is
        additionally weighted by the channel's singular-value
        distribution; if ``None``, the codebook-only penalty is
        returned. AWGN and SISO channels typically pass ``None``.
    mismatch_floor_db
        Lower clip on the per-layer penalty. Default
        :data:`DEFAULT_MISMATCH_FLOOR_DB`.

    Returns
    -------
    numpy.ndarray
        Per-layer SINR penalty in dB, shape ``(scheduled_rank,)``.
        Layers indexed past ``true_rank`` (the spurious-rank regime)
        receive the codebook-mismatch penalty here; the Stage 4c
        helper additionally applies the rank-overflow penalty.

    Notes
    -----
    The SISO bypass short-circuits early so the v1.1 byte-equality
    test path (single-antenna scenarios) returns zero penalty on
    every call without paying the matrix-arithmetic cost.
    """
    scheduled_rank = int(scheduled_rank)
    true_rank = int(true_rank)
    num_bs_ant = int(num_bs_ant)
    reported_pmi = int(reported_pmi)

    if scheduled_rank < 1:
        raise ValueError(
            f"compute_precoder_mismatch_db: scheduled_rank must be >= 1; got {scheduled_rank}"
        )

    # SISO bypass -- v1.1 byte-equality contract.
    if num_bs_ant == 1 or codebook_name == "siso":
        return siso_zero_penalty(scheduled_rank)

    preferred_pmi = int(preferred_pmi_per_ri.get(int(scheduled_rank), 0))

    # Build the two precoders. If the reported PMI is out of the
    # codebook's valid range for this rank, the codebook builder
    # will raise; the runner clips reported PMI at codebook_size
    # before this call.
    try:
        w_reported = build_type1_single_panel_precoder(
            num_bs_ant=num_bs_ant,
            num_layers=scheduled_rank,
            pmi=reported_pmi,
            codebook_name=codebook_name,
        )
    except ValueError:
        # Reported PMI fell outside the codebook for this rank.
        # The runner should have clipped, but as a defensive
        # measure clip here as well so the harness does not crash
        # on a malformed sidecar. Use PMI 0.
        w_reported = build_type1_single_panel_precoder(
            num_bs_ant=num_bs_ant,
            num_layers=scheduled_rank,
            pmi=0,
            codebook_name=codebook_name,
        )

    w_preferred = build_type1_single_panel_precoder(
        num_bs_ant=num_bs_ant,
        num_layers=scheduled_rank,
        pmi=preferred_pmi,
        codebook_name=codebook_name,
    )

    # Projection matrix: |P[k, j]|^2 distributes signal power across
    # layers. Per-layer self-alignment is |P[k, k]|^2; we convert
    # to dB and floor at the configured minimum.
    proj = w_reported.conj().T @ w_preferred  # (rank, rank) complex128
    diag_power = np.abs(np.diag(proj)) ** 2  # (rank,) real
    # Numerical floor to avoid log(0).
    safe = np.maximum(diag_power, 10.0 ** (mismatch_floor_db / 10.0))
    penalty_db = 10.0 * np.log10(safe)
    # Clamp at the configured floor (also handles round-off).
    penalty_db = np.maximum(penalty_db, float(mismatch_floor_db))

    # Optional channel-singular-value weighting. The codebook
    # mismatch is multiplicative on the per-eigenmode signal power;
    # if the channel's k-th singular value is small (in dB), the
    # k-th layer is signal-power-starved regardless of codebook
    # alignment. We add the relative dB shift (relative to the top
    # singular value) so the penalty surface respects the channel's
    # eigenstructure.
    if singular_values_db is not None and len(singular_values_db) >= 1:
        sv = np.asarray(singular_values_db, dtype=np.float64).reshape(-1)
        # Reference the top eigenmode so the dominant layer is
        # un-penalized by the singular-value weighting (its
        # codebook mismatch is the entire penalty for that layer).
        top = float(sv.max()) if sv.size > 0 else 0.0
        rel = sv - top
        for k in range(scheduled_rank):
            if k < rel.size:
                penalty_db[k] = penalty_db[k] + float(rel[k])
        # Clamp again after the singular-value shift.
        penalty_db = np.maximum(penalty_db, float(mismatch_floor_db))
    # If singular_values_db is None or shorter than scheduled_rank
    # and we are in the rank-overflow regime, the Stage 4c helper
    # adds the rank-overflow penalty on the spurious layers; here
    # we leave them at their codebook-mismatch values so the caller
    # can see the per-layer split.

    return penalty_db.astype(np.float64)
