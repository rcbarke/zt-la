"""Unit tests for :mod:`link_adaptation.codebook` (Sprint 9.2 Stage 4b-codebook).

Asserts the four contracts in DEVELOPMENT.md Sprint 9.2 Deliverable
``tests/unit/test_codebook.py``:

(i)   Every codebook matrix has unit Frobenius norm per layer.
(ii)  Byte-equality against tabulated reference matrices for the
      cases TS 38.214 explicitly enumerates.
(iii) ``codebook_size()`` returns counts matching the v1.1
      ``configs/attacks/pmi_randomize.yaml::codebook_sweep`` length
      for every configuration.
(iv)  SISO bypass returns the 1x1 identity unconditionally.

ASCII-only, ruff-clean. Python 3.11+.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from link_adaptation.codebook import (  # noqa: E402
    CODEBOOK_NAMES,
    CODEBOOK_SHA256,
    DEFAULT_CODEBOOK_SIZES,
    build_type1_single_panel_precoder,
    codebook_size,
    iter_codebook_entries,
)

# ---------------------------------------------------------------------------
# (i) Per-column unit-norm and orthogonality
# ---------------------------------------------------------------------------


class TestCodebookOrthonormality:
    """Every codebook matrix W must satisfy ``W^H @ W == I``."""

    @pytest.mark.parametrize("codebook_name", CODEBOOK_NAMES)
    def test_columns_are_unit_norm(self, codebook_name: str) -> None:
        for n_ant, rank, pmi in iter_codebook_entries(codebook_name):
            w = build_type1_single_panel_precoder(
                num_bs_ant=n_ant,
                num_layers=rank,
                pmi=pmi,
                codebook_name=codebook_name,
            )
            norms = np.linalg.norm(w, axis=0)
            np.testing.assert_allclose(
                norms,
                np.ones(rank),
                atol=1e-12,
                err_msg=(
                    f"non-unit-norm column in codebook={codebook_name} "
                    f"rank={rank} pmi={pmi}: norms={norms.tolist()}"
                ),
            )

    @pytest.mark.parametrize("codebook_name", CODEBOOK_NAMES)
    def test_columns_are_mutually_orthogonal(self, codebook_name: str) -> None:
        # For rank > 1, the off-diagonal entries of W^H @ W must be
        # zero (or near-machine-epsilon under floating-point error).
        for n_ant, rank, pmi in iter_codebook_entries(codebook_name):
            if rank == 1:
                continue
            w = build_type1_single_panel_precoder(
                num_bs_ant=n_ant,
                num_layers=rank,
                pmi=pmi,
                codebook_name=codebook_name,
            )
            gram = w.conj().T @ w
            expected = np.eye(rank, dtype=np.complex128)
            np.testing.assert_allclose(
                gram,
                expected,
                atol=1e-12,
                err_msg=(
                    f"non-orthonormal layers in codebook={codebook_name} rank={rank} pmi={pmi}"
                ),
            )


# ---------------------------------------------------------------------------
# (ii) Byte-equality against tabulated reference matrices
# ---------------------------------------------------------------------------


class TestCodebookReferenceMatrices:
    """The standard's tabulated reference values (or analytically
    derivable values from the DFT construction in TS 38.214 Sec.
    5.2.2.2.1) must match the implementation byte-for-byte.

    We pin the rank-1 4-port DFT beam at PMI = 0 (the trivial all-ones
    direction) and the rank-2 2-port pair (the identity matrix) as
    the two anchor reference points.
    """

    def test_siso_returns_one_by_one_identity(self) -> None:
        # SISO bypass invariant. The 1x1 identity is the only valid
        # entry.
        w = build_type1_single_panel_precoder(num_bs_ant=1, num_layers=1, pmi=0)
        np.testing.assert_array_equal(w, np.array([[1.0 + 0.0j]]))

    def test_type1_4port_rank1_pmi0_is_uniform_dft_beam(self) -> None:
        # PMI = 0 is the broadside beam: every port carries the same
        # phase, unit-normalized.
        w = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=1, pmi=0)
        expected = np.full((4, 1), 1.0 / 2.0, dtype=np.complex128)
        np.testing.assert_allclose(w, expected, atol=1e-15)

    def test_type1_4port_rank1_pmi1_phases_match_dft(self) -> None:
        # PMI = 1 picks the second DFT beam direction. The k-th port
        # carries phase ``2*pi * 1 * k / 16``.
        w = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=1, pmi=1)
        expected_phases = 2.0 * np.pi * 1.0 * np.arange(4) / 16.0
        expected = (np.exp(1j * expected_phases) / 2.0).reshape(4, 1)
        np.testing.assert_allclose(w, expected, atol=1e-14)

    def test_type1_2port_rank2_is_identity(self) -> None:
        # The 2-port rank-2 entry is the identity matrix (each layer
        # mapped to its own port). Only PMI = 0 is valid.
        w = build_type1_single_panel_precoder(num_bs_ant=2, num_layers=2, pmi=0)
        expected = np.eye(2, dtype=np.complex128)
        np.testing.assert_array_equal(w, expected)

    def test_type1_2port_rank1_pmi0_is_uniform(self) -> None:
        # PMI = 0 is the broadside beam.
        w = build_type1_single_panel_precoder(num_bs_ant=2, num_layers=1, pmi=0)
        expected = np.array([[1.0], [1.0]], dtype=np.complex128) / np.sqrt(2.0)
        np.testing.assert_allclose(w, expected, atol=1e-15)

    def test_type1_2port_rank1_pmi1_uses_quarter_turn(self) -> None:
        # PMI = 1 picks the half-pi turn: second port carries phase
        # e^{j*pi/2} = j.
        w = build_type1_single_panel_precoder(num_bs_ant=2, num_layers=1, pmi=1)
        expected = np.array([[1.0], [1j]], dtype=np.complex128) / np.sqrt(2.0)
        np.testing.assert_allclose(w, expected, atol=1e-15)

    def test_type1_4port_rank4_pmi0_is_identity(self) -> None:
        # The rank-4 4-port single-PMI entry is the 4x4 identity.
        w = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=4, pmi=0)
        np.testing.assert_array_equal(w, np.eye(4, dtype=np.complex128))


# ---------------------------------------------------------------------------
# (iii) codebook_size matches the v1.1 PMI attack codebook_sweep
# ---------------------------------------------------------------------------


class TestCodebookSize:
    """The v1.1 PMI attack YAML enumerates one PMI strength per
    codebook entry; the sizes here are the canonical v1.1 contract.

    Codebook sizes from configs/attacks/pmi_randomize.yaml /
    src/attacks/pmi_randomize.py default_codebook_sizes::

        siso         -> {1: 1}
        type1_2port  -> {1: 2, 2: 1}  (added in Sprint 9.2)
        type1_4port  -> {1: 4, 2: 4, 3: 4, 4: 1}
    """

    def test_siso_codebook_sizes(self) -> None:
        assert DEFAULT_CODEBOOK_SIZES["siso"] == {1: 1}
        assert codebook_size(num_bs_ant=1, num_layers=1, codebook_name="siso") == 1

    def test_type1_2port_codebook_sizes(self) -> None:
        assert DEFAULT_CODEBOOK_SIZES["type1_2port"] == {1: 2, 2: 1}
        assert codebook_size(num_bs_ant=2, num_layers=1, codebook_name="type1_2port") == 2
        assert codebook_size(num_bs_ant=2, num_layers=2, codebook_name="type1_2port") == 1

    def test_type1_4port_codebook_sizes(self) -> None:
        # Byte-equal to the v1.1 pmi_randomize.py default.
        assert DEFAULT_CODEBOOK_SIZES["type1_4port"] == {1: 4, 2: 4, 3: 4, 4: 1}
        for rank, expected_size in [(1, 4), (2, 4), (3, 4), (4, 1)]:
            assert (
                codebook_size(
                    num_bs_ant=4,
                    num_layers=rank,
                    codebook_name="type1_4port",
                )
                == expected_size
            )

    def test_dispatcher_picks_canonical_codebook(self) -> None:
        # codebook_name=None should pick the canonical mapping from
        # num_bs_ant: 1 -> siso, 2 -> type1_2port, 4 -> type1_4port.
        assert codebook_size(num_bs_ant=1, num_layers=1) == 1
        assert codebook_size(num_bs_ant=2, num_layers=1) == 2
        assert codebook_size(num_bs_ant=4, num_layers=2) == 4

    def test_unsupported_num_bs_ant_raises(self) -> None:
        with pytest.raises(ValueError, match="no canonical codebook"):
            codebook_size(num_bs_ant=3, num_layers=1)


# ---------------------------------------------------------------------------
# (iv) SISO bypass
# ---------------------------------------------------------------------------


class TestSISOBypass:
    """The SISO bypass is the regression contract for Sprint 9.2's
    v1.1 byte-equality test: under POLICY_IGNORE_REPORT with reset
    PMI, the precoder mismatch helper must produce the zero penalty
    vector, which in turn requires the SISO codebook to return the
    1x1 identity unconditionally."""

    def test_siso_only_pmi_zero_valid(self) -> None:
        # Only (rank=1, pmi=0) is a valid SISO configuration.
        with pytest.raises(ValueError, match="pmi=0 only"):
            build_type1_single_panel_precoder(num_bs_ant=1, num_layers=1, pmi=1)
        with pytest.raises(ValueError, match="num_layers=1 only"):
            build_type1_single_panel_precoder(num_bs_ant=1, num_layers=2, pmi=0)

    def test_siso_returns_real_one(self) -> None:
        # The 1x1 identity is a real number, but the dtype is
        # complex128 for downstream matrix-arithmetic compatibility.
        w = build_type1_single_panel_precoder(num_bs_ant=1, num_layers=1, pmi=0)
        assert w.dtype == np.complex128
        assert w.shape == (1, 1)
        assert w[0, 0] == 1.0 + 0.0j


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_unknown_codebook_name_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown codebook_name"):
            build_type1_single_panel_precoder(
                num_bs_ant=4, num_layers=1, pmi=0, codebook_name="nope"
            )

    def test_pmi_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="PMI must be in"):
            build_type1_single_panel_precoder(num_bs_ant=4, num_layers=1, pmi=99)

    def test_num_bs_ant_mismatch_raises(self) -> None:
        # type1_4port is fundamentally a 4-port codebook; asking for
        # it on 2 ports must fail loudly.
        with pytest.raises(ValueError, match="num_bs_ant=4"):
            build_type1_single_panel_precoder(
                num_bs_ant=2, num_layers=1, pmi=0, codebook_name="type1_4port"
            )

    def test_unsupported_rank_for_codebook_raises(self) -> None:
        # type1_2port supports only rank 1 and 2; rank 3 must fail.
        with pytest.raises(ValueError, match="num_layers in"):
            build_type1_single_panel_precoder(
                num_bs_ant=2, num_layers=3, pmi=0, codebook_name="type1_2port"
            )


# ---------------------------------------------------------------------------
# Cache + SHA-256 fingerprint
# ---------------------------------------------------------------------------


class TestCodebookFingerprint:
    def test_sha256_is_hex_string(self) -> None:
        # 64-hex-char SHA-256 digest. The Sprint 9.2 manifest
        # provenance field pins this value; CI asserts the recorded
        # value matches what the runtime produces.
        assert isinstance(CODEBOOK_SHA256, str)
        assert len(CODEBOOK_SHA256) == 64
        assert all(c in "0123456789abcdef" for c in CODEBOOK_SHA256)

    def test_repeated_calls_return_same_matrix(self) -> None:
        # The cache must not mutate across calls. Two consecutive
        # calls with the same args produce identical byte-for-byte
        # output.
        w1 = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=2, pmi=1)
        w2 = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=2, pmi=1)
        np.testing.assert_array_equal(w1, w2)
        # ...but the caller receives a copy, so mutating one does
        # not affect the next call's output.
        w1[0, 0] = 99 + 0j
        w3 = build_type1_single_panel_precoder(num_bs_ant=4, num_layers=2, pmi=1)
        np.testing.assert_array_equal(w2, w3)
