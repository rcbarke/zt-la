"""Phase 2 Sprint 0 — BLER curve loaders and evaluators.

Exercises ``link_adaptation.bler_curves`` against:

1. The vendored SALAD sigmoid-fit CSV at
   ``third_party/salad/data/bler_table_sigmoid_fit.csv``.
2. The pinned ``salad_known_reference_point()`` — BLER waypoints whose
   expected values are derivable analytically (BLER == 0.5 at the
   sigmoid center, etc.).
3. SALAD's own ``utils.interpolators.Sigmoid`` evaluator — bit-for-bit
   parity check, gated on the vendored source being importable.
4. Sionna ``PHYAbstraction`` instantiation, gated on Sionna being
   present (skipped automatically on CPU-only sandboxes that lack
   ``torch`` / ``sionna``).

These tests are the gate for Sprint 0. They must all pass before
Sprint 1 (channels) starts.

We deliberately do *not* mock SALAD or Sionna here. The whole point of
the Sprint 0 gate is to confirm the wiring works end-to-end against the
real vendored artifacts.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from link_adaptation import bler_curves as bc

# ---------------------------------------------------------------------------
# Module fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def salad_table() -> pd.DataFrame:
    """Load the SALAD sigmoid CSV once per module."""
    return bc.load_salad_bler_table()


@pytest.fixture(scope="module")
def salad_pdsch_table1_cbs2000(salad_table: pd.DataFrame) -> bc.SaladSigmoidParams:
    """Per-MCS sigmoid params for the canonical PDSCH/table=1/CBS=2000 fit."""
    return bc.get_salad_sigmoid_params(
        category="PDSCH", table_index=1, cbs=2000, bler_table_df=salad_table
    )


# ---------------------------------------------------------------------------
# CSV plumbing
# ---------------------------------------------------------------------------


def test_salad_csv_is_present_on_disk() -> None:
    """If this fails, the third_party/salad submodule is not initialized."""
    assert bc.SALAD_BLER_TABLE_PATH.is_file(), (
        f"Expected SALAD BLER table at {bc.SALAD_BLER_TABLE_PATH}. "
        "Run `git submodule update --init --recursive`."
    )


def test_salad_csv_loads_with_expected_columns(salad_table: pd.DataFrame) -> None:
    expected = {
        "category",
        "table_index",
        "MCS",
        "spectral_efficiency",
        "CBS_num_info_bits",
        "sigmoid_center_db",
        "sigmoid_scale_db",
        "fit_loss",
    }
    assert expected.issubset(set(salad_table.columns))
    # Sanity: we expect both PDSCH and PUSCH and at least table_index 1.
    assert {"PDSCH", "PUSCH"}.issubset(set(salad_table["category"].unique()))
    assert 1 in set(salad_table["table_index"].unique())


def test_salad_csv_has_no_empty_param_rows(salad_table: pd.DataFrame) -> None:
    """Detect upstream regression: every row must have a finite fit."""
    assert salad_table["sigmoid_center_db"].notna().all()
    assert salad_table["sigmoid_scale_db"].notna().all()
    assert (salad_table["sigmoid_scale_db"] > 0).all()


# ---------------------------------------------------------------------------
# get_salad_sigmoid_params() — input validation and lookup correctness
# ---------------------------------------------------------------------------


def test_pdsch_lookup_is_monotonic_in_mcs(
    salad_pdsch_table1_cbs2000: bc.SaladSigmoidParams,
) -> None:
    """SALAD orders rows by ascending MCS — the loader must preserve that."""
    p = salad_pdsch_table1_cbs2000
    assert (np.diff(p.mcs_index) > 0).all()
    # Centers must rise with MCS (higher MCS needs higher SINR for same
    # BLER target). This is the single most useful sanity check on the
    # whole table — a flipped row order would break SALAD silently.
    assert (np.diff(p["center"]) > 0).all()


def test_pusch_lookup_works_too(salad_table: pd.DataFrame) -> None:
    """SALAD upstream restricts to PDSCH; we generalize to PUSCH as well."""
    p = bc.get_salad_sigmoid_params(
        category="PUSCH", table_index=1, cbs=1000, bler_table_df=salad_table
    )
    assert p.category == "PUSCH"
    assert p.cbs == 1000
    assert p["center"].size == p["scale"].size == p.mcs_index.size
    assert p["center"].size > 0


def test_invalid_category_raises() -> None:
    with pytest.raises(ValueError, match="Unknown category"):
        bc.get_salad_sigmoid_params(category="PSCCH")  # type: ignore[arg-type]


def test_invalid_cbs_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported CBS"):
        bc.get_salad_sigmoid_params(cbs=12345)


def test_unknown_table_index_raises(salad_table: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="No SALAD BLER rows"):
        bc.get_salad_sigmoid_params(table_index=99, bler_table_df=salad_table)


# ---------------------------------------------------------------------------
# salad_bler_db() — analytical correctness
# ---------------------------------------------------------------------------


def test_salad_bler_at_known_reference_waypoints() -> None:
    """The single most important Sprint 0 test.

    The pinned reference point is (PDSCH, table=1, MCS=14, CBS=2000),
    whose sigmoid (center, scale) we hold fixed. ``salad_bler_db`` must
    reproduce the analytic waypoints to within float64 noise.
    """
    ref = bc.salad_known_reference_point()
    params = bc.get_salad_sigmoid_params(
        category=ref["category"],
        table_index=ref["table_index"],
        cbs=ref["cbs"],
    )
    # The center/scale we read from the CSV must match the pinned values
    # — if upstream re-fits the curves this test catches the drift.
    row_idx = bc._resolve_mcs_to_row(ref["mcs"], params)
    assert params["center"][row_idx] == pytest.approx(ref["sigmoid_center_db"], abs=1e-12)
    assert params["scale"][row_idx] == pytest.approx(ref["sigmoid_scale_db"], abs=1e-12)

    # Evaluator must reproduce every waypoint.
    for sinr_db, expected_bler in ref["waypoints"]:
        bler = bc.salad_bler_db(sinr_db, params, mcs=ref["mcs"])
        assert bler.shape == ()  # scalar in -> scalar out
        assert float(bler) == pytest.approx(expected_bler, abs=1e-12)


def test_salad_bler_decreases_with_sinr(
    salad_pdsch_table1_cbs2000: bc.SaladSigmoidParams,
) -> None:
    """Single-MCS BLER vs SINR must be strictly decreasing."""
    sinr_db = np.linspace(-10.0, 30.0, 401)
    mcs = salad_pdsch_table1_cbs2000.mcs_index[len(salad_pdsch_table1_cbs2000.mcs_index) // 2]
    bler = bc.salad_bler_db(sinr_db, salad_pdsch_table1_cbs2000, mcs=int(mcs))
    # The clip at 1e-16 / 1-1e-16 makes equality possible at the rails;
    # use <= rather than < and confirm at least one strict decrease so
    # we catch a fully-flat curve.
    assert (np.diff(bler) <= 0).all()
    assert (np.diff(bler) < 0).any()


def test_salad_bler_increases_with_mcs_under_sweep(
    salad_pdsch_table1_cbs2000: bc.SaladSigmoidParams,
) -> None:
    """Higher MCS = harder to decode, integrated over a SINR sweep.

    The strict invariant SALAD relies on is that *centers* are
    monotonically increasing in MCS (higher MCS needs more SINR for
    the same BLER target) — that's tested separately in
    ``test_pdsch_lookup_is_monotonic_in_mcs``.

    At a single SINR the per-MCS BLER need not be monotone, because
    adjacent sigmoids with different scales can cross in the transition
    region (this is a real property of the upstream fit, not a bug).
    The robust per-MCS test is the *integrated* BLER over a wide SINR
    sweep — the cumulative area under each BLER-vs-SINR curve must
    be non-decreasing in MCS. Equivalently: high-MCS curves sit to
    the right of low-MCS curves on average.
    """
    sinr_db = np.linspace(-15.0, 35.0, 501)
    bler_per_mcs = bc.salad_bler_db(sinr_db, salad_pdsch_table1_cbs2000, mcs=None)
    # Expected shape: (n_mcs, n_sinr)
    assert bler_per_mcs.shape == (
        salad_pdsch_table1_cbs2000.mcs_index.size,
        sinr_db.size,
    )
    integrated = bler_per_mcs.sum(axis=-1)
    # Strict non-decreasing: higher MCS row has at least as much
    # integrated BLER over the same sweep.
    assert (np.diff(integrated) >= -1e-9).all(), (
        f"Integrated BLER should be non-decreasing in MCS; got diffs " f"{np.diff(integrated)}"
    )
    # Sanity: there is at least one strict increase across the table.
    assert (np.diff(integrated) > 0).any()


def test_salad_bler_clipped_into_open_unit_interval(
    salad_pdsch_table1_cbs2000: bc.SaladSigmoidParams,
) -> None:
    """At extreme SINRs the BLER must never hit exactly 0 or exactly 1."""
    very_low = bc.salad_bler_db(-1000.0, salad_pdsch_table1_cbs2000, mcs=None)
    very_high = bc.salad_bler_db(+1000.0, salad_pdsch_table1_cbs2000, mcs=None)
    assert (very_low > 0.0).all()
    assert (very_low < 1.0).all()
    assert (very_high > 0.0).all()
    assert (very_high < 1.0).all()
    # The clip floor / ceiling must be SALAD's own 1e-16 boundary.
    assert very_high.max() <= 1.0 - 1e-16 + 1e-18
    assert very_low.min() >= 1e-16 - 1e-18


def test_unknown_mcs_raises(
    salad_pdsch_table1_cbs2000: bc.SaladSigmoidParams,
) -> None:
    with pytest.raises(ValueError, match="not present in SALAD"):
        bc.salad_bler_db(10.0, salad_pdsch_table1_cbs2000, mcs=999)


# ---------------------------------------------------------------------------
# Bit-for-bit parity with SALAD's vendored Sigmoid evaluator
# ---------------------------------------------------------------------------


def test_salad_bler_matches_vendored_sigmoid_class() -> None:
    """Our reimplementation must match SALAD's own Sigmoid byte-for-byte.

    If SALAD ever changes its Sigmoid clip or formula, this test will
    flag the drift before the SALAD adapter (Sprint 2) can paper over it.
    """
    pytest.importorskip(
        "ctl._third_party",
        reason="ctl._third_party helper unavailable",
    )
    from ctl._third_party import import_salad

    try:
        _, salad_utils = import_salad()
    except ImportError as exc:
        pytest.skip(f"SALAD source not importable: {exc}")

    Sigmoid = salad_utils.Sigmoid

    params = bc.get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000)
    sinr_grid = np.linspace(-10.0, 30.0, 81)

    # Pick a single MCS row mid-table.
    row_idx = len(params.mcs_index) // 2
    mcs = int(params.mcs_index[row_idx])
    center = float(params["center"][row_idx])
    scale = float(params["scale"][row_idx])

    # Our evaluator
    ours = bc.salad_bler_db(sinr_grid, params, mcs=mcs)

    # SALAD's evaluator: BLER = 1 - sigmoid((sinr - center)/scale)
    upstream_likelihood = Sigmoid(center=center, scale=scale)(sinr_grid)
    upstream_bler = 1.0 - upstream_likelihood
    upstream_bler = np.clip(upstream_bler, 1e-16, 1.0 - 1e-16)

    np.testing.assert_allclose(ours, upstream_bler, atol=1e-15, rtol=0)


def test_get_salad_sigmoid_params_matches_upstream_helper() -> None:
    """``utils.misc.get_bler_sigmoid_params`` only handles PDSCH; we must
    return numerically identical center/scale arrays for that case."""
    pytest.importorskip("ctl._third_party")
    from ctl._third_party import import_salad

    try:
        _, salad_utils = import_salad()
    except ImportError as exc:
        pytest.skip(f"SALAD source not importable: {exc}")

    df = bc.load_salad_bler_table()
    upstream = salad_utils.get_bler_sigmoid_params(bler_table_df=df, cbs=2000, table_index=1)
    ours = bc.get_salad_sigmoid_params(category="PDSCH", table_index=1, cbs=2000, bler_table_df=df)
    np.testing.assert_allclose(ours["center"], upstream["center"], atol=0)
    np.testing.assert_allclose(ours["scale"], upstream["scale"], atol=0)


# ---------------------------------------------------------------------------
# Sionna PHYAbstraction (ground-truth simulator) — gated on Sionna being
# importable. CPU-only sandboxes without torch/sionna will skip these.
# ---------------------------------------------------------------------------


def _sionna_available() -> bool:
    try:
        importlib.import_module("torch")
        importlib.import_module("sionna.sys")
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _sionna_available(), reason="torch/sionna not installed")
def test_sionna_phy_abstraction_instantiates() -> None:
    """Sionna's BLER tables must load and PHYAbstraction must build.

    This is the Sionna-side counterpart to the SALAD round-trip test:
    if ``make_phy_abstraction()`` errors out, our ground-truth simulator
    is broken and every downstream Phase 2 sprint is blocked.
    """
    phy_abs = bc.make_phy_abstraction(precision="single", device="cpu")
    # Sanity: PHYAbstraction is a torch nn-style block.
    assert callable(phy_abs)


@pytest.mark.skipif(not _sionna_available(), reason="torch/sionna not installed")
def test_sionna_and_salad_agree_on_directional_bler() -> None:
    """Both BLER models must agree on the *direction* of change.

    They will not agree on absolute values — SALAD is a sigmoid
    approximation while Sionna interpolates real link-level curves.
    What must hold is:

    * At low SINR, both predict BLER close to 1.
    * At high SINR, both predict BLER close to 0.
    * BLER is monotonically non-increasing in SINR for both.

    Tensor shapes follow the SYS-meets-RT tutorial convention:
    ``mcs_index`` has shape ``[num_bs, num_ut]`` and ``sinr`` has
    shape ``[batch_size, num_ofdm_symbols, num_subcarriers, num_ut,
    num_streams_per_ut]``. For our single-cell single-UT smoke test
    that means ``mcs_index`` is ``[[mcs]]`` (shape ``[1, 1]``), not
    ``[mcs]`` — Sionna's EESM block asserts the leading batch dim
    matches the SINR tensor's batch dim and aborts otherwise.
    """
    import torch
    from sionna.phy import config as sionna_config

    # Let Sionna pick its native device. Forcing CPU via .to() while
    # leaving config.device='cuda' creates mixed-device tensors inside
    # EESM. ``make_phy_abstraction`` with no ``device`` argument
    # leaves config.device alone, which is exactly what we want here.
    phy_abs = bc.make_phy_abstraction(precision="single")
    device = sionna_config.device

    mcs = 14
    mcs_table_index = 1
    mcs_category = 1  # 1 = PDSCH (downlink)

    salad_params = bc.get_salad_sigmoid_params(
        category="PDSCH", table_index=mcs_table_index, cbs=2000
    )

    sinr_db = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    sinr_lin = 10.0 ** (sinr_db / 10.0)

    # Single-cell single-UT smoke shape:
    # mcs_index : [num_bs, num_ut]
    # sinr      : [batch_size, num_ofdm_symbols, num_subcarriers,
    #              num_ut, num_streams_per_ut]
    # with num_bs == batch_size == num_ofdm_symbols == num_subcarriers
    # == num_ut == num_streams_per_ut == 1.
    mcs_tensor = torch.tensor([[mcs]], dtype=torch.int32, device=device)

    sionna_bler: list[float] = []
    for sinr_lin_value in sinr_lin:
        sinr_tensor = torch.full(
            (1, 1, 1, 1, 1),
            float(sinr_lin_value),
            dtype=torch.float32,
            device=device,
        )
        out = phy_abs(
            mcs_tensor,
            sinr=sinr_tensor,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
            check_mcs_index_validity=True,
        )
        # PHYAbstraction returns
        # (num_decoded_bits, harq_feedback, sinr_eff, tbler, bler).
        # We log BLER, not TBLER, to compare against SALAD's per-block
        # sigmoid model. (TBLER aggregates BLER across code blocks
        # and would diverge for large transport blocks.)
        bler_value = float(out[-1].detach().cpu().numpy().reshape(()))
        sionna_bler.append(bler_value)

    sionna_bler_arr = np.asarray(sionna_bler)
    salad_bler_arr = bc.salad_bler_db(sinr_db, salad_params, mcs=mcs)

    # Both models should be monotone non-increasing in SINR.
    assert (
        np.diff(sionna_bler_arr) <= 1e-6
    ).all(), f"Sionna BLER not monotone in SINR: {sionna_bler_arr}"
    assert (
        np.diff(salad_bler_arr) <= 1e-12
    ).all(), f"SALAD BLER not monotone in SINR: {salad_bler_arr}"

    # Both models should hit BLER >> 0.5 at very low SINR and << 0.5
    # at very high SINR. Loose tolerances are deliberate — absolute
    # curves genuinely differ.
    assert sionna_bler_arr[0] > 0.5
    assert sionna_bler_arr[-1] < 0.5
    assert salad_bler_arr[0] > 0.5
    assert salad_bler_arr[-1] < 0.5


# ---------------------------------------------------------------------------
# Reference-point self-consistency
# ---------------------------------------------------------------------------


def test_known_reference_point_self_consistent() -> None:
    """``salad_known_reference_point`` advertises the right MCS row."""
    ref = bc.salad_known_reference_point()
    params = bc.get_salad_sigmoid_params(
        category=ref["category"],
        table_index=ref["table_index"],
        cbs=ref["cbs"],
    )
    assert ref["mcs"] in params.mcs_index.tolist()
