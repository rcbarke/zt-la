"""Self-Adaptive Link ADaptation (SALAD) adapter (Phase 2 Sprint 2).

This module exposes :class:`SALADLinkAdapter`, a thin adapter over the
vendored :class:`SALAD` algorithm at ``third_party/salad/algos/
salad.py``. Like the ILLA and OLLA adapters, it conforms to the
:class:`link_adaptation.LinkAdapter` protocol so the harness can swap
between baselines without code changes.

What this adapter is **not**
----------------------------
It is **not** a re-implementation of SALAD. SALAD's published
behavior depends on subtle interactions between its student SINR
estimator, the bias-score test, the integral BLER target controller,
and the optional teacher-driven knowledge distillation. Re-implementing
those would silently de-sync from the upstream repo on every NVlabs
release. We import the vendored copy verbatim through the controlled
:func:`ctl._third_party.import_salad` helper and bridge the I/O.

Three impedance mismatches the adapter resolves
-----------------------------------------------
1. **Tensor framework.** Closing the Loop's harness produces
   ``torch.Tensor`` objects; SALAD operates on Python scalars and
   ``numpy.ndarray``. We accept tensors at the public API and pass
   floats / ints to SALAD; SALAD's outputs are wrapped back into
   tensors before returning so the caller sees a uniform contract.
2. **HARQ-feedback convention.** Sionna SYS uses
   ``harq_feedback in {-1, 0, 1}`` for missing/NACK/ACK; SALAD uses
   ``is_nack in {0, 1}`` -- a strict inversion of the ACK/NACK half
   plus no missing sentinel. We invert and drop missing slots before
   forwarding to SALAD's per-call list.
3. **MCS indexing.** SALAD's :class:`ILLA` returns the row index of
   the chosen MCS within its sigmoid-fit table, which typically
   starts at MCS=2 or MCS=3 (see ``SaladSigmoidParams.mcs_index``).
   The harness reasons in 5G NR MCS indices, so we remap before
   returning. The adapter exposes both flavors via :attr:`last_mcs`
   (5G NR) and :attr:`last_mcs_row` (SALAD-internal).

This adapter is **single-UE only** in Sprint 2. SALAD's per-call
state machine (``mcs_unackned`` list, ACK/NACK history window,
integral error) is shared across all callers of a single
:class:`SALAD` instance, so widening to multi-UE means owning N
estimator instances. That widening is a Sprint 5+ concern and is
deliberately deferred.

References
----------
* SALAD source: ``third_party/salad/algos/salad.py``,
  ``third_party/salad/algos/template.py``, and
  ``third_party/salad/utils/estimators.py``.
* SALAD paper: Wiesmayr, Maggi, Cammerer, Hoydis, Ait Aoudia,
  Keller -- "SALAD: Self-Adaptive Link Adaptation," arXiv 2510.05784.
* Closing the Loop paper Sec. II for the SALAD framing as the
  ACK/NACK-driven baseline that ZT-LA must protect under
  adversarial feedback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    import torch

    from link_adaptation.bler_curves import SaladSigmoidParams

__all__ = ["SALADCQILinkAdapter", "SALADLinkAdapter", "SALADOLLAAdapter"]


# ---------------------------------------------------------------------------
# SALAD adapter
# ---------------------------------------------------------------------------


class SALADLinkAdapter:
    """Single-UE adapter around the vendored ``SALAD`` algorithm.

    Parameters
    ----------
    sigmoid_params
        :class:`link_adaptation.bler_curves.SaladSigmoidParams` for
        the chosen ``(category, table_index, cbs)`` triple. SALAD
        uses these as its **internal** model of BLER -- not the
        ground truth -- so the harness should keep this fixed across
        a sweep even when the channel changes.
    bler_target
        Long-term BLER target ``tau``. Default ``0.1`` matches both
        Sionna SYS and the SALAD paper's nominal evaluation.
    sinr_init_db
        Initial student SINR estimate in dB. SALAD's
        :class:`StudentSINREstimator` defaults to ``10`` dB which is
        a reasonable cold-start value for sub-6 GHz. The adapter
        forwards this verbatim.
    learning_rate_init
        Student learning rate at construction. SALAD's default is
        ``1.0`` and the adapter inherits it. Knowledge distillation
        (teacher-driven learning-rate optimization) is **disabled**
        in Sprint 2; Sprint 5+ may enable it once the teacher's
        offline-training cost is profiled.
    rho_calibration, prob_probe, k_e, score_window, bler_target_probe
        SALAD hyperparameters forwarded verbatim (see SALAD's
        :class:`algos.salad.SALAD` docstring). Sprint 2 keeps the
        upstream defaults so the adapter is bit-comparable to the
        SALAD repo's "Meet SALAD" notebook.
    seed
        Optional integer seed pinned to ``numpy.random`` *before*
        the SALAD instance is constructed. SALAD calls
        ``np.random.rand()`` inside :meth:`_mcs_selection` to decide
        whether to probe; pinning this is essential for the paired
        experiment harness in Sprint 5 (otherwise two paired runs
        would diverge on the very first probing decision even with
        identical channel/attack inputs).

    Notes
    -----
    The adapter holds two pieces of state: the SALAD instance and
    the running ``last_mcs_row`` value. ``select_mcs`` mutates both;
    callers that need a fresh instance for a paired run should
    construct a new adapter rather than try to reset SALAD's
    estimators in place (SALAD does not expose a clean reset API).
    """

    def __init__(
        self,
        sigmoid_params: SaladSigmoidParams,
        *,
        bler_target: float = 0.1,
        sinr_init_db: float = 10.0,
        learning_rate_init: float = 1.0,
        rho_calibration: float = 0.25,
        prob_probe: float = 0.15,
        k_e: float = 0.02,
        score_window: int = 15,
        bler_target_probe: float = 0.95,
        seed: int | None = None,
    ) -> None:
        # Deferred imports keep module load cheap and let the helper
        # surface a clear error if third_party/salad/ is not vendored.
        import numpy as np

        from ctl._third_party import import_salad

        salad_algos, salad_utils = import_salad()

        # SALAD's _mcs_selection calls np.random.rand() against the
        # legacy global numpy RNG. Pinning that global is the only way
        # to make SALAD reproducible without modifying SALAD itself,
        # so we deliberately use the legacy ``np.random.seed`` API.
        if seed is not None:
            np.random.seed(int(seed))  # noqa: NPY002 -- see comment above

        # SALAD's StudentSINREstimator is the natural pairing for
        # SALAD's MCS-selection logic (the bias-score test depends
        # on the BLER history that the student estimator records).
        self._student = salad_utils.StudentSINREstimator(
            bler_sigmoid_params=sigmoid_params,
            sinr_init=float(sinr_init_db),
            learning_rate_init=float(learning_rate_init),
        )
        self._salad = salad_algos.SALAD(
            bler_target=float(bler_target),
            bler_sigmoid_params=sigmoid_params,
            sinr_estimator=self._student,
            rho_calibration=float(rho_calibration),
            prob_probe=float(prob_probe),
            k_e=float(k_e),
            score_window=int(score_window),
            bler_target_probe=float(bler_target_probe),
        )

        self._sigmoid_params = sigmoid_params
        self._bler_target = float(bler_target)
        self._fill_mcs_value: int = int(sigmoid_params.mcs_index[0])
        self._last_mcs_row: int = 0
        self._last_mcs_5g_nr: int = self._fill_mcs_value
        # Cumulative ``is_nack`` count -- exposed for tests that
        # want to assert HARQ inversion is happening.
        self._n_acks_seen: int = 0
        self._n_nacks_seen: int = 0
        # Slots we've actually called select_mcs on (whether
        # scheduled or not). Distinct from len(is_nack_hist) on
        # SALAD's side, which only counts scheduled+ack'd slots.
        self._n_calls: int = 0

    # ------------------------------------------------------------------
    # Read-only state surface
    # ------------------------------------------------------------------

    @property
    def bler_target(self) -> float:
        """Long-term BLER target ``tau``."""
        return self._bler_target

    @property
    def last_mcs(self) -> int:
        """Most recently selected MCS, in 5G NR indexing.

        Equals ``sigmoid_params.mcs_index[last_mcs_row]`` -- i.e.,
        re-mapped from SALAD's row-relative output to the 3GPP TS
        38.214 MCS index that the Sprint 5 trace recorder logs.
        """
        return self._last_mcs_5g_nr

    @property
    def last_mcs_row(self) -> int:
        """Most recently selected MCS, as a row index into the SALAD
        sigmoid table. Useful for tests that assert behavior against
        SALAD's internal arithmetic without going through the remap.
        """
        return self._last_mcs_row

    @property
    def sinr_estimate_db(self) -> float:
        """Current student SINR estimate (dB).

        Tracks paper notation ``hat{gamma}_t`` -- the learned SINR
        derived from ACK/NACK consistency, distinct from the reported
        ``hat{x}_t`` that the harness's verifier scores against gNB
        evidence. Surfacing this lets the trace recorder pin SALAD's
        view of the channel slot-by-slot for offline analysis.
        """
        return float(self._student.sinr)

    @property
    def integral_error(self) -> float:
        """SALAD's integral BLER-target error ``E_t``.

        Used by SALAD's feedback loop to keep long-term BLER near
        ``bler_target`` even when probing fires.
        """
        return float(self._salad.integral_error)

    @property
    def is_probe_history(self) -> list[int]:
        """List of 0/1 flags: whether SALAD probed on each prior call.

        Element i is ``1`` iff SALAD chose ``bler_target_probe`` for
        slot i (probing fired). Used by the Sprint 2 acceptance test
        to assert that probing triggers under a deliberately probe-
        favorable feedback sequence.
        """
        return list(self._salad.is_probe_hist)

    @property
    def bias_score_ratio_history(self) -> list[float]:
        """List of bias-score ratios per call, for offline analysis."""
        return list(self._salad.bias_score_ratio_hist)

    @property
    def n_acks_seen(self) -> int:
        """Cumulative ACKs forwarded to SALAD."""
        return self._n_acks_seen

    @property
    def n_nacks_seen(self) -> int:
        """Cumulative NACKs forwarded to SALAD."""
        return self._n_nacks_seen

    # ------------------------------------------------------------------
    # LinkAdapter protocol
    # ------------------------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor:
        """Select an MCS via SALAD given the latest report and HARQ.

        ``mcs_table_index`` and ``mcs_category`` are accepted for
        protocol uniformity but ignored. SALAD's behavior is
        determined by the ``sigmoid_params`` chosen at construction
        time; switching tables mid-stream would invalidate the
        student estimator's accumulated history. We ``del`` them so
        static analyzers see them being consumed.

        ``rank`` is also accepted for protocol uniformity (Sprint 3).
        Vanilla SALAD's MCS selection is driven entirely by the
        ACK/NACK-fed student-SINR estimator and the precomputed
        sigmoid table; it does not consume rank as a feature, so we
        ``del`` it as well. The Sprint 3 multi-rank runner records
        the per-UE rank in the trace; SALAD's structural CSI-immunity
        property carries through unchanged.

        The reported SINR is **only** used as an optional bias
        forwarded to SALAD's bias-score logic via the inherited
        :meth:`StudentSINREstimator.__call__` interface, which itself
        does not consume CSI reports (SALAD's design is HARQ-only).
        We therefore record the reported value on the adapter for the
        trace recorder's benefit but do not feed it into SALAD's
        gradient-descent update -- that would defeat the very point
        of SALAD's "ACK/NACK only" design and silently make the
        adapter behave like OLLA.

        Notes
        -----
        We track the last-known reported SINR so the trace recorder
        can log ``hat{x}_t`` even on slots where the user is not
        scheduled. The reported value never influences SALAD's MCS
        choice on its own; it is purely observational at this layer.
        """
        del mcs_table_index, mcs_category, rank

        self._last_reported_sinr_db = self._scalarize_sinr_db(sinr_eff_db_reported)
        self._n_calls += 1

        scheduled = self._scalarize_num_allocated_re(num_allocated_re) > 0
        if not scheduled:
            # Not scheduled: no MCS is transmitted this slot, so SALAD
            # must NOT run _mcs_selection or append a new entry to
            # mcs_unackned. But the offline runner's delta=1 HARQ carry
            # can still hand us a *real* ACK/NACK here -- the outcome of
            # the most recent scheduled transmission, delivered on the
            # following slot. When that following slot is a non-DL
            # ("S"/"U") TDD slot, this branch is the only place that
            # feedback is ever offered: the runner overwrites
            # state.last_harq_feedback with MISSING (-1) once this slot
            # is stepped. Dropping it (the historical behaviour) leaves
            # one mcs_unackned entry unresolved every TDD period, so the
            # FIFO grows unbounded and SALAD._process_harq_feedback --
            # which pairs is_nack with mcs_unackned[:len(is_nack)], the
            # OLDEST entries -- attributes every later HARQ outcome to a
            # progressively staler MCS. So we consume it here, running
            # only the feedback half of SALAD's update.
            self._consume_unscheduled_harq(harq_feedback)
            return self._wrap_mcs(self._fill_mcs_value)

        is_nack_list = self._harq_to_is_nack_list(harq_feedback)

        # SALAD's __call__ runs ILLA against the student SINR and
        # appends its own choice to mcs_unackned. We forward all
        # received HARQ in this slot.
        mcs_row = int(self._salad(is_nack=is_nack_list))
        self._last_mcs_row = mcs_row

        # SALAD returns row-relative MCS; remap to 5G NR indexing
        # for the harness's trace recorder.
        mcs_5g_nr = int(self._sigmoid_params.mcs_index[mcs_row])
        self._last_mcs_5g_nr = mcs_5g_nr

        return self._wrap_mcs(mcs_5g_nr)

    # ------------------------------------------------------------------
    # Unscheduled-slot HARQ handling
    # ------------------------------------------------------------------

    def _consume_unscheduled_harq(self, harq_feedback: int | torch.Tensor) -> None:
        """Resolve a HARQ outcome that arrives on a non-scheduled slot.

        This runs the *feedback half* of :meth:`SALAD.__call__` -- the
        SINR-estimator update, integral-error update and ACK/NACK
        history update performed by
        :meth:`SALAD._process_harq_feedback` -- and then pops the
        resolved entries from ``mcs_unackned``. It deliberately does
        NOT run ``_mcs_selection`` or append a new ``mcs_unackned``
        entry: nothing is transmitted on a non-scheduled slot.

        Splitting the feedback half off like this keeps SALAD's FIFO
        invariant intact (each transmitted MCS is resolved by exactly
        one ACK/NACK, in order) without mutating the vendored SALAD
        source. ``MISSING`` (-1) feedback converts to an empty
        ``is_nack`` list and is a no-op, so the common case (a non-DL
        slot carrying nothing) costs nothing.
        """
        is_nack_list = self._harq_to_is_nack_list(harq_feedback)
        if not is_nack_list:
            return
        salad = self._salad
        if len(is_nack_list) > len(salad.mcs_unackned):
            raise ValueError(
                "unscheduled HARQ feedback exceeds the unacknowledged-MCS "
                f"FIFO depth: len(is_nack)={len(is_nack_list)}, "
                f"len(mcs_unackned)={len(salad.mcs_unackned)}. The runner's "
                "HARQ carry is out of sync with SALAD's transmission record."
            )
        self._run_harq_feedback_update(is_nack_list)
        # Pop the resolved entries, mirroring the
        # ``mcs_unackned[len(is_nack):]`` slice in SALAD.__call__ -- but
        # without the trailing ``+ [mcs]`` append, since no MCS is
        # selected on a non-scheduled slot.
        salad.mcs_unackned = salad.mcs_unackned[len(is_nack_list) :]

    def _run_harq_feedback_update(self, is_nack_list: list[int]) -> None:
        """Run :meth:`SALAD._process_harq_feedback` for resolved HARQ.

        Vanilla SALAD's student estimator works in absolute SINR, so
        no transient offset is needed here. :class:`SALADCQILinkAdapter`
        overrides this to apply the ``gamma_rep`` shift, exactly as its
        scheduled path does.
        """
        self._salad._process_harq_feedback(is_nack_list)

    # ------------------------------------------------------------------
    # Coercion helpers (numpy/python <-> torch)
    # ------------------------------------------------------------------

    def _harq_to_is_nack_list(self, harq_feedback: int | torch.Tensor) -> list[int]:
        """Convert Sionna ``{-1, 0, 1}`` to SALAD's ``[is_nack, ...]``.

        Inversion table:

        * ``MISSING_HARQ == -1``  -> dropped (no entry appended)
        * ``NACK == 0``           -> ``is_nack = 1``
        * ``ACK  == 1``           -> ``is_nack = 0``

        We support tensor inputs by flattening; OLLA-style batch
        shapes are not used here since this adapter is single-UE.
        """
        import torch

        if isinstance(harq_feedback, torch.Tensor):
            harq_iter = [int(v) for v in harq_feedback.flatten().tolist()]
        else:
            harq_iter = [int(harq_feedback)]

        is_nack: list[int] = []
        for h in harq_iter:
            if h == -1:
                continue
            if h == 0:
                is_nack.append(1)
                self._n_nacks_seen += 1
            elif h == 1:
                is_nack.append(0)
                self._n_acks_seen += 1
            else:
                raise ValueError(
                    f"harq_feedback entry {h} is not -1, 0, or 1. "
                    "SALADLinkAdapter expects Sionna's HARQ convention."
                )
        return is_nack

    @staticmethod
    def _scalarize_num_allocated_re(num_allocated_re: int | torch.Tensor) -> int:
        import torch

        if isinstance(num_allocated_re, torch.Tensor):
            if num_allocated_re.numel() != 1:
                raise ValueError(
                    "SALADLinkAdapter is single-UE in Sprint 2; "
                    f"got num_allocated_re of shape {tuple(num_allocated_re.shape)}."
                )
            return int(num_allocated_re.item())
        return int(num_allocated_re)

    @staticmethod
    def _scalarize_sinr_db(
        sinr_eff_db_reported: float | torch.Tensor | None,
    ) -> float | None:
        if sinr_eff_db_reported is None:
            return None

        import torch

        if isinstance(sinr_eff_db_reported, torch.Tensor):
            if sinr_eff_db_reported.numel() != 1:
                raise ValueError(
                    "SALADLinkAdapter is single-UE in Sprint 2; "
                    f"got sinr_eff_db_reported of shape "
                    f"{tuple(sinr_eff_db_reported.shape)}."
                )
            return float(sinr_eff_db_reported.item())
        return float(sinr_eff_db_reported)

    @staticmethod
    def _wrap_mcs(mcs_5g_nr: int) -> torch.Tensor:
        """Return a 0-dim ``int32`` tensor matching ILLA/OLLA shape."""
        import torch

        return torch.tensor(int(mcs_5g_nr), dtype=torch.int32)


# ---------------------------------------------------------------------------
# SALAD-CQI adapter (Wiesmayr et al. 2025, Sec. III-A Remark)
# ---------------------------------------------------------------------------


class SALADCQILinkAdapter(SALADLinkAdapter):
    """CQI-augmented SALAD variant -- the realistic TDD-with-CSI-RS mode.

    Phase 3 Sprint 2 adds this baseline to give the harness a SALAD
    deployment mode that *does* consume the reported CSI and is
    therefore susceptible to direct CSI-feedback tampering, in
    contrast to vanilla :class:`SALADLinkAdapter` whose MCS-layer
    immunity is the structural property the directional-RUE
    integration test asserts. The split -- vanilla SALAD immune at
    the MCS layer, SALAD-CQI susceptible like OLLA -- is the
    empirical anchor for the paper's three-way comparison
    (OLLA / SALAD / SALAD-CQI) under adversarial feedback.

    Algorithm
    ---------
    Per Wiesmayr et al. 2025, Sec. III-A Remark::

        gamma_hat_t = gamma_rep_t + gamma_tilde_t

    where ``gamma_rep_t`` is the reported (possibly tampered) SINR
    derived from the UE's CSI/CQI report and ``gamma_tilde_t`` is
    the learned correction maintained by SALAD's
    :class:`StudentSINREstimator`. The student's gradient-descent
    update is computed at the effective SINR ``gamma_hat_t``, which
    is what ILLA inside SALAD's MCS-selection step also consumes.
    This is the variant the SALAD paper actually uses for its
    delayed-feedback experiments (Fig. 4b of that paper).

    Implementation strategy
    -----------------------
    The vendored SALAD source is NOT modified. Between
    :meth:`select_mcs` calls, the inherited ``self._student.sinr``
    attribute holds ``gamma_tilde`` -- the learned correction. Inside
    ``select_mcs`` we transiently shift the student by
    ``gamma_rep`` so SALAD's internal ILLA sees the effective SINR
    ``gamma_hat = gamma_tilde + gamma_rep``. After SALAD's update we
    subtract ``gamma_rep`` again so the persisted state is
    ``gamma_tilde`` as the algorithm requires. The shift / unshift
    is wrapped in ``try/finally`` so an unexpected exception inside
    the SALAD call cannot leak the inflated value into the next slot.

    This works because the gradient with respect to ``gamma_tilde``
    equals the gradient with respect to ``gamma_hat`` -- ``gamma_rep``
    is a constant w.r.t. the optimization variable. Probing,
    bias-score, integral-error, and ILLA all run against
    ``gamma_hat`` during the call, which matches the paper's
    semantics. The numpy global RNG is consumed by SALAD's probing
    decision exactly once per scheduled call, identical to vanilla
    mode, so reproducibility under a fixed ``seed`` is preserved.

    None-report semantics
    ---------------------
    The :class:`link_adaptation.LinkAdapter` protocol allows
    ``sinr_eff_db_reported = None`` to mean "re-use the last known
    value". We honor that: the first ``None`` after a non-``None``
    report continues to apply the prior offset; an unbroken sequence
    of ``None`` calls degenerates to vanilla SALAD (offset stays at
    its initial ``0.0``, the inherited :meth:`select_mcs` super-call
    runs unchanged, and the result is bit-equivalent to a
    :class:`SALADLinkAdapter` constructed with the same seed). The
    test fixture ``test_salad_cqi_adapter.py`` covers both edges.

    Trace-recorder contract
    -----------------------
    :attr:`sinr_estimate_db` is overridden to return ``gamma_hat``
    (i.e. ``student.sinr + last_offset_applied``) so the harness's
    ``salad_sinr_estimate_db`` schema column logs the *effective*
    SINR estimate the controller actually used, rather than the bare
    ``gamma_tilde`` learned correction. The :attr:`last_mcs`
    property is inherited unchanged.

    Parameters
    ----------
    sigmoid_params, bler_target, learning_rate_init,
    rho_calibration, prob_probe, k_e, score_window,
    bler_target_probe, seed
        Forwarded verbatim to :class:`SALADLinkAdapter`. See that
        class's docstring for parameter semantics.
    sinr_init_db
        Initial value of the *student* state, which in CQI mode is
        the bias correction ``gamma_tilde`` (NOT the absolute SINR
        estimate). The default is ``0.0`` because a correction
        starts at "no a-priori bias" -- the student then learns
        whatever offset is needed to align ILLA's MCS choice with
        the observed HARQ outcomes. This is intentionally different
        from :class:`SALADLinkAdapter`'s ``10.0`` default, which is
        a sensible cold-start value for a *full* SINR estimate.
        Using ``10.0`` here would inflate ``gamma_hat = gamma_rep +
        gamma_tilde`` by 10 dB on the first slot and saturate ILLA
        at the reserved MCS 28 -- whose ``code_rate`` is zero -- so
        the run-start NACK burst would not register as ``rue_waste``
        (see Phase 3 Sprint 2's directional-RUE smoke test).

    Notes
    -----
    The adapter is single-UE in Sprint 2, mirroring the vanilla
    SALAD adapter's deferred multi-UE widening (Sprint 5+ concern).

    References
    ----------
    * Wiesmayr, Maggi, Cammerer, Hoydis, Ait Aoudia, Keller --
      "SALAD: Self-Adaptive Link Adaptation," arXiv 2510.05784,
      Sec. III-A Remark and Fig. 4b.
    * Closing the Loop paper Sec. II / Sec. V for the SALAD-vs-
      SALAD-CQI separation in the threat model.
    """

    def __init__(
        self,
        sigmoid_params: SaladSigmoidParams,
        *,
        bler_target: float = 0.1,
        sinr_init_db: float = 0.0,
        learning_rate_init: float = 1.0,
        rho_calibration: float = 0.25,
        prob_probe: float = 0.15,
        k_e: float = 0.02,
        score_window: int = 15,
        bler_target_probe: float = 0.95,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            sigmoid_params,
            bler_target=bler_target,
            sinr_init_db=sinr_init_db,
            learning_rate_init=learning_rate_init,
            rho_calibration=rho_calibration,
            prob_probe=prob_probe,
            k_e=k_e,
            score_window=score_window,
            bler_target_probe=bler_target_probe,
            seed=seed,
        )

        # Cached offset corresponding to the most recent non-``None``
        # report, as a float in dB. ``0.0`` means "no report has been
        # observed yet, treat the next ``None`` as no offset". The
        # invariant we hold across slots is::
        #
        #     gamma_hat = self._student.sinr + self._last_offset_applied_db
        #
        # i.e. ``self._student.sinr`` always holds ``gamma_tilde``
        # outside of an in-flight :meth:`select_mcs` call.
        self._last_offset_applied_db: float = 0.0

    # ------------------------------------------------------------------
    # Read-only state surface (overrides the vanilla SALAD adapter)
    # ------------------------------------------------------------------

    @property
    def sinr_estimate_db(self) -> float:
        """Effective SINR estimate ``gamma_hat = gamma_rep + gamma_tilde``.

        Overrides :attr:`SALADLinkAdapter.sinr_estimate_db`, which
        returns the bare student SINR. In CQI mode that bare value
        is ``gamma_tilde`` (the learned correction); the trace
        recorder consumes the *effective* SINR via the same property
        name, so we add the cached ``gamma_rep`` here. When no
        report has been observed (or every report has been
        ``None``), ``self._last_offset_applied_db`` is ``0.0`` and
        the property degenerates to the vanilla SALAD value.
        """
        return float(self._student.sinr) + float(self._last_offset_applied_db)

    @property
    def last_offset_applied_db(self) -> float:
        """Most recently applied ``gamma_rep`` offset (dB).

        Exposed for tests that want to assert the CQI-mode contract
        directly without going through :attr:`sinr_estimate_db`.
        ``0.0`` until the first non-``None`` report.
        """
        return float(self._last_offset_applied_db)

    # ------------------------------------------------------------------
    # LinkAdapter protocol
    # ------------------------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor:
        """Select an MCS using ``gamma_hat = gamma_rep + gamma_tilde``.

        Resolves the report into an offset, transiently shifts
        ``self._student.sinr`` by that offset so SALAD's internal
        ILLA / probing / bias-score logic operates on the effective
        SINR, calls the inherited SALAD update path, then restores
        the bare ``gamma_tilde`` student state. The
        ``last_offset_applied_db`` cache is updated only AFTER the
        SALAD call returns successfully, so a mid-call exception
        does not leave the adapter in a half-shifted state.

        ``rank`` is accepted for protocol uniformity (Sprint 3
        multi-rank plumbing). SALAD-CQI's gradient compensation runs
        on the scalar ``gamma_rep + gamma_tilde`` estimate; per-UE
        rank is recorded by the runner in the trace and does not
        feed the student update at this layer.
        """
        del mcs_table_index, mcs_category, rank

        # Cache the last-reported scalar early so ``self._last_reported_sinr_db``
        # mirrors :class:`SALADLinkAdapter`'s observational contract on
        # every call -- including the unscheduled ones below.
        reported = self._scalarize_sinr_db(sinr_eff_db_reported)
        self._last_reported_sinr_db = reported
        self._n_calls += 1

        scheduled = self._scalarize_num_allocated_re(num_allocated_re) > 0
        if not scheduled:
            # No MCS is transmitted on an unscheduled slot, so there is
            # no _mcs_selection, no offset rotation and no probing-RNG
            # consumption -- and ``_last_offset_applied_db`` is left
            # untouched (it reflects the most recent *applied* offset).
            # But a real HARQ outcome for the previous scheduled
            # transmission can still be carried here, and it must be
            # consumed: see SALADLinkAdapter.select_mcs and
            # _consume_unscheduled_harq for why dropping it desyncs
            # SALAD's mcs_unackned FIFO. The _run_harq_feedback_update
            # override below replays the feedback half under the
            # gamma_rep offset that transmission was selected with.
            self._consume_unscheduled_harq(harq_feedback)
            return self._wrap_mcs(self._fill_mcs_value)

        # Resolve the offset. ``None`` means re-use the last applied
        # offset, which matches the LinkAdapter protocol's "reuse
        # last known value" semantics. The first-ever ``None`` falls
        # back to ``0.0`` (the constructor default), which is what
        # vanilla SALAD would see anyway.
        offset_db = float(self._last_offset_applied_db) if reported is None else float(reported)

        is_nack_list = self._harq_to_is_nack_list(harq_feedback)

        # Apply the CQI offset. For ``offset_db == 0.0`` this is a
        # no-op so the bit-equivalence-to-vanilla test (a) is exact
        # rather than approximate. The try/finally guarantees the
        # offset is removed even if SALAD raises mid-call.
        applied_offset = offset_db
        if applied_offset != 0.0:
            self._student.sinr = float(self._student.sinr) + applied_offset
        try:
            mcs_row = int(self._salad(is_nack=is_nack_list))
        finally:
            if applied_offset != 0.0:
                self._student.sinr = float(self._student.sinr) - applied_offset

        # Commit cache updates only after the SALAD call returned
        # successfully so the adapter is exception-safe.
        self._last_offset_applied_db = applied_offset
        self._last_mcs_row = mcs_row
        mcs_5g_nr = int(self._sigmoid_params.mcs_index[mcs_row])
        self._last_mcs_5g_nr = mcs_5g_nr
        return self._wrap_mcs(mcs_5g_nr)

    def _run_harq_feedback_update(self, is_nack_list: list[int]) -> None:
        """Replay SALAD's feedback half under the ``gamma_rep`` offset.

        The student-estimator gradient step inside
        :meth:`SALAD._process_harq_feedback` is evaluated at
        ``self._student.sinr``. On a scheduled slot :meth:`select_mcs`
        transiently shifts the student to the effective SINR
        (``gamma_rep + gamma_tilde``) for exactly that reason. A HARQ
        outcome arriving on a non-scheduled slot belongs to the most
        recent scheduled transmission, which was selected under
        ``self._last_offset_applied_db`` -- so we replay the feedback
        half under that same offset, then restore the bare
        ``gamma_tilde``. The try/finally guarantees the student is
        restored even if SALAD raises mid-update, matching the
        exception-safety contract of the scheduled path.
        """
        applied_offset = float(self._last_offset_applied_db)
        if applied_offset != 0.0:
            self._student.sinr = float(self._student.sinr) + applied_offset
        try:
            self._salad._process_harq_feedback(is_nack_list)
        finally:
            if applied_offset != 0.0:
                self._student.sinr = float(self._student.sinr) - applied_offset


# ---------------------------------------------------------------------------
# OLLA-via-SALAD adapter (alternative baseline)
# ---------------------------------------------------------------------------


class SALADOLLAAdapter:
    """OLLA driven by the vendored SALAD ``OLLA`` + ``OLLASINREstimator``.

    Why a second OLLA?
    ------------------
    Sprint 2 already wraps Sionna SYS's OLLA as the primary baseline
    via :class:`OLLALinkAdapter`. We additionally expose an OLLA
    instance built from the SALAD repo's :class:`algos.olla.OLLA`
    + :class:`utils.estimators.OLLASINREstimator` because:

    1. The SALAD paper benchmarks against this OLLA implementation
       specifically. Having both available keeps our results
       directly comparable to SALAD's published baselines.
    2. It gives the Sprint 2 acceptance test a second, independent
       check of the ``Delta_up / Delta_down = (1 - tau) / tau``
       invariant. If both Sionna's and SALAD's OLLA agree on this
       ratio, the test is cross-validated rather than tautological.

    For dataset generation (Phase 3 onwards) the harness uses
    :class:`OLLALinkAdapter`; ``SALADOLLAAdapter`` exists as a
    second-opinion baseline for sanity comparisons.

    Parameters
    ----------
    sigmoid_params
        :class:`SaladSigmoidParams` (same configuration as the
        SALAD adapter; the OLLA sigmoid model is identical to
        SALAD's).
    bler_target
        BLER target ``tau``.
    delta_nack
        SINR-offset increment in dB applied on each NACK. SALAD's
        ``OLLASINREstimator`` derives ``delta_ack`` automatically as
        ``delta_nack * tau / (1 - tau)``. Default ``1.0`` matches
        Sionna's ``delta_up`` so the two OLLAs are step-for-step
        comparable.
    sinr_offset_init
        Initial offset in dB. Default ``0`` matches both Sionna SYS
        and the SALAD repo.
    """

    def __init__(
        self,
        sigmoid_params: SaladSigmoidParams,
        *,
        bler_target: float = 0.1,
        delta_nack: float = 1.0,
        sinr_offset_init: float = 0.0,
    ) -> None:
        from ctl._third_party import import_salad

        salad_algos, salad_utils = import_salad()

        self._estimator = salad_utils.OLLASINREstimator(
            bler_target=float(bler_target),
            delta_nack=float(delta_nack),
            sinr_offset_init=float(sinr_offset_init),
        )
        self._olla = salad_algos.OLLA(
            bler_target=float(bler_target),
            bler_sigmoid_params=sigmoid_params,
            sinr_estimator=self._estimator,
        )

        self._sigmoid_params = sigmoid_params
        self._bler_target = float(bler_target)
        self._fill_mcs_value: int = int(sigmoid_params.mcs_index[0])
        self._last_mcs_row: int = 0
        self._last_mcs_5g_nr: int = self._fill_mcs_value

    # ------------------------------------------------------------------
    # Read-only state surface
    # ------------------------------------------------------------------

    @property
    def bler_target(self) -> float:
        """Long-term BLER target ``tau``."""
        return self._bler_target

    @property
    def delta_nack(self) -> float:
        """Increment applied to the offset on NACK (dB)."""
        return float(self._estimator.delta_nack)

    @property
    def delta_ack(self) -> float:
        """Decrement applied to the offset on ACK (dB).

        Computed by SALAD as ``delta_nack * tau / (1 - tau)`` -- the
        Sampath-Wei-Sehgal 1997 invariant. Read-only.
        """
        return float(self._estimator.delta_ack)

    @property
    def offset_db(self) -> float:
        """Current SINR offset ``Delta_t`` (dB), single-UE."""
        return float(self._estimator.sinr_offset)

    @property
    def last_mcs(self) -> int:
        """Most recently selected MCS, in 5G NR indexing."""
        return self._last_mcs_5g_nr

    # ------------------------------------------------------------------
    # LinkAdapter protocol
    # ------------------------------------------------------------------

    def select_mcs(
        self,
        *,
        num_allocated_re: int | torch.Tensor,
        sinr_eff_db_reported: float | torch.Tensor | None,
        harq_feedback: int | torch.Tensor,
        mcs_table_index: int = 1,
        mcs_category: int = 0,
        rank: int = 1,
    ) -> torch.Tensor:
        """OLLA's MCS choice given the latest report and HARQ.

        ``mcs_table_index`` and ``mcs_category`` are accepted for
        protocol uniformity. SALAD's vendored OLLA pins them at
        construction via ``sigmoid_params``; we ``del`` here so
        static analyzers see them as consumed. ``rank`` is similarly
        accepted for protocol uniformity (Sprint 3); SALAD's
        vendored OLLA does not consume rank as a feature.
        """
        del mcs_table_index, mcs_category, rank

        scheduled = SALADLinkAdapter._scalarize_num_allocated_re(num_allocated_re) > 0
        sinr_db = SALADLinkAdapter._scalarize_sinr_db(sinr_eff_db_reported)
        is_nack_list = self._harq_to_is_nack_list(harq_feedback)

        # Update the SINR estimator with this slot's CQI report and
        # any received HARQ. Unlike SALAD, OLLA explicitly consumes
        # the reported SINR (this is the paper's ``hat{x}_t`` plus
        # the offset ``Delta_t``).
        self._estimator(is_nack=is_nack_list, sinr_report=sinr_db)

        if not scheduled:
            return SALADLinkAdapter._wrap_mcs(self._fill_mcs_value)

        # SALAD's OLLA appends to mcs_unackned per scheduled call.
        mcs_row = int(self._olla(is_nack=is_nack_list))
        self._last_mcs_row = mcs_row
        mcs_5g_nr = int(self._sigmoid_params.mcs_index[mcs_row])
        self._last_mcs_5g_nr = mcs_5g_nr
        return SALADLinkAdapter._wrap_mcs(mcs_5g_nr)

    # ------------------------------------------------------------------
    # Internal HARQ inversion
    # ------------------------------------------------------------------

    @staticmethod
    def _harq_to_is_nack_list(harq_feedback: int | torch.Tensor) -> list[int]:
        """Convert Sionna ``{-1, 0, 1}`` to SALAD's ``is_nack`` list.

        Mirrors :meth:`SALADLinkAdapter._harq_to_is_nack_list` minus
        the cumulative-counter side effect, which is SALAD-only state.
        """
        import torch

        if isinstance(harq_feedback, torch.Tensor):
            harq_iter = [int(v) for v in harq_feedback.flatten().tolist()]
        else:
            harq_iter = [int(harq_feedback)]

        is_nack: list[int] = []
        for h in harq_iter:
            if h == -1:
                continue
            if h == 0:
                is_nack.append(1)
            elif h == 1:
                is_nack.append(0)
            else:
                raise ValueError(
                    f"harq_feedback entry {h} is not -1, 0, or 1. "
                    "SALADOLLAAdapter expects Sionna's HARQ convention."
                )
        return is_nack
