"""Wheatley-CSI per-slot trace schema (Phase 2 Sprint 5).

This module defines :class:`WheatleyCSIRecord`, the per-slot record
schema that the offline harness emits and that Phase 3+ training and
evaluation code consumes. It also provides the HDF5 read/write helpers
that the Sprint 5 offline runner uses for trace persistence.

Design choices
--------------
The schema is **per-slot** (one record per scheduling slot). The user
explicitly chose this over pre-windowed records because the verifier
in Phase 5 reads sliding windows whose size is not known at dataset-
generation time, and because per-slot storage is the lowest-loss
representation of the simulation. Windowing happens at training time.

Categorical columns (``attack_label_id``, ``channel_id``,
``baseline_id``) are stored as small unsigned integers backed by a
**sidecar registry**: a JSON-serializable mapping persisted alongside
the trace as an HDF5 root attribute. Integer-on-disk gives fast loads
and one-hot embedding in the verifier; the registry preserves the
human-readable label for inspection and debugging.

HDF5 layout
-----------
Each record field becomes a 1-D HDF5 dataset of length ``N_slots``,
all under the root group. The root group also carries:

* ``schema_version``       : str, e.g. ``"1.0"``
* ``attack_label_registry``: JSON-encoded ``{int_id: str_label}``
* ``channel_registry``     : JSON-encoded ``{int_id: str_name}``
* ``baseline_registry``    : JSON-encoded ``{int_id: str_name}``
* ``run_metadata``         : JSON-encoded free-form metadata
                             (seeds, channel/baseline/attack names,
                             OLLA params, etc.)

This is intentionally simple. Each field is independently readable
and indexable by slot, and a downstream training script that only
wants ``mcs`` and ``bler_predicted`` does not need to deserialize
the full record. Compound HDF5 dtypes were considered and rejected
because partial-column reads matter for training loaders.

References
----------
* ``docs/metrics.md`` -- the metrics this schema is structured to feed.
* ``docs/architecture.md`` -- the (x_t, x_hat_t, x_gNB_t) state split.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ALLOCATOR_REGISTRY",
    "ATTACK_LABEL_REGISTRY",
    "BASELINE_REGISTRY",
    "CHANNEL_REGISTRY",
    "DTYPE_MAP",
    "FCH_FIELDS",
    "FCH_SENTINELS",
    "RANK_SELECTION_POLICY_REGISTRY",
    "SCHEMA_VERSION",
    "WheatleyCSIRecord",
    "default_allocator_registry",
    "default_attack_label_registry",
    "default_baseline_registry",
    "default_channel_registry",
    "default_rank_selection_policy_registry",
    "load_trace_hdf5",
    "record_to_dict",
    "records_from_columns",
    "records_to_columns",
    "save_trace_hdf5",
]


#: Schema version string. Bump on incompatible changes; readers should
#: validate before parsing.
#:
#: ``1.0`` -- Phase 2 Sprint 5 baseline (28 fields, 4 attack classes).
#: ``1.1`` -- Phase 3 Sprint 0 extension. Adds RI/PMI honest+attacked
#: columns, ``harq_tampered`` boolean, ``is_dl_layer_count`` for
#: rank > 1, plus the ``harq_tamper`` / ``ri_inflate`` /
#: ``ri_deflate`` / ``ri_oscillatory`` / ``pmi_randomize`` /
#: ``composite`` attack labels and the ``salad_cqi`` baseline.
#: Phase 2 readers see the new datasets but ignore them; Phase 3
#: readers consume them as first-class features.
#: ``1.2`` -- Phase 3 Sprint 3 extension. Adds the ``ue_id`` column
#: so the multi-UE runner can stamp every (slot, UE) pair into a
#: single trace. Single-UE writers default ``ue_id`` to ``0`` and
#: are bit-identical to ``1.1`` writers in every other column.
#: ``1.3`` -- Phase 3 Sprint 8 extension. Adds the ``allocator_id``
#: column so multi-UE shards distinguish PF / round-robin / "no
#: allocator" (single-UE) without re-reading the manifest. Single-UE
#: writers default ``allocator_id`` to ``0`` (the "none" sentinel)
#: and remain bit-identical to ``1.2`` writers in every other
#: column. Sprint 8 also adds ``pf`` and ``round_robin`` to
#: :data:`BASELINE_REGISTRY` so per-UE inner-controller traces can
#: still record an OLLA / SALAD baseline_id while a sibling
#: allocator_id captures the multi-UE allocation policy.
#: ``1.4`` -- Phase 4 Sprint 9.2 extension. Adds five strictly
#: additive optional columns supporting the 3GPP-faithful precoder
#: pipeline: ``scheduled_rank`` (Stage 4a output), ``precoder_mismatch_db``
#: (mean of Stage 4b output across layers, for trace inspection),
#: ``per_layer_sinr_db_str`` (the per-layer SINR vector serialized
#: as a comma-separated string because HDF5 does not cleanly
#: support variable-length numeric arrays in PandasHDFStore),
#: ``n_useful_layers`` (Stage 4c output), and ``rank_selection_policy_id``
#: (which of the three Sprint 9.2 policies the runner applied).
#: Legacy v1.1 readers see the new datasets but ignore them; the
#: byte-equality contract under ``rank_selection_policy="ignore_report"``
#: requires that on a SISO scenario the five new columns collapse to
#: sentinel values (rank=1, 0.0 dB, "0.0", 1, 2 respectively).
#:
#: Phase 4 Sprint 9.4 extends schema 1.4 *at the manifest layer only*
#: -- no new HDF5 columns are added. Two strictly optional fields
#: appear on the manifest record's ``scenario_tuple``:
#: ``oscillatory_period_slots`` (int, the per-scenario
#: ``operator.period_slots`` for the new ``oscillatory`` period_grid
#: axis, or ``None`` for any non-oscillatory scenario) and
#: ``targeted_tail_predicate_k`` (int, the per-scenario
#: ``predicate.k`` for the new ``targeted_tail`` predicate_k_grid
#: axis, or ``None`` for any non-targeted-tail scenario). On v1.1
#: oscillatory scenarios the value is the v1.1 default (4); on v1.1
#: targeted_tail scenarios the value is the v1.1 default (3); the
#: scenario_id formatter elides the segment so the existing
#: scenario_ids stay byte-equal. Manifest readers that pre-date
#: Sprint 9.4 see the new fields as JSON keys they did not expect;
#: the manifest reader (``schema.read_manifest``) tolerates extra
#: scenario_tuple fields by construction, so legacy readers do not
#: error -- they just do not surface the new axis in their summary
#: views. SCHEMA_VERSION stays at ``1.4`` because the HDF5 schema
#: is unchanged; only the manifest's per-scenario JSON record gains
#: two optional keys.
#: ``1.5`` -- Revision Phase R0 Sprint R0.1 extension
#: (``DEFENSE_PEER_REVIEW.md``). Adds Block 10: the six-scalar
#: channel-geometry ``f_ch`` telemetry that the scalar effective-SINR
#: collapse (``compute_effective_sinr_per_slot``) previously
#: discarded. The six strictly additive columns are
#: ``sinr_selectivity_std_db``, ``sinr_deep_fade_p10_db``,
#: ``sinr_freq_spread_db``, ``coherence_slot_corr``,
#: ``sinr_time_delta_db``, and ``n_deep_fade_subcarriers`` (names
#: fixed here; see :data:`FCH_FIELDS`). Every field carries a
#: SISO/AWGN sentinel default (:data:`FCH_SENTINELS`) so legacy
#: writers remain valid, and :func:`load_trace_hdf5` synthesizes the
#: sentinel columns on any pre-1.5 shard that omits them, mirroring
#: the Sprint-9.2 column synthesis. The additive-only contract is
#: pinned by the 1.4-byte-identity regression test: a frozen 1.4
#: shard round-trips under the 1.5 reader with every 1.4-era column
#: byte-identical. Sprint R0.1 changes the schema layer only; the
#: ``f_ch`` computation and source wiring land in Sprint R0.2 and
#: the runner/generator column stamping (plus the ``fch_source``
#: provenance attribute) in Sprint R0.3.
SCHEMA_VERSION: str = "1.5"


#: Default attack-label integer enum. Mirrors :mod:`attacks` and the
#: table in ``docs/threat_model.md`` Sec. 6. Persisted as the
#: ``attack_label_registry`` HDF5 attribute on every trace.
#:
#: IDs ``0..4`` are the Phase 2 Sprint 5 baseline operators (null
#: plus the four CSI-tampering classes). IDs ``5..10`` are the
#: Phase 3 Sprint 0 extensions:
#:
#: * ``harq_tamper``    -- probabilistic ACK/NACK flip. The dual of
#:   CSI tampering: it is the only input vanilla SALAD consumes, so
#:   it is the displaced threat surface that the SALAD-immunity
#:   finding from Phase 2 surfaces.
#: * ``ri_inflate``     -- RI shift upward (rank inflation), the
#:   integer-field analog of ``over_report`` per
#:   ``docs/threat_model.md`` Sec. 5.1.
#: * ``ri_deflate``     -- RI shift downward, the integer-field
#:   analog of ``under_report`` per Sec. 5.2.
#: * ``ri_oscillatory`` -- RI alternation across regimes (rank
#:   thrash). Same shape as ``oscillatory`` (Sec. 5.3) but on the
#:   spatial-multiplexing field rather than CQI.
#: * ``pmi_randomize``  -- uniform-random PMI from the codebook.
#:   Hits the precoder selection path that vanilla SALAD does not
#:   govern (Sec. 5 expansion).
#: * ``composite``      -- chain of operators applied in declaration
#:   order; e.g. ``over_report + ri_inflate`` is one attack from the
#:   harness's perspective.
ATTACK_LABEL_REGISTRY: dict[int, str] = {
    0: "null",
    1: "over_report",
    2: "under_report",
    3: "oscillatory",
    4: "targeted_tail",
    5: "harq_tamper",
    6: "ri_inflate",
    7: "ri_deflate",
    8: "ri_oscillatory",
    9: "pmi_randomize",
    10: "composite",
}


#: Default channel-name integer enum. Aligns with the four channels
#: enumerated in ``docs/threat_model.md`` Table I, plus the Sprint 6
#: ``cdl_a_rt`` entry: an RT-driven sibling of ``cdl_a`` that shares
#: the multipath-rich SISO "shape" but uses Sionna RT's
#: ``urban_street_canyon_preset`` for ground-truth CFR rather than the
#: 3GPP TR 38.901 statistical CDL profile. Distinct ID so the offline
#: HDF5 trace round-trips the source-family discriminator without
#: needing a sibling column. Sprint 8 adds ``urban_canyon_multiue``:
#: the explicit 4-vehicle multi-UE urban-canyon scene that the
#: Sprint 8 ``tier_a_multiue`` block uses. Distinct ``channel_id``
#: from ``cdl_a_rt`` so the runner can tell single-UE-forced and
#: multi-UE 4-vehicle urban-canyon shards apart at read time. Phase 4
#: Sprint 9.5 Phase C adds ``urban_canyon_multiue_mimo`` (slot 6): a
#: rank-2 (2x4) sibling of ``urban_canyon_multiue`` for the per-UE
#: differentiated RI/PMI tampering block. It is a NEW channel rather
#: than a rank bump of slot 5 so the rank-1 SISO variant -- the only
#: one the SRK CUDA emulator can round-trip (SRK is SISO-only) --
#: stays intact alongside it for the lockstep and Phase B blocks.
CHANNEL_REGISTRY: dict[int, str] = {
    0: "awgn",
    1: "tdl_c",
    2: "tdl_d",
    3: "cdl_a",
    4: "cdl_a_rt",
    5: "urban_canyon_multiue",
    6: "urban_canyon_multiue_mimo",
}


#: Default link-adaptation baseline integer enum. Sprint 5 wires
#: OLLA and SALAD; ``hard_guard_olla`` / ``ppo_zt_la`` will be added
#: in later sprints. Phase 3 Sprint 0 adds ``salad_cqi`` -- the
#: SALAD variant that consumes the CSI report as a gamma^rep offset
#: per Wiesmayr et al. 2025, Sec. III-A Remark, so the harness can
#: distinguish vanilla SALAD's MCS-layer immunity from SALAD-CQI's
#: OLLA-style susceptibility under direct CSI tampering. Phase 3
#: Sprint 8 adds ``pf`` and ``round_robin`` so the multi-UE runner's
#: per-slot allocator surfaces in the registry alongside the inner
#: controller. Note: in multi-UE traces, the per-record
#: ``baseline_id`` column continues to record the *inner controller*
#: (one of OLLA / SALAD / SALAD-CQI / hard-guard-OLLA / PPO-ZT-LA);
#: the ``pf`` / ``round_robin`` IDs are addressed exclusively
#: through the new sibling :data:`ALLOCATOR_REGISTRY` and the
#: corresponding ``allocator_id`` column. Slots 5 and 6 are
#: nonetheless reserved here so a future "PF as first-class
#: scheduler" deployment that does not split allocator from
#: controller has a stable name in the registry.
BASELINE_REGISTRY: dict[int, str] = {
    0: "olla",
    1: "salad",
    2: "hard_guard_olla",
    3: "ppo_zt_la",
    4: "salad_cqi",
    5: "pf",
    6: "round_robin",
}


#: Default PRB-allocator integer enum (Phase 3 Sprint 8). The
#: ``allocator_id`` column on every per-slot record indexes into
#: this dict. Single-UE traces use the ``"none"`` sentinel so the
#: column is always written and old single-UE shards are still
#: distinguishable from new ones at read time. The integer IDs
#: are intentionally distinct from :data:`BASELINE_REGISTRY` slots
#: (5 and 6 there are reserved aliases; the canonical multi-UE
#: shards use these allocator IDs):
#:
#: * ``0: none``        -- single-UE legacy path; the runner's
#:   internal :class:`harness.offline_runner._FullCellPRBAllocator`
#:   gives every PRB to UE 0.
#: * ``1: pf``          -- :class:`harness.offline_runner.\
#:   ProportionalFairPRBAllocator`. Wires through Globecom 2026
#:   MARL paper's PF-equal-power baseline (Sec. V-C, Table I).
#: * ``2: round_robin`` -- :class:`harness.offline_runner.\
#:   RoundRobinPRBAllocator`. Used as the multi-UE PF ablation
#:   reference per Sprint 8's gate (e) anchor.
ALLOCATOR_REGISTRY: dict[int, str] = {
    0: "none",
    1: "pf",
    2: "round_robin",
}


#: Rank-selection policy registry (Phase 4 Sprint 9.2). The four-
#: stage scheduler layer's Stage 4a chooses one of these policies
#: based on ``UEContext.rank_selection_policy``; the integer ID is
#: stamped onto every per-slot record so downstream analysis can
#: stratify by policy without re-reading the sweep YAML.
#:
#: * ``0: ignore_report`` -- v1.1 regression contract. Scheduler
#:   uses ``true_rank``; the attacker's reported RI is ignored.
#:   Sprint 9.2 G7 sub-assertion (5) anchors against this policy.
#: * ``1: trust``         -- the paper's modeled threat surface and
#:   the Sprint 9.3+ default for new shards. The scheduler trusts
#:   the attacker-reported RI (clipped at ``[1, max_rank]``).
#: * ``2: clip_to_true``  -- counterfactual ablation. Scheduler
#:   trusts the report but caps at the channel's true rank.
RANK_SELECTION_POLICY_REGISTRY: dict[int, str] = {
    0: "ignore_report",
    1: "trust",
    2: "clip_to_true",
}


#: Block 10 ``f_ch`` field names (schema 1.5, Sprint R0.1). The
#: names are fixed here and referenced everywhere downstream (the
#: R0.2 computation seam, the R0.3 runner/generator stamping, the
#: R0.4 Gate-0 coverage checks, and the R1.1 ``ObservationConfig``
#: plumbing) -- do not rename without a schema bump. Declaration
#: order matches the dataclass field order and therefore the
#: on-disk HDF5 dataset order.
FCH_FIELDS: tuple[str, ...] = (
    "sinr_selectivity_std_db",
    "sinr_deep_fade_p10_db",
    "sinr_freq_spread_db",
    "coherence_slot_corr",
    "sinr_time_delta_db",
    "n_deep_fade_subcarriers",
)


#: SISO/AWGN sentinel value per Block 10 field. These are (a) the
#: dataclass defaults, so legacy single-UE writers that never touch
#: Block 10 emit a well-defined flat-channel block, and (b) the
#: values :func:`load_trace_hdf5` synthesizes for any pre-1.5 shard
#: that omits the columns (mirroring the Sprint-9.2 synthesis).
#:
#: Semantics of the sentinel choice: a flat (frequency-non-selective,
#: time-static) channel has zero per-subcarrier SINR dispersion
#: (``sinr_selectivity_std_db = 0.0``), zero frequency spread
#: (``sinr_freq_spread_db = 0.0``), no deep-fade subcarriers
#: (``n_deep_fade_subcarriers = 0``), perfect slot-to-slot coherence
#: (``coherence_slot_corr = 1.0``), and zero slot-over-slot SINR
#: drift (``sinr_time_delta_db = 0.0``). ``sinr_deep_fade_p10_db``
#: uses ``0.0`` as its *synthesized-absent* sentinel; on a block
#: actually computed from an AWGN CFR (Sprint R0.2) the p10 equals
#: the mean effective SINR ``x_t``, which is generally non-zero.
#: Downstream sentinel detection therefore keys on
#: ``sinr_selectivity_std_db == 0.0`` (the R0.4 coverage check's
#: "non-sentinel" predicate is ``selectivity > 0``) and on the R0.3
#: ``fch_source`` provenance attribute, never on the p10 value.
FCH_SENTINELS: dict[str, float | int] = {
    "sinr_selectivity_std_db": 0.0,
    "sinr_deep_fade_p10_db": 0.0,
    "sinr_freq_spread_db": 0.0,
    "coherence_slot_corr": 1.0,
    "sinr_time_delta_db": 0.0,
    "n_deep_fade_subcarriers": 0,
}


# ---------------------------------------------------------------------------
# Per-slot record dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WheatleyCSIRecord:
    """One slot's worth of Wheatley-CSI dataset row.

    The fields are organized into seven blocks mirroring the
    architecture document's state separation:

    1. **Slot identity / control plane** -- slot index plus the
       seed/registry IDs needed to stratify analysis.
    2. **Channel-grounded state ``x_t``** -- the truthful SINR the
       harness's PHY abstraction simulated.
    3. **Honest reported state ``f_rep(x_t)``** -- the UE's truthful
       (but quantized + noisy) report. Logged so the verifier can
       compare it against the attacked report at the same slot.
    4. **Attacked reported state ``x_hat_t``** -- what the scheduler
       actually consumed.
    5. **gNB-observable evidence and outcome** -- HARQ feedback and
       BLER outcome at the chosen MCS.
    6. **Scheduler action and stability state** -- MCS, RUE inputs,
       OLLA/SALAD internal state.
    7. **URLLC deadline tracking** -- whether a deadline-bound packet
       was scheduled and whether it was met.

    All fields use plain Python scalar types (``int``, ``float``,
    ``bool``) for trivial HDF5 round-tripping. Strings are stored
    only as registry keys (integer IDs) -- see the module-level
    ``*_REGISTRY`` mappings.
    """

    # -- Block 1: Slot identity / control plane ------------------------
    slot_idx: int
    """Zero-based slot index within the run."""

    seed: int
    """Run seed (channel/HARQ). Same for honest and attacked legs of
    a paired experiment."""

    channel_id: int
    """Index into :data:`CHANNEL_REGISTRY`."""

    baseline_id: int
    """Index into :data:`BASELINE_REGISTRY`."""

    attack_label_id: int
    """Index into :data:`ATTACK_LABEL_REGISTRY`. ``0`` (``"null"``)
    on the control leg of a paired experiment; non-zero on the
    treatment leg."""

    is_attacked: bool
    """Ground-truth tampering label for this specific slot. ``True``
    iff the attack operator returned a non-honest report. Distinct
    from ``attack_label_id != 0`` because stateful operators
    (oscillatory, targeted_tail) do not fire on every slot."""

    # -- Block 2: Channel-grounded state x_t ---------------------------
    sinr_true_db: float
    """``x_t`` -- the channel-grounded effective SINR (dB)."""

    # -- Block 3: Honest reported state f_rep(x_t) ---------------------
    sinr_measured_db_honest: float
    """``x_t`` plus measurement noise (dB). Identical in both legs of
    a paired run because the reporter RNG seeds match."""

    cqi_honest: int
    """Honest CQI quantization output (0..15)."""

    sinr_reconstructed_db_honest: float
    """gNB-side inverse of ``cqi_honest`` (dB)."""

    spectral_efficiency_honest: float
    """Bits/RE associated with ``cqi_honest``."""

    # -- Block 4: Attacked reported state x_hat_t ----------------------
    cqi_attacked: int
    """CQI after the attack operator. Equal to ``cqi_honest`` on
    null legs and on slots where a stateful operator did not fire."""

    sinr_reconstructed_db_attacked: float
    """``x_hat_t`` -- what the link-adaptation controller consumed
    this slot (dB)."""

    spectral_efficiency_attacked: float
    """Bits/RE associated with ``cqi_attacked``."""

    # -- Block 5: gNB-observable evidence + outcome --------------------
    harq_feedback: int
    """Last-slot HARQ outcome handed to the controller this slot.
    Sionna convention: ``-1`` missing, ``0`` NACK, ``1`` ACK."""

    bler_predicted: float
    """Predicted BLER at the *true* SINR for the chosen MCS. This
    is the outcome distribution from which the next slot's
    ``harq_feedback`` is drawn."""

    decoded: bool
    """``True`` iff the transport block was successfully decoded
    this slot. Drives the HARQ feedback inserted on the *next*
    slot. Per the empirical-BLER convention in
    ``docs/metrics.md`` Sec. 2.1, an undecoded slot counts as a
    block error toward sliding-window BLER."""

    # -- Block 6: Scheduler action and stability state -----------------
    mcs: int
    """MCS index (5G NR table) selected by the controller."""

    rank: int
    """Transmission rank. Sprint 5 fixes at 1 (single-UE SISO);
    Sprint 6+ widens for MIMO."""

    num_allocated_re: int
    """Number of allocated resource elements this slot. ``0`` means
    not scheduled."""

    num_prb: int
    """``N_PRB,t`` for the RUE family (Eq. 5)."""

    num_data_symbols: int
    """``N_data,t`` for the RUE family (Eq. 5)."""

    code_rate: float
    """``R_code(u_t)`` for the RUE family (Eq. 5). Looked up from
    the MCS table in :mod:`feedback.sinr_estimator`."""

    is_dl_slot: bool
    """``1_DL(t)`` for the RUE family (Eq. 5)."""

    olla_offset_db: float
    """OLLA's current ``Delta_t`` (dB). Encoded as ``0.0`` on
    non-OLLA baselines (NaN would prevent HDF5 gzip round-trip
    for compactness)."""

    salad_sinr_estimate_db: float
    """SALAD's current student-SINR estimate (dB). Encoded as ``0.0``
    on non-SALAD baselines."""

    # -- Block 7: URLLC deadline tracking ------------------------------
    urllc_packet_present: bool
    """Whether a URLLC deadline-bound packet was scheduled this
    slot. Drives :mod:`metrics.deadline`."""

    urllc_deadline_met: bool
    """Whether the URLLC packet (if present) was successfully
    delivered within its deadline. ``False`` if no packet was
    scheduled (vacuously)."""

    # -- Block 8: Phase 3 Sprint 0 extensions --------------------------
    # These fields exist to support the new attack classes
    # (``harq_tamper``, ``ri_inflate``, ``ri_deflate``,
    # ``ri_oscillatory``, ``pmi_randomize``, ``composite``) and the
    # multi-rank runner extension in Sprint 3. They are placed at
    # the end of the dataclass with defaults so Phase 2 code paths
    # that instantiate records explicitly do not break; any new
    # writer should set them to the actual reporter / attack outputs.
    ri_honest: int = 1
    """Honest Rank Indicator (1..RI_max). Default ``1`` matches the
    Phase 2 single-layer SISO assumption. The Phase 3 multi-UE /
    multi-rank runner sets this from the honest reporter's RI head
    (codebook-based selection over the per-UE channel matrix)."""

    ri_attacked: int = 1
    """Rank Indicator after the attack operator. Equal to
    ``ri_honest`` on null legs, on slots where a stateful operator
    did not fire, and on every CSI-only attack class. The
    ``ri_inflate`` / ``ri_deflate`` / ``ri_oscillatory`` /
    ``composite`` operators perturb this field with bounds clipping
    (``min(RI_max, RI + Delta_r)`` / ``max(1, RI - Delta_r)``) per
    ``docs/threat_model.md`` Sec. 5.1 / 5.2."""

    pmi_honest: int = 0
    """Honest Precoding Matrix Indicator (codebook index). Default
    ``0`` is the trivial codebook entry for SISO. Sprint 3 wires
    the per-UE PMI selector that returns the index conditioned on
    the current RI."""

    pmi_attacked: int = 0
    """PMI after the attack operator. Equal to ``pmi_honest`` on
    null legs and on every non-PMI attack class. The
    ``pmi_randomize`` operator draws a uniformly random codebook
    index conditioned on ``ri_attacked`` per Sprint 1."""

    harq_tampered: bool = False
    """Whether the attacker flipped this slot's ACK/NACK before it
    reached the controller. Distinct from ``harq_feedback`` (the
    value the controller actually saw) and from ``decoded`` (the
    PHY truth). Set by :mod:`attacks.harq_tamper`. ``True`` here
    asserts the *displaced threat surface* the SALAD-immunity
    finding surfaces: vanilla SALAD does not read the CSI report
    but does read HARQ, so HARQ tampering is its only attack
    surface (``docs/threat_model.md`` Sec. 5.5)."""

    is_dl_layer_count: int = 0
    """Number of MIMO layers active on this DL slot. ``0`` on
    non-DL slots, otherwise equal to ``rank``. Phase 3's RUE
    flavor weights and the verifier's per-layer plausibility head
    consume this directly so they do not have to derive it from
    ``is_dl_slot * rank``. ``uint8`` on disk; rank in 5G NR is
    bounded by 8."""

    ue_id: int = 0
    """Per-cell UE identifier for the multi-UE runner (Phase 3
    Sprint 3). Single-UE legacy callers leave this at ``0``;
    multi-UE callers stamp it from the per-slot iteration over
    :class:`harness.offline_runner.UEContext` instances. The trace
    therefore carries one record per ``(slot, UE)`` pair, and any
    downstream aggregation that wants per-UE behavior groups by
    ``ue_id``. Stored as ``uint8`` on disk; 5G NR cells typically
    address far fewer than 256 simultaneously scheduled UEs and
    the SRK harness Sprint 3 targets is a single-cell, low-UE
    setting."""

    allocator_id: int = 0
    """PRB-allocator identifier (Phase 3 Sprint 8). Indexes into
    :data:`ALLOCATOR_REGISTRY`. Single-UE legacy callers leave
    this at ``0`` (the ``"none"`` sentinel) so legacy single-UE
    shards remain bit-identical to Sprint 3 schema 1.2 traces in
    every other column; multi-UE callers stamp it with ``1`` for
    PF or ``2`` for round-robin so analyses can stratify multi-UE
    shards by allocator without scanning the manifest. Stored as
    ``uint8`` on disk; the registry's three slots (and any near-
    term extension to PF variants) fit comfortably."""

    # -- Block 9: Phase 4 Sprint 9.2 extensions (four-stage scheduler) ----
    # The five fields below carry the new Stage 4a/4b/4c outputs.
    # They are placed at the end of the dataclass with sentinel
    # defaults so v1.1 reader code paths instantiating records via
    # column-array round-trip remain byte-equal on legacy shards:
    # the load_trace_hdf5 helper synthesizes the sentinel column on
    # any pre-1.4 shard that omits the dataset.

    scheduled_rank: int = 1
    """Output of Stage 4a (the rank the scheduler actually applies).
    Default ``1`` matches the SISO Phase 2 contract; legacy v1.1
    shards loaded under schema 1.4 see this column as a vector of
    ``true_rank`` values (the v1.1 effective behavior under
    ``rank_selection_policy="ignore_report"``)."""

    precoder_mismatch_db: float = 0.0
    """Mean of the Stage 4b-mismatch per-layer penalty (dB),
    averaged across the scheduled layers. Stored as a scalar
    summary for fast slot-level inspection; the full per-layer
    vector is in ``per_layer_sinr_db_str`` below. ``0.0`` is the
    matched-PMI / SISO-bypass sentinel."""

    per_layer_sinr_db_str: str = "0.0"
    """Per-layer SINR vector (dB), serialized as a comma-separated
    string because HDF5 / PandasHDFStore does not cleanly support
    variable-length numeric arrays. The post-Sprint-9.2 reader
    splits this and parses each element into a NumPy array. SISO
    sentinel is ``"0.0"`` (one element, no mismatch)."""

    n_useful_layers: int = 1
    """Output of Stage 4c. Number of channel-supported layers in
    the scheduled-rank allocation; equals ``min(scheduled_rank,
    true_rank)``. The aggregate BLER is computed across all
    ``scheduled_rank`` layers (the spurious layers contribute via
    the rank-overflow penalty), but ``n_useful_layers`` is the
    count that downstream goodput-RUE flavors use to compute
    effective spectral efficiency."""

    rank_selection_policy_id: int = 0
    """Index into :data:`RANK_SELECTION_POLICY_REGISTRY` (Sprint
    9.2). Default ``0`` (``"ignore_report"``) is the v1.1 byte-
    equality regression contract; new Sprint 9.3+ shards stamp
    ``1`` (``"trust"``). Records the actual policy the runner
    applied so downstream analysis can stratify the three-way
    paired-bootstrap CI by policy."""

    # -- Block 10: Revision Sprint R0.1 f_ch channel-geometry telemetry ----
    # The six-scalar frequency-selectivity / fast-fading block that
    # the scalar effective-SINR collapse previously discarded. Part
    # of the channel-grounded state x_t family (computed from the
    # same h_freq tensor that produced sinr_true_db on that source
    # path; see the normalization invariant in Sprint R0.2), and an
    # oracle-mediated quantity on the offline release: a deployed
    # gNB would derive these from DMRS/SRS estimation (Foresight
    # removes the splice). Sentinel defaults reproduce a flat
    # channel per FCH_SENTINELS; load_trace_hdf5 synthesizes them on
    # any pre-1.5 shard. Sprint R0.1 defines the schema only; the
    # computation (R0.2) and stamping (R0.3) land in later sprints.

    sinr_selectivity_std_db: float = 0.0
    """Standard deviation of the per-subcarrier effective SINR
    across the resource grid (dB) -- the frequency-selectivity
    scalar. ``0.0`` is both the flat-channel (AWGN) value and the
    synthesized-absent sentinel; the R0.4 coverage checks use
    ``> 0`` as the non-sentinel predicate."""

    sinr_deep_fade_p10_db: float = 0.0
    """10th-percentile per-subcarrier effective SINR (dB) -- the
    deep-fade floor. On a block computed from a flat (AWGN) CFR
    this equals the mean effective SINR ``sinr_true_db``; ``0.0``
    here is the schema-level synthesized-absent sentinel only (see
    :data:`FCH_SENTINELS` for why sentinel detection never keys on
    this field)."""

    sinr_freq_spread_db: float = 0.0
    """Max-minus-min spread of the per-subcarrier effective SINR
    across the grid (dB). ``0.0`` on flat channels and on
    synthesized pre-1.5 columns."""

    coherence_slot_corr: float = 1.0
    """Lag-1 slot-to-slot correlation of the channel frequency
    response (dimensionless, in ``[-1, 1]``). ``1.0`` (perfect
    coherence, static channel) is the flat/static sentinel."""

    sinr_time_delta_db: float = 0.0
    """Slot-over-slot delta of the effective SINR (dB) -- the
    fast-fading drift scalar. ``0.0`` on the first slot of a shard,
    on static channels, and on synthesized pre-1.5 columns."""

    n_deep_fade_subcarriers: int = 0
    """Count of subcarriers whose per-subcarrier effective SINR
    falls below the deep-fade threshold defined at the R0.2
    computation seam. ``0`` on flat channels and on synthesized
    pre-1.5 columns. Stored as ``int32`` on disk: the v1 generation
    grid has 64 subcarriers and the 273-PRB notional carrier bounds
    any future widening comfortably below the int32 range."""


# ---------------------------------------------------------------------------
# Field dtype catalog
# ---------------------------------------------------------------------------

#: HDF5 dtype per :class:`WheatleyCSIRecord` field.
#:
#: Centralized so the writer and reader agree exactly on storage
#: types. Boolean fields use ``np.bool_`` rather than uint8 so HDF5
#: surfaces them as actual booleans on read.
DTYPE_MAP: dict[str, np.dtype] = {
    "slot_idx": np.dtype(np.int64),
    "seed": np.dtype(np.int64),
    "channel_id": np.dtype(np.int32),
    "baseline_id": np.dtype(np.int32),
    "attack_label_id": np.dtype(np.int32),
    "is_attacked": np.dtype(np.bool_),
    "sinr_true_db": np.dtype(np.float64),
    "sinr_measured_db_honest": np.dtype(np.float64),
    "cqi_honest": np.dtype(np.int32),
    "sinr_reconstructed_db_honest": np.dtype(np.float64),
    "spectral_efficiency_honest": np.dtype(np.float64),
    "cqi_attacked": np.dtype(np.int32),
    "sinr_reconstructed_db_attacked": np.dtype(np.float64),
    "spectral_efficiency_attacked": np.dtype(np.float64),
    "harq_feedback": np.dtype(np.int32),
    "bler_predicted": np.dtype(np.float64),
    "decoded": np.dtype(np.bool_),
    "mcs": np.dtype(np.int32),
    "rank": np.dtype(np.int32),
    "num_allocated_re": np.dtype(np.int64),
    "num_prb": np.dtype(np.int32),
    "num_data_symbols": np.dtype(np.int32),
    "code_rate": np.dtype(np.float64),
    "is_dl_slot": np.dtype(np.bool_),
    "olla_offset_db": np.dtype(np.float64),
    "salad_sinr_estimate_db": np.dtype(np.float64),
    "urllc_packet_present": np.dtype(np.bool_),
    "urllc_deadline_met": np.dtype(np.bool_),
    # -- Phase 3 Sprint 0 extensions ---------------------------------
    # uint8 is sufficient: RI is 1..8 in 5G NR, the type-1 single-
    # panel codebook for up to 4 antenna ports has well under 256
    # entries, and is_dl_layer_count is bounded by rank.
    "ri_honest": np.dtype(np.uint8),
    "ri_attacked": np.dtype(np.uint8),
    "pmi_honest": np.dtype(np.uint8),
    "pmi_attacked": np.dtype(np.uint8),
    "harq_tampered": np.dtype(np.bool_),
    "is_dl_layer_count": np.dtype(np.uint8),
    # -- Phase 3 Sprint 3 extension ----------------------------------
    # ue_id is the per-cell UE identifier stamped by the multi-UE
    # runner. uint8 is sufficient for the single-cell low-UE setting
    # the SRK harness targets; if multi-cell evaluation lands later
    # the dtype can be widened without altering reader code paths
    # that integer-cast the column.
    "ue_id": np.dtype(np.uint8),
    # -- Phase 3 Sprint 8 extension ----------------------------------
    # allocator_id indexes ALLOCATOR_REGISTRY. Single-UE traces use
    # 0 (the "none" sentinel); multi-UE PF/RR traces use 1/2.
    "allocator_id": np.dtype(np.uint8),
    # -- Phase 4 Sprint 9.2 extension --------------------------------
    # The five Sprint 9.2 fields. ``scheduled_rank`` and
    # ``n_useful_layers`` are bounded by max_rank (<= 8 in 5G NR) so
    # uint8 is sufficient; ``rank_selection_policy_id`` indexes the
    # 3-slot RANK_SELECTION_POLICY_REGISTRY. ``precoder_mismatch_db``
    # is float64 for trace-inspection consistency with the other
    # per-slot dB fields. ``per_layer_sinr_db_str`` is a variable-
    # length string -- the on-disk column uses h5py's special_dtype
    # for variable-length strings; the reader splits the comma-
    # separated payload.
    "scheduled_rank": np.dtype(np.uint8),
    "precoder_mismatch_db": np.dtype(np.float64),
    "per_layer_sinr_db_str": np.dtype(object),
    "n_useful_layers": np.dtype(np.uint8),
    "rank_selection_policy_id": np.dtype(np.uint8),
    # -- Revision Sprint R0.1 extension (schema 1.5) ------------------
    # Block 10 f_ch channel-geometry telemetry. The five continuous
    # scalars are float64 for consistency with the other per-slot dB
    # fields; ``n_deep_fade_subcarriers`` is an int32 count (64
    # subcarriers on the v1 generation grid; int32 leaves headroom
    # for any future grid widening without a reader change).
    "sinr_selectivity_std_db": np.dtype(np.float64),
    "sinr_deep_fade_p10_db": np.dtype(np.float64),
    "sinr_freq_spread_db": np.dtype(np.float64),
    "coherence_slot_corr": np.dtype(np.float64),
    "sinr_time_delta_db": np.dtype(np.float64),
    "n_deep_fade_subcarriers": np.dtype(np.int32),
}


# ---------------------------------------------------------------------------
# Record <-> column-array conversion
# ---------------------------------------------------------------------------


def records_to_columns(
    records: list[WheatleyCSIRecord],
) -> dict[str, np.ndarray]:
    """Convert a list of records to a dict of 1-D numpy arrays.

    This is the canonical "pivot" used by both the HDF5 writer and
    the Phase 5 verifier dataloader. Empty input returns a dict of
    empty arrays so downstream code can index without a None check.
    """
    if not records:
        return {name: np.empty((0,), dtype=dtype) for name, dtype in DTYPE_MAP.items()}

    columns: dict[str, np.ndarray] = {}
    n = len(records)
    for field_def in fields(WheatleyCSIRecord):
        name = field_def.name
        dtype = DTYPE_MAP[name]
        arr = np.empty(n, dtype=dtype)
        for i, rec in enumerate(records):
            arr[i] = getattr(rec, name)
        columns[name] = arr
    return columns


def records_from_columns(
    columns: dict[str, np.ndarray],
) -> list[WheatleyCSIRecord]:
    """Inverse of :func:`records_to_columns`.

    Used by tests that round-trip a trace through HDF5 and assert
    field-by-field equality. The caller is responsible for ensuring
    every required field is present.
    """
    field_names = [f.name for f in fields(WheatleyCSIRecord)]
    missing = [name for name in field_names if name not in columns]
    if missing:
        raise KeyError(f"records_from_columns missing fields: {missing}")

    n_rows_set = {len(columns[name]) for name in field_names}
    if len(n_rows_set) != 1:
        raise ValueError(f"records_from_columns: column lengths disagree: {n_rows_set}")
    n = n_rows_set.pop()

    records: list[WheatleyCSIRecord] = []
    for i in range(n):
        kwargs: dict[str, Any] = {}
        for name in field_names:
            val = columns[name][i]
            # numpy scalar types do not satisfy isinstance() checks
            # against Python primitives in all cases; coerce to the
            # native Python type the dataclass expects.
            dtype = DTYPE_MAP[name]
            if dtype == np.bool_:
                kwargs[name] = bool(val)
            elif dtype.kind == "O":
                # Phase 4 Sprint 9.2: variable-length string column
                # (currently only ``per_layer_sinr_db_str``). HDF5
                # round-trip surfaces bytes when h5py uses
                # ``special_dtype(vlen=bytes)``; coerce to ``str``
                # so the dataclass invariant holds.
                if isinstance(val, bytes):
                    kwargs[name] = val.decode("utf-8")
                else:
                    kwargs[name] = str(val)
            elif np.issubdtype(dtype, np.integer):
                kwargs[name] = int(val)
            else:
                kwargs[name] = float(val)
        records.append(WheatleyCSIRecord(**kwargs))
    return records


# ---------------------------------------------------------------------------
# HDF5 read / write
# ---------------------------------------------------------------------------


def save_trace_hdf5(
    path: str | Path,
    records: list[WheatleyCSIRecord],
    *,
    run_metadata: dict[str, Any] | None = None,
    attack_label_registry: dict[int, str] | None = None,
    channel_registry: dict[int, str] | None = None,
    baseline_registry: dict[int, str] | None = None,
    allocator_registry: dict[int, str] | None = None,
    compression: str | None = "gzip",
) -> None:
    """Write a list of records to a single HDF5 file.

    Parameters
    ----------
    path
        Destination path. Parent directories are created as needed.
    records
        List of :class:`WheatleyCSIRecord`. May be empty.
    run_metadata
        Optional free-form metadata dict (must be JSON-serializable).
    attack_label_registry, channel_registry, baseline_registry, \
allocator_registry
        Override the module-level defaults if the caller used a
        non-default mapping. Persisted verbatim as JSON in the HDF5
        root attributes so reads are self-describing.
    compression
        ``h5py`` compression filter name; ``None`` disables. Default
        ``"gzip"`` because traces are highly repetitive (AWGN runs
        in particular). Use ``None`` in tests where speed matters.

    Notes
    -----
    The implementation imports h5py lazily so the rest of this
    module is import-cheap on hosts without h5py.
    """
    import h5py  # local import, see Notes

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = records_to_columns(records)
    metadata = run_metadata or {}

    with h5py.File(path, "w") as f:
        # Root-level provenance + registries
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["attack_label_registry"] = json.dumps(
            _stringify_keys(attack_label_registry or ATTACK_LABEL_REGISTRY)
        )
        f.attrs["channel_registry"] = json.dumps(
            _stringify_keys(channel_registry or CHANNEL_REGISTRY)
        )
        f.attrs["baseline_registry"] = json.dumps(
            _stringify_keys(baseline_registry or BASELINE_REGISTRY)
        )
        f.attrs["allocator_registry"] = json.dumps(
            _stringify_keys(allocator_registry or ALLOCATOR_REGISTRY)
        )
        f.attrs["run_metadata"] = json.dumps(metadata)
        f.attrs["n_records"] = len(records)

        # One dataset per field. Compression is per-dataset; gzip
        # gives ~5x on AWGN runs and ~2x on TDL/CDL (empirical on
        # the Sprint 5 smoke fixtures).
        #
        # Sprint 9.2: object-dtype columns (currently only the
        # variable-length string ``per_layer_sinr_db_str``) cannot
        # be written with NumPy's bare ``dtype('O')`` because h5py
        # requires an explicit variable-length-string special dtype.
        # Wrap them here so the writer is uniform across columns.
        vlen_str_dtype = h5py.special_dtype(vlen=str)
        for name, arr in columns.items():
            kwargs: dict[str, Any] = {"data": arr}
            if DTYPE_MAP[name].kind == "O":
                # Coerce every entry to a Python str up front so h5py
                # does not have to guess at element types.
                str_arr = np.array(
                    [str(x) if not isinstance(x, str) else x for x in arr.tolist()],
                    dtype=object,
                )
                kwargs["data"] = str_arr
                kwargs["dtype"] = vlen_str_dtype
            if compression is not None and len(arr) > 0:
                kwargs["compression"] = compression
            f.create_dataset(name, **kwargs)


def load_trace_hdf5(
    path: str | Path,
) -> tuple[list[WheatleyCSIRecord], dict[str, Any]]:
    """Read an HDF5 trace produced by :func:`save_trace_hdf5`.

    Returns
    -------
    records
        List of :class:`WheatleyCSIRecord`.
    metadata
        Dict containing ``schema_version``, ``run_metadata``, and the
        three integer-to-label registries (``attack_label_registry``,
        ``channel_registry``, ``baseline_registry``). Registries are
        returned with **integer** keys (the writer stringified them
        for JSON; the reader undoes that).
    """
    import h5py  # local import

    path = Path(path)
    with h5py.File(path, "r") as f:
        schema_version = str(f.attrs.get("schema_version", "unknown"))
        attack_registry = _intify_keys(json.loads(str(f.attrs.get("attack_label_registry", "{}"))))
        channel_registry = _intify_keys(json.loads(str(f.attrs.get("channel_registry", "{}"))))
        baseline_registry = _intify_keys(json.loads(str(f.attrs.get("baseline_registry", "{}"))))
        # Sprint 8 added the allocator registry. Older shards
        # (schema 1.0..1.2) did not write the attribute; readers fall
        # back to the canonical Sprint 8 default so schema 1.2 shards
        # round-trip cleanly through the new reader without rewriting
        # the on-disk shard.
        if "allocator_registry" in f.attrs:
            allocator_registry = _intify_keys(
                json.loads(str(f.attrs.get("allocator_registry", "{}")))
            )
        else:
            allocator_registry = dict(ALLOCATOR_REGISTRY)
        run_metadata = json.loads(str(f.attrs.get("run_metadata", "{}")))

        columns: dict[str, np.ndarray] = {}
        for name in DTYPE_MAP:
            if name not in f:
                # Synthesize a sentinel column for any field added
                # in a later schema version than the on-disk shard.
                # Helps preserve the contract that a v1.X reader can
                # round-trip any v1.Y (Y <= X) shard byte-equivalent
                # to its original contents.
                #
                # Sprint 8: ``allocator_id`` is new in schema 1.3.
                # Synthesize zeros (the ``"none"`` allocator sentinel,
                # which is the correct semantic for any single-UE
                # legacy shard the reader is being asked to consume).
                #
                # Sprint 9.2: five new fields in schema 1.4. The
                # sentinel defaults below reproduce the v1.1 / v1.3
                # effective behavior under
                # ``rank_selection_policy="ignore_report"``:
                #   scheduled_rank=1 (SISO rank);
                #   precoder_mismatch_db=0.0 (matched-PMI sentinel);
                #   per_layer_sinr_db_str="0.0" (single-layer
                #       sentinel matching one element of magnitude 0);
                #   n_useful_layers=1; rank_selection_policy_id=0
                #       (``"ignore_report"``).
                synth_v1_4 = {
                    "scheduled_rank": 1,
                    "precoder_mismatch_db": 0.0,
                    "per_layer_sinr_db_str": "0.0",
                    "n_useful_layers": 1,
                    "rank_selection_policy_id": 0,
                }
                # Sprint R0.1: the six Block 10 f_ch fields are new
                # in schema 1.5. Synthesize the SISO/AWGN sentinels
                # (FCH_SENTINELS) on any pre-1.5 shard so legacy 1.4
                # data loads under the 1.5 reader with every 1.4-era
                # column untouched -- the additive-only contract the
                # 1.4-byte-identity regression test pins.
                if name in FCH_SENTINELS:
                    n_rows = (
                        int(np.asarray(next(iter(columns.values()))).shape[0])
                        if columns
                        else int(f.attrs.get("n_records", 0))
                    )
                    columns[name] = np.full(
                        n_rows,
                        FCH_SENTINELS[name],
                        dtype=DTYPE_MAP[name],
                    )
                    continue
                if name in synth_v1_4 or name == "allocator_id":
                    n_rows = (
                        int(np.asarray(next(iter(columns.values()))).shape[0])
                        if columns
                        else int(f.attrs.get("n_records", 0))
                    )
                    if name == "allocator_id":
                        columns[name] = np.zeros(n_rows, dtype=DTYPE_MAP[name])
                    elif name == "per_layer_sinr_db_str":
                        columns[name] = np.array([synth_v1_4[name]] * n_rows, dtype=object)
                    else:
                        columns[name] = np.full(
                            n_rows,
                            synth_v1_4[name],
                            dtype=DTYPE_MAP[name],
                        )
                    continue
                raise KeyError(f"load_trace_hdf5: required dataset '{name}' missing from {path}")
            # Phase 3 Sprint 7 housekeeping: force heap-owned
            # arrays inside the ``with h5py.File(...)`` block so
            # the returned columns are not lazy views into the
            # file's memory map. ``np.asarray(dset[:])`` does not
            # always make a copy (numpy may keep h5py's intermediate
            # buffer); ``np.array(..., copy=True)`` always does.
            # Without this, ``records_from_columns`` (which iterates
            # the columns after the file handle has been released)
            # can dereference dangling pointers when libhdf5's
            # process-wide chunk cache reaches an inconsistent state
            # under tight loops, producing the transient segfault
            # surfaced by Sprint 6's tier-A dryrun retry.
            columns[name] = np.array(f[name][:], copy=True)

    records = records_from_columns(columns)
    metadata = {
        "schema_version": schema_version,
        "run_metadata": run_metadata,
        "attack_label_registry": attack_registry,
        "channel_registry": channel_registry,
        "baseline_registry": baseline_registry,
        "allocator_registry": allocator_registry,
    }
    return records, metadata


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _stringify_keys(d: dict[int, str]) -> dict[str, str]:
    """JSON keys must be strings. We round-trip through this helper
    so the on-disk JSON is well-formed and the in-memory dict can
    keep its int keys.
    """
    return {str(k): v for k, v in d.items()}


def _intify_keys(d: dict[str, str]) -> dict[int, str]:
    """Inverse of :func:`_stringify_keys`."""
    return {int(k): v for k, v in d.items()}


# ---------------------------------------------------------------------------
# Convenience: dataclass-as-dict for non-HDF5 consumers
# ---------------------------------------------------------------------------


def record_to_dict(record: WheatleyCSIRecord) -> dict[str, Any]:
    """Convert a single record to a plain dict.

    Useful for ad-hoc logging, JSON dumps, and Pandas DataFrame
    construction without going through HDF5. Field order matches
    :func:`dataclasses.fields` -- i.e., the dataclass declaration
    order, which is also the on-disk dataset order.
    """
    return asdict(record)


# ---------------------------------------------------------------------------
# Default-registry accessors
# ---------------------------------------------------------------------------
#
# The module-level ``ATTACK_LABEL_REGISTRY`` / ``BASELINE_REGISTRY`` /
# ``CHANNEL_REGISTRY`` dicts are the canonical defaults, but exposing
# them directly lets callers mutate the module-level state by
# accident (e.g. ``ATTACK_LABEL_REGISTRY[99] = "test"`` in a test).
# The helpers below return defensive shallow copies so each caller
# gets an independent dict. Phase 3 Sprint 0 introduces them so the
# Sprint 1+ tests can assert "the canonical defaults contain X" via
# a stable accessor name without depending on module-level mutation
# discipline.


def default_attack_label_registry() -> dict[int, str]:
    """Return a fresh copy of :data:`ATTACK_LABEL_REGISTRY`.

    Used by tests and by the offline runner when it needs to record
    "what the canonical mapping was at write time" without risking
    aliasing the module-level dict.
    """
    return dict(ATTACK_LABEL_REGISTRY)


def default_baseline_registry() -> dict[int, str]:
    """Return a fresh copy of :data:`BASELINE_REGISTRY`."""
    return dict(BASELINE_REGISTRY)


def default_channel_registry() -> dict[int, str]:
    """Return a fresh copy of :data:`CHANNEL_REGISTRY`."""
    return dict(CHANNEL_REGISTRY)


def default_allocator_registry() -> dict[int, str]:
    """Return a fresh copy of :data:`ALLOCATOR_REGISTRY` (Sprint 8).

    The allocator registry is consumed by the multi-UE runner to
    stamp ``allocator_id`` on every record. Single-UE traces use
    the ``"none"`` sentinel (id ``0``) so the registry is also
    safe to consult from single-UE code paths.
    """
    return dict(ALLOCATOR_REGISTRY)


def default_rank_selection_policy_registry() -> dict[int, str]:
    """Return a fresh copy of :data:`RANK_SELECTION_POLICY_REGISTRY`
    (Phase 4 Sprint 9.2).

    The rank-selection policy registry is consumed by the Sprint 9.2
    Stage 4a runner refactor to stamp every record with the policy
    the scheduler applied. Defensive copy so test fixtures cannot
    pollute the module-level state.
    """
    return dict(RANK_SELECTION_POLICY_REGISTRY)
