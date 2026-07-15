# Dataset description (v1 release)

Release fingerprint: short_sha=cd0bf4a889c0, schema=1.5, n_scenarios=28695, frozen_at=2026-07-15T18:21:19Z.

## 1. Tier structure

The v1 sweep is partitioned into two mutually exclusive tiers. Tier B is the SRK-online-eligible subset (SISO, single-UE, AWGN / TDL-C / TDL-D, stationary, low-rate URLLC traffic). Tier A covers the offline-only superset that the SRK CUDA channel emulator and RFSim transport cannot reproduce faithfully online: CDL-A, multi-UE and multi-UE-MIMO scenarios, saturating eMBB traffic, and non-zero UE mobility. The full set of nine attacks runs on Tier A; Tier B excludes the RI and PMI attacks because SRK is SISO.

## 2. Per-axis enumeration

- Channels (7): awgn, cdl_a, cdl_a_rt, tdl_c, tdl_d, urban_canyon_multiue, urban_canyon_multiue_mimo. The cdl_a_rt channel is reserved for SRK-RT integration and carries no v1 scenarios; the urban_canyon_multiue_mimo channel exists to surface the rank-2 spatial degrees of freedom that ri_inflate and pmi_randomize exercise.
- Attacks (9): harq_tamper, null, oscillatory, over_report, pmi_randomize, ri_deflate, ri_inflate, targeted_tail, under_report. The ri_inflate / ri_deflate / pmi_randomize trio is Tier-A only (SRK is SISO so these degenerate online). The remaining operators (over_report, under_report, oscillatory, targeted_tail, harq_tamper, plus the null control leg) exercise both tiers.
- Baselines (5): olla, pf, round_robin, salad, salad_cqi. The olla / salad / salad_cqi triad is the inner-controller axis. The pf / round_robin pair is the multi-UE allocator axis; the multi-UE harness places these on a separate field so the inner-controller axis stays orthogonal.
- Selective per-UE: the Sprint 9.5 Phase B/C selective-attacker convention adds a selective_target_ue_id axis (values 0, 1, 2, 3 plus None for lockstep). The multi-UE-MIMO channel only carries selective shards; the lockstep null leg on urban_canyon_multiue serves as the rank-1 reference for the selective block.
- Strength: per-attack grid declared in configs/attacks/<attack>.yaml. Every grid includes a no-op anchor value (strength=0.0 or codebook_index=0) attested by the flat_cell_diagnostic no_op_strength_anchor verdict.
- Seeds: five per cube cell (0-4).
- Traffic: urllc_low_rate_udp (Tier B online) and embb_saturating (Tier A only).
- Mobility: stationary (Tier B online) and mobile_3kmh (Tier A only).

## 3. Per-block cardinality and documented gaps

The v1 archive is partitioned into the following blocks (scenario counts shown reflect the materialized manifest):

- tier_a: tier=A, channels=4, attacks=9, baselines=3, num_ues=1, allocators=1, traffic=2, mobility=2, scenarios=?
- tier_a_multiue: tier=A, channels=1, attacks=4, baselines=3, num_ues=4, allocators=2, traffic=1, mobility=1, scenarios=?
- tier_a_multiue_selective_csi: tier=A, channels=1, attacks=3, baselines=3, num_ues=4, allocators=2, traffic=1, mobility=1, scenarios=?
- tier_a_multiue_selective_spatial: tier=A, channels=1, attacks=2, baselines=3, num_ues=4, allocators=2, traffic=1, mobility=1, scenarios=?
- tier_b: tier=B, channels=3, attacks=6, baselines=3, num_ues=1, allocators=1, traffic=1, mobility=1, scenarios=?
- tier_b_mimo: tier=B, channels=2, attacks=3, baselines=3, num_ues=1, allocators=1, traffic=1, mobility=1, scenarios=?

Documented gaps and their evidence-coverage path:

1. cdl_a_rt has no v1 scenarios. The channel is reserved for the SRK-RT integration milestone scheduled for Phase 5+. The rue_table, jain_fairness, and per_attack_metrics tables carry no cells on this channel.
2. urban_canyon_multiue x targeted_tail has no v1 scenarios. Sprint 9.5 superseded the lockstep targeted_tail with the per-UE selective-attacker convention on the rank-1 multi-UE channel; the evidence path is now jain_fairness_selective.
3. urban_canyon_multiue_mimo x {over_report, under_report, oscillatory, targeted_tail} have no v1 scenarios. The rank-2 MIMO channel exists for the spatial RI/PMI surface (ri_inflate and pmi_randomize); CSI-only attacks would add no new signal on the rank-2 geometry.
4. urban_canyon_multiue_mimo RUE coverage: prior to the Sprint 10 rue_emitter fix, the MIMO channel emitted n_seeds=0 / NaN for every RUE cell because the per-UE selective aggregation was not implemented. The Sprint 10 compute_per_cell_rue_selective_multiue helper pairs each attacked shard with the strength=0 no-op anchor of the same target_ue_id, then averages the per-UE RUE values into a per-seed scalar before bootstrapping. The post-Sprint-10 archive populates every MIMO RUE cell; pre-Sprint-10 archives render the rows as n/a placeholders in Table 3.
