# Dataset axes table (v1 release)

| Axis | Values | Cardinality | Tier coverage | Online eligible | Notes |
| --- | --- | --- | --- | --- | --- |
| allocator (multi-UE only) | pf, round_robin | 2 | A only | no | Multi-UE block only. Single-UE shards have allocator=null in the scenario_tuple. |
| attack | harq_tamper, null, oscillatory, over_report, pmi_randomize, ri_deflate, ri_inflate, targeted_tail, under_report | 9 | A + B (partial; see notes) | partial | ri_inflate / ri_deflate / pmi_randomize are Tier-A only (SRK is SISO and these degenerate online). harq_tamper, over_report, under_report, oscillatory, targeted_tail exercise both tiers. |
| baseline | olla, pf, round_robin, salad, salad_cqi | 5 | A + B | yes | olla / salad / salad_cqi exercise the inner controller axis. pf / round_robin exercise the multi-UE allocator axis; the multi-UE harness places the allocator on a separate field so the inner controller axis is orthogonal. |
| channel | awgn, cdl_a, cdl_a_rt, tdl_c, tdl_d, urban_canyon_multiue, urban_canyon_multiue_mimo | 7 | B: 3, A only: 4 | partial | cdl_a_rt reserved for SRK-RT integration (no v1 scenarios). urban_canyon_multiue_mimo carries the rank-2 spatial surface for ri_inflate / pmi_randomize. |
| mobility | stationary, mobile_3kmh | 2 | A only carries mobile_3kmh | partial | Stationary is the Tier-B online-eligible mode; mobile scenarios are Tier-A only. |
| num_ues | 1, 4 | 2 | A only carries num_ues=4 | partial | Single-UE shards have num_ues=1 (default). Multi-UE shards carry num_ues=4 across both lockstep and selective regimes. |
| seed | 0, 1, 2, 3, 4 (per-cell) | 5 | A + B | yes | Five seeds per cube cell. Bootstrap CIs are computed by paired-bootstrap-on-difference (the gate (b) convention) with the seed list as the resample unit. |
| selective_target_ue_id | 0, 1, 2, 3 (and None for lockstep) | 4 | A only | no | Sprint 9.5 Phase B/C selective-attacker convention. Lockstep shards carry None; selective shards stamp the integer. The multi-UE-MIMO channel only has selective shards (the lockstep null leg on urban_canyon_multiue serves as the rank-1 reference). |
| strength (per-attack) |  | 0 | follows attack tier | follows attack | Strength field varies by attack. Cardinality is the sum of per-attack grid lengths. Every grid includes a no-op anchor value (0.0 or codebook_index=0) attested by the flat_cell_diagnostic no_op_strength_anchor verdict. |
| traffic | urllc_low_rate_udp, embb_saturating | 2 | A only carries embb_saturating | partial | urllc_low_rate_udp is the Tier-B online-eligible mode; embb_saturating is Tier-A only because the SRK transport budget does not support saturating eMBB. |

Per-axis enumeration of the v1 sweep cube. Cardinality is read from the materialized manifest when a check_dataset_report payload is available; otherwise it reflects the YAML grid size.
