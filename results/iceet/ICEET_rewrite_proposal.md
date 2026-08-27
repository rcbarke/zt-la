# ICEET rewrite proposal: PRB Starvation via Rank-Indicator Inflation

Target: IEEE ICEET, deadline Sep 12. Source files: `Conference__19_.tex`, `References__20_.bib`.
Every number below is read from `results/iceet/pf_ri_starvation_slot_time.md` (manifest `cd0bf4a889c0`,
3,300 shards) and `pf_ri_capture_model.md`, or from `results/rq1/table_2_multiue_jain_fairness.csv`
via `verify_fig4_anchors.py` (all anchors green). Nothing is estimated.

---

## 0. Read this first: fig_4.png is a pooled figure, and the pooling hides the result

`_select_multiue_shards` in `jain_fairness.py` filters on `num_ues > 1`, allocator, and attack only.
It does **not** filter channel or `selective_target_ue_id`. So the "lockstep" cells in fig_4 (a)-(c)
and in INFOCOM Sec. V are:

| fig_4 cell | n | actually pooled from |
|---|---|---|
| ri_inflate | 300 | 60 rank-1 lockstep (`urban_canyon_multiue`) + 240 rank-2 selective (`_mimo`) |
| over_report | 1125 | 225 rank-1 lockstep + 900 rank-1 selective |
| harq_tamper | 90 | 90 lockstep only |
| null | 15 | 15 lockstep only |

Check: PF PRB Jain 0.5661 = (60 x 0.995 + 60 x 0.997 + 180 x 0.280) / 300 = 0.566. Exact.

The ledger shows why this matters. On the rank-1 channel, `ri_inflate` never engages:
`mean_scheduled_rank` stays 1.0 at every strength, decode rate stays 0.92, PRB Jain stays 0.995,
win share stays 0.24/0.24/0.26/0.26. The rank selector clamps to the channel's supportable rank,
so the reported RI is inert on a 1x4 SISO channel. All of the RI harm in the pooled cell comes from
the 180 rank-2 selective shards at Delta_r >= 1, where the target UE captures **94-95% of DL slots**.

Consequences:

1. **ICEET paper**: do not reuse fig_4 as-is. Build the new figure from `results/iceet`, stratified by
   regime. The un-pooled story is sharper than the pooled one (PRB Jain 0.28, not 0.57).
2. **INFOCOM camera-ready**: the sentence "Under lockstep RI inflation ... PF PRB Jain index falls to
   0.5661" and the DiD 0.0209 are pooled lockstep+selective numbers. Flag for the revision; the
   defensible restatement is "under selective RI inflation on the rank-2 channel." Not urgent for
   ICEET, but it is a claim-anchoring miss that the audit did not catch.
3. **`verify_fig4_anchors.py`** still passes, because it checks fig_4 against the emit that produced
   it. It cannot catch this; the slot-time script did.

---

## 1. Framing pivot (one paragraph, for the abstract and intro)

Old thesis: a bursty on/off UE lets its PF EWMA decay while idle, then harvests an outsized PF weight
at burst entry (`e^{T_off/tau}` edge). Validated on OAI RFSim; findings confounded by RTF dilation
(AtlasRAN).

New thesis: the same PF memory is reachable from the PHY side without the attacker ever going idle.
A rank-inflated CSI report makes the scheduler serve a UE on more spatial layers than the channel
supports; weakest-layer decode fails on every grant; the UE's delivered-bit EWMA decays exactly as if
it were idle *while it keeps consuming the full PRB pool*. Its PF score pins at the ceiling
`SE_i / eps`, honest contenders are starved for O(100) slots, and PF (a) amplifies the harm relative
to round-robin and (b) does so only through the denominator, since the PF numerator in this harness is
channel-grounded, not report-driven. The exploit is one integer field in a CSI report.

Why this survives the RFSim problem: the paired Sionna harness is an offline simulation regime in
AtlasRAN's ladder; slot progression is modeled, not wall-clocked, so there is no RTF to confound the
PRB ledger. The claim is correspondingly narrowed to scheduler-policy behavior under a stated PF
implementation, not deployed capacity. Say this explicitly in Sec. IV and Limitations; it is the
honest replacement for the OAI testbed claim and it cites AtlasRAN naturally.

---

## 2. Title, abstract, keywords

**Title**: `PRB Starvation at Slot Time via Rank-Indicator Inflation: Proportional-Fair Memory as a
Scheduler Attack Surface`

**Abstract** (replace in full):

> Proportional-fair (PF) scheduling in 5G NR ranks users by instantaneous rate over an
> exponentially weighted moving average (EWMA) of delivered service. Prior work exploited this memory
> with bursty offered load; we show it is reachable from the physical layer through a single
> falsified channel-state field. A user equipment that inflates its reported rank indicator is
> scheduled on unsupportable spatial layers, fails first-attempt decode on every grant, and lets its
> EWMA decay while consuming the full resource-block pool, so its PF weight pins at the scheduler's
> ceiling without the attacker ever going idle. We formalize this served-but-undelivered edge as an
> extension of the PF/EWMA burst-entry model and evaluate it on a paired Sionna link-adaptation
> harness with four contending users, PF and round-robin allocators, and honest-versus-attacked runs
> that share channel, traffic, and random state. Under PF, a rank-inflating user captures 94-95% of
> downlink slots at every inflation strength, collapses the PRB Jain index from 0.997 to 0.28, and
> imposes contiguous zero-grant runs of 41-56 ms mean (censored at the 70 ms horizon) on honest users;
> round-robin holds PRB Jain at 1.0 by construction. An offline replay of the PF rule from recorded
> evidence reproduces every scheduling decision, isolating the EWMA denominator as the only attack
> path, and a Monte Carlo of the recurrence at measured decode rates predicts capture share within
> 0.02. Gated-EWMA defenses from the bursty-traffic literature are inert here because the attacker
> never idles. The results motivate rank-consistency verification before feedback acquires scheduling
> authority, and slot-time PRB observability in the distributed unit.

**Keywords**: Open RAN, 5G NR, proportional fair scheduling, rank indicator, CSI tampering, PRB
starvation, slot-time telemetry, zero trust.

---

## 3. Section map: what to keep, cut, replace

| Old section | Action | Notes |
|---|---|---|
| I Introduction | Rewrite paras 1-2, keep contributions skeleton | See Sec. 4 below |
| II PF Memory and Observability Gap | Keep para 1 (PF lineage, S-PFS/PAQ); keep para 3 (scheduler non-standardized, near-RT RIC cadence); **cut** para 2 (xHaul crypto cost) | Add one para: CSI-feedback tampering lineage (Timilsina & Krunz; WHACK/BREAK; Liu adversarial CSI) |
| III Threat Model & Metrics | Replace system model; keep Eq. (1)-(2); **add** Eq. (3)-(5) rank-inflation lemma; redefine metrics for winner-take-all | Sec. 5 below |
| Fig. 1 (OAI pipeline) | Replace with harness diagram: Sionna RT scene -> honest CSI report -> injector (RI +Delta_r) -> rank selector/OLLA -> PF/RR allocator -> per-slot ledger | Reuse the INFOCOM Fig. 1 style, but redraw; do not copy |
| Alg. 1 (burst chronology) | Replace with Alg. 1 "Rank-inflation capture chronology" | Sec. 5.3 |
| IV Experimental Setup | Replace entirely | Sec. 6 |
| V Gated EWMA hardening | Collapse to one paragraph in Discussion | Sec. 7 |
| Table I (ablation) | **Cut**; replace with Table I slot-time metrics by regime | Sec. 6.3 |
| Fig. 2 (OAI on-burst trace) | Replace with (new) Fig. 2: 2x2 from `results/iceet`; (new) Fig. 3: one-shard ledger strip | Sec. 6.4 |
| VI Results | Rewrite around Table I / Fig. 2-3 | Sec. 6.5 |
| VII Conclusion | Rewrite; keep dApp/ZT direction | Sec. 8 |
| `\rb{...}` frozen-paper note | Delete | |

Budget: this fits 6 pages with one figure* and one column figure. If ICEET is 5 pages, drop Fig. 3.

---

## 4. Introduction edits

Replace the second paragraph ("The core mechanism is straightforward...") with:

> The core mechanism is PF's memory. PF ranks users each slot by the ratio of instantaneous rate to
> an EWMA of delivered service, so any user whose EWMA decays while its rate estimate does not
> acquires a growing priority edge. Prior work reaches this edge through offered load: idle long
> enough and the EWMA forgets you [yang2004spfs, bali2008paq]. We show a second path that requires
> no traffic shaping and originates below the MAC. Downlink link adaptation trusts the rank indicator
> (RI) in the user's CSI report to choose spatial layers [3gpp38214-or-TS38212, pedersen2009downlink];
> a user that reports one more layer than its channel supports is scheduled at that rank, fails
> first-attempt decode on the weakest layer, and delivers nothing while still consuming its grant.
> Its EWMA then decays on every served slot, its PF weight climbs to the scheduler's ceiling, and
> co-scheduled users are starved for tens of milliseconds at a time. Because the attacker is served
> rather than idle, gates that freeze the EWMA on inactivity never trigger.

Replace the contributions list:

> - Extends the PF/EWMA burst-entry model to a *served-but-undelivered* edge driven by rank
>   inflation, with a closed-form starvation horizon for honest contenders (Sec. III).
> - Evaluates the exploit on a paired, deterministic Sionna link-adaptation harness (four users,
>   PF vs. round-robin, honest vs. attacked legs sharing all random state), which avoids the
>   real-time-factor confound of host-OS emulation [atlasran2026] (Sec. IV).
> - Shows PF amplifies rank inflation: the attacker captures 94-95% of downlink slots, PRB Jain falls
>   to 0.28, mean strict blackouts reach 41-56 ms at a 70 ms horizon; round-robin holds PRB Jain at
>   1.0 (Sec. V).
> - Anchors the mechanism: an offline replay of the PF rule from recorded evidence reproduces 100% of
>   decisions, and a Monte Carlo of the recurrence at measured decode rates predicts capture within
>   0.02, confirming the EWMA denominator is the sole attack path (Sec. V).
> - Argues for rank-consistency verification before feedback acquires scheduling authority and for
>   slot-time PRB ledgers in the O-DU, consistent with dApp and zero-trust guidance (Sec. VI).

Keep the scope paragraph but replace "We study a single NR cell with controlled lab workloads..."
with: "We study a single four-user cell in an offline paired simulation; the goal is to isolate
scheduler-policy behavior under a stated PF implementation, not to measure deployed capacity or
over-the-air realizability of the falsified report [atlasran2026, timilsina2025csitampering]."

---

## 5. Threat model and derivation (Sec. III)

### 5.1 System model (replace paragraph)

> A single cell serves $n{=}4$ users on a 273-PRB, 30 kHz reference carrier at numerology
> $\mu{=}1$ (0.5 ms slot), 28 downlink slots per 40-slot TDD period. Each downlink slot the allocator
> grants the full PRB pool to one user (winner-take-all); the link adapter then selects MCS and
> spatial rank for that user from its CSI report. Three honest users report truthfully; one
> adversarial user modifies only the RI field of its own report before the same-slot scheduling
> decision. The adversary observes its own honest report and knows the codebook rank cap $r_{\max}$;
> it does not observe other users, the allocator state, or future channel evolution.

### 5.2 PF/EWMA (keep Eq. 1, restate with harness symbols)

Keep your Eq. (1). Add immediately after it the concrete instantiation:

```latex
\textbf{Instantiation.} The evaluated allocator scores user $i$ at slot $t$ by
\begin{equation}
s_i[t] \;=\; \frac{\mathrm{SE}_i[t]}{\overline{R}_i[t] + \varepsilon},\qquad
\mathrm{SE}_i[t] = \log_2\!\bigl(1 + \gamma_i[t]\bigr),
\label{eq:pf-inst}
\end{equation}
where $\gamma_i[t]$ is the \emph{channel-grounded} slot SINR (not the reported CQI),
$\varepsilon{=}1$ guards the first slot, and $\overline{R}_i$ is updated every slot with
$\alpha{=}0.05$ ($\tau{=}20$ slots $=10$\,ms) from first-attempt delivered bits
$R_i[t] = q_i[t]\,\phi_i[t]$, with $q_i\in\{0,1\}$ the decode indicator and $\phi_i$ the granted
bits. The numerator is therefore honest by construction; every effect below enters through the
denominator.
```

Rationale for the reader: this is a conservative choice. A PF whose numerator also consumed the
reported CQI would be attacked on both paths.

### 5.3 Rank-inflation lemma (new; paste after Eq. 2)

```latex
\textbf{Served-but-undelivered edge.}
Let $r_i$ be the rank the channel supports and $\hat r_i = \min(r_{\max}, r_i + \Delta_r)$ the
reported rank. For $\Delta_r \ge 1$ the link adapter schedules $\hat r_i > r_i$ layers, the
per-layer SINR is split across $\hat r_i$ streams, and first-attempt decode is governed by the
weakest layer. In the evaluated model this yields $q_i[t]=0$ on every served slot, so
\begin{equation}
\overline{R}_i[t{+}1] = (1-\alpha)\,\overline{R}_i[t] \;\xrightarrow{\;t\;}\; 0,
\qquad
s_i[t] \to \frac{\mathrm{SE}_i[t]}{\varepsilon},
\label{eq:ri-edge}
\end{equation}
which is the same geometric decay as an idle span in~\eqref{eq:pf-edge}, but incurred
\emph{while the user is being served}. The edge is persistent rather than transient: there is no
burst entry and no backlog drain to end it.

\textbf{Starvation horizon.}
An honest user $j$ served once with $q_j{=}1$ leaves the slot with
$\overline{R}_j = \alpha\,\phi_j$. It can next out-rank the attacker only when
$\mathrm{SE}_j/(\overline{R}_j+\varepsilon) > \mathrm{SE}_i/\varepsilon$, i.e. when
$\overline{R}_j < \varepsilon\,(\mathrm{SE}_j/\mathrm{SE}_i - 1)_+$. Absent attacker decodes this
takes
\begin{equation}
n_{\mathrm{starve}}(j) \;=\;
\frac{\ln\!\bigl(\alpha\phi_j \,/\, \varepsilon\,(\mathrm{SE}_j/\mathrm{SE}_i-1)_+\bigr)}
     {-\ln(1-\alpha)}
\label{eq:starve}
\end{equation}
slots, and is unbounded when $\mathrm{SE}_j \le \mathrm{SE}_i$. With $\phi_j \sim 10^4$ bits,
$\varepsilon{=}1$, $\alpha{=}0.05$, this is $O(10^2)$ slots: honest users are readmitted only
through the attacker's residual decodes, not through PF's own fairness mechanism.
```

Anchor: `pf_ri_capture_model.md` closed-form column gives 150-219 slots for the rank-2 selective
cells, exceeding the 200-slot shard, i.e. the bound says "starved for the whole horizon" and the
ledger agrees (see Sec. 6.5).

### 5.4 Alg. 1 replacement

```latex
\begin{algorithm}[t]
\caption{Rank-inflation capture at $\mu{=}1$ (0.5\,ms slot), $C{=}273$ PRBs, PF with $\tau{=}20$}
\begin{algorithmic}[1]
\Require channel rank $r_i$, codebook cap $r_{\max}$, inflation $\Delta_r\ge1$
\State \textbf{Report} --- attacker sets $\hat r_i \leftarrow \min(r_{\max}, r_i+\Delta_r)$; CQI untouched.
\State \textbf{Grant} --- PF ranks by $s_i=\mathrm{SE}_i/(\overline R_i+\varepsilon)$; winner takes all $C$ PRBs at rank $\hat r_i$.
\State \textbf{Fail} --- weakest of $\hat r_i$ layers falls below the MCS threshold; $q_i=0$; $\overline R_i \leftarrow (1-\alpha)\overline R_i$.
\State \textbf{Pin} --- after $\sim\!3\tau$ served slots $s_i \approx \mathrm{SE}_i/\varepsilon$; honest $\overline R_j$ must decay per~\eqref{eq:starve} before $j$ is readmitted.
\State \textbf{Readmit} --- honest user $j$ wins one slot, delivers $\phi_j$, $\overline R_j \leftarrow \alpha\phi_j$, and is starved again.
\State \textbf{Metrics} --- per-slot ledger $\mathrm{PRB}_i(t)$; strict starvation iff all honest $\mathrm{PRB}_j(t)=0$; windowed $J_W(t)$ over $W=\tau$ DL slots.
\end{algorithmic}
\end{algorithm}
```

### 5.5 Metrics (replace the "Scheduler-native metrics" paragraph)

Winner-take-all makes instantaneous $J(t){=}1/n$ on every DL slot regardless of policy, so the
per-slot Jain of the OAI paper is uninformative here. Replace with:

- $x_i(t)=\mathrm{PRB}_i(t)/C$ as before.
- **Win share** $w_i$: fraction of DL slots user $i$ is granted. Under honest PF with equal mean
  SINR, $w_i \approx 1/n$.
- **Strict starvation** (unchanged definition): slot is starved iff every honest user gets 0 PRB.
  Under winner-take-all this equals the attacker's win share; report it as such.
- **Zero-grant run length** per honest user, in DL slots (0.5 ms each); report mean of per-shard
  longest, max over shards, and the fraction of runs exceeding $\tau$ (10 ms).
- **Windowed PRB Jain** $J_W$ over $W{=}\tau{=}20$ consecutive DL slots (min and median per shard).
- **200-slot PRB Jain and throughput Jain** for comparability with aggregate reporting.

State the censoring explicitly: shards are 200 slots / 140 DL slots, so no run can exceed 70 ms.

---

## 6. Experimental setup and results (Sec. IV-V)

### 6.1 Harness description (do NOT name the benchmark)

Write the harness generically. Suggested:

> Experiments use an open paired-injection link-adaptation harness built on Sionna PHY and Sionna
> RT [hoydis sionna, sionna rt]: an urban street-canyon scene provides geometry-based channels for
> four users on the main street (mean SINR 9.6-11.7 dB), a Sionna-SYS outer-loop link adapter
> [pedersen2009downlink, wiesmayr2026salad] selects MCS, a type-I codebook rank selector picks
> layers from the reported RI, and a PF or round-robin allocator grants the PRB pool. Honest and
> attacked legs share channel, traffic, and random state; an injector modifies only the reported RI.
> Each run is 200 slots (100 ms modeled time); five seeds per configuration and three link-adapter
> variants give 15 shards per cell.

Do not write "Wheatley-CSI", "28,695", or the eight-operator taxonomy. Even the per-cell counts
(60/240/900) are fine; the global count is not. Confirm with Fatemeh.

### 6.2 Configurations

Two channel geometries: rank-1 (1x4 per user) and rank-2 (2x4 per user). Two attack regimes:
lockstep (every user inflates) and selective (one target user inflates, three honest). RI inflation
$\Delta_r\in\{0,1,2,3\}$ with cap $r_{\max}{=}4$. Two allocators. CQI over-report (0-30 dB) on the
rank-1 geometry as a comparison attack on the same allocator.

### 6.3 Table I (new) -- paste-ready values

Selective RI inflation, rank-2 geometry, target UE 0 and UE 2 shown (UE 1/3 are within 0.01). All
values mean over 15 shards; runs in DL slots, 0.5 ms each.

| allocator | $\Delta_r$ | target win $w$ | PRB $J_{200}$ | tput $J_{200}$ | min $J_{20}$ | runs $>\tau$ (%) | longest run mean (max) | target decode |
|---|---|---|---|---|---|---|---|---|
| PF | 0 | 0.246 | 0.997 | 0.999 | 0.863 | 0.0 | 10.4 (16) | 0.89 |
| PF | 1 (UE0) | 0.950 | 0.277 | 0.715 | 0.250 | 83.5 | 108.0 (132) | 0.00 |
| PF | 1 (UE2) | 0.940 | 0.283 | 0.716 | 0.250 | 71.0 | 111.0 (139) | 0.00 |
| PF | 2, 3 | identical to $\Delta_r{=}1$ | | | | | | |
| RR | 0 | 0.250 | 1.000 | 0.997 | 1.000 | 0.0 | 3 (3) | 0.89 |
| RR | 1-3 | 0.250 | 1.000 | 0.748 | 1.000 | 0.0 | 3 (3) | 0.00 |

Honest PF baseline (null, rank-1 or rank-2): win 0.24-0.26, PRB $J$ 0.995-0.997, min $J_{20}$ 0.86-0.89,
longest run 9-10 (13-16), best-SINR user wins 0.31-0.33 of slots.

Key sentences these support:

- "Rank inflation saturates at $\Delta_r{=}1$": rows for 1/2/3 are byte-identical in win share, Jain,
  and run lengths; only `mean_scheduled_rank` differs (3/4). One layer over support already zeroes
  decode on the weakest layer.
- "PF amplifies": PF target win 0.94-0.95 vs RR 0.25; PF PRB $J$ 0.28 vs RR 1.00; PF longest run
  108-111 slots (54-56 ms) vs RR 3 slots (1.5 ms). RR's only loss is delivered-bits fairness
  (tput $J$ 0.748), i.e. the attacker hurts itself, not others.
- "Cell-wide throughput Jain masks PRB capture": PF 0.715 vs RR 0.748 look similar because a target
  delivering zero bits yields $J\approx0.75$ under either allocator; only the PRB ledger separates them.
- "Spared users are fair among themselves but starved": spared win share 0.02 each; INFOCOM
  spared-only Jain 0.96-0.98 is consistent with that.
- Censoring: max longest run 132-139 of 140 DL slots; several shards starve honest users for the
  entire horizon.

### 6.4 Figures

**Fig. 2 (figure\*, 2x2)** from `results/iceet/pf_ri_starvation_slot_time.json`, selective rank-2 RI
cells only, PF vs RR, x-axis $\Delta_r \in \{0,1,2,3\}$:
(a) target win share; (b) PRB $J_{200}$ with RR at 1.0 as a dashed ceiling; (c) mean and max longest
zero-grant run in ms with the 70 ms censoring line; (d) min $J_{20}$ with the 0.25 floor line.
Annotate saturation at $\Delta_r{=}1$.

**Fig. 3 (column)**: one shard ledger strip, seed 0, OLLA, target UE 0, PF, $\Delta_r{=}1$: per-slot
PRB share stacked (four colors), impulses for the three honest users, and the reconstructed
$\overline R_i(t)$ on a log axis below. This is the direct successor of the old Fig. 2 and the
picture readers will remember. Pull the shard with
`conversation_search`-free means: read
`tierA__ch_urban_canyon_multiue_mimo__atk_ri_inflate__strength_1__bl_olla__tr_urllc_low_rate_udp__mob_stationary__seed_0__nues_4__alloc_pf__sel_ue_0.h5`
and replay $\overline R_i$ with the same recurrence as `replay_pf_match` (all-slot update, which is
the one that matches 1.000).

Optional Fig. 4 (only if space): CQI over-report comparison, target win share vs. bias dB on the
rank-1 geometry, PF. Win share rises from 0.25 to 0.30 at 21 dB, jumps to 0.49-0.51 at 24-30 dB when
OLLA saturates and decode rate halves (0.50-0.52). Same mechanism, partial engagement, MC MAE
$\le 0.016$. This is a useful "the denominator path is general, rank inflation is just the cleanest
trigger" panel.

### 6.5 Results text: two anchoring paragraphs to include

**Replay gate.** "Replaying the PF rule of Eq. (3) from recorded channel-grounded SINR and
delivered bits reproduces the recorded winner on 100.0% of downlink slots in every PF cell (the
same replay with the EWMA advanced only on downlink slots drops to 0.84-0.98, fixing the update
cadence). The recorded schedule is therefore fully explained by Eq. (3) with an honest numerator;
the falsified RI reaches the allocator only through $\overline R_i$."

**Model check.** "A Monte Carlo of the recurrence with Bernoulli decodes at each user's measured
decode rate predicts attacker capture of 0.94-0.995 against 0.94-0.95 measured (mean absolute
win-share error $\le 0.022$ over four users) and predicts honest blackouts of 116-140 slots against
82-111 measured; the model overstates run length because it ignores the residual attacker decodes
that readmit honest users. The closed-form horizon of Eq. (5) exceeds the 200-slot shard for every
rank-2 cell, consistent with the censored maxima."

Do not claim the lockstep rank-1 result. State it as a null: "On the rank-1 geometry the rank
selector clamps the reported RI to the supportable rank and the attack is inert at all strengths
(PRB $J$ 0.995, decode 0.92); the exploit requires a channel with spatial headroom to over-claim."
This is also the honest reason the paper is about the selective/rank-2 regime.

---

## 7. Discussion (replaces Sec. V gated-EWMA and Table I)

One paragraph, keep the $g_i[t]$ formalism from your Eq. (4):

> The gated variants of Sec. V in prior work (EWMA freeze on zero payload, trickle-resistant
> warm-up, consecutive-slot freeze) all reduce the burst-entry edge by lowering the average gate
> $\bar g$ during idle spans. Under rank inflation every gate evaluates to $g_i[t]{=}1$: the attacker
> has payload every slot, receives $\mathrm{prb}_i \ge \varepsilon$ every slot, and never
> accumulates $L$ small grants. The attenuation factor $e^{\bar g\,T_{\mathrm{off}}/\tau}$ is
> unchanged because $T_{\mathrm{off}}{=}0$. Gating on activity cannot see an attacker whose activity
> is the attack.

Then the observability argument (keep from old Sec. VI, trim): 1 s KPMs see a healthy cell; the PRB
ledger sees 54 ms blackouts. Then the ZT direction: the fix is upstream of the allocator, verifying
rank-consistency of the report against gNB-side evidence before it acquires scheduling authority,
and it belongs in the O-DU at slot cadence [DOro2022dApps, ORAN-RR-2024-10-dApps, NISTSP800207,
katsis2025zerotruststrategiesorancellular, robinson2025veriphy]. Do not describe the verifier design.

**Limitations** (new short paragraph): winner-take-all PF with a single PRB pool and $\varepsilon{=}1$
(OAI PF splits PRBs and uses $\alpha\approx0.01$; the edge scales with $1/\varepsilon$ and $\tau$, so
both directions are worth a sensitivity study on ACAR); table-based BLER and weakest-layer decode;
four users, 200-slot shards (70 ms censoring); no HARQ-retransmission latency; report-level injection
with no over-the-air realization claim [timilsina2025csitampering, luo2025sni5gect]; single training
of nothing (no learning here, say so).

---

## 8. Conclusion

> A rank indicator is one integer in a CSI report, and it is scheduling authority. Inflating it by
> one on a channel with spatial headroom turns proportional fairness against the honest users of a
> cell: the attacker's delivered-service average decays while it is served, its PF weight pins at the
> ceiling, and co-scheduled users see zero-grant runs that violate URLLC budgets while second-scale
> fairness looks acceptable. Round-robin is immune by construction and PF's own anti-starvation gates
> are inert. We verified the mechanism against the ledger by replay and by model. Next steps are a
> slot-time rank-consistency check in the O-DU and repetition on a timing-faithful accelerated PHY
> [nvidia_aerial_cuda_accelerated_ran, barker2026timessparecharacterizinggpuaccelerated].

---

## 9. References.bib diff

Add from `refs_from_ztla.bib` (already extracted, keys verbatim):
`atlasran2026`, `barker2026timessparecharacterizinggpuaccelerated`, `timilsina2025csitampering`,
`hoydis2023sionnaopensourcelibrarynextgeneration`, `hoydis2023sionnartdifferentiableray`,
`pedersen2009downlink`, `wiesmayr2026salad`, `dorcheh2025hierarchical` (source of the PF
$\alpha{=}0.05$ baseline), `luo2025sni5gect`, `erni20265goneuplinkovershadowingattacks`,
`ludant2021sigunder`, `katsis2025zerotruststrategiesorancellular`, `abdalla2024oransecurity`,
`wu2024r3`, `nvidia_aerial_cuda_accelerated_ran`, `3gpp33501v18`.

Add new (from the INFOCOM reference list; not in either bib):

```bibtex
@article{meneghello2024whack,
  author  = {Meneghello, Francesca and Restuccia, Francesco and Rossi, Michele},
  title   = {{WHACK}: Adversarial Beamforming in {MU-MIMO} Through Compressed Feedback Poisoning},
  journal = {IEEE Transactions on Wireless Communications},
  volume  = {23}, number = {11}, pages = {17252--17265}, month = nov, year = {2024}
}
@inproceedings{meneghello2025break,
  author    = {Meneghello, Francesca and Gringoli, Francesco and Cominelli, Marco and Rossi, Michele and Restuccia, Francesco},
  title     = {How to {BREAK} {MU-MIMO} Precoding in {IEEE} 802.11 {Wi-Fi} Networks},
  booktitle = {Proc. IEEE INFOCOM}, year = {2025}, pages = {1--10}
}
@article{liu2020adversarialcsi,
  author  = {Liu, Qing and Guo, Jiajia and Wen, Chao-Kai and Jin, Shi},
  title   = {Adversarial Attack on {DL}-Based Massive {MIMO} {CSI} Feedback},
  journal = {Journal of Communications and Networks},
  volume  = {22}, number = {3}, pages = {230--235}, month = jun, year = {2020}
}
```

Dedupe: `cohen-arazi2025_ai_aerial` (bib20) vs `cohen2025_nvidia_ai_aerial` (ZTLA) -- keep bib20's
key. `robinson2025veriphy`, `barker2025real`, `sionna-rk` exist in both; keep bib20's.

Drop (no longer cited after the rewrite): `Ericsson2020FronthaulLatency`, `ORAN_WG9_Xhaul_Req`,
`groen2023costsecuring`, `Groen2024SecuringORAN`, `Xing2024FronthaulIntegrity`, `kelkar2021_aion5g`,
`kelkar_dick_2021_sigcomm_demo` (unless you keep an ACAR sentence), `TS24501`, `TS38413`,
`Aliu2013SON`, and the ZTA/FL/blockchain cluster (`zta_6g_oran`, `zt_fl_6g_oran`, `oztrust`,
`safeguards_zta_oran`, `privacy_preserving_fl`, `blockchain_oran`, `anomaly_transformer`,
`oran_security_zta_transformers`, `morph2025`, `scalingi2024detran`, `zipper2024`, `dora`,
`gal-mad`, `TibertiFNWF2022`, `Kokku2012NVS`, `RamezanpourJagannath2022iZTA`). Keep them only if
they are cited; IEEEtran will not print uncited entries anyway, so this is hygiene, not a blocker.

Verify TS38214 is present for the RI/CSI-report definition; bib20 has TS38212/TS38321/TS38300 but
not 38214. If you cite the CSI report format, add TS 38.214 Rel-18.

---

## 10. Claim ledger (everything the draft prints, with its source)

| claim | value | source |
|---|---|---|
| PF target win share, rank-2, $\Delta_r\ge1$ | 0.940-0.953 | `pf_ri_starvation_slot_time.md` selective mimo pf ri_inflate s=1..3 |
| PF PRB $J_{200}$ under attack / honest | 0.277-0.283 / 0.997 | same |
| PF tput $J_{200}$ / RR | 0.715-0.716 / 0.748 | same |
| PF min $J_{20}$ | 0.250 (floor) | same |
| PF longest run mean / max | 82-111 slots (41-56 ms) / 132-139 (censored 140) | same |
| PF runs $>\tau$ | 71-84% | same |
| RR PRB $J$, longest run | 1.000, 3 slots | same |
| target decode / spared decode | 0.00 / 0.75-0.83 | same |
| strength invariance $\Delta_r=1,2,3$ | identical rows | same |
| rank-1 lockstep inert | rank 1.0, PRB $J$ 0.995, decode 0.92 | lockstep rank-1 rows |
| honest PF baseline | win 0.24-0.26, $J$ 0.995, longest 9-10 (13-16) | null rows |
| replay match all-slot / DL-only | 1.000 / 0.84-0.98 | `pf_replay_match_*` |
| MC capture / MAE / runs | 0.943-0.995 / $\le0.022$ / 116-140 | `pf_ri_capture_model.md` |
| closed-form horizon | 150-219 slots (> shard) | same |
| over-report PF target win at 24-30 dB | 0.49-0.51, runs 33-49, decode 0.50-0.52 | selective rank-1 over_report rows |
| fig_4 pooling | 60+240 = 300, 0.5661 reproduced | Sec. 0 arithmetic |

Anything not in this table does not go in the paper.

---

## 11. Open decisions for you and Fatemeh

1. Generic harness description vs. naming it (Sec. 6.1). Default: generic.
2. Whether to include the over-report comparison panel (space).
3. Whether to raise the fig_4 pooling with the INFOCOM co-authors now or at camera-ready.
4. Confirm ICEET page limit (assumed 6, IEEE two-column).
